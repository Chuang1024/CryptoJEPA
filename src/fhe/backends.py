"""Computation backends for the slot-level CryptoJEPA graph.

* ``SimBackend``: plaintext numpy simulation of the exact slot operations
  (rotations, masks, BSGS products, block sums).  Correctness reference only.
* ``FHEBackend``: real OpenFHE CKKS evaluation in ``FIXEDMANUAL`` scaling mode:
  ``mul_pt`` / ``mul_ct`` / ``square`` return an *unrescaled* (noise degree 2)
  ciphertext and ``rescale`` normalises it (one multiplicative level).  The
  operator layer batches products and calls ``rescale`` explicitly, which makes
  the homomorphic cost deterministic and avoids the repeated automatic
  rescaling / level-adjustment overhead of ``FLEXIBLEAUTO``.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import layout


@dataclass
class Stats:
    add: int = 0
    add_pt: int = 0
    mul_pt: int = 0
    mul_ct: int = 0
    square: int = 0
    rotate: int = 0
    rescale: int = 0
    level_burn: int = 0
    encrypt: int = 0
    decrypt: int = 0
    times: dict = field(default_factory=dict)

    def time(self, key: str, dt: float):
        self.times[key] = self.times.get(key, 0.0) + dt

    def as_dict(self, include_times: bool = True) -> dict:
        d = {
            "add": self.add, "add_pt": self.add_pt, "mul_pt": self.mul_pt,
            "mul_ct": self.mul_ct, "square": self.square, "rotate": self.rotate,
            "rescale": self.rescale, "level_burn": self.level_burn,
            "encrypt": self.encrypt, "decrypt": self.decrypt,
        }
        if include_times:
            d["times_s"] = {k: round(v, 6) for k, v in self.times.items()}
        return d


class SimBackend:
    """numpy slot simulator (correctness reference only)."""

    name = "sim"

    def __init__(self):
        self.stats = Stats()

    def pt(self, vec, level: int = 0) -> np.ndarray:
        return np.asarray(vec, dtype=np.float64).reshape(-1).copy()

    def make_ct(self, vec) -> np.ndarray:
        self.stats.encrypt += 1
        return self.pt(vec)

    def encrypt(self, vec) -> np.ndarray:
        return self.make_ct(vec)

    def decrypt(self, ct) -> np.ndarray:
        self.stats.decrypt += 1
        return np.asarray(ct, dtype=np.float64).copy()

    def add(self, a, b):
        self.stats.add += 1
        return a + b

    def add_pt(self, a, p):
        self.stats.add_pt += 1
        return a + p

    def mul_pt(self, a, p):
        self.stats.mul_pt += 1
        return a * p

    def mul_ct(self, a, b):
        self.stats.mul_ct += 1
        return a * b

    def square(self, a):
        self.stats.square += 1
        return a * a

    def rescale(self, a):
        # no-op in the plaintext simulator
        return a

    def rot(self, a, s: int):
        if s == 0:
            return a
        self.stats.rotate += 1
        return np.roll(a, -s)  # R_s(x)[i] = x[(i+s) mod M]

    def level(self, a) -> int:
        return 0

    def noise_deg(self, a) -> int:
        return 1

    def burn_to(self, a, target_level: int):
        return a


class FHEBackend:
    """OpenFHE CKKS backend (FIXEDMANUAL scaling, real ciphertexts)."""

    name = "fhe"

    def __init__(self, cc, public_key=None, secret_key=None, stats: Optional[Stats] = None):
        self.cc = cc
        self.pk = public_key
        self.sk = secret_key
        self.stats = stats or Stats()
        self._ones_pt = None

    # ---- setup -----------------------------------------------------------
    def pt(self, vec, level: int = 0):
        arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float64).reshape(-1))
        assert arr.shape[0] == layout.M, arr.shape
        return self.cc.MakeCKKSPackedPlaintext(arr, 1, int(level))

    def make_ct(self, vec):
        assert self.pk is not None, "public key required for encryption"
        t0 = time.perf_counter()
        ct = self.cc.Encrypt(self.pk, self.pt(vec, 0))
        self.stats.encrypt += 1
        self.stats.time("encrypt", time.perf_counter() - t0)
        return ct

    def encrypt(self, vec):
        return self.make_ct(vec)

    def decrypt(self, ct) -> np.ndarray:
        assert self.sk is not None, "secret key required for decryption"
        t0 = time.perf_counter()
        p = self.cc.Decrypt(self.sk, ct)
        p.SetLength(layout.M)
        out = np.asarray(p.GetRealPackedValueArray(), dtype=np.float64).reshape(-1)
        self.stats.decrypt += 1
        self.stats.time("decrypt", time.perf_counter() - t0)
        return out

    # ---- arithmetic (raw ops return pending noise-degree-2 ciphertexts) ----
    def add(self, a, b):
        t0 = time.perf_counter()
        r = self.cc.EvalAdd(a, b)
        self.stats.add += 1
        self.stats.time("add", time.perf_counter() - t0)
        return r

    def add_pt(self, a, p):
        t0 = time.perf_counter()
        r = self.cc.EvalAdd(a, p)
        self.stats.add_pt += 1
        self.stats.time("add_pt", time.perf_counter() - t0)
        return r

    def mul_pt(self, a, p):
        t0 = time.perf_counter()
        r = self.cc.EvalMult(a, p)
        self.stats.mul_pt += 1
        self.stats.time("mul_pt", time.perf_counter() - t0)
        return r

    def mul_ct(self, a, b):
        t0 = time.perf_counter()
        r = self.cc.EvalMult(a, b)
        self.stats.mul_ct += 1
        self.stats.time("mul_ct", time.perf_counter() - t0)
        return r

    def square(self, a):
        t0 = time.perf_counter()
        r = self.cc.EvalSquare(a)
        self.stats.square += 1
        self.stats.time("square", time.perf_counter() - t0)
        return r

    def rescale(self, a):
        t0 = time.perf_counter()
        r = self.cc.Rescale(a)
        self.stats.rescale += 1
        self.stats.time("rescale", time.perf_counter() - t0)
        return r

    def rot(self, a, s: int):
        if s == 0:
            return a
        t0 = time.perf_counter()
        r = self.cc.EvalRotate(a, int(s))
        self.stats.rotate += 1
        self.stats.time("rotate", time.perf_counter() - t0)
        return r

    def level(self, a) -> int:
        try:
            return int(a.GetLevel())
        except Exception:
            return 0

    def noise_deg(self, a) -> int:
        try:
            return int(a.GetNoiseScaleDeg())
        except Exception:
            return 1

    def burn_to(self, a, target_level: int):
        """Raise a normal ciphertext to ``target_level`` by multiplying by 1."""
        if self._ones_pt is None:
            self._ones_pt = self.pt(np.ones(layout.M, dtype=np.float64), 0)
        while self.level(a) < target_level:
            a = self.rescale(self.mul_pt(a, self._ones_pt))
            self.stats.level_burn += 1
        return a

    # ---- serialization ----------------------------------------------------
    def serialize_ct(self, ct) -> bytes:
        from openfhe import BINARY, Serialize

        t0 = time.perf_counter()
        blob = Serialize(ct, BINARY)
        self.stats.time("serialize_ct", time.perf_counter() - t0)
        return bytes(blob)

    def deserialize_ct(self, blob: bytes):
        from openfhe import BINARY, DeserializeCiphertextString

        t0 = time.perf_counter()
        ct = DeserializeCiphertextString(blob, BINARY)
        self.stats.time("deserialize_ct", time.perf_counter() - t0)
        return ct
