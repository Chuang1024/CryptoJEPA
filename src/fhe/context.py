"""OpenFHE CKKS context, key generation and serialization helpers.

Security: 128-bit classical security (``HEStd_128_classic``) enforced by OpenFHE.
At ring dimension 2^16 this permits up to 30 multiplicative levels with a 60-bit
first modulus and 40-bit scaling modulus; CryptoJEPA-Tiny uses 26.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import numpy as np

from . import layout

DEFAULT_FHE_CFG = {
    "ring_dim": 65536,
    "first_mod_bits": 60,
    "scaling_mod_bits": 40,
    "multiplicative_depth": 28,
    "batch_size": 32768,
}


@dataclass
class KeyPaths:
    root: str
    context: str = "crypto_context.bin"
    public_key: str = "public_key.bin"
    secret_key: str = "secret_key.bin"
    eval_mult_key: str = "eval_mult_key.bin"
    eval_rot_key: str = "eval_rot_key.bin"
    meta: str = "meta.json"

    def path(self, name: str) -> str:
        return os.path.join(self.root, name)


def build_context(cfg: dict | None = None, verbose: bool = True):
    """Create the CKKS crypto context (client side)."""
    from openfhe import (
        CCParamsCKKSRNS,
        CryptoContext,
        GenCryptoContext,
        PKESchemeFeature,
        ScalingTechnique,
        SecurityLevel,
    )

    c = dict(DEFAULT_FHE_CFG)
    if cfg:
        c.update(cfg)
    p = CCParamsCKKSRNS()
    p.SetMultiplicativeDepth(int(c["multiplicative_depth"]))
    p.SetScalingModSize(int(c["scaling_mod_bits"]))
    p.SetFirstModSize(int(c["first_mod_bits"]))
    p.SetRingDim(int(c["ring_dim"]))
    p.SetBatchSize(int(c["batch_size"]))
    p.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    # FIXEDMANUAL: explicit rescaling with deterministic multiplicative levels
    # (the operator layer batches products and rescales once per level).
    p.SetScalingTechnique(ScalingTechnique.FIXEDMANUAL)
    cc = GenCryptoContext(p)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.KEYSWITCH)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    if verbose:
        print(
            f"[CKKS] ringDim={cc.GetRingDimension()} slots={cc.GetRingDimension() // 2} "
            f"depth={c['multiplicative_depth']} firstMod={c['first_mod_bits']} "
            f"scaleMod={c['scaling_mod_bits']} security=HEStd_128_classic"
        )
    return cc


def generate_keys(cc, rotation_indices=None, verbose: bool = True):
    """Generate key pair and evaluation keys; returns (keypair, timings)."""
    if rotation_indices is None:
        rotation_indices = layout.all_rotation_indices()
    timings = {}
    t0 = time.perf_counter()
    keys = cc.KeyGen()
    timings["keygen_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cc.EvalMultKeyGen(keys.secretKey)
    timings["eval_mult_keygen_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cc.EvalRotateKeyGen(keys.secretKey, list(rotation_indices))
    timings["eval_rot_keygen_s"] = time.perf_counter() - t0
    timings["n_rotation_keys"] = len(rotation_indices)
    if verbose:
        print(f"[CKKS] keygen: {timings}")
    return keys, timings


# ---- serialization -----------------------------------------------------------
def _write(path: str, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mode = "wb" if isinstance(data, (bytes, bytearray)) else "w"
    with open(path, mode) as f:
        f.write(data)


def _read(path: str):
    with open(path, "rb") as f:
        return f.read()


def save_client_material(cc, keys, root: str, rotation_indices=None, verbose: bool = True):
    """Serialize context, public key, secret key and evaluation keys to ``root``."""
    from openfhe import (
        BINARY,
        Serialize,
        SerializeEvalAutomorphismKeyString,
        SerializeEvalMultKeyString,
    )

    kp = KeyPaths(root)
    sizes = {}
    t0 = time.perf_counter()
    _write(kp.path(kp.context), Serialize(cc, BINARY))
    _write(kp.path(kp.public_key), Serialize(keys.publicKey, BINARY))
    _write(kp.path(kp.secret_key), Serialize(keys.secretKey, BINARY))
    sizes["context_bytes"] = os.path.getsize(kp.path(kp.context))
    sizes["public_key_bytes"] = os.path.getsize(kp.path(kp.public_key))
    sizes["secret_key_bytes"] = os.path.getsize(kp.path(kp.secret_key))
    t0 = time.perf_counter()
    _write(kp.path(kp.eval_mult_key), SerializeEvalMultKeyString(BINARY, ""))
    sizes["eval_mult_key_bytes"] = os.path.getsize(kp.path(kp.eval_mult_key))
    _write(kp.path(kp.eval_rot_key), SerializeEvalAutomorphismKeyString(BINARY, ""))
    sizes["eval_rot_key_bytes"] = os.path.getsize(kp.path(kp.eval_rot_key))
    sizes["eval_key_bytes"] = sizes["eval_mult_key_bytes"] + sizes["eval_rot_key_bytes"]
    sizes["serialization_s"] = time.perf_counter() - t0
    meta = {
        "rotation_indices": list(rotation_indices) if rotation_indices is not None else layout.all_rotation_indices(),
        "sizes": sizes,
    }
    _write(kp.path(kp.meta), json.dumps(meta, indent=2))
    if verbose:
        print(f"[CKKS] serialized client material to {root}: {sizes}")
    return sizes


def export_server_bundle(client_keydir: str, server_dir: str, verbose: bool = True):
    """Copy public material (context, public key, eval keys, meta) to a server dir.

    The secret key is never copied.  The server process is only given this directory.
    """
    import shutil

    kp = KeyPaths(client_keydir)
    os.makedirs(server_dir, exist_ok=True)
    copied = {}
    for name in [kp.context, kp.public_key, kp.eval_mult_key, kp.eval_rot_key, kp.meta]:
        src = kp.path(name)
        dst = os.path.join(server_dir, name)
        shutil.copyfile(src, dst)
        copied[name] = os.path.getsize(dst)
    if verbose:
        print(f"[CKKS] exported server bundle to {server_dir}: {copied}")
    return copied


def load_context(root: str):
    from openfhe import BINARY, DeserializeCryptoContextString

    kp = KeyPaths(root)
    return DeserializeCryptoContextString(_read(kp.path(kp.context)), BINARY)


def load_public_key(root: str):
    from openfhe import BINARY, DeserializePublicKeyString

    kp = KeyPaths(root)
    return DeserializePublicKeyString(_read(kp.path(kp.public_key)), BINARY)


def load_secret_key(root: str):
    from openfhe import BINARY, DeserializePrivateKeyString

    kp = KeyPaths(root)
    return DeserializePrivateKeyString(_read(kp.path(kp.secret_key)), BINARY)


def load_eval_keys(root: str, verbose: bool = True):
    """Load the evaluation keys into OpenFHE's static key cache (server side)."""
    from openfhe import (
        BINARY,
        DeserializeEvalAutomorphismKeyString,
        DeserializeEvalMultKeyString,
    )

    kp = KeyPaths(root)
    t0 = time.perf_counter()
    DeserializeEvalMultKeyString(_read(kp.path(kp.eval_mult_key)), BINARY)
    t1 = time.perf_counter()
    DeserializeEvalAutomorphismKeyString(_read(kp.path(kp.eval_rot_key)), BINARY)
    t2 = time.perf_counter()
    timings = {"eval_mult_load_s": t1 - t0, "eval_rot_load_s": t2 - t1}
    if verbose:
        print(f"[CKKS] loaded evaluation keys: {timings}")
    return timings
