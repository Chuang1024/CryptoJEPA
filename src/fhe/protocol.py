"""Length-prefixed message framing for the client/server demo.

Request  = 4-byte header length + JSON header + concatenated blobs
Response = 4-byte header length + JSON header + y_blob

A request header contains ``recipe`` (single|packed|naive|reuse), ``B``,
``sample`` and a list of blob specs ``[{"name": ..., "nbytes": ...}, ...]``.
"""
from __future__ import annotations

import json
import struct
import socket

U32 = struct.Struct(">I")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError(f"connection closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def pack_message(header: dict, blobs: list[bytes]) -> bytes:
    h = json.dumps(header).encode("utf-8")
    return U32.pack(len(h)) + h + b"".join(blobs)


def unpack_message(data: bytes):
    (hlen,) = U32.unpack_from(data, 0)
    header = json.loads(data[4:4 + hlen].decode("utf-8"))
    off = 4 + hlen
    blobs = []
    for spec in header.get("blobs", []):
        n = int(spec["nbytes"])
        blobs.append(data[off: off + n])
        off += n
    return header, blobs


def send_message(sock: socket.socket, header: dict, blobs: list[bytes]):
    sock.sendall(pack_message(header, blobs))


def recv_message(sock: socket.socket):
    (hlen,) = U32.unpack(_recv_exact(sock, 4))
    h = json.loads(_recv_exact(sock, hlen).decode("utf-8"))
    blobs = []
    for spec in h.get("blobs", []):
        blobs.append(_recv_exact(sock, int(spec["nbytes"])))
    return h, blobs
