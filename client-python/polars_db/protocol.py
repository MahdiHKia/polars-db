"""Wire protocol constants and payload serialization helpers.

Every message on the wire is:
    [4 bytes: total_len u32 LE]  <- length of (tag + payload), not including these 4 bytes
    [1 byte:  tag]
    [N bytes: payload]

Name strings inside payloads use a 2-byte (u16 LE) length prefix.
"""

from __future__ import annotations

import io
import json
import struct

import polars as pl

# ── Message type tags ────────────────────────────────────────────────────────
TAG_SET: int = 0x01
TAG_GET: int = 0x02
TAG_QUERY: int = 0x03          # Phase 1: JSON expression-tree query
TAG_LIST: int = 0x04
TAG_DROP: int = 0x05
TAG_NATIVE_QUERY: int = 0x06   # Phase 2: native Polars Expr JSON query
TAG_OK: int = 0x10
TAG_ERR: int = 0x11


# ── Name encoding ─────────────────────────────────────────────────────────────

def encode_name(name: str) -> bytes:
    """Encode a frame name with a 2-byte (u16 LE) length prefix."""
    name_bytes = name.encode("utf-8")
    return struct.pack("<H", len(name_bytes)) + name_bytes


# ── DataFrame serialization ───────────────────────────────────────────────────

def ipc_to_bytes(df: pl.DataFrame) -> bytes:
    """Serialize a Polars DataFrame to Arrow IPC stream format."""
    buf = io.BytesIO()
    df.write_ipc_stream(buf)
    return buf.getvalue()


def bytes_to_ipc(data: bytes) -> pl.DataFrame:
    """Deserialize Arrow IPC stream bytes to a Polars DataFrame."""
    return pl.read_ipc_stream(io.BytesIO(data))


# ── Payload builders ──────────────────────────────────────────────────────────

def encode_set(name: str, df: pl.DataFrame) -> bytes:
    """Build the payload for a SET command."""
    return encode_name(name) + ipc_to_bytes(df)


def encode_get(name: str) -> bytes:
    """Build the payload for a GET command."""
    return encode_name(name)


def encode_query(name: str, plan: dict) -> bytes:  # type: ignore[type-arg]
    """Build the payload for a QUERY command."""
    plan_bytes = json.dumps(plan).encode("utf-8")
    return encode_name(name) + plan_bytes


def encode_list() -> bytes:
    """Build the (empty) payload for a LIST command."""
    return b""


def encode_drop(name: str) -> bytes:
    """Build the payload for a DROP command."""
    return encode_name(name)


def encode_native_query(name: str, plan: dict) -> bytes:  # type: ignore[type-arg]
    """Build the payload for a NATIVE_QUERY command (Phase 2).

    The plan contains native Polars ``Expr`` JSON from
    ``expr.meta.serialize(format="json")``.
    """
    plan_bytes = json.dumps(plan).encode("utf-8")
    return encode_name(name) + plan_bytes
