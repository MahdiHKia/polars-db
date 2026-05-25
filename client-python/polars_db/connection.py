"""TCP connection to a polars-db server.

Wire format (same as server/src/protocol.rs):

    [4 bytes: total_len u32 LE]   <- length of (tag + payload)
    [1 byte:  tag]
    [N bytes: payload]
"""

from __future__ import annotations

import json
import socket
import struct
from typing import Any

import polars as pl

from polars_db.frame import NativeLazyFrame, RemoteLazyFrame
from polars_db.protocol import (
    TAG_DROP,
    TAG_ERR,
    TAG_GET,
    TAG_LIST,
    TAG_NATIVE_QUERY,
    TAG_OK,
    TAG_QUERY,
    TAG_SET,
    bytes_to_ipc,
    encode_drop,
    encode_get,
    encode_list,
    encode_native_query,
    encode_query,
    encode_set,
)


class Connection:
    """A synchronous connection to a polars-db server.

    Use :func:`polars_db.connect` to create one.

    Supports the context-manager protocol::

        with polars_db.connect("localhost:7687") as db:
            db.set("orders", df)
    """

    def __init__(self, host: str, port: int) -> None:
        # Prefer IPv4 to avoid proxy/NAT issues with dual-stack loopback.
        # getaddrinfo returns IPv6 first on many systems; we reorder to try IPv4 first.
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        ipv4 = [i for i in infos if i[0] == socket.AF_INET]
        ordered = ipv4 + [i for i in infos if i[0] != socket.AF_INET]
        last_exc: Exception = OSError("no addresses to connect to")
        for _family, _type, _proto, _canon, addr_tuple in ordered:
            try:
                s = socket.socket(_family, _type, _proto)
                s.connect(addr_tuple)
                self._sock = s
                break
            except OSError as exc:
                last_exc = exc
        else:
            raise last_exc
        # Use a buffered file-like wrapper for easy recv
        self._file = self._sock.makefile("rb")

    # ── Low-level framing ─────────────────────────────────────────────────────

    def _send_message(self, tag: int, payload: bytes) -> None:
        """Send one framed message."""
        total_len = 1 + len(payload)  # tag byte + payload
        header = struct.pack("<I", total_len)
        self._sock.sendall(header + bytes([tag]) + payload)

    def _recv_message(self) -> tuple[int, bytes]:
        """Receive one framed message.  Returns ``(tag, payload)``."""
        header = self._file.read(4)
        if len(header) < 4:
            raise ConnectionError("server closed connection")
        (total_len,) = struct.unpack("<I", header)
        body = self._file.read(total_len)
        if len(body) < total_len:
            raise ConnectionError("incomplete message from server")
        tag = body[0]
        payload = body[1:]
        return tag, payload

    def _exchange(self, tag: int, payload: bytes) -> bytes:
        """Send a command and return the OK payload, or raise on ERR."""
        self._send_message(tag, payload)
        resp_tag, resp_payload = self._recv_message()
        if resp_tag == TAG_ERR:
            raise RuntimeError(f"server error: {resp_payload.decode('utf-8', errors='replace')}")
        if resp_tag != TAG_OK:
            raise RuntimeError(f"unexpected response tag: 0x{resp_tag:02x}")
        return resp_payload

    # ── Public API ────────────────────────────────────────────────────────────

    def set(self, name: str, df: pl.DataFrame) -> None:
        """Store a DataFrame on the server under *name*.

        Args:
            name: Key to store the frame under.
            df: The Polars DataFrame to upload.
        """
        self._exchange(TAG_SET, encode_set(name, df))

    def get(self, name: str) -> pl.DataFrame:
        """Retrieve a full DataFrame from the server.

        Args:
            name: Key of the stored frame.

        Returns:
            The frame as a local Polars DataFrame.
        """
        payload = self._exchange(TAG_GET, encode_get(name))
        return bytes_to_ipc(payload)

    def list(self) -> list[str]:
        """List the names of all stored frames.

        Returns:
            Sorted list of frame names.
        """
        payload = self._exchange(TAG_LIST, encode_list())
        return json.loads(payload)

    def drop(self, name: str) -> None:
        """Delete a named frame from the server.

        Args:
            name: Key of the frame to delete.
        """
        self._exchange(TAG_DROP, encode_drop(name))

    def frame(self, name: str) -> RemoteLazyFrame:
        """Return a Phase 1 lazy query proxy for the named remote frame.

        Expressions are built with ``polars_db.col()`` rather than
        ``polars.col()``.  Use :meth:`native_frame` for full Polars Expr support.

        Args:
            name: Key of the frame to query.

        Returns:
            A :class:`~polars_db.frame.RemoteLazyFrame` you can chain
            ``.filter()``, ``.select()``, etc. on.  Call ``.collect()``
            to execute the query and get back a Polars DataFrame.
        """
        return RemoteLazyFrame(self, name)

    def native_frame(self, name: str) -> NativeLazyFrame:
        """Return a Phase 2 lazy query proxy that accepts native ``polars.Expr``.

        Supports the **full** Polars expression API: window functions,
        ``with_columns``, complex aggregations, and anything else the installed
        Polars version understands.  Expressions are serialised via
        ``expr.meta.serialize(format="json")`` and sent using
        ``TAG_NATIVE_QUERY`` (0x06).

        Args:
            name: Key of the frame to query.

        Returns:
            A :class:`~polars_db.frame.NativeLazyFrame` you can chain
            Polars-native operations on.  Call ``.collect()`` to execute.
        """
        return NativeLazyFrame(self, name)

    def _query(self, name: str, plan: dict[str, Any]) -> pl.DataFrame:
        """Internal: send a QUERY command and decode the response."""
        payload = self._exchange(TAG_QUERY, encode_query(name, plan))
        return bytes_to_ipc(payload)

    def _native_query(self, name: str, plan: dict[str, Any]) -> pl.DataFrame:
        """Internal: send a NATIVE_QUERY command and decode the response."""
        payload = self._exchange(TAG_NATIVE_QUERY, encode_native_query(name, plan))
        return bytes_to_ipc(payload)

    # ── Context manager ───────────────────────────────────────────────────────

    def close(self) -> None:
        """Close the underlying TCP connection."""
        try:
            self._file.close()
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> Connection:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
