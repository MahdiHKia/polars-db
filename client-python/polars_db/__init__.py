"""polars-db Python client.

Two query APIs are provided:

**Phase 1** — custom expression builders (``polars_db.col``):

    import polars_db
    from polars_db import col

    db = polars_db.connect("localhost:7687")
    result = (
        db.frame("users")
          .filter(col("age") > 25)
          .collect()
    )

**Phase 2** — native Polars Expr (``db.native_frame``):

    import polars as pl

    result = (
        db.native_frame("users")
          .filter(pl.col("age") > 25)
          .with_columns([pl.col("age") * 2 .alias("age2")])
          .collect()
    )

    db.drop("users")
    db.close()
"""

from __future__ import annotations

from polars_db.connection import Connection
from polars_db.frame import (
    AggExpr,
    Expr,
    FilterExpr,
    GroupByFrame,
    NativeGroupByFrame,
    NativeLazyFrame,
    RemoteLazyFrame,
    col,
)

__all__ = [
    "connect",
    "col",
    "Connection",
    "Expr",
    "FilterExpr",
    "AggExpr",
    "GroupByFrame",
    "RemoteLazyFrame",
    "NativeLazyFrame",
    "NativeGroupByFrame",
]


def connect(addr: str) -> Connection:
    """Connect to a polars-db server.

    Args:
        addr: ``"host:port"`` string (e.g. ``"localhost:7687"``).

    Returns:
        A :class:`~polars_db.connection.Connection` ready to use.

    Example::

        db = polars_db.connect("localhost:7687")
    """
    host, _, port_str = addr.rpartition(":")
    if not host:
        raise ValueError(f"invalid address {addr!r}: expected 'host:port'")
    port = int(port_str)
    return Connection(host, port)
