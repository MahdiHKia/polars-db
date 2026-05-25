"""polars-db Python client.

Example::

    import polars_db
    from polars_db import col
    import polars as pl

    db = polars_db.connect("localhost:7687")

    df = pl.DataFrame({"name": ["Alice", "Bob"], "age": [31, 24]})
    db.set("users", df)

    result = (
        db.frame("users")
          .filter(col("age") > 25)
          .collect()
    )

    db.drop("users")
    db.close()
"""

from __future__ import annotations

from polars_db.connection import Connection
from polars_db.frame import AggExpr, Expr, FilterExpr, GroupByFrame, RemoteLazyFrame, col

__all__ = [
    "connect",
    "col",
    "Connection",
    "Expr",
    "FilterExpr",
    "AggExpr",
    "GroupByFrame",
    "RemoteLazyFrame",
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
