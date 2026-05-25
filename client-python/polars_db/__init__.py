"""polars-db Python client.

Two query APIs are selected at connection time via the ``native`` flag:

**Phase 1** — custom expression builders (``polars_db.col``):

    import polars_db
    from polars_db import col

    db = polars_db.connect("localhost:7687")
    result = (
        db.frame("users")
          .filter(col("age") > 25)
          .collect()
    )

**Phase 2** — native Polars Expr (``native=True``):

    import polars as pl
    import polars_db

    db = polars_db.connect("localhost:7687", native=True)
    result = (
        db.frame("users")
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
]


def connect(addr: str, *, native: bool = False) -> Connection:
    """Connect to a polars-db server.

    Args:
        addr: ``"host:port"`` string (e.g. ``"localhost:7687"``).
        native: When ``True``, :meth:`~polars_db.connection.Connection.frame`
            returns a :class:`~polars_db.frame.NativeLazyFrame` that accepts
            native ``polars.Expr`` objects (Phase 2 — full Polars API parity).
            When ``False`` (default), ``frame()`` returns a
            :class:`~polars_db.frame.RemoteLazyFrame` that uses the
            ``polars_db.col()`` expression builder (Phase 1).

    Returns:
        A :class:`~polars_db.connection.Connection` ready to use.

    Examples::

        # Phase 1 — JSON expression tree
        db = polars_db.connect("localhost:7687")
        db.frame("orders").filter(col("age") > 30).collect()

        # Phase 2 — native Polars Expr
        db = polars_db.connect("localhost:7687", native=True)
        db.frame("orders").filter(pl.col("age") > 30).collect()
    """
    host, _, port_str = addr.rpartition(":")
    if not host:
        raise ValueError(f"invalid address {addr!r}: expected 'host:port'")
    port = int(port_str)
    return Connection(host, port, native=native)
