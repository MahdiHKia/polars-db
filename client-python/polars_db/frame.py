"""RemoteLazyFrame and expression builders for polars-db queries.

Two query APIs are provided:

**Phase 1 — custom expression builders** (``polars_db.col``):

    from polars_db import col

    result = (
        db.frame("users")
          .filter(col("age") > 25)
          .select(["name", "country"])
          .collect()
    )

**Phase 2 — native Polars Expr** (``db.native_frame``):

    import polars as pl

    result = (
        db.native_frame("users")
          .filter(pl.col("age") > 25)
          .with_columns([pl.col("revenue").alias("rev")])
          .group_by(["country"])
          .agg([pl.col("rev").sum()])
          .sort(["rev"], descending=[True])
          .collect()
    )

The ``native_frame`` path serialises Polars ``Expr`` objects using
``expr.meta.serialize(format="json")`` and sends them via ``TAG_NATIVE_QUERY``
(0x06).  This supports **all** Polars expressions including window functions,
``with_columns``, complex aggregations, and anything else the local Polars
version understands.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import polars as pl

    from polars_db.connection import Connection


# ── Phase 1 expression types ──────────────────────────────────────────────────


class FilterExpr:
    """A fully-formed filter predicate ready to be embedded in a plan op."""

    def __init__(self, col_name: str, op: str, val: Any) -> None:
        self._col = col_name
        self._op = op
        self._val = val

    def to_dict(self) -> dict:  # type: ignore[type-arg]
        """Serialize to the JSON expression format expected by the server."""
        return {"col": self._col, "op": self._op, "val": self._val}


class AggExpr:
    """An aggregation expression (col + function name)."""

    def __init__(self, col_name: str, fn: str) -> None:
        self._col = col_name
        self._fn = fn

    def to_dict(self) -> dict:  # type: ignore[type-arg]
        """Serialize to the JSON agg spec expected by the server."""
        return {"col": self._col, "fn": self._fn}


class Expr:
    """Lightweight column expression builder.

    Create via ``polars_db.col("column_name")`` then apply comparison or
    aggregation operators to build a :class:`FilterExpr` or :class:`AggExpr`.
    """

    def __init__(self, col_name: str) -> None:
        self._col = col_name

    # ── Comparison operators → FilterExpr ────────────────────────────────────

    def __gt__(self, val: Any) -> FilterExpr:
        return FilterExpr(self._col, ">", val)

    def __lt__(self, val: Any) -> FilterExpr:
        return FilterExpr(self._col, "<", val)

    def __eq__(self, val: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr(self._col, "==", val)

    def __ge__(self, val: Any) -> FilterExpr:
        return FilterExpr(self._col, ">=", val)

    def __le__(self, val: Any) -> FilterExpr:
        return FilterExpr(self._col, "<=", val)

    def __ne__(self, val: Any) -> FilterExpr:  # type: ignore[override]
        return FilterExpr(self._col, "!=", val)

    # ── Aggregation methods → AggExpr ─────────────────────────────────────────

    def sum(self) -> AggExpr:
        """Sum aggregation."""
        return AggExpr(self._col, "sum")

    def mean(self) -> AggExpr:
        """Mean aggregation."""
        return AggExpr(self._col, "mean")

    def min(self) -> AggExpr:
        """Min aggregation."""
        return AggExpr(self._col, "min")

    def max(self) -> AggExpr:
        """Max aggregation."""
        return AggExpr(self._col, "max")

    def count(self) -> AggExpr:
        """Count aggregation."""
        return AggExpr(self._col, "count")


def col(name: str) -> Expr:
    """Create a column expression builder.

    Args:
        name: Column name on the remote DataFrame.

    Returns:
        An :class:`Expr` you can apply comparison or aggregation methods to.

    Example::

        from polars_db import col
        db.frame("orders").filter(col("amount") > 100).collect()
    """
    return Expr(name)


# ── Phase 1 GroupByFrame ──────────────────────────────────────────────────────


class GroupByFrame:
    """Intermediate state representing a group-by without aggregation yet."""

    def __init__(self, parent: RemoteLazyFrame, by: list[str]) -> None:
        self._parent = parent
        self._by = by

    def agg(self, exprs: list[AggExpr]) -> RemoteLazyFrame:
        """Add an aggregation to the group-by.

        Args:
            exprs: List of :class:`AggExpr` (e.g. ``[col("revenue").sum()]``).

        Returns:
            A new :class:`RemoteLazyFrame` with the group_by + agg op appended.
        """
        op = {
            "type": "group_by",
            "by": self._by,
            "agg": [e.to_dict() for e in exprs],
        }
        return self._parent._append_op(op)


# ── Phase 1 RemoteLazyFrame ────────────────────────────────────────────────────


class RemoteLazyFrame:
    """A lazy query proxy that builds up a JSON plan and sends it on ``collect()``.

    Don't instantiate directly; use :meth:`polars_db.Connection.frame` instead.
    """

    def __init__(self, conn: Connection, name: str, ops: list | None = None) -> None:
        self._conn = conn
        self._name = name
        self._ops: list[dict] = ops or []  # type: ignore[type-arg]

    def _append_op(self, op: dict) -> RemoteLazyFrame:  # type: ignore[type-arg]
        return RemoteLazyFrame(self._conn, self._name, self._ops + [op])

    def filter(self, expr: FilterExpr) -> RemoteLazyFrame:
        """Filter rows on the remote frame.

        Args:
            expr: A :class:`FilterExpr` from e.g. ``col("age") > 30``.
        """
        op = {"type": "filter", "expr": expr.to_dict()}
        return self._append_op(op)

    def select(self, cols: list[str] | str) -> RemoteLazyFrame:
        """Select a subset of columns.

        Args:
            cols: Column name(s) to keep.
        """
        if isinstance(cols, str):
            cols = [cols]
        op = {"type": "select", "cols": list(cols)}
        return self._append_op(op)

    def sort(self, by: str, *, descending: bool = False) -> RemoteLazyFrame:
        """Sort the frame by a column.

        Args:
            by: Column name to sort by.
            descending: If ``True``, sort in descending order.
        """
        op = {"type": "sort", "by": by, "desc": descending}
        return self._append_op(op)

    def limit(self, n: int) -> RemoteLazyFrame:
        """Limit to the first *n* rows.

        Args:
            n: Number of rows to keep.
        """
        op = {"type": "limit", "n": n}
        return self._append_op(op)

    def group_by(self, by: list[str] | str) -> GroupByFrame:
        """Start a group-by operation.

        Args:
            by: Column name(s) to group by.

        Returns:
            A :class:`GroupByFrame`; call ``.agg()`` on it to finish.
        """
        if isinstance(by, str):
            by = [by]
        return GroupByFrame(self, list(by))

    def collect(self) -> pl.DataFrame:
        """Execute the query on the server and return the result.

        Sends a QUERY command with the accumulated JSON plan, waits for the
        server response, and decodes the Arrow IPC payload into a
        :class:`polars.DataFrame`.

        Returns:
            The result as a local Polars DataFrame.
        """
        plan = {"ops": self._ops}
        return self._conn._query(self._name, plan)


# ── Phase 2 helpers ────────────────────────────────────────────────────────────


def _serialize_expr(expr: pl.Expr) -> Any:
    """Serialise a native Polars Expr to the JSON dict the server expects."""
    return json.loads(expr.meta.serialize(format="json"))


def _serialize_exprs(exprs: list[pl.Expr]) -> list[Any]:
    return [_serialize_expr(e) for e in exprs]


# ── Phase 2 NativeGroupByFrame ────────────────────────────────────────────────


class NativeGroupByFrame:
    """Intermediate state for a native-Expr group-by."""

    def __init__(self, parent: NativeLazyFrame, by: list[pl.Expr]) -> None:
        self._parent = parent
        self._by = by

    def agg(self, exprs: list[pl.Expr]) -> NativeLazyFrame:
        """Add an aggregation step using native Polars ``Expr`` objects.

        Args:
            exprs: List of native ``polars.Expr`` (e.g. ``[pl.col("rev").sum()]``).

        Returns:
            A new :class:`NativeLazyFrame` with the group_by + agg op appended.
        """
        op = {
            "type": "native_group_by",
            "by": _serialize_exprs(self._by),
            "agg": _serialize_exprs(exprs),
        }
        return self._parent._append_op(op)


# ── Phase 2 NativeLazyFrame ────────────────────────────────────────────────────


class NativeLazyFrame:
    """A lazy query proxy that accepts native Polars ``Expr`` objects.

    Don't instantiate directly; use :meth:`polars_db.Connection.native_frame` instead.

    Expressions are serialised via ``expr.meta.serialize(format="json")`` and
    sent to the server using ``TAG_NATIVE_QUERY`` (0x06), which supports the
    **full** Polars expression API including window functions, ``with_columns``,
    complex aggregations, and more.

    Example::

        import polars as pl

        result = (
            db.native_frame("orders")
              .filter(pl.col("status") == "shipped")
              .with_columns([pl.col("amount") * 1.1 .alias("amount_adjusted")])
              .group_by(["region"])
              .agg([pl.col("amount_adjusted").sum()])
              .sort(["amount_adjusted"], descending=[True])
              .collect()
        )
    """

    def __init__(self, conn: Connection, name: str, ops: list | None = None) -> None:
        self._conn = conn
        self._name = name
        self._ops: list[dict] = ops or []  # type: ignore[type-arg]

    def _append_op(self, op: dict) -> NativeLazyFrame:  # type: ignore[type-arg]
        return NativeLazyFrame(self._conn, self._name, self._ops + [op])

    def filter(self, expr: pl.Expr) -> NativeLazyFrame:
        """Filter rows using a native Polars expression.

        Args:
            expr: Any ``polars.Expr`` predicate, e.g. ``pl.col("age") > 30``.
        """
        op = {"type": "native_filter", "expr": _serialize_expr(expr)}
        return self._append_op(op)

    def select(self, exprs: list[pl.Expr] | list[str]) -> NativeLazyFrame:
        """Select columns or compute new ones.

        Args:
            exprs: List of native ``polars.Expr`` or plain column name strings.
        """
        import polars as pl  # noqa: PLC0415

        resolved = [pl.col(e) if isinstance(e, str) else e for e in exprs]
        op = {"type": "native_select", "exprs": _serialize_exprs(resolved)}
        return self._append_op(op)

    def with_columns(self, exprs: list[pl.Expr]) -> NativeLazyFrame:
        """Add or replace columns using native Polars expressions.

        Args:
            exprs: List of ``polars.Expr`` (typically aliased with ``.alias()``).
        """
        op = {"type": "native_with_columns", "exprs": _serialize_exprs(exprs)}
        return self._append_op(op)

    def group_by(self, by: list[pl.Expr] | list[str]) -> NativeGroupByFrame:
        """Start a group-by operation.

        Args:
            by: Group key expressions or plain column name strings.

        Returns:
            A :class:`NativeGroupByFrame`; call ``.agg()`` to finish.
        """
        import polars as pl  # noqa: PLC0415

        resolved = [pl.col(e) if isinstance(e, str) else e for e in by]
        return NativeGroupByFrame(self, resolved)

    def sort(
        self,
        by: list[pl.Expr] | list[str],
        *,
        descending: list[bool] | bool = False,
        maintain_order: bool = False,
    ) -> NativeLazyFrame:
        """Sort by one or more expressions.

        Args:
            by: Sort key expressions or plain column name strings.
            descending: Per-key descending flags (or a single bool for all).
            maintain_order: If ``True``, preserve the original row order for
                equal values (stable sort).
        """
        import polars as pl  # noqa: PLC0415

        resolved = [pl.col(e) if isinstance(e, str) else e for e in by]
        if isinstance(descending, bool):
            descending = [descending] * len(resolved)
        op = {
            "type": "native_sort",
            "by": _serialize_exprs(resolved),
            "descending": descending,
            "maintain_order": maintain_order,
        }
        return self._append_op(op)

    def limit(self, n: int) -> NativeLazyFrame:
        """Limit to the first *n* rows.

        Args:
            n: Number of rows to keep.
        """
        op = {"type": "native_limit", "n": n}
        return self._append_op(op)

    def collect(self) -> pl.DataFrame:
        """Execute the query on the server and return the result.

        Sends a ``TAG_NATIVE_QUERY`` (0x06) command with the accumulated plan,
        waits for the server response, and decodes the Arrow IPC payload into a
        :class:`polars.DataFrame`.

        Returns:
            The result as a local Polars DataFrame.
        """
        plan = {"ops": self._ops}
        return self._conn._native_query(self._name, plan)
