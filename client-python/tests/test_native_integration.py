"""Integration test for polars-db Phase 2 — native Polars Expr queries.

Uses ``db.native_frame()`` (TAG_NATIVE_QUERY / 0x06) to send full Polars
``Expr`` objects serialised via ``expr.meta.serialize(format="json")``.

Run with::

    cd client-python
    pytest tests/test_native_integration.py -v
"""

from __future__ import annotations

import pathlib
import random
import socket
import subprocess
import time

import polars as pl
import pytest

import polars_db

SERVER_BIN = (
    pathlib.Path(__file__).parents[2] / "server" / "target" / "release" / "polars-db-server"
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    """Start the server for this test module."""
    if not SERVER_BIN.exists():
        pytest.fail(
            f"Server binary not found at {SERVER_BIN}. "
            "Run `cargo build --release` in the server/ directory first."
        )
    port = _free_port()
    proc = subprocess.Popen([str(SERVER_BIN), str(port)], stderr=subprocess.PIPE)
    time.sleep(1.5)
    if proc.poll() is not None:
        _, err = proc.communicate()
        pytest.fail(f"Server exited immediately. stderr: {err.decode()}")
    yield port, proc
    proc.terminate()
    proc.wait(timeout=5)


@pytest.fixture(scope="module")
def db_and_df(server):
    """Upload a 10k-row test frame and yield (connection, dataframe)."""
    port, _proc = server
    rng = random.Random(99)
    n = 10_000
    df = pl.DataFrame(
        {
            "id": list(range(n)),
            "age": [rng.randint(18, 80) for _ in range(n)],
            "country": [rng.choice(["DE", "US", "FR"]) for _ in range(n)],
            "revenue": [round(rng.uniform(0.0, 1000.0), 4) for _ in range(n)],
        }
    )
    with polars_db.connect(f"localhost:{port}") as conn:
        conn.set("native_test", df)
        yield conn, df
        # cleanup
        try:
            conn.drop("native_test")
        except Exception:
            pass


# ── Individual operation tests ────────────────────────────────────────────────


def test_native_filter(db_and_df):
    """Native filter with a BinaryExpr."""
    conn, df = db_and_df
    result = conn.native_frame("native_test").filter(pl.col("age") > 50).collect()
    expected = df.filter(pl.col("age") > 50)
    assert result.shape == expected.shape


def test_native_select(db_and_df):
    """Native select of specific columns."""
    conn, df = db_and_df
    result = conn.native_frame("native_test").select([pl.col("id"), pl.col("age")]).collect()
    assert result.columns == ["id", "age"]
    assert result.height == df.height


def test_native_with_columns(db_and_df):
    """Native with_columns: add a computed column."""
    conn, df = db_and_df
    result = (
        conn.native_frame("native_test")
        .with_columns([(pl.col("revenue") * 2).alias("revenue_2x")])
        .select([pl.col("id"), pl.col("revenue"), pl.col("revenue_2x")])
        .collect()
    )
    assert "revenue_2x" in result.columns
    assert result.height == df.height
    diff = (result["revenue_2x"] - result["revenue"] * 2).abs().max()
    assert diff < 1e-6, f"with_columns value mismatch: {diff}"


def test_native_group_by_sum(db_and_df):
    """Native group_by + sum aggregation."""
    conn, df = db_and_df
    result = (
        conn.native_frame("native_test")
        .group_by(["country"])
        .agg([pl.col("revenue").sum()])
        .collect()
    )
    expected = df.group_by("country").agg(pl.col("revenue").sum())

    result_s = result.sort("country")
    expected_s = expected.sort("country")

    assert result_s.shape == expected_s.shape
    diff = (result_s["revenue"] - expected_s["revenue"]).abs().max()
    assert diff < 1e-3, f"group_by sum diff: {diff}"


def test_native_sort(db_and_df):
    """Native sort in descending order."""
    conn, df = db_and_df
    result = (
        conn.native_frame("native_test").sort(["age"], descending=[True]).limit(100).collect()
    )
    ages = result["age"].to_list()
    assert all(ages[i] >= ages[i + 1] for i in range(len(ages) - 1)), "not sorted descending"


def test_native_limit(db_and_df):
    """Native limit."""
    conn, df = db_and_df
    result = conn.native_frame("native_test").limit(42).collect()
    assert result.height == 42


def test_native_chained(db_and_df):
    """Full chain: filter → with_columns → group_by → sort → limit."""
    conn, df = db_and_df
    result = (
        conn.native_frame("native_test")
        .filter(pl.col("age") > 30)
        .with_columns([(pl.col("revenue") * 1.1).alias("rev_adj")])
        .group_by(["country"])
        .agg([pl.col("rev_adj").sum()])
        .sort(["rev_adj"], descending=[True])
        .limit(3)
        .collect()
    )

    # Verify locally
    expected = (
        df.lazy()
        .filter(pl.col("age") > 30)
        .with_columns([(pl.col("revenue") * 1.1).alias("rev_adj")])
        .group_by(["country"])
        .agg(pl.col("rev_adj").sum())
        .sort("rev_adj", descending=True)
        .limit(3)
        .collect()
    )

    result_s = result.sort("country")
    expected_s = expected.sort("country")

    assert result_s.shape == expected_s.shape
    diff = (result_s["rev_adj"] - expected_s["rev_adj"]).abs().max()
    assert diff < 1e-2, f"chained result mismatch: max diff {diff}"


def test_native_no_dummy_columns(db_and_df):
    """Dummy columns added by the group_by workaround must not leak into results."""
    conn, _df = db_and_df
    result = (
        conn.native_frame("native_test")
        .group_by(["country"])
        .agg([pl.col("revenue").sum()])
        .collect()
    )
    assert "__gb_dummy1__" not in result.columns
    assert "__gb_dummy2__" not in result.columns
