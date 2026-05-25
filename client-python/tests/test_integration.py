"""Integration test for polars-db Phase 1.

Starts the server as a subprocess, runs the full acceptance test from CLAUDE.md,
asserts results match local Polars output, then tears down the server.

Run with::

    cd client-python
    pytest tests/test_integration.py -v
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
from polars_db import col

SERVER_BIN = (
    pathlib.Path(__file__).parents[2] / "server" / "target" / "release" / "polars-db-server"
)


def _free_port() -> int:
    """Ask the OS for an available TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def server():
    """Start the polars-db server subprocess for the test session."""
    if not SERVER_BIN.exists():
        pytest.fail(
            f"Server binary not found at {SERVER_BIN}. "
            "Run `cargo build --release` in the server/ directory first."
        )
    port = _free_port()
    proc = subprocess.Popen(
        [str(SERVER_BIN), str(port)],
        stderr=subprocess.PIPE,
    )
    # Give the server time to bind the port
    time.sleep(1.5)
    if proc.poll() is not None:
        _, err = proc.communicate()
        pytest.fail(f"Server exited immediately. stderr: {err.decode()}")
    yield port, proc
    proc.terminate()
    proc.wait(timeout=5)


def test_round_trip(server: tuple[int, subprocess.Popen]) -> None:
    """Full acceptance test: set, list, get, query, drop."""
    port, _proc = server
    rng = random.Random(42)
    n = 10_000

    # Build a 10k-row DataFrame with a mix of types
    df = pl.DataFrame(
        {
            "id": list(range(n)),
            "age": [rng.randint(18, 80) for _ in range(n)],
            "country": [rng.choice(["DE", "US", "FR"]) for _ in range(n)],
            "revenue": [round(rng.uniform(0.0, 1000.0), 4) for _ in range(n)],
        }
    )

    with polars_db.connect(f"localhost:{port}") as db:
        # ── SET ───────────────────────────────────────────────────────────────
        db.set("test_frame", df)

        # ── LIST ──────────────────────────────────────────────────────────────
        names = db.list()
        assert names == ["test_frame"], f"expected ['test_frame'], got {names}"

        # ── GET (round-trip) ──────────────────────────────────────────────────
        retrieved = db.get("test_frame")
        assert retrieved.shape == df.shape
        assert retrieved.columns == df.columns

        # ── QUERY (filter + group_by + sort) ──────────────────────────────────
        result = (
            db.frame("test_frame")
            .filter(col("age") > 30)
            .group_by(["country"])
            .agg([col("revenue").sum()])
            .sort("revenue", descending=True)
            .collect()
        )

        # Compute the same result locally using Polars
        expected = (
            df.lazy()
            .filter(pl.col("age") > 30)
            .group_by(["country"])
            .agg(pl.col("revenue").sum())
            .sort("revenue", descending=True)
            .collect()
        )

        # Sort by country for deterministic comparison (group_by order is unspecified)
        result_sorted = result.sort("country")
        expected_sorted = expected.sort("country")

        assert result_sorted.columns == expected_sorted.columns, (
            f"columns differ: {result_sorted.columns} vs {expected_sorted.columns}"
        )
        assert result_sorted.shape == expected_sorted.shape, (
            f"shape differs: {result_sorted.shape} vs {expected_sorted.shape}"
        )

        # Compare values (with tolerance for float)
        for col_name in result_sorted.columns:
            r_col = result_sorted[col_name]
            e_col = expected_sorted[col_name]
            if r_col.dtype in (pl.Float32, pl.Float64):
                diff = (r_col - e_col).abs().max()
                assert diff < 1e-3, (
                    f"column {col_name!r} max diff {diff} exceeds tolerance"
                )
            else:
                assert r_col.to_list() == e_col.to_list(), (
                    f"column {col_name!r} values differ"
                )

        # ── DROP ──────────────────────────────────────────────────────────────
        db.drop("test_frame")
        names_after = db.list()
        assert names_after == [], f"expected empty list after drop, got {names_after}"
