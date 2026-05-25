# polars-db — Claude Code context

## What this project is

polars-db is a Polars-native in-memory database server. Think Redis, but instead of key-value
lookups the query language is the Polars expression API. Clients store named DataFrames on the
server and run Polars expressions against them remotely. The server executes everything
server-side and streams results back.

The core insight: Polars LazyFrame is already a query planner. polars-db exposes it over a
network so multiple processes share warm in-memory columnar data without reloading it.

## Architecture

```
clients (Python / Rust / HTTP)
        │  TCP  (Arrow IPC frames)
        ▼
┌─────────────────────────────────┐
│  Connection layer  (Tokio)      │
│  Query engine                   │  ← deserialize plan → execute LazyFrame → serialize result
│  Namespace store                │  ← HashMap<String, DataFrame> behind Arc<RwLock<>>
│  Persistence layer              │  ← Parquet snapshots (Phase 3)
└─────────────────────────────────┘
        │
      disk (.parquet / .arrow)
```

## Tech stack

- **Server**: Rust 1.80+ stable, Tokio (async runtime), Polars (engine), Arrow IPC (wire format)
- **Python client**: `polars_db` — Python 3.11+, thin wrapper that mirrors the Polars LazyFrame API
- **Wire protocol**: length-prefixed Arrow IPC over TCP (Phase 1); Arrow Flight upgrade in Phase 3
- **Serialization**: Arrow IPC for DataFrames, MessagePack for control messages (commands, errors)

## Repo layout (target)

```
polars-db/
├── server/          # Rust crate — the database server
│   ├── src/
│   │   ├── main.rs
│   │   ├── server.rs       # TCP listener, connection handling
│   │   ├── store.rs        # Namespace store (Arc<RwLock<HashMap>>)
│   │   ├── engine.rs       # Query execution (LazyFrame plans)
│   │   ├── protocol.rs     # Wire format: framing, command enums, serialization
│   │   └── error.rs
│   └── Cargo.toml
├── client-python/   # Python package — polars-db client
│   ├── polars_db/
│   │   ├── __init__.py
│   │   ├── connection.py   # TCP connection, send/recv frames
│   │   ├── frame.py        # RemoteLazyFrame — mirrors pl.LazyFrame API
│   │   └── protocol.py     # Matches server wire format
│   ├── tests/
│   └── pyproject.toml
├── README.md
└── CLAUDE.md        # ← this file
```

## Phase 1 scope (build this now)

Prove the end-to-end round-trip works. Nothing more.

### Server commands (Phase 1 only)

| Command  | Payload                        | Response              |
|----------|--------------------------------|-----------------------|
| `SET`    | name (string) + Arrow IPC DataFrame | `OK` or `ERR` |
| `GET`    | name (string)                  | Arrow IPC DataFrame   |
| `QUERY`  | name (string) + serialized plan | Arrow IPC DataFrame  |
| `LIST`   | —                              | JSON array of frame names |
| `DROP`   | name (string)                  | `OK` or `ERR`         |

### Wire format (Phase 1)

Every message is:
```
[4 bytes: total message length (u32 LE)]
[1 byte:  message type tag]
[N bytes: payload]
```

Message type tags:
- `0x01` SET request
- `0x02` GET request
- `0x03` QUERY request
- `0x04` LIST request
- `0x05` DROP request
- `0x10` OK response (may carry Arrow IPC payload)
- `0x11` ERR response (UTF-8 error string)

### Query serialization (Phase 1)

For Phase 1, serialize the query as a **JSON expression tree** — simple and debuggable.
No need to round-trip a full Polars LazyFrame plan yet. Support these operations:

```json
{
  "ops": [
    { "type": "filter",   "expr": { "col": "age", "op": ">",  "val": 30 } },
    { "type": "select",   "cols": ["name", "age", "country"] },
    { "type": "group_by", "by": ["country"], "agg": [{ "col": "revenue", "fn": "sum" }] },
    { "type": "sort",     "by": "revenue", "desc": true },
    { "type": "limit",    "n": 100 }
  ]
}
```

This gives enough coverage for real queries without full plan serialization complexity.

### Python client API (Phase 1 target)

```python
import polars_db
import polars as pl

# Connect
db = polars_db.connect("localhost:7687")

# Write a DataFrame
df = pl.DataFrame({"name": ["Alice", "Bob"], "age": [31, 24], "country": ["DE", "US"]})
db.set("users", df)

# List frames
print(db.list())  # ["users"]

# Raw get
df2 = db.get("users")

# Query via RemoteLazyFrame
result = (
    db.frame("users")
      .filter(pl.col("age") > 25)
      .select(["name", "country"])
      .collect()
)

# Drop
db.drop("users")
```

`db.frame("users")` returns a `RemoteLazyFrame`. Calling `.filter()`, `.select()`,
`.sort()`, `.limit()`, `.group_by().agg()` on it builds up a JSON plan locally.
`.collect()` sends the QUERY command and returns a `pl.DataFrame`.

## Version requirements

- **Rust**: 1.80+ stable (pin via `rust-toolchain.toml`). Do not use nightly — Polars SIMD nightly
  features are not needed in Phase 1. Do not use syntax or APIs introduced after 1.80.
- **Python**: 3.11+ (set `requires-python = ">=3.11"` in `pyproject.toml`). Do not use
  syntax or stdlib features introduced after 3.11.

## Implementation notes

- Use `polars = { version = "...", features = ["lazy", "ipc"] }` in Cargo.toml
- Arrow IPC: use `polars::io::ipc::IpcStreamWriter` / `IpcStreamReader` to serialize DataFrames
- Keep the store simple: `Arc<RwLock<HashMap<String, polars::frame::DataFrame>>>`
- Each TCP connection gets its own Tokio task; the store Arc is cloned into each task
- For Phase 1, no auth, no TLS, no persistence — pure in-memory, single process
- Default port: `7687`
- Python client: use plain `socket` module first (no extra deps), add async later

## What NOT to build in Phase 1

- Persistence / Parquet snapshots
- Pub/sub / subscriptions
- Auth or namespaces
- Arrow Flight transport
- Joins across multiple frames
- Streaming large results
- Any web UI or HTTP API

All of the above are tracked in `README.md` under future development.

## Testing Phase 1

Write an integration test that:
1. Starts the server as a subprocess
2. Connects the Python client
3. Sets a DataFrame with 10k rows
4. Runs a filter + group_by + sort query
5. Asserts the result matches what local Polars would return
6. Drops the frame and confirms LIST is empty

This is the acceptance test. Phase 1 is done when this test passes.

## Code style

- Rust: standard `rustfmt`, `clippy` clean, no `unwrap()` in production paths — use `?` and proper error types
- Python: `ruff` for linting, type hints everywhere, docstrings on public methods
- Commit messages: `feat:`, `fix:`, `test:`, `docs:` prefixes