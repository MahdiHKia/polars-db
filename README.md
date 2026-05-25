# polars-db

A Polars-native in-memory database server. Store named DataFrames on a server, query them
remotely using the Polars expression API. Think Redis, but your query language is
`filter`, `group_by`, `select` — not `GET`/`SET`.

```python
import polars_db
import polars as pl

db = polars_db.connect("localhost:7687")

db.set("orders", pl.read_parquet("orders.parquet"))

result = (
    db.frame("orders")
      .filter(pl.col("status") == "shipped")
      .group_by("region")
      .agg(pl.col("amount").sum())
      .sort("amount", descending=True)
      .collect()
)
```

## Why

- **Shared warm data** — load a DataFrame once, query it from many processes without reloading
- **Columnar analytical queries** — filters, aggregations, joins at Polars speed, not SQL round-trips
- **Familiar API** — if you know Polars, you already know polars-db
- **Lightweight** — single Rust binary, no JVM, no cluster required

## Status

✅ Phase 1 complete — 🚧 Phase 2 in development

---

## Roadmap & future development

### Phase 1 — MVP ✅ complete
- [x] Project structure (server crate + Python client package)
- [x] Rust TCP server with Tokio async runtime
- [x] `Arc<RwLock<HashMap>>` namespace store
- [x] Wire protocol: length-prefixed messages with type tags
- [x] Arrow IPC serialization for DataFrames
- [x] Commands: `SET`, `GET`, `QUERY`, `LIST`, `DROP`
- [x] JSON expression tree for query plans (retained for non-SDK clients)
- [x] Supported ops: `filter`, `select`, `group_by/agg`, `sort`, `limit`
- [x] Python client: `connect`, `set`, `get`, `list`, `drop`
- [x] `RemoteLazyFrame` proxy mirroring Polars LazyFrame API
- [x] Integration test: round-trip filter + group_by + sort vs local Polars result
- [x] Basic error handling and propagation client ↔ server

### Phase 2 — Polars parity (current)
- [x] Full native `Expr` serialization via `expr.meta.serialize()` — full Polars feature parity
- [x] `with_columns` support via native expr path
- [ ] Window functions and rolling aggregations via native expr path (needs testing)
- [ ] Cross-frame joins: `db.frame("orders").join(db.frame("users"), on="user_id")`
- [ ] Streaming results for large DataFrames (chunked Arrow IPC)
- [ ] Rust client crate (`polars-db-rs`)
- [ ] Connection pooling in the Python client
- [ ] Schema validation on `SET` — reject DataFrames that don't match existing schema
- [ ] `APPEND` command — insert rows into an existing frame
- [ ] `UPDATE` command — upsert rows by key column
- [ ] Async Python client (`asyncio` / `aiohttp` compatible)

### Phase 3 — Production features

#### Persistence
- [ ] Parquet snapshot on `SET` / `APPEND` (configurable, async)
- [ ] Write-ahead log (WAL) for crash recovery
- [ ] Arrow IPC fast-reload on server startup (memory-map existing files)
- [ ] Configurable flush intervals
- [ ] Point-in-time recovery via WAL replay
- [ ] S3 / GCS backend for snapshots

#### Pub / sub
- [ ] `SUBSCRIBE name` — server pushes diff on every mutation
- [ ] `SUBSCRIBE name QUERY {...}` — filtered subscription, only push rows matching expr
- [ ] WebSocket transport for browser clients
- [ ] Backpressure handling for slow subscribers

#### Auth & multi-tenancy
- [ ] Namespace isolation: `db.namespace("team-a").frame("orders")`
- [ ] Token-based auth (JWT or API key)
- [ ] Per-namespace read/write permissions
- [ ] TLS for the TCP connection

#### Transport upgrade
- [ ] Arrow Flight as primary transport (replaces hand-rolled TCP framing)
- [ ] Arrow Flight SQL for SQL-speaking clients (BI tools, Tableau, etc.)
- [ ] gRPC control plane alongside Flight data plane

#### Performance
- [ ] Query result cache (LRU, keyed by frame + plan hash)
- [ ] Parallel query execution across multiple frames
- [ ] Column-level compression on stored frames (Zstd via Arrow)
- [ ] Memory budget per namespace with LRU eviction
- [ ] SIMD-accelerated aggregations (Polars nightly features)
- [ ] Benchmarks vs DuckDB in-process for equivalent queries

### Phase 4 — Ecosystem

#### Integrations
- [ ] HTTP/REST API layer (for non-Rust/Python clients)
- [ ] Node.js client
- [ ] Go client
- [ ] JDBC driver (via Arrow Flight SQL)
- [ ] Polars plugin: `pl.read_polars_db("localhost:7687/orders")`
- [ ] Pandas compatibility shim (`db.get_pandas("frame")`)

#### Observability
- [ ] Prometheus metrics endpoint (`/metrics`)
- [ ] Per-frame stats: row count, memory usage, last modified, query count
- [ ] Query execution tracing (latency, plan details)
- [ ] Web UI: frame browser, live query editor, metrics dashboard

#### Deployment
- [ ] Docker image
- [ ] Helm chart for Kubernetes
- [ ] Systemd unit file
- [ ] Config file support (`polars-db.toml`)
- [ ] Hot reload of config without restart

#### Distributed (long-term)
- [ ] Sharding: partition a frame across multiple server nodes by key column
- [ ] Replication: primary + read replicas
- [ ] Distributed joins across shards
- [ ] Raft-based leader election for HA

---

## Architecture

```
clients (Python / Rust / HTTP)
        │  TCP  (Arrow IPC frames)
        ▼
┌─────────────────────────────────────┐
│  Connection layer  (Tokio)          │
│  Query engine                       │
│  Namespace store                    │
│  Persistence layer  (Phase 3)       │
└─────────────────────────────────────┘
        │
   disk (.parquet / .arrow)
```

See `CLAUDE.md` for full implementation details and coding conventions.

## Requirements

- Rust 1.80+ stable
- Python 3.11+

## Development

```bash
# Server
cd server
cargo run

# Python client
cd client-python
pip install -e ".[dev]"
pytest tests/
```

Default port: `7687`

## License

MIT