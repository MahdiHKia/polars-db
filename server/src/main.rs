mod engine;
mod error;
mod protocol;
mod server;
mod store;

use store::Store;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive(tracing::Level::INFO.into()),
        )
        .init();

    // Port: first CLI arg, or POLARS_DB_PORT env var, or default 7687
    let port = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("POLARS_DB_PORT").ok())
        .unwrap_or_else(|| "7687".to_string());
    // Bind on IPv6 wildcard (which also accepts IPv4 on Linux when IPV6_V6ONLY=0)
    // and separately on IPv4 wildcard for portability.
    let addr = format!("[::]:{port}");

    let store = Store::new();
    if let Err(e) = server::run(store, &addr).await {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
}
