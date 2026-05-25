use std::io::Cursor;

use polars::io::ipc::{IpcStreamReader, IpcStreamWriter};
use polars::io::SerReader;
use polars::io::SerWriter;
use tokio::net::{TcpListener, TcpStream};
use tracing::{error, info, warn};

use crate::engine;
use crate::error::DbError;
use crate::protocol::{
    decode_name, read_message, write_message, TAG_DROP, TAG_ERR, TAG_GET, TAG_LIST,
    TAG_NATIVE_QUERY, TAG_OK, TAG_QUERY, TAG_SET,
};
use crate::store::Store;

/// Start the TCP server and accept connections forever.
pub async fn run(store: Store, addr: &str) -> Result<(), DbError> {
    let listener = TcpListener::bind(addr).await?;
    info!("polars-db listening on {addr}");

    loop {
        let (socket, peer) = listener.accept().await?;
        info!("connection from {peer}");
        let store = store.clone();
        tokio::spawn(async move {
            if let Err(e) = handle_connection(store, socket).await {
                warn!("connection from {peer} closed: {e}");
            }
        });
    }
}

/// Handle one client connection: read commands in a loop until the client disconnects.
async fn handle_connection(store: Store, mut socket: TcpStream) -> Result<(), DbError> {
    let (reader, writer) = socket.split();
    let mut reader = reader;
    let mut writer = writer;

    loop {
        let (tag, payload) = match read_message(&mut reader).await {
            Ok(msg) => msg,
            Err(DbError::Io(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof
                    || e.kind() == std::io::ErrorKind::ConnectionReset =>
            {
                // Client closed the connection gracefully
                break;
            }
            Err(e) => return Err(e),
        };

        let result = dispatch(&store, tag, &payload).await;

        match result {
            Ok(response_payload) => {
                write_message(&mut writer, TAG_OK, &response_payload).await?;
            }
            Err(e) => {
                let msg = e.to_string();
                error!("command error: {msg}");
                write_message(&mut writer, TAG_ERR, msg.as_bytes()).await?;
            }
        }
    }

    Ok(())
}

/// Dispatch a single command to the store/engine and return the response payload.
async fn dispatch(store: &Store, tag: u8, payload: &[u8]) -> Result<Vec<u8>, DbError> {
    match tag {
        TAG_SET => cmd_set(store, payload).await,
        TAG_GET => cmd_get(store, payload).await,
        TAG_QUERY => cmd_query(store, payload).await,
        TAG_NATIVE_QUERY => cmd_native_query(store, payload).await,
        TAG_LIST => cmd_list(store).await,
        TAG_DROP => cmd_drop(store, payload).await,
        other => Err(DbError::InvalidMessage(format!("unknown tag: 0x{other:02x}"))),
    }
}

// ── SET ───────────────────────────────────────────────────────────────────────

async fn cmd_set(store: &Store, payload: &[u8]) -> Result<Vec<u8>, DbError> {
    let (name, ipc_bytes) = decode_name(payload)?;
    let df = decode_ipc(ipc_bytes)?;
    info!("SET {} ({} rows)", name, df.height());
    store.set(name.to_string(), df).await;
    Ok(vec![])
}

// ── GET ───────────────────────────────────────────────────────────────────────

async fn cmd_get(store: &Store, payload: &[u8]) -> Result<Vec<u8>, DbError> {
    let (name, _rest) = decode_name(payload)?;
    info!("GET {name}");
    let df = store.get(name).await?;
    encode_ipc(&df)
}

// ── QUERY ─────────────────────────────────────────────────────────────────────

async fn cmd_query(store: &Store, payload: &[u8]) -> Result<Vec<u8>, DbError> {
    let (name, plan_bytes) = decode_name(payload)?;
    info!("QUERY {name}");
    let plan: serde_json::Value = serde_json::from_slice(plan_bytes)?;
    let df = store.get(name).await?;
    let result = engine::execute(df, &plan)?;
    encode_ipc(&result)
}

// ── NATIVE_QUERY ──────────────────────────────────────────────────────────────

async fn cmd_native_query(store: &Store, payload: &[u8]) -> Result<Vec<u8>, DbError> {
    let (name, plan_bytes) = decode_name(payload)?;
    info!("NATIVE_QUERY {name}");
    let plan: serde_json::Value = serde_json::from_slice(plan_bytes)?;
    let df = store.get(name).await?;
    let result = engine::execute_native(df, &plan)?;
    encode_ipc(&result)
}

// ── LIST ──────────────────────────────────────────────────────────────────────

async fn cmd_list(store: &Store) -> Result<Vec<u8>, DbError> {
    let names = store.list().await;
    info!("LIST -> {} frames", names.len());
    Ok(serde_json::to_vec(&names)?)
}

// ── DROP ──────────────────────────────────────────────────────────────────────

async fn cmd_drop(store: &Store, payload: &[u8]) -> Result<Vec<u8>, DbError> {
    let (name, _rest) = decode_name(payload)?;
    info!("DROP {name}");
    store.drop_frame(name).await?;
    Ok(vec![])
}

// ── IPC helpers ───────────────────────────────────────────────────────────────

fn encode_ipc(df: &polars::frame::DataFrame) -> Result<Vec<u8>, DbError> {
    let mut buf = Vec::new();
    IpcStreamWriter::new(&mut buf)
        .finish(
            // IpcStreamWriter::new takes a mut ref; we pass a mutable clone
            &mut df.clone(),
        )
        .map_err(DbError::Polars)?;
    Ok(buf)
}

fn decode_ipc(bytes: &[u8]) -> Result<polars::frame::DataFrame, DbError> {
    let cursor = Cursor::new(bytes);
    let df = IpcStreamReader::new(cursor).finish().map_err(DbError::Polars)?;
    Ok(df)
}
