use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::error::DbError;

// ── Message type tags ────────────────────────────────────────────────────────
pub const TAG_SET: u8 = 0x01;
pub const TAG_GET: u8 = 0x02;
pub const TAG_QUERY: u8 = 0x03;       // Phase 1: JSON expression-tree query
pub const TAG_LIST: u8 = 0x04;
pub const TAG_DROP: u8 = 0x05;
pub const TAG_NATIVE_QUERY: u8 = 0x06; // Phase 2: native Polars Expr JSON query
pub const TAG_OK: u8 = 0x10;
pub const TAG_ERR: u8 = 0x11;

// ── Wire framing ─────────────────────────────────────────────────────────────
/// Read one framed message.
///
/// Frame layout:
/// ```text
/// [4 bytes: total_len u32 LE]   ← length of (tag + payload), excluding these 4 bytes
/// [1 byte:  tag]
/// [N bytes: payload]
/// ```
pub async fn read_message<R>(r: &mut R) -> Result<(u8, Vec<u8>), DbError>
where
    R: AsyncReadExt + Unpin,
{
    let mut len_buf = [0u8; 4];
    r.read_exact(&mut len_buf).await?;
    let total_len = u32::from_le_bytes(len_buf) as usize;

    if total_len == 0 {
        return Err(DbError::InvalidMessage("zero-length message".into()));
    }

    let mut body = vec![0u8; total_len];
    r.read_exact(&mut body).await?;

    let tag = body[0];
    let payload = body[1..].to_vec();
    Ok((tag, payload))
}

/// Write one framed message.
pub async fn write_message<W>(w: &mut W, tag: u8, payload: &[u8]) -> Result<(), DbError>
where
    W: AsyncWriteExt + Unpin,
{
    let total_len = 1 + payload.len(); // tag byte + payload
    let len_bytes = (total_len as u32).to_le_bytes();

    w.write_all(&len_bytes).await?;
    w.write_all(&[tag]).await?;
    w.write_all(payload).await?;
    w.flush().await?;
    Ok(())
}

// ── Payload helpers ──────────────────────────────────────────────────────────

/// Encode a name string with a 2-byte (u16 LE) length prefix.
/// Used in tests; the server only decodes (clients send the names).
#[cfg_attr(not(test), allow(dead_code))]
pub fn encode_name(name: &str) -> Vec<u8> {
    let bytes = name.as_bytes();
    let len = bytes.len() as u16;
    let mut out = Vec::with_capacity(2 + bytes.len());
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

/// Decode a name string from the front of a payload slice.
/// Returns `(name, remaining_payload)`.
pub fn decode_name(payload: &[u8]) -> Result<(&str, &[u8]), DbError> {
    if payload.len() < 2 {
        return Err(DbError::InvalidMessage("payload too short for name length".into()));
    }
    let name_len = u16::from_le_bytes([payload[0], payload[1]]) as usize;
    if payload.len() < 2 + name_len {
        return Err(DbError::InvalidMessage("payload too short for name".into()));
    }
    let name = std::str::from_utf8(&payload[2..2 + name_len])
        .map_err(|_| DbError::InvalidMessage("name is not valid UTF-8".into()))?;
    Ok((name, &payload[2 + name_len..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::duplex;

    #[tokio::test]
    async fn test_roundtrip_empty_payload() {
        let (mut client, mut server) = duplex(1024);
        write_message(&mut client, TAG_OK, b"").await.unwrap();
        let (tag, payload) = read_message(&mut server).await.unwrap();
        assert_eq!(tag, TAG_OK);
        assert_eq!(payload, b"");
    }

    #[tokio::test]
    async fn test_roundtrip_with_payload() {
        let (mut client, mut server) = duplex(4096);
        let data = b"hello world";
        write_message(&mut client, TAG_SET, data).await.unwrap();
        let (tag, payload) = read_message(&mut server).await.unwrap();
        assert_eq!(tag, TAG_SET);
        assert_eq!(payload, data);
    }

    #[test]
    fn test_name_encoding() {
        let encoded = encode_name("my_frame");
        let (name, rest) = decode_name(&encoded).unwrap();
        assert_eq!(name, "my_frame");
        assert_eq!(rest, b"");
    }

    #[test]
    fn test_name_encoding_with_trailing() {
        let mut encoded = encode_name("users");
        encoded.extend_from_slice(b"extra data");
        let (name, rest) = decode_name(&encoded).unwrap();
        assert_eq!(name, "users");
        assert_eq!(rest, b"extra data");
    }
}
