//! Just enough HTTP/1.1 to ask the server two questions: `/health`, and
//! `/v1/models` for the name and modalities it serves.

use serde::Deserialize;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

const TIMEOUT: Duration = Duration::from_millis(1500);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServedModel {
    pub id: String,
    pub input: Vec<String>,
    pub output: Vec<String>,
}

/// The address to connect to for a bind address: a server bound to every
/// interface is reached on loopback.
pub fn connect_host(bind: &str) -> String {
    match bind.trim() {
        "" | "0.0.0.0" => "127.0.0.1".to_owned(),
        "::" | "[::]" => "::1".to_owned(),
        host => host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_owned(),
    }
}

pub fn health(host: &str, port: u16) -> Result<Duration, String> {
    let started = Instant::now();
    match get(host, port, "/health", None)? {
        (200, _) => Ok(started.elapsed()),
        (status, _) => Err(format!("HTTP {status}")),
    }
}

pub fn served_model(host: &str, port: u16, api_key: Option<&str>) -> Option<ServedModel> {
    #[derive(Deserialize)]
    struct List {
        data: Vec<Card>,
    }
    #[derive(Deserialize)]
    struct Card {
        id: String,
        #[serde(default)]
        architecture: Option<Architecture>,
    }
    #[derive(Deserialize)]
    struct Architecture {
        #[serde(default)]
        input_modalities: Vec<String>,
        #[serde(default)]
        output_modalities: Vec<String>,
    }
    let (status, body) = get(host, port, "/v1/models", api_key).ok()?;
    if status != 200 {
        return None;
    }
    let card = serde_json::from_str::<List>(&body)
        .ok()?
        .data
        .into_iter()
        .next()?;
    let architecture = card.architecture;
    Some(ServedModel {
        id: card.id,
        input: architecture
            .as_ref()
            .map(|a| a.input_modalities.clone())
            .unwrap_or_default(),
        output: architecture
            .map(|a| a.output_modalities)
            .unwrap_or_default(),
    })
}

fn get(host: &str, port: u16, path: &str, api_key: Option<&str>) -> Result<(u16, String), String> {
    let address = (host, port)
        .to_socket_addrs()
        .map_err(|e| e.to_string())?
        .next()
        .ok_or_else(|| format!("{host} resolves to nothing"))?;
    let mut stream = TcpStream::connect_timeout(&address, TIMEOUT).map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(TIMEOUT))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(TIMEOUT))
        .map_err(|e| e.to_string())?;
    let authority = if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    };
    let mut request = format!(
        "GET {path} HTTP/1.1\r\nHost: {authority}\r\nAccept: application/json\r\nConnection: close\r\n"
    );
    if let Some(key) = api_key {
        request.push_str(&format!("Authorization: Bearer {key}\r\n"));
    }
    request.push_str("\r\n");
    stream
        .write_all(request.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut response = Vec::new();
    stream
        .take(4 << 20)
        .read_to_end(&mut response)
        .map_err(|e| e.to_string())?;
    parse(&response)
}

fn parse(response: &[u8]) -> Result<(u16, String), String> {
    let split = response
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("no end of headers")?;
    let head = String::from_utf8_lossy(&response[..split]);
    let body = &response[split + 4..];
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .ok_or("no status line")?;
    let chunked = head.lines().any(|line| {
        let line = line.to_ascii_lowercase();
        line.starts_with("transfer-encoding:") && line.contains("chunked")
    });
    let body = if chunked {
        dechunk(body)
    } else {
        body.to_vec()
    };
    Ok((status, String::from_utf8_lossy(&body).into_owned()))
}

fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(end) = body.windows(2).position(|w| w == b"\r\n") {
        let size = std::str::from_utf8(&body[..end])
            .ok()
            .and_then(|s| usize::from_str_radix(s.split(';').next().unwrap_or("").trim(), 16).ok());
        let Some(size) = size.filter(|&s| s > 0) else {
            break;
        };
        let start = end + 2;
        let Some(chunk) = body.get(start..start + size) else {
            break;
        };
        out.extend_from_slice(chunk);
        body = body.get(start + size + 2..).unwrap_or(&[]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plain_response_parses() {
        let (status, body) = parse(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok").unwrap();
        assert_eq!((status, body.as_str()), (200, "ok"));
    }

    #[test]
    fn a_chunked_response_is_reassembled() {
        let response =
            b"HTTP/1.1 401 Unauthorized\r\ntransfer-encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n";
        let (status, body) = parse(response).unwrap();
        assert_eq!((status, body.as_str()), (401, "abcde"));
    }

    #[test]
    fn a_wildcard_bind_is_reached_on_loopback() {
        assert_eq!(connect_host("0.0.0.0"), "127.0.0.1");
        assert_eq!(connect_host("::"), "::1");
        assert_eq!(connect_host("10.0.0.5"), "10.0.0.5");
    }
}
