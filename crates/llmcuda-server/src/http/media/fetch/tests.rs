use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::Body;
use axum::extract::Path;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Redirect};
use axum::routing::get;

use super::*;

#[test]
fn only_the_public_internet_is_public() {
    for address in [
        "0.0.0.0",
        "10.1.2.3",
        "100.64.0.4",
        "100.100.100.200",
        "100.127.255.255",
        "127.0.0.1",
        "127.8.8.8",
        "168.63.129.16",
        "169.254.169.254",
        "172.16.0.1",
        "172.31.255.255",
        "192.0.0.192",
        "192.0.2.1",
        "192.88.99.1",
        "192.168.1.1",
        "198.18.0.1",
        "198.19.255.255",
        "198.51.100.7",
        "203.0.113.7",
        "224.0.0.1",
        "240.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "::7f00:1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "64:ff9b::a9fe:a9fe",
        "64:ff9b:1::a00:1",
        "100::1",
        "2001::1",
        "2001:db8::1",
        "2002:7f00:1::1",
        "2002:a9fe:a9fe::1",
        "3fff:1::1",
        "fc00::1",
        "fd00:ec2::254",
        "fd7a:115c:a1e0::1",
        "fe80::1",
        "fec0::1",
        "ff02::1",
    ] {
        assert!(!is_public(address.parse().expect(address)), "{address}");
    }
    for address in [
        "1.1.1.1",
        "8.8.8.8",
        "100.63.255.255",
        "100.128.0.1",
        "168.63.129.17",
        "169.253.1.1",
        "172.15.0.1",
        "172.32.0.1",
        "192.0.1.1",
        "198.17.0.1",
        "198.20.0.1",
        "223.255.255.255",
        "::ffff:8.8.8.8",
        "64:ff9b::808:808",
        "2001:4860:4860::8888",
        "2002:808:808::1",
        "2606:4700:4700::1111",
        "2a00:1450:4001:81b::200e",
    ] {
        assert!(is_public(address.parse().expect(address)), "{address}");
    }
}

/// A server on loopback, and how often it was asked for anything.
async fn server() -> (SocketAddr, Arc<AtomicUsize>) {
    let asked = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await;
    let listener = listener.expect("a port");
    let address = listener.local_addr().expect("an address");
    let port = address.port();
    let pieces = || {
        async_stream::stream! {
            for _ in 0..10 {
                yield Ok::<_, std::io::Error>(axum::body::Bytes::from(vec![5; 1000]));
            }
        }
    };
    let app = Router::new()
        .route("/clip", get(|| async { vec![5u8; 10_000] }))
        .route(
            // Without a length.
            "/pieces",
            get(move || async move { Body::from_stream(pieces()) }),
        )
        .route("/moved", get(|| async { Redirect::temporary("/clip") }))
        .route(
            "/round/{n}",
            get(|Path(n): Path<u32>| async move { Redirect::to(&format!("/round/{}", n + 1)) }),
        )
        .route(
            "/inside",
            get(move || async move { Redirect::to(&format!("http://127.0.0.2:{port}/clip")) }),
        )
        .route(
            "/disk",
            get(|| async { Redirect::to("file:///etc/passwd") }),
        )
        .route(
            "/nowhere",
            get(|| async { StatusCode::FOUND.into_response() }),
        );
    let count = Arc::clone(&asked);
    let app = app.layer(axum::middleware::map_request(
        move |request: axum::extract::Request| {
            count.fetch_add(1, Ordering::Relaxed);
            async { request }
        },
    ));
    tokio::spawn(async move { axum::serve(listener, app).await });
    (address, asked)
}

async fn read(fetcher: &Fetcher, url: &str, most: u64) -> Result<usize, String> {
    let mut fetched = fetcher.get(url, most).await?;
    let mut bytes = 0;
    while let Some(piece) = fetched.chunk().await? {
        bytes += piece.len();
    }
    Ok(bytes)
}

fn only_localhost(address: IpAddr) -> bool {
    address == IpAddr::V4(Ipv4Addr::LOCALHOST) || address == IpAddr::V6(Ipv6Addr::LOCALHOST)
}

#[tokio::test]
async fn nothing_on_this_host_is_asked_however_it_is_spelled() {
    let (address, asked) = server().await;
    let port = address.port();
    let fetcher = Fetcher::new();
    for host in [
        "127.0.0.1",
        "localhost",
        "LOCALHOST.",
        "2130706433",
        "0x7f.1",
        "017700000001",
        "0",
        "[::1]",
        "[::ffff:127.0.0.1]",
        "user:password@127.0.0.1",
    ] {
        let url = format!("http://{host}:{port}/clip");
        let refused = read(&fetcher, &url, 1 << 20).await.expect_err(host);
        assert!(
            refused.contains("public internet") || refused.contains("not found"),
            "{host}: {refused}"
        );
    }
    assert_eq!(asked.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn a_redirect_is_checked_as_the_first_url_was() {
    let (address, asked) = server().await;
    let fetcher = Fetcher::allowing(only_localhost);
    let read = async |path: &str| {
        let url = format!("http://{address}{path}");
        read(&fetcher, &url, 1 << 20).await
    };
    assert_eq!(read("/moved").await, Ok(10_000));
    let before = asked.load(Ordering::Relaxed);
    // 127.0.0.2 is this server too, and not an address that is allowed.
    let refused = read("/inside").await.expect_err("inside");
    assert!(refused.contains("public internet"), "{refused}");
    assert_eq!(asked.load(Ordering::Relaxed), before + 1);
    let refused = read("/disk").await.expect_err("a file");
    assert!(refused.contains("only http"), "{refused}");
    let refused = read("/round/0").await.expect_err("round and round");
    assert!(refused.contains("redirects"), "{refused}");
    assert!(read("/nowhere").await.is_err());
    let refused = read("/none").await.expect_err("not there");
    assert!(refused.contains("404"), "{refused}");
}

#[tokio::test]
async fn a_name_is_connected_to_at_the_addresses_that_were_checked() {
    let (address, _) = server().await;
    let url = format!("http://localhost:{}/clip", address.port());
    let fetcher = Fetcher::allowing(only_localhost);
    assert_eq!(read(&fetcher, &url, 1 << 20).await, Ok(10_000));
}

#[tokio::test]
async fn what_says_it_is_too_large_is_not_read() {
    let (address, _) = server().await;
    let fetcher = Fetcher::allowing(only_localhost);
    let get = async |path: &str, most| {
        let url = format!("http://{address}{path}");
        read(&fetcher, &url, most).await
    };
    let refused = get("/clip", 9_999).await.expect_err("a byte too many");
    assert!(refused.contains("limit"), "{refused}");
    assert_eq!(get("/clip", 10_000).await, Ok(10_000));
    // One that does not say is counted by who reads it.
    assert_eq!(get("/pieces", 9_999).await, Ok(10_000));
}
