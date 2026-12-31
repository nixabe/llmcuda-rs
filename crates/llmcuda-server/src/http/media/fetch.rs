//! Fetching what a request names by URL, with `--media-urls`.
//!
//! The server then connects to where a caller says, from where the server
//! is: behind a firewall, beside services that trust their neighbours, on a
//! cloud machine whose metadata address hands out keys. So only addresses
//! of the public internet are connected to. A name is resolved here, every
//! address it has is checked, and the connection goes to those addresses,
//! not to whatever the name says a moment later. Redirects are followed by
//! hand, each checked as the first URL was, and no proxy is used, which
//! would resolve names by itself.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::Duration;

use reqwest::header::LOCATION;
use reqwest::redirect::Policy;
use reqwest::{Client, Response, Url};
use tokio::sync::{Semaphore, SemaphorePermit};

use super::space::megabytes;

/// The most redirects followed.
const REDIRECTS: usize = 5;

const CONNECT: Duration = Duration::from_secs(10);

/// The longest a server may be silent.
const SILENCE: Duration = Duration::from_secs(15);

/// Transfers at once, of all requests together.
const TRANSFERS: usize = 4;

pub(crate) struct Fetcher {
    transfers: Semaphore,
    /// Whether an address may be connected to: [`is_public`], but in tests.
    allowed: fn(IpAddr) -> bool,
}

/// A response whose body is still to be read.
pub(crate) struct Fetched<'a> {
    response: Response,
    _transfer: SemaphorePermit<'a>,
}

impl Fetched<'_> {
    pub(crate) async fn chunk(&mut self) -> Result<Option<axum::body::Bytes>, String> {
        let chunk = self.response.chunk().await;
        chunk.map_err(|why| format!("the transfer broke off: {}", cause(&why)))
    }
}

impl Fetcher {
    pub(crate) fn new() -> Self {
        Self::allowing(is_public)
    }

    pub(crate) fn allowing(allowed: fn(IpAddr) -> bool) -> Self {
        Self {
            transfers: Semaphore::new(TRANSFERS),
            allowed,
        }
    }

    /// Ask for `url`, which may hold at most `most` bytes.
    pub(crate) async fn get(&self, url: &str, most: u64) -> Result<Fetched<'_>, String> {
        let transfer = self.transfers.acquire().await;
        let transfer = transfer.expect("the semaphore is never closed");
        let mut url = Url::parse(url).map_err(|why| format!("its URL cannot be read: {why}"))?;
        for _ in 0..=REDIRECTS {
            let response = self.ask(&url).await?;
            let status = response.status();
            if status.is_redirection() {
                let to = response.headers().get(LOCATION);
                let to = to.and_then(|to| to.to_str().ok());
                let to = to.ok_or("its server redirects to nowhere")?;
                url = url
                    .join(to)
                    .map_err(|why| format!("its server redirects to what is no URL: {why}"))?;
                continue;
            }
            if !status.is_success() {
                return Err(format!("its server answered {status}"));
            }
            if let Some(bytes) = response.content_length().filter(|&bytes| bytes > most) {
                return Err(format!(
                    "it is {}, over the limit of {}",
                    megabytes(bytes),
                    megabytes(most)
                ));
            }
            return Ok(Fetched {
                response,
                _transfer: transfer,
            });
        }
        Err(format!("it is behind more than {REDIRECTS} redirects"))
    }

    /// One request, to addresses that were checked.
    async fn ask(&self, url: &Url) -> Result<Response, String> {
        if !matches!(url.scheme(), "http" | "https") {
            return Err(format!(
                "a `{}:` URL is not fetched, only http and https",
                url.scheme()
            ));
        }
        let host = url.host_str().ok_or("its URL names no host")?.to_owned();
        // The system's resolver, which may block. An address written out, in
        // whatever spelling, is one of the results as it is.
        let resolving = url.clone();
        let found = tokio::task::spawn_blocking(move || resolving.socket_addrs(|| None)).await;
        let addresses = match found {
            Ok(Ok(addresses)) if !addresses.is_empty() => addresses,
            _ => return Err(format!("the host `{host}` was not found")),
        };
        // One address that is not public is reason enough: a name for both
        // is not a mistake.
        if !addresses.iter().all(|address| (self.allowed)(address.ip())) {
            return Err(format!(
                "`{host}` is not on the public internet, and this server fetches from nowhere else"
            ));
        }
        let client = Client::builder()
            .no_proxy()
            .redirect(Policy::none())
            .resolve_to_addrs(&host, &addresses)
            .connect_timeout(CONNECT)
            .read_timeout(SILENCE)
            .user_agent("llmcuda")
            .build()
            .map_err(|why| format!("it could not be fetched: {}", cause(&why)))?;
        let response = client.get(url.clone()).send().await;
        let response =
            response.map_err(|why| format!("it could not be fetched: {}", cause(&why)))?;
        // The connection went where it was sent. Should it ever not, nothing
        // of the answer is used.
        if !response
            .remote_addr()
            .is_some_and(|address| (self.allowed)(address.ip()))
        {
            return Err(format!("`{host}` was reached at an unchecked address"));
        }
        Ok(response)
    }
}

/// The innermost reason: the outer ones repeat the URL, which may hold a
/// signature, and say no more.
fn cause(why: &reqwest::Error) -> String {
    let mut inner: &dyn std::error::Error = why;
    while let Some(next) = inner.source() {
        inner = next;
    }
    if why.is_timeout() {
        "it took too long".to_owned()
    } else if std::ptr::addr_eq(inner, why) {
        "the request failed".to_owned()
    } else {
        inner.to_string()
    }
}

/// Whether an address is one of the public internet's: none that the
/// registries of special-purpose addresses (IANA's, after RFC 6890) keep for
/// anything else, and none that carries such a one inside it.
pub(crate) fn is_public(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(address) => is_public_v4(address),
        IpAddr::V6(address) => is_public_v6(address),
    }
}

fn is_public_v4(address: Ipv4Addr) -> bool {
    let special = match address.octets() {
        // This network; private; loopback.
        [0 | 10 | 127, ..] => true,
        // Shared by a carrier's customers, and by overlay networks.
        [100, b, ..] => b & 0xC0 == 64,
        // Link-local, with the clouds' metadata at 169.254.169.254.
        [169, 254, ..] => true,
        [172, b, ..] => b & 0xF0 == 16,
        // Protocol assignments, documentation, the old 6to4 relays; private.
        [192, 0, 0 | 2, _] | [192, 88, 99, _] | [192, 168, ..] => true,
        // Benchmarks; documentation.
        [198, 18 | 19, ..] | [198, 51, 100, _] | [203, 0, 113, _] => true,
        // Azure's own services, the metadata's among them.
        [168, 63, 129, 16] => true,
        // Multicast, reserved, broadcast.
        [a, ..] => a >= 224,
    };
    !special
}

fn is_public_v6(address: Ipv6Addr) -> bool {
    let inside = |high: u16, low: u16| {
        let ([a, b], [c, d]) = (high.to_be_bytes(), low.to_be_bytes());
        is_public_v4(Ipv4Addr::new(a, b, c, d))
    };
    match address.segments() {
        // An IPv4 address as the sockets write it, and through NAT64.
        [0, 0, 0, 0, 0, 0xFFFF, high, low] | [0x64, 0xFF9B, 0, 0, 0, 0, high, low] => {
            inside(high, low)
        }
        // 6to4 has the IPv4 address of its relay.
        [0x2002, high, low, ..] => inside(high, low),
        // Protocol assignments (Teredo, benchmarks, ORCHID); documentation.
        [0x2001, b, ..] if b < 0x200 || b == 0xDB8 => false,
        [0x3FFF, b, ..] if b < 0x1000 => false,
        // Global unicast is 2000::/3. Loopback, unique-local, link-local and
        // multicast addresses all lie outside it.
        [a, ..] => a & 0xE000 == 0x2000,
    }
}

#[cfg(test)]
mod tests;
