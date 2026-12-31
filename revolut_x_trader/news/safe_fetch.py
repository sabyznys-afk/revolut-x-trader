"""Guarded HTTPS GET for article pages whose URLs come from third-party feeds.

Server-side request forgery defences:
- https on port 443 to an explicit allowlist of publisher domains; no IP literals or userinfo;
- every address the name resolves to must be globally routable, and the connection is made to
  that checked address (SNI and certificate still bound to the host name), so DNS cannot rebind;
- redirects are never followed automatically: each hop goes through the same checks;
- no environment proxies, bounded size (after decompression), bounded total time, text only.
"""

import ipaddress
import re
import socket
import time
import zlib
from typing import Callable, Optional
from urllib.parse import urljoin, urlsplit

import httpx

TRUSTED_DOMAINS: tuple[str, ...] = (
    "federalreserve.gov", "ecb.europa.eu", "bankofengland.co.uk", "boj.or.jp", "bis.org", "bls.gov",
    "bea.gov", "treasury.gov", "ec.europa.eu", "worldbank.org", "imf.org", "sec.gov", "cftc.gov",
    "cnbc.com", "bbc.co.uk", "bbc.com", "ft.com", "bloomberg.com", "reuters.com", "apnews.com",
    "ethereum.org", "rekt.news", "coindesk.com", "theblock.co", "cointelegraph.com", "decrypt.co",
)
ALLOWED_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
MAX_BYTES = 1_000_000
MAX_REDIRECTS = 3
TOTAL_TIMEOUT_SECONDS = 12.0
USER_AGENT = "Mozilla/5.0 (compatible; RevolutXResearchBot/1.0)"

Resolver = Callable[[str], list[str]]


class BlockedURL(ValueError):
    """The URL, a redirect target or the response violates the fetch policy."""


def resolve_host(host: str) -> list[str]:
    return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})


def is_trusted_host(host: str, domains: tuple[str, ...] = TRUSTED_DOMAINS) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _public_address(value: str) -> bool:
    ip = ipaddress.ip_address(value.split("%")[0])
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local)


def check_url(url: str, resolver: Resolver = resolve_host) -> tuple[str, str]:
    """Return (host, pinned_ip) or raise BlockedURL."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if parts.scheme != "https":
        raise BlockedURL("Only https URLs are fetched.")
    if parts.username or parts.password:
        raise BlockedURL("URLs with credentials are refused.")
    try:
        port = parts.port
    except ValueError as exc:
        raise BlockedURL("Invalid port.") from exc
    if port not in (None, 443):
        raise BlockedURL("Only port 443 is allowed.")
    if not re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", host):
        raise BlockedURL("Host must be a domain name, not an address.")
    if not is_trusted_host(host):
        raise BlockedURL(f"{host} is not an allowlisted publisher.")
    if parts.path.lower().endswith(".pdf"):
        raise BlockedURL("PDF documents are not fetched.")
    try:
        addresses = resolver(host)
    except OSError as exc:
        raise BlockedURL(f"Could not resolve {host}: {exc}") from exc
    if not addresses or not all(_public_address(a) for a in addresses):
        raise BlockedURL(f"{host} resolves to a non-public address.")
    return host, addresses[0]


def _read_limited(response: httpx.Response, deadline: float, max_bytes: int) -> bytes:
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("identity", "", "gzip", "deflate"):
        raise BlockedURL(f"Unsupported content encoding {encoding}.")
    inflater = None
    if encoding in ("gzip", "deflate"):
        inflater = zlib.decompressobj(16 + zlib.MAX_WBITS if encoding == "gzip" else zlib.MAX_WBITS)
    body = bytearray()
    for chunk in response.iter_raw():
        if inflater is not None:
            chunk = inflater.decompress(chunk, max_bytes + 1 - len(body))
            if inflater.unconsumed_tail:
                raise BlockedURL("Decompressed response is too large.")
        body += chunk
        if len(body) > max_bytes:
            raise BlockedURL("Response is too large.")
        if time.monotonic() > deadline:
            raise BlockedURL("Response took too long.")
    return bytes(body)


def safe_get_text(
    url: str,
    resolver: Resolver = resolve_host,
    transport: Optional[httpx.BaseTransport] = None,
    max_bytes: int = MAX_BYTES,
    total_timeout: float = TOTAL_TIMEOUT_SECONDS,
) -> str:
    """Fetch one allowlisted page. Raises BlockedURL or httpx.HTTPError."""
    deadline = time.monotonic() + total_timeout
    with httpx.Client(timeout=min(8.0, total_timeout), trust_env=False, follow_redirects=False, transport=transport) as client:
        for _ in range(MAX_REDIRECTS + 1):
            host, address = check_url(url, resolver)
            parts = urlsplit(url)
            netloc = f"[{address}]" if ":" in address else address
            pinned = f"https://{netloc}{parts.path or '/'}" + (f"?{parts.query}" if parts.query else "")
            request = client.build_request(
                "GET", pinned,
                headers={"Host": host, "User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
                extensions={"sni_hostname": host},
            )
            response = client.send(request, stream=True)
            try:
                if response.status_code in (301, 302, 303, 307, 308):
                    url = urljoin(url, response.headers.get("location", ""))
                    continue
                if response.status_code != 200:
                    raise BlockedURL(f"HTTP {response.status_code}.")
                content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if content_type not in ALLOWED_TYPES:
                    raise BlockedURL(f"Unsupported content type '{content_type}'.")
                declared = response.headers.get("content-length", "")
                if declared.isdigit() and int(declared) > max_bytes:
                    raise BlockedURL("Response is too large.")
                raw = _read_limited(response, deadline, max_bytes)
                return raw.decode(response.charset_encoding or "utf-8", errors="replace")
            finally:
                response.close()
    raise BlockedURL("Too many redirects.")
