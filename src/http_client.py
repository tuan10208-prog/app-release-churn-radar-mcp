#!/usr/bin/env python3
"""Polite, SSRF-pinned, streaming HTTP client with TokenBucket (<=1.5 req/s), certifi TLS, and Consent tracking."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import http.client
from http.cookies import SimpleCookie
import json
import re
import socket
import ssl
import threading
import time
from typing import Any
import urllib.parse
import zlib

from . import __version__
from .security import ALLOWED_STORE_HOSTS, ResolvedTarget, validate_and_resolve_store_url

try:
    import certifi  # type: ignore[import-not-found]

    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = ssl.create_default_context()

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
API_USER_AGENT = f"AureliaAppChurnRadar/{__version__} (+https://apify.com/aurelia-labs/app-release-churn-radar-mcp)"

MAX_REQUESTS_PER_SEC_PER_HOST = 1.5
MAX_DECOMPRESSED_BYTES = 32 * 1024 * 1024  # 32 MB ceiling for 256MB RAM safety
MAX_COMPRESSED_BYTES = 32 * 1024 * 1024
STREAM_CHUNK_BYTES = 64 * 1024
MAX_RETRY_AFTER_SECS = 25.0
MAX_RETRIES = 2
MAX_CONSENT_REDIRECTS = 4

DEFAULT_GOOGLE_CONSENT_COOKIES: dict[str, str] = {
    "CONSENT": "YES+cb.20210328-17-p0.en+FX+999",
    "SOCS": "CAI",
}


class StoreHttpError(RuntimeError):
    """Base HTTP/transport error for App Store / Google Play requests."""

    def __init__(self, message: str, *, status: int = 0, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class PayloadTooLargeError(StoreHttpError):
    """Raised mid-stream if compressed or decompressed response exceeds the 32 MB ceiling."""


class RedirectBlockedError(StoreHttpError):
    """Raised when an endpoint redirects to a disallowed host or exceeds redirect hops."""


@dataclass(frozen=True)
class HttpResponse:
    """Decoded text/JSON response with redirect and size telemetry."""

    status: int
    url: str
    headers: dict[str, str]
    body_text: str
    compressed_bytes: int
    decompressed_bytes: int
    redirect_history: tuple[str, ...] = field(default_factory=tuple)

    def json(self) -> Any:
        if not self.body_text.strip():
            return None
        return json.loads(self.body_text)


def parse_retry_after(raw_value: str | None, *, now_epoch: float | None = None) -> float | None:
    """Parse HTTP Retry-After header (delta-seconds or RFC 7231 HTTP-date)."""
    if not raw_value:
        return None
    text = raw_value.strip()
    if not text:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return max(0.0, float(text))
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now_ts = now_epoch if now_epoch is not None else time.time()
        return max(0.0, dt.timestamp() - now_ts)
    except Exception:
        return None


class TokenBucketRateLimiter:
    """Thread-safe per-host token bucket strictly enforcing <= 1.5 req/s sustained rate."""

    def __init__(
        self,
        max_rps: float = MAX_REQUESTS_PER_SEC_PER_HOST,
        *,
        capacity: float = 1.0,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        if max_rps <= 0:
            raise ValueError("max_rps must be positive")
        if capacity < 1.0:
            raise ValueError("capacity must be >= 1.0")
        # 2% safety factor guarantees <= max_rps even under floating-point jitter.
        self._rate = max_rps * 0.98
        self._capacity = capacity
        self._clock = clock or time.monotonic
        self._sleeper = sleeper or time.sleep
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}

    @property
    def rate_per_sec(self) -> float:
        return self._rate

    def acquire(self, host: str) -> float:
        """Wait until 1 token is available for `host`; returns seconds slept."""
        norm_host = (host or "").strip().lower()
        slept = 0.0
        while True:
            with self._lock:
                now = self._clock()
                tokens, last_ts = self._buckets.get(norm_host, (self._capacity, now))
                elapsed = max(0.0, now - last_ts)
                tokens = min(self._capacity, tokens + elapsed * self._rate)
                if tokens >= 1.0 - 1e-9:
                    self._buckets[norm_host] = (max(0.0, tokens - 1.0), now)
                    return slept
                wait_for = max((1.0 - tokens) / self._rate, 1e-6) + 1e-9
                # Keep bucket state consistent before sleeping.
                self._buckets[norm_host] = (tokens, now)
            self._sleeper(wait_for)
            slept += wait_for

    def apply_backoff(self, host: str, delay_seconds: float) -> None:
        """Push back token refill for `host` after 429/503 Retry-After."""
        if delay_seconds <= 0:
            return
        norm_host = (host or "").strip().lower()
        with self._lock:
            now = self._clock()
            tokens, last_ts = self._buckets.get(norm_host, (self._capacity, now))
            elapsed = max(0.0, now - last_ts)
            current_tokens = min(self._capacity, tokens + elapsed * self._rate)
            # Negative token debt requires delay_seconds to refill back to 0, then 1/rate for next request.
            debt_tokens = min(current_tokens, 0.0) - delay_seconds * self._rate
            self._buckets[norm_host] = (debt_tokens, now)


def _connect_pinned(targets: tuple[ResolvedTarget, ...], timeout: float) -> socket.socket:
    last_err: OSError | None = None
    for af, socktype, proto, sockaddr in targets:
        sock: socket.socket | None = None
        try:
            sock = socket.socket(af, socktype, proto)
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            last_err = exc
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    if last_err is not None:
        raise last_err
    raise OSError("No validated public IP targets available")


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to SSRF-validated public IPs with SNI + certifi SSL context."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        pinned_targets: tuple[ResolvedTarget, ...],
        timeout: float,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, context=_SSL_CTX)
        self._pinned_targets = pinned_targets

    def connect(self) -> None:
        raw_sock = _connect_pinned(self._pinned_targets, float(self.timeout or 20.0))
        try:
            raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


def decompress_and_read_stream(
    read_chunk: Callable[[int], bytes],
    *,
    content_encoding: str,
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES,
    max_compressed_bytes: int = MAX_COMPRESSED_BYTES,
) -> tuple[bytes, int, int]:
    """Stream-read and decompress response body via zlib.decompressobj with strict ceiling."""
    enc = (content_encoding or "").strip().lower()
    decomp: Any = None
    if enc == "gzip":
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    elif enc == "deflate":
        decomp = zlib.decompressobj(zlib.MAX_WBITS)

    chunks: list[bytes] = []
    compressed_total = 0
    decompressed_total = 0

    while True:
        chunk = read_chunk(STREAM_CHUNK_BYTES)
        if not chunk:
            break
        compressed_total += len(chunk)
        if compressed_total > max_compressed_bytes:
            raise PayloadTooLargeError(f"Compressed stream exceeded {max_compressed_bytes} byte cap", status=413)

        if decomp is None:
            remaining = max_decompressed_bytes - decompressed_total
            if len(chunk) > remaining:
                raise PayloadTooLargeError(f"Response body exceeded {max_decompressed_bytes} byte cap", status=413)
            chunks.append(chunk)
            decompressed_total += len(chunk)
        else:
            remaining = max_decompressed_bytes - decompressed_total
            if remaining <= 0:
                raise PayloadTooLargeError(f"Decompressed payload exceeded {max_decompressed_bytes} byte cap", status=413)
            try:
                out = decomp.decompress(chunk, remaining)
            except zlib.error:
                if enc == "deflate" and compressed_total == len(chunk):
                    decomp = zlib.decompressobj(-zlib.MAX_WBITS)
                    out = decomp.decompress(chunk, remaining)
                else:
                    raise
            if out:
                chunks.append(out)
                decompressed_total += len(out)
            if decomp.unconsumed_tail:
                raise PayloadTooLargeError(f"Decompressed payload exceeded {max_decompressed_bytes} byte cap", status=413)

    if decomp is not None:
        remaining = max_decompressed_bytes - decompressed_total
        tail = decomp.flush(remaining) if remaining > 0 else b""
        if tail:
            chunks.append(tail)
            decompressed_total += len(tail)
        if decompressed_total > max_decompressed_bytes:
            raise PayloadTooLargeError(f"Decompressed payload exceeded {max_decompressed_bytes} byte cap", status=413)

    raw_payload = b"".join(chunks)
    chunks.clear()
    return raw_payload, compressed_total, decompressed_total


def _format_cookie_header(cookies: dict[str, str]) -> str:
    return "; ".join(f"{k}={v}" for k, v in cookies.items() if k and v)


def _merge_set_cookie_headers(cookies: dict[str, str], headers: dict[str, str]) -> None:
    raw = headers.get("set-cookie") or ""
    if not raw:
        return
    sc = SimpleCookie()
    try:
        sc.load(raw)
        for name, morsel in sc.items():
            if name and morsel.value:
                cookies[name] = morsel.value
    except Exception:
        for part in raw.split(","):
            kv = part.split(";", 1)[0].strip()
            if "=" in kv:
                k, v = kv.split("=", 1)
                if k.strip():
                    cookies[k.strip()] = v.strip()


def _extract_consent_continue_url(html_or_url: str) -> str | None:
    m = re.search(r"https://play\.google\.com/store/apps/details\?[^\"'<>\s]+", html_or_url)
    if m:
        return m.group(0).replace("&amp;", "&")
    return None


TransportFn = Callable[
    [str, str, dict[str, str], bytes | None, float],
    tuple[int, dict[str, str], Callable[[int], bytes], Callable[[], None]],
]


class StoreHttpClient:
    """SSRF-pinned, certifi-verified, TokenBucket-rate-limited HTTP client for iOS + Google Play."""

    def __init__(
        self,
        *,
        rate_limiter: TokenBucketRateLimiter | None = None,
        timeout: float = 20.0,
        sleeper: Callable[[float], None] | None = None,
        transport: TransportFn | None = None,
    ) -> None:
        self.rate_limiter = rate_limiter or TokenBucketRateLimiter(max_rps=MAX_REQUESTS_PER_SEC_PER_HOST)
        self.timeout = timeout
        self._sleeper = sleeper or time.sleep
        self._transport = transport

    def _default_transport(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> tuple[int, dict[str, str], Callable[[int], bytes], Callable[[], None]]:
        ok, reason, pinned = validate_and_resolve_store_url(url)
        if not ok:
            raise StoreHttpError(f"SSRF/Allowlist blocked {url}: {reason}", status=0)

        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        path_query = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        conn = _PinnedHTTPSConnection(host, 443, pinned_targets=pinned, timeout=timeout)
        conn.request(method, path_query, body=body, headers=headers)
        resp = conn.getresponse()

        # Preserve multiple Set-Cookie headers separated by comma for SimpleCookie.
        resp_headers: dict[str, str] = {}
        set_cookies: list[str] = []
        for k, v in resp.getheaders():
            kl = k.lower()
            if kl == "set-cookie":
                set_cookies.append(v)
            else:
                resp_headers[kl] = v
        if set_cookies:
            resp_headers["set-cookie"] = ", ".join(set_cookies)
        return int(resp.status), resp_headers, resp.read, conn.close

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        cookies: dict[str, str] | None = None,
        follow_consent_redirects: bool = False,
        accept_statuses: tuple[int, ...] = (400, 404),
    ) -> HttpResponse:
        """Perform HTTP GET/POST with strict host allowlist, <=1.5 req/s token bucket, and consent redirect handling."""
        current_url = url
        cookie_jar: dict[str, str] = dict(cookies or {})
        redirect_history: list[str] = []
        last_err: Exception | None = None

        for hop in range(MAX_CONSENT_REDIRECTS + 1):
            parsed = urllib.parse.urlparse(current_url)
            host = (parsed.hostname or "").strip().lower().rstrip(".")
            if host not in ALLOWED_STORE_HOSTS:
                raise RedirectBlockedError(f"Host {host!r} is not allowlisted", status=0)

            req_headers = {
                "User-Agent": USER_AGENT if host in ("play.google.com", "consent.google.com") else API_USER_AGENT,
                "Accept-Encoding": "gzip, deflate",
                "Connection": "close",
            }
            if headers:
                req_headers.update(headers)
            if cookie_jar:
                req_headers["Cookie"] = _format_cookie_header(cookie_jar)

            for attempt in range(MAX_RETRIES + 1):
                self.rate_limiter.acquire(host)
                close_fn: Callable[[], None] = lambda: None
                try:
                    transport_fn = self._transport or self._default_transport
                    status, resp_headers, read_chunk, close_fn = transport_fn(
                        method, current_url, req_headers, body, self.timeout
                    )
                    _merge_set_cookie_headers(cookie_jar, resp_headers)

                    if status in (301, 302, 303, 307, 308):
                        loc = resp_headers.get("location", "").strip()
                        if not follow_consent_redirects or not loc:
                            raise RedirectBlockedError(f"Redirect blocked (HTTP {status} from {host})", status=status)
                        next_url = urllib.parse.urljoin(current_url, loc)
                        next_host = (urllib.parse.urlparse(next_url).hostname or "").strip().lower().rstrip(".")
                        if next_host not in ALLOWED_STORE_HOSTS:
                            raise RedirectBlockedError(
                                f"Redirect to disallowed host {next_host!r} blocked",
                                status=status,
                            )
                        if next_host == "consent.google.com":
                            # Ensure CONSENT + SOCS cookies are attached for subsequent play.google.com hop.
                            for ck, cv in DEFAULT_GOOGLE_CONSENT_COOKIES.items():
                                cookie_jar.setdefault(ck, cv)
                        redirect_history.append(next_url)
                        current_url = next_url
                        break  # Proceed to next redirect hop

                    if status == 429 or (status == 503 and "retry-after" in resp_headers):
                        retry_after = parse_retry_after(resp_headers.get("retry-after"))
                        delay = retry_after if retry_after is not None else min(2.0 * (attempt + 1), MAX_RETRY_AFTER_SECS)
                        if delay > MAX_RETRY_AFTER_SECS or attempt >= MAX_RETRIES:
                            raise StoreHttpError(
                                f"Rate limited by {host} (HTTP {status}, Retry-After={delay:.1f}s)",
                                status=status,
                                retry_after=delay,
                            )
                        self.rate_limiter.apply_backoff(host, delay)
                        self._sleeper(delay)
                        continue

                    raw_payload, comp_bytes, decomp_bytes = decompress_and_read_stream(
                        read_chunk,
                        content_encoding=resp_headers.get("content-encoding", ""),
                    )
                    body_text = raw_payload.decode("utf-8", errors="replace")
                    del raw_payload

                    # If consent.google.com served an HTML consent wall with 200 instead of 302, follow continue URL if allowed.
                    if (
                        follow_consent_redirects
                        and host == "consent.google.com"
                        and status == 200
                        and hop < MAX_CONSENT_REDIRECTS
                    ):
                        cont_url = _extract_consent_continue_url(current_url) or _extract_consent_continue_url(body_text)
                        if cont_url:
                            for ck, cv in DEFAULT_GOOGLE_CONSENT_COOKIES.items():
                                cookie_jar.setdefault(ck, cv)
                            redirect_history.append(cont_url)
                            current_url = cont_url
                            break

                    if status in accept_statuses:
                        return HttpResponse(
                            status=status,
                            url=current_url,
                            headers=resp_headers,
                            body_text=body_text,
                            compressed_bytes=comp_bytes,
                            decompressed_bytes=decomp_bytes,
                            redirect_history=tuple(redirect_history),
                        )

                    if status >= 400:
                        raise StoreHttpError(f"HTTP {status} from {host}: {body_text[:200]}", status=status)

                    return HttpResponse(
                        status=status,
                        url=current_url,
                        headers=resp_headers,
                        body_text=body_text,
                        compressed_bytes=comp_bytes,
                        decompressed_bytes=decomp_bytes,
                        redirect_history=tuple(redirect_history),
                    )
                except (RedirectBlockedError, PayloadTooLargeError):
                    raise
                except StoreHttpError as exc:
                    if exc.status in (400, 401, 403, 404, 429):
                        raise
                    last_err = exc
                    if attempt >= MAX_RETRIES:
                        raise
                    self._sleeper(0.5 * (attempt + 1))
                except (OSError, TimeoutError, ssl.SSLError, http.client.HTTPException) as exc:
                    last_err = exc
                    if attempt >= MAX_RETRIES:
                        raise StoreHttpError(f"Network error from {host}: {exc}", status=0) from exc
                    self._sleeper(0.5 * (attempt + 1))
                finally:
                    try:
                        close_fn()
                    except Exception:
                        pass
            else:
                raise StoreHttpError(f"Request failed for {current_url}: {last_err}", status=0)

        raise RedirectBlockedError(f"Exceeded max consent redirects ({MAX_CONSENT_REDIRECTS}) for {url}", status=302)

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        follow_consent_redirects: bool = False,
        accept_statuses: tuple[int, ...] = (400, 404),
    ) -> HttpResponse:
        return self.request(
            "GET",
            url,
            headers=headers,
            cookies=cookies,
            follow_consent_redirects=follow_consent_redirects,
            accept_statuses=accept_statuses,
        )

    def post_form(
        self,
        url: str,
        form_data: dict[str, str],
        *,
        headers: dict[str, str] | None = None,
        cookies: dict[str, str] | None = None,
        accept_statuses: tuple[int, ...] = (400, 404),
    ) -> HttpResponse:
        encoded = urllib.parse.urlencode(form_data).encode("utf-8")
        req_headers = {"Content-Type": "application/x-www-form-urlencoded;charset=utf-8"}
        if headers:
            req_headers.update(headers)
        return self.request(
            "POST",
            url,
            headers=req_headers,
            body=encoded,
            cookies=cookies,
            follow_consent_redirects=False,
            accept_statuses=accept_statuses,
        )
