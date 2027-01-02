"""HTTP access to Revolut X: signing, rate limits, timeouts and error mapping.

Reads and cancels are repeated a little. An order is sent at most once: when its answer is lost, OutcomeUnknown is raised.
Use one client per process, because the limits are counted here.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from typing import Any, Optional
from urllib.parse import quote, urlencode

import httpx

from revolut_x_trader.exchange.credentials import Credentials
from revolut_x_trader.trading.types import AuthenticationFailed, BrokerError, ExchangeUnavailable, OrderRejected, OutcomeUnknown

HOST = "revx.revolut.com"
TIMEOUT = httpx.Timeout(10.0, connect=5.0)
ATTEMPTS = 3
READ_WAIT = 65.0  # longest wait for a free slot, seconds; the per-minute limit fits in it
ORDER_WAIT = 2.0  # an order that had to wait longer was decided on old prices
CLOCK_WARNING_MS = 1_500
CLOCK_LIMIT_MS = 5_000
# The only private requests this program can make. No transfers, sub-accounts, block trades, replacing or cancelling everything.
_ID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
PRIVATE = {
    "GET": re.compile(rf"/1\.0/(balances|configuration/fees/tiers|orders/(active|historical|(fills/)?{_ID}))"),
    "POST": re.compile(r"/1\.0/orders"),
    "DELETE": re.compile(rf"/1\.0/orders/{_ID}"),
}
# The request certainly never left this computer.
NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

log = logging.getLogger(__name__)


class ApiError(ExchangeUnavailable):
    """The exchange answered a read or a cancel with an error."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class RateLimit:
    """Sliding windows of (units, seconds). Never looser than the token buckets in the specification."""

    def __init__(self, *windows: tuple[int, float], clock: Callable[[], float], sleep: Callable[[float], None]):
        self._windows, self._clock, self._sleep = windows, clock, sleep
        self._used: deque[tuple[float, int]] = deque()
        self._closed_until = 0.0
        self._lock = threading.Lock()

    def acquire(self, cost: int, longest_wait: float) -> None:
        deadline = self._clock() + longest_wait
        while True:
            with self._lock:
                now = self._clock()
                wait = self._wait(now, cost)
                if wait <= 0:
                    self._used.append((now, cost))
                    return
            if now + wait > deadline:
                raise ExchangeUnavailable(f"not sent: the request limit is used up for another {wait:.0f} s")
            self._sleep(wait)

    def pause(self, seconds: float) -> None:
        with self._lock:
            self._closed_until = max(self._closed_until, self._clock() + seconds)

    def _wait(self, now: float, cost: int) -> float:
        longest = max(seconds for _, seconds in self._windows)
        while self._used and self._used[0][0] + longest <= now:
            self._used.popleft()
        wait = self._closed_until - now
        for units, seconds in self._windows:
            free = units
            for at, used in reversed(self._used):
                if at + seconds <= now:
                    break
                free -= used
                if free < cost:
                    wait = max(wait, at + seconds - now)
                    break
        return wait


class RevolutXClient:
    def __init__(
        self,
        credentials: Optional[Credentials] = None,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        wall_clock: Callable[[], float] = time.time,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._credentials = credentials
        self._wall_clock, self._sleep = wall_clock, sleep
        self.clock_offset_ms: Optional[int] = None  # exchange time minus ours, at the last answer
        # trust_env off: a proxy variable or .netrc must not receive or change a signed request.
        self._http = httpx.Client(
            transport=transport, timeout=TIMEOUT, follow_redirects=False, trust_env=False,
            headers={"Accept": "application/json", "User-Agent": "trading-client"},
        )

        def limit(*windows: tuple[int, float]) -> RateLimit:
            return RateLimit(*windows, clock=clock, sleep=sleep)

        self._public = limit((1, 1.1))  # 1 per second, plus a margin for network jitter
        self._reads = limit((100, 1), (1_000, 60))
        self._fees = limit((10, 1), (100, 60))
        self._cancels = limit((100, 1), (1_000, 60))  # apart, so that reads can never hold up a cancel
        self._orders = limit((10, 1), (1_000, 86_400))

    def __repr__(self) -> str:
        return f"RevolutXClient(signed={self._credentials is not None})"

    def close(self) -> None:
        self._http.close()

    def now_ms(self) -> int:
        return int(self._wall_clock() * 1000)

    def get_public(self, path: str, params: Optional[Mapping[str, object]] = None) -> Any:
        return self._repeatable("GET", path, params, self._public, 1, signed=False)

    def get(self, path: str, params: Optional[Mapping[str, object]] = None, cost: int = 1) -> Any:
        return self._repeatable("GET", path, params, self._fees if "/fees/" in path else self._reads, cost, signed=True)

    def cancel(self, path: str) -> None:
        self._repeatable("DELETE", path, None, self._cancels, 1, signed=True)

    def post_order(self, body: Mapping[str, object]) -> Any:
        """Sends one order once. Anything but a clear answer is OutcomeUnknown."""
        offset = self.clock_offset_ms
        if offset is not None and abs(offset) > CLOCK_LIMIT_MS:
            raise AuthenticationFailed(f"not sent: this computer's clock differs from the exchange by {offset} ms; synchronise it")
        request = self._request("POST", "/1.0/orders", None, json.dumps(body, separators=(",", ":")).encode())
        self._orders.acquire(1, ORDER_WAIT)
        self._sign(request)
        response: Optional[httpx.Response] = None
        failure: BrokerError
        try:
            response = self._send(request)
        except NOT_SENT as error:
            failure = ExchangeUnavailable(f"order not sent, no connection: {type(error).__name__}")
        except Exception as error:  # noqa: BLE001 - the order may be on its way, whatever went wrong here
            failure = OutcomeUnknown(f"order sent, answer lost: {type(error).__name__}")
        if response is None:
            raise failure
        if response.status_code == 200:
            try:
                return json.loads(response.content, parse_float=Decimal)
            except ValueError:
                pass
            raise OutcomeUnknown("order sent, the answer could not be read")
        message = self._message(response)
        status = response.status_code
        if status in (401, 403) or self._about_clock(response, message):
            raise self._authentication(status, message)
        if status == 429:
            self._orders.pause(self._retry_after(response))
            raise ExchangeUnavailable(f"order not accepted, too many requests: {message}")
        # A used client_order_id answers 400 "... has already been placed": that order exists.
        if status == 400 and "already" not in message.lower():
            raise OrderRejected(message)
        raise OutcomeUnknown(f"order sent, answer {status}: {message}")

    def _repeatable(
        self, method: str, path: str, params: Optional[Mapping[str, object]], limit: RateLimit, cost: int, signed: bool
    ) -> Any:
        failure: BrokerError = ExchangeUnavailable("no attempt was made")
        for attempt in range(ATTEMPTS):
            if attempt:
                self._sleep(0.5 * 2**attempt)
            request = self._request(method, path, params, b"", signed)
            limit.acquire(cost, READ_WAIT)
            if signed:
                self._sign(request)
            try:
                response = self._send(request)
            except httpx.HTTPError as error:
                failure = ExchangeUnavailable(f"{method} {path}: {type(error).__name__}")
                continue
            status, unreadable = response.status_code, False
            if status == 204 and method == "DELETE":
                return None
            if status == 200 and method == "GET":
                try:
                    return json.loads(response.content, parse_float=Decimal)
                except ValueError:
                    unreadable = True
            message = "the answer could not be read" if unreadable else self._message(response)
            if status in (401, 403) or self._about_clock(response, message):
                raise self._authentication(status, message)
            failure = ApiError(f"{method} {path}: answer {status}: {message}", status)
            if status == 429:
                limit.pause(self._retry_after(response))
            elif status < 500 and not unreadable:
                break
        raise failure

    def _request(
        self, method: str, path: str, params: Optional[Mapping[str, object]], body: bytes = b"", signed: bool = True
    ) -> httpx.Request:
        allowed = PRIVATE[method].fullmatch(path) if signed else method == "GET" and re.match(r"/[12]\.0/public/", path)
        if not allowed:
            raise BrokerError(f"{method} {path} is not a request this program may make")
        query = urlencode({k: str(v) for k, v in (params or {}).items()}, quote_via=quote, safe="")
        request = self._http.build_request(
            method, f"https://{HOST}/api{path}" + (f"?{query}" if query else ""), content=body or None,
            headers={"Content-Type": "application/json"} if body else None,
        )
        if (request.url.scheme, request.url.host, request.url.port) != ("https", HOST, None):
            raise BrokerError("only the official exchange address may be contacted")
        return request

    def _sign(self, request: httpx.Request) -> None:
        if self._credentials is None:
            raise AuthenticationFailed("not sent: this request needs an API key")
        # Taken from the finished request, so that exactly the bytes that travel are signed.
        path, _, query = request.url.raw_path.decode().partition("?")
        request.headers.update(self._credentials.headers(self.now_ms(), request.method, path, query, request.content))

    def _send(self, request: httpx.Request) -> httpx.Response:
        before = self._wall_clock()
        response = self._http.send(request)
        after = self._wall_clock()
        log.debug("%s %s: %s in %.0f ms", request.method, request.url.path, response.status_code, (after - before) * 1000)
        self._measure_clock(response, (before + after) / 2)
        return response

    def _measure_clock(self, response: httpx.Response, ours: float) -> None:
        try:
            theirs = parsedate_to_datetime(response.headers["Date"]).timestamp() + 0.5  # the header has whole seconds
        except (KeyError, ValueError, TypeError):
            return
        before, self.clock_offset_ms = self.clock_offset_ms, round((theirs - ours) * 1000)
        if abs(self.clock_offset_ms) > CLOCK_WARNING_MS and (before is None or abs(self.clock_offset_ms - before) > CLOCK_WARNING_MS):  # once, not every minute
            log.warning("This computer's clock differs from the exchange by %d ms", self.clock_offset_ms)

    def _message(self, response: httpx.Response) -> str:
        try:
            text = str(json.loads(response.content)["message"])
        except (ValueError, KeyError, TypeError):
            text = "no explanation"
        if self._credentials is not None:
            text = self._credentials.redact(text)
        return "".join(c if c.isprintable() else " " for c in text)[:300]

    @staticmethod
    def _about_clock(response: httpx.Response, message: str) -> bool:
        return response.status_code == 409 and "timestamp" in message.lower()

    def _authentication(self, status: int, message: str) -> AuthenticationFailed:
        offset = self.clock_offset_ms
        clock = f"; this computer's clock differs from the exchange by {offset} ms" if offset and abs(offset) > CLOCK_WARNING_MS else ""
        return AuthenticationFailed(f"answer {status}: {message}{clock}")

    @staticmethod
    def _retry_after(response: httpx.Response) -> float:
        """Seconds. The header is in milliseconds; at least a second, in case a proxy answers in whole seconds."""
        try:
            return max(1.0, int(response.headers["Retry-After"]) / 1000)
        except (KeyError, ValueError):
            return 1.0


def normalize_symbol(symbol: str) -> str:
    """"btc/eur" and "BTC-EUR" are both "BTC-EUR"."""
    name = symbol.strip().upper().replace("/", "-")
    if not re.fullmatch(r"[A-Z0-9]+-[A-Z0-9]+", name):
        raise BrokerError(f"not a trading pair: {symbol[:40]!r}")
    return name


def number(row: Mapping[str, Any], field: str) -> Decimal:
    """A finite Decimal, or an error: a missing or odd number must never be read as zero."""
    value = row.get(field)
    if isinstance(value, (str, int, Decimal)) and not isinstance(value, bool):
        try:
            result = Decimal(value)
        except InvalidOperation:
            result = Decimal("NaN")
        if result.is_finite():
            return result
    raise ExchangeUnavailable(f"the exchange sent no usable {field}")


def section(answer: Any, name: str, kind: type) -> Any:
    """answer[name], which must be of this kind."""
    value = answer.get(name) if isinstance(answer, dict) else None
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):  # True would pass for an int
        raise ExchangeUnavailable(f"the exchange sent an answer without {name}")
    return value
