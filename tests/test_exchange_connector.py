"""The Revolut X connector against made-up answers. No test here opens a real connection, and the key is created on the spot."""

import base64
import json
import logging
import uuid
from decimal import Decimal as D
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from cryptography.hazmat.primitives import serialization as s
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from revolut_x_trader.exchange.broker import OrdersDisabled, RevolutXBroker
from revolut_x_trader.exchange.client import RevolutXClient
from revolut_x_trader.exchange.credentials import Credentials, load_credentials
from revolut_x_trader.exchange.market import RevolutXMarketData
from revolut_x_trader.trading.types import (
    AuthenticationFailed, BrokerError, ExchangeUnavailable, OrderIntent, OrderKind, OrderRejected, OrderState, OutcomeUnknown, Side,
)

KEY, API_KEY = Ed25519PrivateKey.generate(), "a1B2" * 16
NOW = 1_800_000_000.0
OURS, THEIRS = str(uuid.uuid4()), str(uuid.uuid4())


class Exchange:
    """Answers with the next item of a list: (status, body), (status, body, headers) or an exception."""

    def __init__(self, *answers: Any, allow_orders: bool = True) -> None:
        self.answers, self.requests, self.seconds = list(answers), [], NOW
        self.client = RevolutXClient(Credentials(API_KEY, KEY), transport=httpx.MockTransport(self._answer), wall_clock=lambda: self.seconds,
                                     clock=lambda: self.seconds, sleep=self._sleep)
        self.broker, self.market = RevolutXBroker(self.client, allow_orders), RevolutXMarketData(self.client)

    def _sleep(self, seconds: float) -> None:
        self.seconds += seconds

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            answer = answer(request)
        return httpx.Response(answer[0], json=answer[1], headers=answer[2] if len(answer) > 2 else {})


def order(**changes: Any) -> OrderIntent:
    values: dict[str, Any] = dict(client_order_id=OURS, symbol="BTC-EUR", side=Side.BUY, kind=OrderKind.LIMIT, quantity=D("0.0000001"), strategy="s",
                                  reason="r", created_ms=0, limit_price=D("50000.00"), immediate_or_cancel=True)
    return OrderIntent(**{**values, **changes})


def details(**changes: Any) -> dict[str, Any]:
    return {"id": THEIRS, "client_order_id": OURS, "symbol": "BTC/EUR", "side": "buy", "type": "limit", "quantity": "2", "filled_quantity": "0",
            "status": "new", "created_date": int(NOW * 1000), "updated_date": int(NOW * 1000), **changes}


def placed(state: str = "new") -> tuple[int, Any]:
    return 200, {"data": {"venue_order_id": THEIRS, "client_order_id": OURS, "state": state}}


def test_the_signature_covers_exactly_what_was_sent() -> None:
    x = Exchange(placed(), (200, {"data": [], "metadata": {}}))
    x.broker.place(order())
    x.broker.open_orders()
    post, get = x.requests
    for r in (post, get):
        path, _, query = r.url.raw_path.decode().partition("?")
        message = f"{r.headers['X-Revx-Timestamp']}{r.method}{path}{query}".encode() + r.content
        KEY.public_key().verify(base64.b64decode(r.headers["X-Revx-Signature"]), message)
        assert r.headers["X-Revx-API-Key"] == API_KEY and r.url.host == "revx.revolut.com"
    assert json.loads(post.content) == {"client_order_id": OURS, "symbol": "BTC-EUR", "side": "buy", "order_configuration": {"limit": {
        "base_size": "0.0000001", "price": "50000.00", "time_in_force": "ioc", "execution_instructions": ["allow_taker"]}}}


@pytest.mark.parametrize("answer,error", [
    (httpx.ConnectError("x"), ExchangeUnavailable), (httpx.ReadTimeout("x"), OutcomeUnknown), (httpx.RemoteProtocolError("x"), OutcomeUnknown),
    ((500, {"message": "oops"}), OutcomeUnknown), ((400, {"message": "insufficient balance"}), OrderRejected),
    ((400, {"message": "order has already been placed"}), OutcomeUnknown), ((401, {"message": "no"}), AuthenticationFailed),
    ((429, {"message": "slow"}, {"Retry-After": "3000"}), ExchangeUnavailable), ((200, {"data": {}}), OutcomeUnknown),
])
def test_an_order_is_sent_once_whatever_happens(answer: Any, error: type[Exception]) -> None:
    x = Exchange(answer)
    with pytest.raises(error):
        x.broker.place(order())
    assert len(x.requests) == 1


def test_orders_need_permission_and_sense() -> None:
    x = Exchange(allow_orders=False)
    with pytest.raises(OrdersDisabled):
        x.broker.place(order())
    y = Exchange()
    for wrong in (order(quantity=D(0)), order(quantity=D("NaN")), order(limit_price=None), order(kind=OrderKind.STOP, limit_price=None, trigger_price=D(1))):
        with pytest.raises(OrderRejected):
            y.broker.place(wrong)
    assert not x.requests and not y.requests


def test_the_client_can_do_nothing_but_trade_and_read() -> None:
    x = Exchange()
    for path in ("/1.0/sub-accounts/transfer", "/1.0/withdrawals", "/1.0/orders/../sub-accounts"):
        with pytest.raises(BrokerError):
            x.client.get(path)
    with pytest.raises(BrokerError):
        x.client.cancel("/1.0/orders")  # would cancel the protective stops too
    assert not x.requests


def test_reads_are_repeated_and_respect_the_pause() -> None:
    x = Exchange(httpx.ReadTimeout("x"), (429, {"message": "slow"}, {"Retry-After": "7000"}), (200, [{"currency": "EUR", "available": "5", "reserved": "1"}]))
    assert x.broker.balances()["EUR"].total == 6 and len(x.requests) == 3 and x.seconds >= NOW + 7
    y = Exchange((200, [{"currency": "EUR", "available": None, "reserved": "1"}]))
    with pytest.raises(ExchangeUnavailable):
        y.broker.balances()  # a missing number is not zero


def test_public_requests_keep_the_limit_of_one_per_second() -> None:
    book = {"data": {"bids": [{"price": "1", "quantity": "1"}], "asks": [{"price": "2", "quantity": "1"}]}}

    def answer(x: Callable[[], float]) -> Callable[[httpx.Request], Any]:
        return lambda r: (200, {**book, "metadata": {"timestamp": int(x() * 1000)}})

    x = Exchange()
    x.answers = [answer(lambda: x.seconds)] * 3
    for _ in range(3):
        x.market.book("BTC-EUR")
    assert x.seconds >= NOW + 2
    assert "X-Revx-API-Key" not in x.requests[0].headers


@pytest.mark.parametrize("change", [{"bids": []}, {"bids": [{"price": "3", "quantity": "1"}]}, {"bids": [{"price": "-1", "quantity": "1"}]}])
def test_unusable_books_are_refused(change: dict[str, Any]) -> None:
    data = {"bids": [{"price": "1", "quantity": "1"}], "asks": [{"price": "2", "quantity": "1"}], **change}
    with pytest.raises(ExchangeUnavailable):
        Exchange((200, {"data": data, "metadata": {"timestamp": int(NOW * 1000)}})).market.book("BTC-EUR")
    with pytest.raises(ExchangeUnavailable, match="old"):
        Exchange((200, {"data": {**data, "bids": [{"price": "1", "quantity": "1"}]}, "metadata": {"timestamp": int(NOW * 1000) - 60_000}})).market.book("BTC-EUR")


def test_the_unfinished_candle_is_left_out() -> None:
    row = {"open": "1", "high": "2", "low": "1", "close": "2", "volume": "3"}
    start = int(NOW * 1000) // 60_000 * 60_000
    x = Exchange((200, {"data": [{**row, "start": start - 60_000}, {**row, "start": start}], "metadata": {"timestamp": start + 30_000}}))
    assert [c.start_ms for c in x.market.candles("BTC-EUR", 1, start - 60_000, start + 60_000)] == [start - 60_000]


def test_cancelled_rest_after_a_partial_fill_is_recognised() -> None:
    partial = (200, {"data": details(status="partially_filled", filled_quantity="0.5", average_fill_price="100")})
    x = Exchange(partial, (200, {"data": [], "metadata": {}}), partial)
    update = x.broker.order(THEIRS)
    assert update.state is OrderState.CANCELLED and update.filled == D("0.5") and update.average_price == 100


def test_fills_share_the_fee_and_must_add_up() -> None:
    full = (200, {"data": details(status="filled", filled_quantity="2", average_fill_price="100", total_fee="0.18", fee_currency="EUR")})
    trades = [{"tid": str(i), "p": "100", "q": "1", "tdt": 1, "im": False} for i in range(2)]
    fills = Exchange(full, (200, {"data": trades}), full).broker.fills(THEIRS)
    assert sum(f.fee for f in fills) == D("0.18") and {f.client_order_id for f in fills} == {OURS}
    with pytest.raises(ExchangeUnavailable):
        Exchange(full, (200, {"data": trades[:1]}), full).broker.fills(THEIRS)


def test_an_order_that_is_not_listed_yet_is_not_called_missing() -> None:
    empty = (200, {"data": [], "metadata": {}})
    x = Exchange(empty, empty)
    with pytest.raises(OutcomeUnknown):
        x.broker.find(OURS, "BTC-EUR", int(NOW * 1000))
    y = Exchange(empty, empty)
    assert y.broker.find(OURS, "BTC-EUR", int(NOW * 1000) - 3_600_000) is None


def test_the_key_never_appears_in_messages_or_logs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    x = Exchange((401, {"message": f"unknown key {API_KEY}"}))
    with pytest.raises(AuthenticationFailed) as e:
        x.broker.balances()
    assert API_KEY not in str(e.value) + caplog.text + repr(x.client) + repr(Credentials(API_KEY, KEY))
    pem = KEY.private_bytes(s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption())
    (tmp_path / "key.pem").write_bytes(pem)
    assert load_credentials({"REVX_API_KEY": API_KEY, "REVX_PRIVATE_KEY_FILE": str(tmp_path / "key.pem")})
    for broken in ({}, {"REVX_API_KEY": "short", "REVX_PRIVATE_KEY_FILE": str(tmp_path / "key.pem")}, {"REVX_API_KEY": API_KEY, "REVX_PRIVATE_KEY_FILE": pem.decode()}):
        with pytest.raises(AuthenticationFailed) as e:
            load_credentials(broken)
        assert "PRIVATE KEY-" not in str(e.value) and "short" not in str(e.value)
