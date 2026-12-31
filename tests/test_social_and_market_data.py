"""Optional X connector (off without credentials) and sourced market observations."""

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from revolut_x_trader.research.market_data import current_observations, import_observations
from revolut_x_trader.research.social_x import XConnector, classify_post
from tests.test_macro_event_engine import _setup

SECRET = "token-value-that-must-never-be-stored"


def _connector(tmp_path, handler, monkeypatch, enabled=True, token=SECRET):
    cfg, db, _ = _setup(tmp_path)
    cfg.research.x.enabled = enabled
    cfg.research.x.queries = ["bitcoin"]
    if token:
        monkeypatch.setenv("X_API_BEARER_TOKEN", token)
    else:
        monkeypatch.delenv("X_API_BEARER_TOKEN", raising=False)
    return cfg, db, XConnector(cfg, db, transport=httpx.MockTransport(handler))


def _never(request):  # pragma: no cover
    raise AssertionError("no request may be made")


@pytest.mark.parametrize("enabled,token,state", [(False, SECRET, "X_CONNECTOR_DISABLED"), (True, "", "AUTH_MISSING")])
def test_without_opt_in_or_credentials_nothing_is_requested(tmp_path, monkeypatch, enabled, token, state):
    _, _, x = _connector(tmp_path, _never, monkeypatch, enabled, token)
    assert x.collect() == {"state": state, "new_posts": 0} and x.status()["state"] == state


def test_posts_are_deduplicated_paged_from_since_id_counted_and_token_not_stored(tmp_path, monkeypatch):
    seen = []

    def handler(request):
        assert request.headers["authorization"] == f"Bearer {SECRET}"
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={
            "data": [{"id": "101", "author_id": "1", "text": "BREAKING: bitcoin ETF approved", "created_at": "2027-01-01T00:00:00Z"}],
            "includes": {"users": [{"id": "1", "username": "someone"}]},
            "meta": {"newest_id": "101", "result_count": 1},
        })

    cfg, db, x = _connector(tmp_path, handler, monkeypatch)
    assert x.collect() == {"state": "OK", "new_posts": 1}
    assert x.collect()["new_posts"] == 0
    assert "since_id" not in seen[0] and seen[1]["since_id"] == "101"
    post = db.list_social_posts()[0]
    assert post["category"] == "UNVERIFIED_CLAIM" and post["url"] == "https://x.com/someone/status/101"
    assert x.status()["posts_read_today"] == 2 and x.status()["estimated_cost_usd_today"] == 0.01
    assert db.list_recent_news_events("1970-01-01") == []  # chatter never becomes a news event
    assert SECRET not in json.dumps([x.status(), db.list_social_posts()])
    assert SECRET.encode() not in (cfg.resolve_path(cfg.storage.database_path)).read_bytes()


@pytest.mark.parametrize("code,state", [(429, "RATE_LIMITED"), (401, "AUTH_FAILED"), (503, "ERROR: HTTP 503")])
def test_api_errors_are_reported_without_retry_storms(tmp_path, monkeypatch, code, state):
    calls = []
    _, _, x = _connector(tmp_path, lambda r: calls.append(1) or httpx.Response(code), monkeypatch)
    x.config.research.x.queries = ["a", "b", "c"]
    assert x.collect()["state"] == state and len(calls) == 1 and x.status()["state"] == state


def test_daily_budget_stops_reads(tmp_path, monkeypatch):
    cfg, db, x = _connector(tmp_path, _never, monkeypatch)
    cfg.research.x.max_posts_per_day = 5
    assert x.collect()["state"] == "BUDGET_EXHAUSTED"


def test_promotion_and_official_accounts_are_classified(tmp_path):
    cfg, _, _ = _setup(tmp_path)
    assert classify_post("100x airdrop, join our telegram", "x", cfg) == "POTENTIAL_PROMOTION_OR_MANIPULATION"
    assert classify_post("same words", "x", cfg, duplicate_authors=4) == "POTENTIAL_PROMOTION_OR_MANIPULATION"
    assert classify_post("Statement", "federalreserve", cfg) == "OFFICIAL_ANNOUNCEMENT"


def test_observations_need_a_source_and_go_stale(tmp_path):
    _, db, _ = _setup(tmp_path)
    now = datetime.now(timezone.utc)
    path = tmp_path / "obs.json"
    path.write_text(json.dumps([
        {"metric": "gold_usd", "value": 2000, "unit": "USD/oz", "source": "operator", "observed_at": now.isoformat()},
        {"metric": "btc_dominance", "value": 55, "unit": "%", "source": "operator", "observed_at": (now - timedelta(days=5)).isoformat()},
    ]), encoding="utf-8")
    import_observations(db, path)
    current = current_observations(db)
    assert [o["metric"] for o in current["fresh"]] == ["gold_usd"]
    assert "Bitcoin share of crypto market value" in current["missing"]
    path.write_text(json.dumps([{"metric": "gold_usd", "value": 1, "unit": "x", "source": " ", "observed_at": now.isoformat()}]), encoding="utf-8")
    with pytest.raises(ValueError):
        import_observations(db, path)
