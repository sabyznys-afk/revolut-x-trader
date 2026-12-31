"""Deliver test observations through the real job lifecycle, as the Antigravity worker would."""

from typing import Any

from revolut_x_trader.browser.bridge import AntigravityNativeBrowserAdapter
from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import utc_now_iso
from revolut_x_trader.storage.db import Database


def validated_scan(cfg: AppConfig, db: Database, prices: dict[str, float] | None = None) -> str:
    """Queue a multi-pair scan and ingest a complete result; returns the job id."""
    prices = prices or {p: 100.0 for p in cfg.dual_paper.pairs}
    pairs = list(dict.fromkeys([*cfg.dual_paper.pairs, *prices]))
    adapter = AntigravityNativeBrowserAdapter(cfg, db)
    job = adapter.queue_multi_pair_scan(pairs)
    now = utc_now_iso()
    snapshots: list[dict[str, Any]] = [
        {
            "pair": pair,
            "url": f"https://exchange.revolut.com/trade/{pair}",
            "timestamp": now,
            "authenticated": True,
            "last_price": price,
            "bid_rows": [f"{price * 0.9999:.4f} 5.00K 5.00K"],
            "ask_rows": [f"{price * 1.0001:.4f} 5.00K 5.00K"],
        }
        for pair in pairs
        for price in [prices.get(pair, 100.0)]
    ]
    summary = adapter.queue.ingest_result(job.id, {"ok": True, "job_type": "multi_pair_scan", "snapshots": snapshots})
    assert summary["job_status"] == "VALIDATED", summary
    return job.id
