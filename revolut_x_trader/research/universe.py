"""Which assets may be researched and paper-traded, and on what evidence.

A candidate is only DISCOVERED until the Revolut X browser shows a complete, current
observation of its trade page (AVAILABLE). Extra assets must then be approved explicitly
(APPROVED_FOR_PAPER). The configured starting pairs are approved by configuration; like every
pair they still need a validated observation in the current cycle before anything is entered.
"""

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from revolut_x_trader.config import AppConfig
from revolut_x_trader.models import utc_now_iso
from revolut_x_trader.storage.db import Database

STATES = ("DISCOVERED", "AVAILABLE", "APPROVED_FOR_PAPER", "UNAVAILABLE", "DISABLED")
VERIFICATION_VALID_DAYS = 7

# asset: (names used to spot it in news, main economic and market drivers)
PROFILES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "BTC": (("bitcoin", "btc"), ("global liquidity", "Federal Reserve policy", "USD strength", "real yields", "institutional demand", "Bitcoin ETF flows", "risk appetite", "sovereign and regulatory developments")),
    "ETH": (("ethereum", "ether", "eth"), ("Ethereum ecosystem demand", "staking", "network activity and upgrades", "institutional and ETF flows", "regulation")),
    "SOL": (("solana", "sol"), ("Solana ecosystem activity", "network reliability", "institutional demand", "DeFi and trading activity", "regulation")),
    "XRP": (("xrp", "ripple"), ("Ripple regulatory and legal outcomes", "payment infrastructure", "institutional adoption", "financial partnerships")),
    "ADA": (("cardano", "ada"), ("Cardano protocol upgrades", "staking", "ecosystem activity", "regulation")),
    "DOGE": (("dogecoin", "doge"), ("retail sentiment", "social attention", "payment acceptance", "broad risk appetite")),
    "LINK": (("chainlink",), ("oracle and cross-chain adoption", "tokenisation partnerships", "DeFi activity")),
    "AVAX": (("avalanche", "avax"), ("Avalanche ecosystem activity", "institutional chains and tokenisation", "network reliability")),
    "DOT": (("polkadot",), ("Polkadot upgrades", "parachain activity", "staking", "regulation")),
    "LTC": (("litecoin", "ltc"), ("payments use", "Bitcoin correlation", "ETF filings", "network events")),
    "BCH": (("bitcoin cash", "bch"), ("payments use", "Bitcoin correlation", "network upgrades")),
}


def asset_of(pair: str) -> str:
    return pair.split("-")[0].upper()


def drivers_for(asset: str) -> list[str]:
    return list(PROFILES[asset][1]) if asset in PROFILES else ["no analytical profile recorded"]


class Universe:
    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        self.db = db

    def _configured(self) -> list[str]:
        return [p.upper() for p in self.config.dual_paper.pairs]

    def entries(self) -> dict[str, dict[str, Any]]:
        quote = self.config.research.universe_quote
        rows: dict[str, dict[str, Any]] = {}
        for asset in self.config.research.candidate_assets:
            pair = f"{asset.upper()}-{quote}"
            rows[pair] = {"pair": pair, "state": "DISCOVERED", "verified_at": None, "evidence_job_id": None, "note": "candidate, not yet observed in Revolut X"}
        for pair in self._configured():
            rows[pair] = {"pair": pair, "state": "APPROVED_FOR_PAPER", "verified_at": None, "evidence_job_id": None, "note": "approved in configuration"}
        for row in self.db.list_universe():
            rows[row["pair"]] = row
        return rows

    def active_pairs(self) -> list[str]:
        """Pairs that are scanned, analysed and eligible for paper entries."""
        entries = self.entries()
        configured = [p for p in self._configured() if entries[p]["state"] == "APPROVED_FOR_PAPER"]
        extra = sorted(p for p, e in entries.items() if e["state"] == "APPROVED_FOR_PAPER" and p not in self._configured())
        return configured + extra

    def active_assets(self) -> list[str]:
        return list(dict.fromkeys(asset_of(p) for p in self.active_pairs()))

    def pending_verification(self) -> list[str]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=VERIFICATION_VALID_DAYS)).isoformat()
        return [
            p for p, e in self.entries().items()
            if e["state"] != "DISABLED" and (not e["verified_at"] or e["verified_at"] < cutoff)
        ]

    def _save(self, pair: str, **changes: Any) -> dict[str, Any]:
        row = self.entries().get(pair, {"pair": pair, "state": "DISCOVERED", "verified_at": None, "evidence_job_id": None, "note": ""})
        row.update(changes, updated_at=utc_now_iso())
        self.db.save_universe_entry(row)
        return row

    def record_observation(self, pair: str, job_id: Optional[str]) -> None:
        """A complete, validated Revolut X observation is the only proof of availability."""
        entry = self.entries().get(pair)
        if entry is None:
            return
        state = "AVAILABLE" if entry["state"] in ("DISCOVERED", "UNAVAILABLE") else entry["state"]
        self._save(pair, state=state, verified_at=utc_now_iso(), evidence_job_id=job_id, note="validated Revolut X observation")

    def record_unavailable(self, pair: str, job_id: Optional[str], why: str) -> None:
        entry = self.entries().get(pair)
        if entry and entry["state"] != "DISABLED":
            self._save(pair, state="UNAVAILABLE", evidence_job_id=job_id, note=why[:200])

    def approve(self, pair: str) -> dict[str, Any]:
        pair = pair.upper()
        entry = self.entries().get(pair)
        cutoff = (datetime.now(timezone.utc) - timedelta(days=VERIFICATION_VALID_DAYS)).isoformat()
        if entry is None or entry["state"] == "UNAVAILABLE" or not entry["verified_at"] or entry["verified_at"] < cutoff:
            raise ValueError(
                f"{pair} has no Revolut X observation from the last {VERIFICATION_VALID_DAYS} days. "
                "Run universe-verify and let the browser worker complete it first."
            )
        return self._save(pair, state="APPROVED_FOR_PAPER", note="approved by the operator")

    def disable(self, pair: str) -> dict[str, Any]:
        return self._save(pair.upper(), state="DISABLED", note="disabled by the operator")

    def report(self) -> list[dict[str, Any]]:
        return [
            {**e, "drivers": drivers_for(asset_of(p)), "active": p in self.active_pairs()}
            for p, e in sorted(self.entries().items())
        ]
