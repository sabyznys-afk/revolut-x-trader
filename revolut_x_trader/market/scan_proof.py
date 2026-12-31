"""Proof that THIS cycle's Revolut X scan succeeded. New entries are impossible without it."""

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional

from revolut_x_trader.market.quality import check_snapshot, parse_iso
from revolut_x_trader.models import MarketSnapshot
from revolut_x_trader.storage.db import Database

QUEUE_SKEW_SECONDS = 2.0


@dataclass
class ScanProof:
    ok: bool
    job_id: Optional[str]
    snapshots: dict[str, MarketSnapshot] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        return {"ok": self.ok, "job_id": self.job_id, "failures": self.failures}


def verify_scan(db: Database, job_id: Optional[str], pairs: list[str], max_age_seconds: int) -> ScanProof:
    job = db.get_browser_job(job_id) if job_id else None
    if job is None:
        return ScanProof(False, job_id, failures=["No browser scan was completed for this cycle."])
    proof = ScanProof(False, job.id)
    if job.job_type != "multi_pair_scan":
        proof.failures.append(f"Job {job.id} is a {job.job_type}, not a multi_pair_scan.")
    if job.status != "VALIDATED":
        proof.failures.append(f"Scan job {job.id} is {job.status}, not VALIDATED. {job.error or ''}".strip())
    requested = {str(p).upper() for p in job.payload.get("pairs", [])}
    queued_at = parse_iso(job.created_at)
    for pair in (p.upper() for p in pairs):
        if pair not in requested:
            proof.failures.append(f"{pair} was not requested by this scan.")
            continue
        snap = db.get_job_snapshot(job.id, pair)
        if snap is None:
            proof.failures.append(f"{pair}: no accepted observation from this scan.")
            continue
        ok, _, reason = check_snapshot(snap, max_age_seconds, require_bid_ask=True)
        if not ok:
            proof.failures.append(f"{pair}: {reason}")
        elif parse_iso(snap.timestamp) < queued_at - timedelta(seconds=QUEUE_SKEW_SECONDS):
            proof.failures.append(f"{pair}: observation is older than the job that asked for it.")
        elif not snap.raw_url.split("?")[0].rstrip("/").upper().endswith(f"/TRADE/{pair}"):
            proof.failures.append(f"{pair}: observation URL is not the {pair} trade page.")
        else:
            proof.snapshots[pair] = snap
    proof.ok = not proof.failures
    return proof
