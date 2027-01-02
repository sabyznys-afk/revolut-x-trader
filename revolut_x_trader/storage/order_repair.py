"""Old paper orders: fill in columns that did not exist when they were written, and check the books.

The first version stored orders without `is_simulated`, `filled_quote_amount`, `remaining_base_qty` and
`lifecycle_state`. Adding those columns later gave existing rows the column defaults, so a filled paper
order reads as "not simulated, nothing filled, still PROPOSED". The repair derives the values from what
the row itself proves, records the row as it was in `data_repairs`, and never touches money or LIVE orders.
"""

import json
import sqlite3
from typing import TYPE_CHECKING, Any

from revolut_x_trader.models import utc_now_iso

if TYPE_CHECKING:
    from revolut_x_trader.storage.db import Database

REPAIRS_SQL = """
CREATE TABLE IF NOT EXISTS data_repairs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name TEXT NOT NULL,
    row_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    before_json TEXT NOT NULL,
    after_json TEXT NOT NULL,
    applied_at TEXT NOT NULL
)
"""
SEEDED_PAPER_CASH_USD = 10_000.0  # what a new database gives the single paper account, whatever the config says
_TERMINAL = ("FILLED", "CANCELLED", "REJECTED")


def _corrections(row: dict[str, Any]) -> dict[str, Any]:
    fix: dict[str, Any] = {}
    if not row["is_simulated"]:
        fix["is_simulated"] = 1
    qty, price = row["executed_base_qty"] or 0.0, row["executed_price"] or 0.0
    if qty > 0 and price > 0 and not row["filled_quote_amount"]:
        fix["filled_quote_amount"] = round(qty * price, 4)
    if row["remaining_base_qty"] is None:
        fix["remaining_base_qty"] = round(max(0.0, row["requested_base_qty"] - qty), 8)
    if row["status"] in _TERMINAL and row["lifecycle_state"] == "PROPOSED":
        fix["lifecycle_state"] = "RECONCILED"
    return fix


def repair_paper_orders(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Idempotent. Only orders that are simulated beyond doubt: mode PAPER and a PAPER- reference."""
    conn.execute(REPAIRS_SQL)
    cur = conn.execute(
        """
        SELECT * FROM orders WHERE mode = 'PAPER' AND exchange_order_ref LIKE 'PAPER-%' AND (
            is_simulated = 0 OR remaining_base_qty IS NULL
            OR (COALESCE(executed_base_qty, 0) > 0 AND COALESCE(executed_price, 0) > 0 AND filled_quote_amount = 0)
            OR (status IN ('FILLED', 'CANCELLED', 'REJECTED') AND lifecycle_state = 'PROPOSED')
        )
        """
    )
    names = [c[0] for c in cur.description]
    applied: list[dict[str, Any]] = []
    for raw in cur.fetchall():
        row = dict(zip(names, tuple(raw)))
        fix = _corrections(row)
        if not fix:
            continue
        conn.execute(f"UPDATE orders SET {', '.join(f'{k} = ?' for k in fix)} WHERE id = ?", (*fix.values(), row["id"]))
        conn.execute(
            "INSERT INTO data_repairs(table_name, row_id, reason, before_json, after_json, applied_at) VALUES ('orders', ?, ?, ?, ?, ?)",
            (row["id"], "columns added after the order was written", json.dumps({k: row[k] for k in fix}), json.dumps(fix), utc_now_iso()),
        )
        applied.append({"order_id": row["id"], "before": {k: row[k] for k in fix}, "after": fix})
    return applied


def reconcile_paper_books(db: "Database", starting_cash_usd: float = SEEDED_PAPER_CASH_USD) -> dict[str, Any]:
    """Replay the single-account paper book and both experiment accounts' orders. Reports, never corrects."""
    with db.connect() as conn:
        conn.row_factory = sqlite3.Row
        orders = [dict(r) for r in conn.execute("SELECT * FROM orders ORDER BY created_at")]
        trades = [dict(r) for r in conn.execute("SELECT * FROM trades WHERE mode = 'PAPER' ORDER BY opened_at, rowid")]
        positions = {r["pair"]: r["quantity_base"] for r in conn.execute("SELECT pair, quantity_base FROM positions WHERE mode = 'PAPER'")}
        account_orders = [dict(r) for r in conn.execute("SELECT * FROM paper_account_orders")]
        repairs = conn.execute("SELECT COUNT(*) FROM data_repairs").fetchone()[0]
    issues: list[dict[str, Any]] = []

    def issue(code: str, ref: str, detail: str) -> None:
        issues.append({"code": code, "ref": ref, "detail": detail})

    traded = {t["order_id"] for t in trades}
    for o in orders:
        if o["mode"] != "PAPER":
            continue
        qty = o["executed_base_qty"] or 0.0
        if not o["is_simulated"]:
            issue("PAPER_ORDER_NOT_MARKED_SIMULATED", o["id"], "mode is PAPER but is_simulated is false")
        if qty > 0 and abs((o["filled_quote_amount"] or 0.0) - qty * (o["executed_price"] or 0.0)) > 0.01:
            issue("FILLED_AMOUNT_MISMATCH", o["id"], f"filled {o['filled_quote_amount']} but quantity x price is {qty * (o['executed_price'] or 0.0):.4f}")
        if qty > 0 and o["id"] not in traded:
            issue("FILL_WITHOUT_TRADE", o["id"], "an executed order has no trade record")

    cash, held, unbacked = starting_cash_usd, {}, 0.0  # type: float, dict[str, float], float
    for t in trades:
        pair, qty = t["pair"], t["quantity_base"]
        if t["side"] == "BUY":
            cash -= t["notional_quote"] + t["fees_quote"]
            held[pair] = held.get(pair, 0.0) + qty
            continue
        cash += t["notional_quote"] - t["fees_quote"]
        short = qty - held.get(pair, 0.0)
        if short > 1e-8:
            proceeds = t["notional_quote"] * short / qty
            unbacked += proceeds
            issue("SOLD_WITHOUT_HOLDING", t["order_id"], f"sold {short:.8f} {pair} that the account never held; {proceeds:.2f} of cash has no source")
        held[pair] = max(0.0, held.get(pair, 0.0) - qty)
    actual = float(db.get_state("paper_cash_usd", "") or starting_cash_usd)
    if abs(actual - cash) > 0.01:
        issue("CASH_MISMATCH", "paper_cash_usd", f"stored {actual:.4f}, trades give {cash:.4f}")
    for pair in sorted({*held, *positions}):
        if abs(held.get(pair, 0.0) - positions.get(pair, 0.0)) > 1e-6:
            issue("POSITION_MISMATCH", pair, f"stored {positions.get(pair, 0.0)}, trades give {held.get(pair, 0.0)}")
    for o in account_orders:
        if (o.get("executed_qty_base") or 0) > 0 and not (o.get("notional_eur") or 0) > 0:
            issue("FILLED_AMOUNT_MISMATCH", str(o["id"]), "experiment order has a quantity but no amount")
    return {
        "reconciled": not issues,
        "issues": issues,
        "paper_orders": sum(1 for o in orders if o["mode"] == "PAPER"),
        "experiment_orders": len(account_orders),
        "stored_cash_usd": actual,
        "cash_from_trades_usd": round(cash, 4),
        "cash_without_source_usd": round(unbacked, 4),
        "rows_repaired_so_far": repairs,
    }
