"""Emergency stop that keeps working when everything else is broken.

    python -m revolut_x_trader.trading.killswitch engage "reason" --folder <state folder>
    python -m revolut_x_trader.trading.killswitch status          --folder <state folder>
    python -m revolut_x_trader.trading.killswitch release         --folder <state folder>   (asks for the word RELEASE)

Running this file directly does the same. It needs only the standard library: no database, network or configuration.

Engaged means that no new order is sent, except one that only reduces a holding and that the owner asked for.
Protective stop orders already held by the exchange stay there. Cancelling them would leave the coins without
protection, which is the opposite of an emergency stop.

The switch is a file whose name starts with TRADING_STOP in the state folder. Anyone can also create it by hand; its
content does not matter. A folder that is missing or cannot be read counts as engaged.

Reaching the maximum drawdown engages the switch (see risk.stop_on_drawdown). Nothing in the program releases it: only
the owner does. After a drawdown stop the loss is still there, so the switch would engage again at the next check.
`release --accept-drawdown` measures the drawdown from that moment on, which allows a further loss of the same size.
"""

import os
import sys

if not __package__:
    # Run as a file, Python puts this folder first on the path, where types.py would hide the standard module.
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p) != _here]

import argparse
import time
from datetime import datetime, timezone
from typing import Optional

NAME = "TRADING_STOP"
CONFIRMATION = "RELEASE"
ACCEPTED = "DRAWDOWN_ACCEPTED"
HISTORY = "stop_history.log"


def _stop_files(folder: str | os.PathLike[str]) -> list[str]:
    """Also finds TRADING_STOP.txt and a half-finished write. Raises OSError if the folder cannot be read."""
    found = [os.path.join(folder, n) for n in os.listdir(folder) if n.upper().startswith(NAME)]
    target = os.path.join(folder, NAME)
    # Looked up again by name: a listing made during the rename in engage() may contain neither name.
    if target not in found:
        try:
            os.lstat(target)
            found.append(target)
        except FileNotFoundError:
            pass
    return found


def is_engaged(folder: str | os.PathLike[str]) -> bool:
    try:
        return bool(_stop_files(folder))
    except Exception:
        return True


def status(folder: str | os.PathLike[str]) -> tuple[bool, str]:
    """(engaged, explanation)"""
    try:
        files = _stop_files(folder)
    except Exception as exc:
        return True, f"the state folder cannot be read, which counts as engaged: {exc}"
    if not files:
        return False, "not engaged"
    for path in files:
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                text = handle.read(2000).strip()
            if text:
                return True, text
        except OSError:
            pass
    return True, "engaged, no reason recorded"


def allows(folder: str | os.PathLike[str], *, reduces_holding: bool, requested_by_owner: bool, protective: bool = False) -> bool:
    """Ask this immediately before sending any order. `protective`: a stop order, or the sale that replaces one."""
    return not is_engaged(folder) or (reduces_holding is True and (requested_by_owner is True or protective is True))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write(path: str, text: str) -> None:
    """The file appears under its name complete or not at all."""
    temporary = f"{path}.{os.getpid()}.{time.monotonic_ns()}"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _record(folder: str | os.PathLike[str], text: str) -> None:
    try:
        with open(os.path.join(folder, HISTORY), "a", encoding="utf-8") as handle:
            handle.write(f"{_now()} {text}\n")
    except OSError:
        pass  # a note for people; never a reason to fail


def engage(folder: str | os.PathLike[str], reason: str = "") -> None:
    """Raises OSError if the stop could not be stored. The first reason is kept when it is already engaged."""
    if not os.path.isdir(folder):  # creating it would hide a mistyped name while trading goes on elsewhere
        raise FileNotFoundError(f"there is no state folder {folder}")
    reason = " ".join(str(reason).split()) or "no reason given"
    target = os.path.join(folder, NAME)
    if not os.path.lexists(target):
        try:
            _write(target, f"{_now()} {reason}\n")
        except OSError:
            # Disk full, or a release running at the same moment: an empty file is enough.
            with open(target, "a", encoding="utf-8"):
                pass
    if not os.path.lexists(target):
        raise OSError(f"the stop file is missing after writing it: {target}")
    _record(folder, f"engaged: {reason}")


def release(folder: str | os.PathLike[str], confirmation: str, accept_drawdown: bool = False) -> None:
    """Only for the owner. Raises ValueError without the exact word, OSError if the stop is still there afterwards."""
    if confirmation != CONFIRMATION:
        raise ValueError(f"not released: the confirmation word is {CONFIRMATION}")
    if accept_drawdown:
        _write(os.path.join(folder, ACCEPTED), str(time.time_ns() // 1_000_000))
    for path in _stop_files(folder):
        for attempt in range(20):
            try:
                os.unlink(path)
                break
            except FileNotFoundError:
                break
            except PermissionError:  # Windows, while another process reads the reason
                if attempt == 19:
                    raise
                time.sleep(0.05)
    if is_engaged(folder):
        raise OSError("the stop is still engaged")
    _record(folder, "released by the owner" + (", drawdown accepted" if accept_drawdown else ""))


def drawdown_accepted_ms(folder: str | os.PathLike[str]) -> int:
    """When the owner last accepted a drawdown; 0 = never or unreadable, so that the whole history counts."""
    try:
        with open(os.path.join(folder, ACCEPTED), encoding="utf-8") as handle:
            return max(0, int(handle.read(40)))
    except (OSError, ValueError):
        return 0


def main(arguments: Optional[list[str]] = None) -> int:
    """Exit code 0 = done (for status: not engaged), 1 = failed, 3 = status is engaged."""
    parser = argparse.ArgumentParser(prog="killswitch", description="Emergency stop for all trading.")
    parser.add_argument("action", choices=["engage", "release", "status"])
    parser.add_argument("reason", nargs="?", default="", help="engage only")
    parser.add_argument("--folder", required=True, help="state folder of the trading platform")
    parser.add_argument("--confirm", help=f"release only: the word {CONFIRMATION}")
    parser.add_argument("--accept-drawdown", action="store_true", help="release only: measure the drawdown from now on")
    options = parser.parse_args(arguments)
    try:
        if options.action == "engage":
            engage(options.folder, options.reason)
        elif options.action == "release":
            word = options.confirm
            if word is None:
                print(f"Type {CONFIRMATION} to allow new orders again: ", end="", flush=True)
                word = sys.stdin.readline().strip()
            release(options.folder, word, options.accept_drawdown)
    except (OSError, ValueError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    engaged, text = status(options.folder)
    print(f"ENGAGED: {text}" if engaged else "NOT ENGAGED: new orders are allowed")
    return 3 if engaged and options.action == "status" else 0


if __name__ == "__main__":
    raise SystemExit(main())
