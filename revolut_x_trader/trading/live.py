"""What has to be true before the program may send a real order. Checked at the start and again in every cycle.

Only the owner can create the activation: the command asks for a sentence to be typed at the keyboard. It is bound to the exact
configuration and expires, so a changed limit, coin or strategy has to be confirmed again.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from revolut_x_trader.exchange.credentials import load_credentials
from revolut_x_trader.trading.types import AuthenticationFailed, Mode

if TYPE_CHECKING:
    from revolut_x_trader.trading.runner import Config

NAME = "live_activation.json"
SENTENCE = "I ACCEPT REAL LOSSES"
UNPROVEN = "I ACCEPT REAL LOSSES WITH AN UNPROVEN STRATEGY"
DAYS = 30


def _path(config: "Config") -> Path:
    return config.state_folder / "live" / NAME


def _bound_to(config: "Config") -> str:
    return hashlib.sha256(json.dumps(config.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


def sentence(config: "Config") -> str:
    return SENTENCE if config.strategy.validated else UNPROVEN


def problems(config: "Config", now: float) -> list[str]:
    found = []
    if config.mode is not Mode.LIVE:
        found.append("the configuration does not say LIVE")
    found += [f"{name} is not set" for name in config.limits.missing_for_live()]
    try:
        load_credentials()
    except AuthenticationFailed as error:
        found.append(str(error))
    try:
        stored = json.loads(_path(config).read_text("utf-8"))
        if stored["sentence"] != sentence(config) or stored["configuration"] != _bound_to(config):
            found.append("the configuration changed after the activation")
        elif not stored["created"] <= now + 60 or now >= stored["created"] + DAYS * 86_400:
            found.append("the activation has expired")
    except FileNotFoundError:
        found.append("the owner has not activated it")
    except (OSError, ValueError, KeyError, TypeError):
        found.append("the activation cannot be read")
    return found


def activate(config: "Config", typed: str) -> None:
    """Called by the command line with what the owner typed."""
    if typed.strip() != sentence(config):
        raise PermissionError("not activated: the sentence does not match")
    _path(config).parent.mkdir(parents=True, exist_ok=True)
    _path(config).write_text(json.dumps({"sentence": sentence(config), "configuration": _bound_to(config), "created": time.time()}), "utf-8")
    left = problems(config, time.time())
    if left:
        _path(config).unlink()
        raise PermissionError("not activated: " + "; ".join(left))


def deactivate(config: "Config") -> None:
    _path(config).unlink(missing_ok=True)
