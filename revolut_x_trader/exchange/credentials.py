"""The owner's Revolut X API key and Ed25519 private key.

Neither value, nor the raw content of the two environment variables, may appear in a message, a log or a repr: an owner
who pastes the key itself into the wrong variable must not find it in a log file.
"""

from __future__ import annotations

import base64
import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from revolut_x_trader.trading.types import AuthenticationFailed

API_KEY_VARIABLE = "REVX_API_KEY"
KEY_FILE_VARIABLE = "REVX_PRIVATE_KEY_FILE"
REPOSITORY = Path(__file__).resolve().parents[2]

log = logging.getLogger(__name__)


class Credentials:
    __slots__ = ("_api_key", "_private_key")

    def __init__(self, api_key: str, private_key: Ed25519PrivateKey):
        if not re.fullmatch(r"[A-Za-z0-9]{64}", api_key):
            raise AuthenticationFailed(f"{API_KEY_VARIABLE} must be the 64 letters and digits shown by Revolut X")
        self._api_key = api_key
        self._private_key = private_key

    def __repr__(self) -> str:
        return "Credentials(hidden)"

    def __reduce__(self) -> str:
        raise TypeError("credentials cannot be serialised")

    def headers(self, timestamp_ms: int, method: str, path: str, query: str, body: bytes) -> dict[str, str]:
        """Signs timestamp + METHOD + path (with /api) + query (without "?") + body, as Revolut's own client does."""
        message = f"{timestamp_ms}{method}{path}{query}".encode() + body
        return {
            "X-Revx-API-Key": self._api_key,
            "X-Revx-Timestamp": str(timestamp_ms),
            "X-Revx-Signature": base64.b64encode(self._private_key.sign(message)).decode(),
        }

    def redact(self, text: str) -> str:
        return text.replace(self._api_key, "[hidden]")


def load_credentials(environment: Optional[Mapping[str, str]] = None) -> Credentials:
    env = os.environ if environment is None else environment
    missing = [name for name in (API_KEY_VARIABLE, KEY_FILE_VARIABLE) if not env.get(name, "").strip()]
    if missing:
        raise AuthenticationFailed(f"not set: {' and '.join(missing)}")
    path = Path(env[KEY_FILE_VARIABLE].strip())
    pem: Optional[bytes] = None
    try:
        pem = path.read_bytes()
        folder = path.resolve().parent
    except (OSError, ValueError):
        pass  # raised below, so that the original error, which quotes the variable, is not attached
    if pem is None:
        raise AuthenticationFailed(f"the file named by {KEY_FILE_VARIABLE} cannot be read")
    if folder.is_relative_to(REPOSITORY) or any((x / ".git").exists() for x in (folder, *folder.parents)):
        log.warning("The private key file lies inside a repository and could be committed. Move it elsewhere.")
    key: object = None
    try:
        key = load_pem_private_key(pem, password=None)
    except Exception:  # noqa: BLE001 - whatever is wrong with the file, its content must not reach the message
        pass
    if not isinstance(key, Ed25519PrivateKey):
        raise AuthenticationFailed(f"the file named by {KEY_FILE_VARIABLE} is not an Ed25519 private key in PEM form without password")
    return Credentials(env[API_KEY_VARIABLE].strip(), key)
