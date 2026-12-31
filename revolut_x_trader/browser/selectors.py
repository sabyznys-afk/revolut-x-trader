from pathlib import Path
from typing import Any

import yaml


class SelectorRegistry:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    @property
    def version(self) -> str:
        return str(self.data.get("version", "unknown"))

    @property
    def required_health_landmarks(self) -> list[str]:
        return list(self.data.get("required_health_landmarks", []))

    @property
    def forbidden_button_patterns(self) -> list[str]:
        return list(self.data.get("order_form", {}).get("forbidden_button_patterns", []))


def check_ui_drift(observed_landmarks: dict[str, bool], required_landmarks: list[str]) -> dict[str, Any]:
    missing = [name for name in required_landmarks if not observed_landmarks.get(name, False)]
    return {
        "ui_drift_detected": len(missing) > 0,
        "missing_landmarks": missing,
        "checked_landmarks": required_landmarks,
        "observed_landmarks": observed_landmarks,
    }
