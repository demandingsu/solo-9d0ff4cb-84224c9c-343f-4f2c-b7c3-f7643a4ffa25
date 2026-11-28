"""上次成功对位结果的持久化（data/last_result.json）。"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict
from typing import Optional

from .solver import SolveResult

_LOCK = threading.Lock()


class ResultStore:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)

    def save(self, result: SolveResult, payload: dict) -> None:
        data = {
            "result": self._serialize(result),
            "input": payload,
        }
        with _LOCK:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)

    def load(self) -> Optional[dict]:
        with _LOCK:
            if not os.path.exists(self.path):
                return None
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return None

    def clear(self) -> None:
        with _LOCK:
            if os.path.exists(self.path):
                os.remove(self.path)

    @staticmethod
    def _serialize(result: SolveResult) -> dict:
        d = asdict(result)
        d["regions"] = [asdict(r) if not isinstance(r, dict) else r
                        for r in result.regions]
        return d
