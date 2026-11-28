"""上次成功对位结果的持久化（data/last_result.json）。

存储格式 v2 只保存稀疏的 ``segment_regions``（每个段实际重合的区），
体量与「段数 + 区数 + 实际重合数」成正比，不再写 n×m 的稠密收量矩阵。
读取时兼容旧数据卷（v1，只有稠密 ``region_ease``）：由
``solver.make_result`` 就地重建稀疏视图，旧文件无需任何迁移即可打开。

旧接口（``/api/solve``、``/api/last``）默认仍按 v1 的字段格式输出，稠密
矩阵只在真正需要旧格式时才展开；``?format=sparse`` 供新页面使用。
"""
from __future__ import annotations

import json
import os
import threading
from typing import Optional

from .solver import SolveResult, make_result, region_ease_matrix

_LOCK = threading.Lock()
FORMAT_VERSION = 2


class ResultStore:
    def __init__(self, path: str):
        self.path = path
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def save(self, result: SolveResult, payload: dict) -> None:
        # 新表只存稀疏数据：segment_regions + 各区合计，不写稠密矩阵。
        data = {
            "version": FORMAT_VERSION,
            "result": result_to_dict(result, dense=False),
            "input": payload,
        }
        with _LOCK:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
            os.replace(tmp, self.path)

    def load(self) -> Optional[dict]:
        """读取原始存储 dict（未做格式转换），不存在或损坏时返回 None。"""
        with _LOCK:
            if not os.path.exists(self.path):
                return None
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (json.JSONDecodeError, OSError):
                return None
        if not isinstance(data, dict) or not isinstance(data.get("result"), dict):
            return None
        return data

    def load_result(self) -> Optional[SolveResult]:
        """读取并还原为 SolveResult，自动兼容 v1 旧数据卷。"""
        data = self.load()
        if data is None:
            return None
        try:
            return make_result(data["result"])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None

    def clear(self) -> None:
        with _LOCK:
            if os.path.exists(self.path):
                os.remove(self.path)


def result_to_dict(result: SolveResult, *, dense: bool) -> dict:
    """序列化结果。

    dense=True：输出与旧版相同的字段（含 region_ease 稠密矩阵）。
    dense=False：新格式，输出稀疏 segment_regions，不输出稠密矩阵。
    """
    common = {
        "sleeve_len": result.sleeve_len,
        "armhole_len": result.armhole_len,
        "sleeve_points": list(result.sleeve_points),
        "armhole_points": list(result.armhole_points),
        "segment_sleeve": list(result.segment_sleeve),
        "segment_armhole": list(result.segment_armhole),
        "segment_ease": list(result.segment_ease),
        "regions": [{"lo": r.lo, "hi": r.hi, "cap": r.cap}
                    for r in result.regions],
    }
    if dense:
        # 旧接口的字段保持原样：region_ease 位于 regions 之后。
        out = {key: common[key] for key in (
            "sleeve_len", "armhole_len", "sleeve_points",
            "armhole_points", "segment_sleeve", "segment_armhole",
            "segment_ease", "regions")}
        out["region_ease"] = region_ease_matrix(result)
        out["region_totals"] = list(result.region_totals)
        out["warnings"] = list(result.warnings)
        return out
    common["region_totals"] = list(result.region_totals)
    common["warnings"] = list(result.warnings)
    common["segment_regions"] = [
        [[k, ov, z] for k, ov, z in row] for row in result.segment_regions
    ]
    return common
