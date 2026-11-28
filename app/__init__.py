"""Flask 应用：纸样对位网页。"""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from .solver import SolveError, make_result, solve
from .storage import ResultStore, result_to_dict


def create_app() -> Flask:
    app = Flask(__name__)
    store = ResultStore(os.environ.get(
        "RESULT_STORE_PATH", os.path.join(os.getcwd(), "data", "last_result.json")
    ))

    def _sparse() -> bool:
        # 现有接口默认 format=full，字段与历史版本完全一致（含 region_ease
        # 稠密矩阵）。网页用 format=sparse，只传每个段实际重合的区，
        # 传输/序列化体量随段数 + 区数 + 实际重合数线性增长。
        return request.args.get("format") == "sparse"

    def _stale_view(sparse: bool):
        raw = store.load()
        if raw is None:
            return None
        try:
            result = make_result(raw["result"])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None
        return {
            "result": result_to_dict(result, dense=not sparse),
            "input": raw.get("input"),
        }

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/solve")
    def api_solve():
        sparse = _sparse()
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"ok": False, "errors": ["请求体必须是 JSON 对象"]}), 400
        try:
            result = solve(payload)
        except SolveError as exc:
            return jsonify({
                "ok": False,
                "errors": exc.messages,
                "stale_result": _stale_view(sparse),
            }), 200
        store.save(result, payload)
        return jsonify({
            "ok": True,
            "result": result_to_dict(result, dense=not sparse),
        })

    @app.get("/api/last")
    def api_last():
        sparse = _sparse()
        result = store.load_result()
        if result is None:
            return jsonify({"ok": True, "result": None})
        return jsonify({
            "ok": True,
            "result": result_to_dict(result, dense=not sparse),
        })

    @app.post("/api/clear")
    def api_clear():
        store.clear()
        return jsonify({"ok": True})

    return app


def main() -> None:
    app = create_app()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
