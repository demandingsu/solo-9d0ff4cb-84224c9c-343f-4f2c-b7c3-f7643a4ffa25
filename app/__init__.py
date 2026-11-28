"""Flask 应用：纸样对位网页。"""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from .solver import SolveError, solve
from .storage import ResultStore


def create_app() -> Flask:
    app = Flask(__name__)
    store = ResultStore(os.environ.get(
        "RESULT_STORE_PATH", os.path.join(os.getcwd(), "data", "last_result.json")
    ))

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/api/solve")
    def api_solve():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"ok": False, "errors": ["请求体必须是 JSON 对象"]}), 400
        try:
            result = solve(payload)
        except SolveError as exc:
            stale = store.load()
            return jsonify({
                "ok": False,
                "errors": exc.messages,
                "stale_result": stale,
            }), 200
        store.save(result, payload)
        return jsonify({"ok": True, "result": store.load()["result"]})

    @app.get("/api/last")
    def api_last():
        data = store.load()
        if data is None:
            return jsonify({"ok": True, "result": None})
        return jsonify({"ok": True, "result": data["result"]})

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
