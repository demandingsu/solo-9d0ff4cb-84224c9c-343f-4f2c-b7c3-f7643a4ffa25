"""Flask 接口测试：成功、冲突保留旧结果、锁点冲突场景。"""
import pytest

from app import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULT_STORE_PATH", str(tmp_path / "last.json"))
    app = create_app()
    app.testing = True
    return app.test_client()


def good_payload():
    return dict(
        sleeve_len=100, armhole_len=80, sleeve_points=[40, 70],
        regions=[{"lo": 10, "hi": 35, "cap": 8},
                 {"lo": 45, "hi": 90, "cap": 15}],
        locks={},
    )


def bad_payload():
    # 总收量 20，但全区上限合计 5
    return dict(
        sleeve_len=100, armhole_len=80, sleeve_points=[40],
        regions=[{"lo": 0, "hi": 100, "cap": 5}], locks={},
    )


def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "纸样对位".encode() in resp.data


def test_solve_success_and_persist(client):
    resp = client.post("/api/solve", json=good_payload())
    data = resp.get_json()
    assert data["ok"] is True
    assert data["result"]["armhole_points"][0] == 0
    assert data["result"]["armhole_points"][-1] == 80

    last = client.get("/api/last").get_json()
    assert last["result"]["armhole_points"] == data["result"]["armhole_points"]


def test_conflict_keeps_stale_result(client):
    # 先成功一次
    ok = client.post("/api/solve", json=good_payload()).get_json()
    assert ok["ok"]
    saved_points = ok["result"]["armhole_points"]

    # 再提交冲突数据
    fail = client.post("/api/solve", json=bad_payload()).get_json()
    assert fail["ok"] is False
    assert fail["errors"]
    assert fail["stale_result"]["result"]["armhole_points"] == saved_points

    # 旧结果接口仍可查看
    last = client.get("/api/last").get_json()
    assert last["result"]["armhole_points"] == saved_points


def test_lock_conflict_via_api(client):
    p = good_payload()
    p["locks"] = {40: 5}  # 强锁导致第一段收量超出第一段与区的重合能力
    data = client.post("/api/solve", json=p).get_json()
    assert data["ok"] is False
    assert any("锁" in m or "段" in m for m in data["errors"])


def test_lock_honored_via_api(client):
    p = good_payload()
    p["locks"] = {40: 34}
    data = client.post("/api/solve", json=p).get_json()
    assert data["ok"]
    assert data["result"]["armhole_points"][1] == 34


def test_clear_endpoint(client):
    client.post("/api/solve", json=good_payload())
    assert client.post("/api/clear").get_json()["ok"]
    assert client.get("/api/last").get_json()["result"] is None


def test_bad_json_body(client):
    resp = client.post("/api/solve", data="not-json",
                       content_type="application/json")
    assert resp.status_code == 400
