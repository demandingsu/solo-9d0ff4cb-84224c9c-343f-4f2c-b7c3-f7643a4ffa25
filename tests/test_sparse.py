"""对位页新表（按段列重合区）与稀疏存储的测试。

- 可行输入与原版结果一致（以原实现生成的黄金值固定）。
- 每个段只列实际重合的区，收量为 0 的重合区也保留。
- 稀疏结果与 API 旧格式（稠密 region_ease）一致。
- 旧数据卷（v1，只有稠密矩阵）可直接读取。
- 上千段 / 上千区样例：稀疏表体量与重合数成正比，且可解。
"""
import json
import random
import time

import pytest

from app import create_app
from app.solver import SolveError, solve
from app.storage import ResultStore, result_to_dict

GOLDEN = {
    "simple": dict(
        payload=dict(
            sleeve_len=100, armhole_len=80, sleeve_points=[40, 70],
            regions=[{"lo": 10, "hi": 35, "cap": 8},
                     {"lo": 45, "hi": 90, "cap": 15}], locks={}),
        armhole_points=[0, 32, 50, 80],
        region_ease=[[8, 0], [0, 12], [0, 0]],
        region_totals=[8, 12],
        segment_ease=[8, 12, 0],
    ),
    "locks": dict(
        payload=dict(
            sleeve_len=120, armhole_len=100,
            sleeve_points=[30, 60, 90],
            regions=[{"lo": 0, "hi": 40, "cap": 7},
                     {"lo": 40, "hi": 80, "cap": 9},
                     {"lo": 80, "hi": 120, "cap": 9}],
            locks={"30": 26, "60": 50}),
        armhole_points=[0, 26, 50, 70, 100],
        region_ease=[[4, 0, 0], [3, 3, 0], [0, 6, 4], [0, 0, 0]],
        region_totals=[7, 9, 4],
        segment_ease=[4, 6, 10, 0],
    ),
    "shared_region": dict(
        payload=dict(
            sleeve_len=200, armhole_len=180, sleeve_points=[50, 120],
            regions=[{"lo": 20, "hi": 180, "cap": 25}], locks={}),
        armhole_points=[0, 30, 100, 180],
        region_ease=[[20], [0], [0]],
        region_totals=[20],
        segment_ease=[20, 0, 0],
    ),
    "no_terms": dict(
        payload=dict(
            sleeve_len=80, armhole_len=80, sleeve_points=[25, 55],
            regions=[{"lo": 0, "hi": 80, "cap": 5}], locks={}),
        armhole_points=[0, 25, 55, 80],
        region_ease=[[0], [0], [0]],
        region_totals=[0],
        segment_ease=[0, 0, 0],
    ),
    "clamped_cap": dict(
        payload=dict(
            sleeve_len=100, armhole_len=90, sleeve_points=[],
            regions=[{"lo": 10, "hi": 30, "cap": 999}], locks={}),
        armhole_points=[0, 90],
        region_ease=[[10]],
        region_totals=[10],
        segment_ease=[10],
    ),
}


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_same_solution_as_original(name):
    """同一份可行输入得到与原版相同的定位点与收量。"""
    g = GOLDEN[name]
    r = solve(dict(g["payload"]))
    assert r.armhole_points == g["armhole_points"]
    assert r.segment_ease == g["segment_ease"]
    assert [list(row) for row in r.region_ease] == g["region_ease"]
    assert r.region_totals == g["region_totals"]


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_sparse_view_matches_dense(name):
    """稀疏 segment_regions 展开后必须与稠密 region_ease 完全一致。"""
    r = solve(dict(GOLDEN[name]["payload"]))
    m = len(r.regions)
    dense = [[0] * m for _ in range(len(r.segment_ease))]
    for i, slices in enumerate(r.segment_regions):
        prev_k = -1
        for k, ov, z in slices:
            assert 0 < ov
            assert k > prev_k  # 区内下标升序
            prev_k = k
            dense[i][k] = z
            assert z <= ov
        assert sum(z for _k, _ov, z in slices) == r.segment_ease[i]
    assert dense == [list(row) for row in r.region_ease]


def test_zero_ease_overlaps_are_listed():
    """收量为 0 但确有重合的区仍要出现在该段的列表里。"""
    r = solve(dict(GOLDEN["simple"]["payload"]))
    # 第 3 段（70~100）只与区 2（45~90）重合 20mm，本段收量 0
    assert r.segment_regions[2] == [(1, 20, 0)]
    # 第 1 段与区 2（45~90）没有重合，不应出现
    assert [k for k, _ov, _z in r.segment_regions[0]] == [0]
    # 第 2 段（40~70）与区 1 在 40mm 处只是相邻，不算重合
    assert [k for k, _ov, _z in r.segment_regions[1]] == [1]


def test_all_zero_case_lists_overlaps():
    r = solve(dict(GOLDEN["no_terms"]["payload"]))
    assert r.segment_regions == [[(0, 25, 0)], [(0, 30, 0)], [(0, 25, 0)]]
    assert r.region_totals == [0]


def test_sparse_only_stores_overlaps():
    """非重合的段-区对不能进入稀疏数据（否则体量会退化回 n×m）。"""
    p = dict(sleeve_len=1000, armhole_len=990,
             sleeve_points=[100 * i for i in range(1, 10)],
             regions=[{"lo": 0, "hi": 5, "cap": 100},
                      {"lo": 995, "hi": 1000, "cap": 100}],
             locks={})
    r = solve(p)
    total = sum(len(row) for row in r.segment_regions)
    # 两个小区各自只压到一两段边界
    assert total <= 4


def test_storage_v2_is_sparse(tmp_path):
    store = ResultStore(str(tmp_path / "last.json"))
    p = dict(GOLDEN["simple"]["payload"])
    store.save(solve(p), p)
    raw = json.loads((tmp_path / "last.json").read_text(encoding="utf-8"))
    assert raw["version"] == 2
    assert "region_ease" not in raw["result"]
    assert raw["result"]["segment_regions"] == [[[0, 25, 8]], [[1, 25, 12]],
                                                [[1, 20, 0]]]
    loaded = store.load_result()
    assert loaded.armhole_points == GOLDEN["simple"]["armhole_points"]
    assert [list(row) for row in loaded.region_ease] == \
        GOLDEN["simple"]["region_ease"]


def test_legacy_v1_volume_is_readable(tmp_path):
    """旧数据卷（v1：只有稠密 region_ease，无 version/segment_regions）可直接读。"""
    g = GOLDEN["simple"]
    old = {
        "result": {
            "sleeve_len": 100, "armhole_len": 80,
            "sleeve_points": [0, 40, 70, 100],
            "armhole_points": g["armhole_points"],
            "segment_sleeve": [40, 30, 30],
            "segment_armhole": [32, 18, 30],
            "segment_ease": g["segment_ease"],
            "regions": [{"lo": 10, "hi": 35, "cap": 8},
                        {"lo": 45, "hi": 90, "cap": 15}],
            "region_ease": g["region_ease"],
            "region_totals": g["region_totals"],
            "warnings": [],
        },
        "input": dict(g["payload"]),
    }
    path = tmp_path / "old_result.json"
    path.write_text(json.dumps(old), encoding="utf-8")

    store = ResultStore(str(path))
    loaded = store.load_result()
    assert loaded.armhole_points == g["armhole_points"]
    assert loaded.segment_regions == [[(0, 25, 8)], [(1, 25, 12)],
                                      [(1, 20, 0)]]
    # 旧字段按需展开后与旧数据一致
    assert result_to_dict(loaded, dense=True)["region_ease"] == g["region_ease"]
    # 稀疏视图也与旧数据一致
    sparse = result_to_dict(loaded, dense=False)
    assert sparse["segment_regions"] == [[[0, 25, 8]], [[1, 25, 12]],
                                         [[1, 20, 0]]]


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULT_STORE_PATH", str(tmp_path / "last.json"))
    app = create_app()
    app.testing = True
    return app.test_client()


def test_api_full_format_unchanged(client):
    """现有 API（不带 format）继续返回旧格式：含稠密 region_ease。"""
    p = dict(GOLDEN["simple"]["payload"])
    data = client.post("/api/solve", json=p).get_json()
    assert data["ok"] is True
    res = data["result"]
    assert set(res) == {
        "sleeve_len", "armhole_len", "sleeve_points", "armhole_points",
        "segment_sleeve", "segment_armhole", "segment_ease", "regions",
        "region_ease", "region_totals", "warnings",
    }
    assert res["region_ease"] == GOLDEN["simple"]["region_ease"]

    last = client.get("/api/last").get_json()["result"]
    assert last == res


def test_api_sparse_format(client):
    p = dict(GOLDEN["simple"]["payload"])
    res = client.post("/api/solve?format=sparse", json=p).get_json()["result"]
    assert "region_ease" not in res
    assert res["segment_regions"] == [[[0, 25, 8]], [[1, 25, 12]],
                                      [[1, 20, 0]]]
    assert res["armhole_points"] == GOLDEN["simple"]["armhole_points"]
    last = client.get("/api/last?format=sparse").get_json()["result"]
    assert last == res


def test_api_conflict_stale_both_formats(client):
    ok = client.post("/api/solve", json=dict(GOLDEN["simple"]["payload"]))
    full = ok.get_json()["result"]
    bad = dict(sleeve_len=100, armhole_len=80, sleeve_points=[40],
               regions=[{"lo": 0, "hi": 100, "cap": 5}], locks={})
    fail = client.post("/api/solve", json=bad).get_json()
    assert fail["ok"] is False and fail["errors"]
    assert fail["stale_result"]["result"] == full

    sparse = client.post("/api/solve?format=sparse", json=bad).get_json()
    assert sparse["stale_result"]["result"]["segment_regions"] == \
        [[[0, 25, 8]], [[1, 25, 12]], [[1, 20, 0]]]


def test_legacy_volume_via_api(tmp_path, monkeypatch):
    g = GOLDEN["simple"]
    old = {"result": {
        "sleeve_len": 100, "armhole_len": 80,
        "sleeve_points": [0, 40, 70, 100],
        "armhole_points": g["armhole_points"],
        "segment_sleeve": [40, 30, 30],
        "segment_armhole": [32, 18, 30],
        "segment_ease": g["segment_ease"],
        "regions": [{"lo": 10, "hi": 35, "cap": 8},
                    {"lo": 45, "hi": 90, "cap": 15}],
        "region_ease": g["region_ease"],
        "region_totals": g["region_totals"],
        "warnings": [],
    }}
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    monkeypatch.setenv("RESULT_STORE_PATH", str(path))
    app = create_app()
    app.testing = True
    c = app.test_client()

    sparse = c.get("/api/last?format=sparse").get_json()["result"]
    assert sparse["segment_regions"] == [[[0, 25, 8]], [[1, 25, 12]],
                                         [[1, 20, 0]]]
    full = c.get("/api/last").get_json()["result"]
    assert full["region_ease"] == g["region_ease"]
    # 冲突时的旧结果也来自旧数据卷
    bad = dict(sleeve_len=100, armhole_len=80, sleeve_points=[40],
               regions=[{"lo": 0, "hi": 100, "cap": 5}], locks={})
    fail = c.post("/api/solve?format=sparse", json=bad).get_json()
    assert fail["stale_result"]["result"]["segment_regions"] == \
        [[[0, 25, 8]], [[1, 25, 12]], [[1, 20, 0]]]


# --------------------------------------------------------------------------- #
# 上千段 / 上千区的合成样例
# --------------------------------------------------------------------------- #
def make_large(n_seg=1000, n_reg=1000, seed=7):
    rng = random.Random(seed)
    seg = 20
    Ls = n_seg * seg
    La = Ls - 2 * n_seg            # 每段平均收 2mm
    pts = [i * seg for i in range(1, n_seg)]
    regions = []
    step = max(1, (Ls - seg) // n_reg)
    k = 0
    while len(regions) < n_reg and k * step < Ls - 1:
        lo = k * step
        hi = min(Ls, lo + rng.randint(2, 5))
        if hi > lo:
            regions.append({"lo": lo, "hi": hi, "cap": 10 ** 6})
        k += 1
    return dict(sleeve_len=Ls, armhole_len=La, sleeve_points=pts,
                regions=regions, locks={})


def test_large_synthetic_thousand_segments_regions():
    p = make_large(1000, 1000)
    t0 = time.perf_counter()
    r = solve(p)
    elapsed = time.perf_counter() - t0
    assert sum(r.segment_ease) == p["sleeve_len"] - p["armhole_len"]
    overlaps = sum(len(row) for row in r.segment_regions)
    # 每个区只压到两段左右：重合数远小于 n×m
    assert overlaps < 4 * len(r.regions)
    assert len(r.regions) == 1000
    assert elapsed < 30  # 宽松上限，仅防止退化

    sparse = result_to_dict(r, dense=False)
    # 稀疏序列化体量随「段+区+重合数」线性，而不是 n×m
    text = json.dumps(sparse, ensure_ascii=False)
    assert len(text) < 400_000
    assert "region_ease" not in sparse


def test_large_conflict_diagnosed_quickly():
    # 上千段但没有足够的收褶区：必须快速给出冲突而不是卡死
    n = 1000
    p = dict(sleeve_len=n * 10, armhole_len=n * 10 - 3 * n,
             sleeve_points=[i * 10 for i in range(1, n)],
             regions=[{"lo": 0, "hi": 10, "cap": 5}], locks={})
    t0 = time.perf_counter()
    with pytest.raises(SolveError) as ei:
        solve(p)
    assert time.perf_counter() - t0 < 10
    assert ei.value.messages
