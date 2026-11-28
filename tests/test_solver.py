"""求解器单元测试：补齐定位、锁点冲突、收褶区约束、旧结果。"""
import pytest

from app.solver import SolveError, solve
from app.storage import ResultStore


def base_payload(**over):
    p = dict(
        sleeve_len=100,
        armhole_len=80,
        sleeve_points=[40, 70],
        regions=[
            {"lo": 10, "hi": 35, "cap": 8},
            {"lo": 45, "hi": 90, "cap": 15},
        ],
        locks={},
    )
    p.update(over)
    return p


def verify_result(r):
    """对任意成功结果做完整规则校验。"""
    n = len(r.segment_sleeve)
    # 端点对齐
    assert r.sleeve_points[0] == 0
    assert r.sleeve_points[-1] == r.sleeve_len
    assert r.armhole_points[0] == 0
    assert r.armhole_points[-1] == r.armhole_len
    # 对位点依序互不重合
    for i in range(1, len(r.armhole_points)):
        assert r.armhole_points[i] > r.armhole_points[i - 1]
    # 段长关系
    for i in range(n):
        assert r.segment_sleeve[i] >= r.segment_armhole[i]
        assert r.segment_armhole[i] >= 1
        assert r.segment_ease[i] == r.segment_sleeve[i] - r.segment_armhole[i]
        assert sum(r.region_ease[i]) == r.segment_ease[i]
    # 整数
    for v in r.armhole_points + r.segment_ease + r.region_totals:
        assert isinstance(v, int)
    # 区上限与重合长度
    for k, rg in enumerate(r.regions):
        cap = min(rg["cap"] if isinstance(rg, dict) else rg.cap,
                  (rg["hi"] if isinstance(rg, dict) else rg.hi)
                  - (rg["lo"] if isinstance(rg, dict) else rg.lo))
        assert r.region_totals[k] <= cap
        for i in range(n):
            seg_lo, seg_hi = r.sleeve_points[i], r.sleeve_points[i + 1]
            rlo = rg["lo"] if isinstance(rg, dict) else rg.lo
            rhi = rg["hi"] if isinstance(rg, dict) else rg.hi
            overlap = max(0, min(seg_hi, rhi) - max(seg_lo, rlo))
            assert r.region_ease[i][k] <= overlap
    assert sum(r.segment_ease) == r.sleeve_len - r.armhole_len


def test_basic_auto_fill():
    r = solve(base_payload())
    verify_result(r)
    assert len(r.armhole_points) == 4


def test_no_interior_points_single_region():
    p = dict(sleeve_len=100, armhole_len=80, sleeve_points=[],
             regions=[{"lo": 0, "hi": 100, "cap": 20}], locks={})
    r = solve(p)
    verify_result(r)
    assert r.armhole_points == [0, 80]
    assert r.region_ease[0][0] == 20


def test_zero_ease_when_equal_length():
    p = dict(sleeve_len=60, armhole_len=60, sleeve_points=[20],
             regions=[{"lo": 0, "hi": 60, "cap": 10}], locks={})
    r = solve(p)
    verify_result(r)
    assert r.segment_ease == [0, 0]
    assert r.armhole_points == [0, 20, 60]


def test_feasible_lock_is_respected():
    # 锁点 x=40 -> y=34：F1=6，段1仅与区0（上限8、重合25）相交，6 可行
    p = base_payload(locks={40: 34})
    r = solve(p)
    verify_result(r)
    assert r.armhole_points[1] == 34  # 锁定值原样保留


def test_lock_out_of_natural_range_conflict():
    # 点 50 锁到袖窿 10：F = 20 - 80 + 10 = -50，负值，必然冲突
    p = dict(sleeve_len=100, armhole_len=80, sleeve_points=[50],
             regions=[{"lo": 0, "hi": 100, "cap": 20}], locks={50: 10})
    with pytest.raises(SolveError) as ei:
        solve(p)
    assert any("锁点冲突" in m for m in ei.value.messages)


def test_lock_order_conflict():
    # 两个锁点顺序颠倒（袖片 30 -> 袖窿 60；袖片 60 -> 袖窿 20）
    p = dict(sleeve_len=100, armhole_len=80, sleeve_points=[30, 60],
             regions=[{"lo": 0, "hi": 100, "cap": 20}],
             locks={30: 60, 60: 20})
    with pytest.raises(SolveError):
        solve(p)


def test_lock_requires_ease_without_region_overlap():
    # 段 1（0~40）内没有任何收褶区，却锁点要求该段收短
    p = dict(sleeve_len=100, armhole_len=80, sleeve_points=[40],
             regions=[{"lo": 50, "hi": 100, "cap": 20}], locks={40: 30})
    with pytest.raises(SolveError) as ei:
        solve(p)
    assert any("第 1 段" in m for m in ei.value.messages)


def test_total_region_cap_too_small():
    p = dict(sleeve_len=100, armhole_len=80, sleeve_points=[],
             regions=[{"lo": 0, "hi": 100, "cap": 10}], locks={})
    with pytest.raises(SolveError) as ei:
        solve(p)
    assert any("20mm" in m for m in ei.value.messages)


def test_overlapping_regions_rejected():
    p = base_payload(regions=[{"lo": 10, "hi": 50, "cap": 5},
                              {"lo": 40, "hi": 80, "cap": 5}])
    with pytest.raises(SolveError) as ei:
        solve(p)
    assert any("重叠" in m for m in ei.value.messages)


def test_sleeve_shorter_than_armhole_rejected():
    p = base_payload(sleeve_len=70, armhole_len=80)
    with pytest.raises(SolveError) as ei:
        solve(p)
    assert any("短于" in m for m in ei.value.messages)


def test_unit_segment_cannot_ease():
    # 第一段长 1mm，却必须收短（区只在第一段且总收量 2）
    p = dict(sleeve_len=10, armhole_len=8, sleeve_points=[1],
             regions=[{"lo": 0, "hi": 1, "cap": 2}], locks={})
    with pytest.raises(SolveError):
        solve(p)


def test_region_cap_larger_than_length_warns_and_clamps():
    p = dict(sleeve_len=100, armhole_len=90, sleeve_points=[],
             regions=[{"lo": 10, "hi": 30, "cap": 999}], locks={})
    r = solve(p)
    verify_result(r)
    assert r.warnings and any("封顶" in w for w in r.warnings)
    assert r.region_totals[0] <= 20


def test_shared_region_cap_across_segments():
    # 一个区跨两段，上限 5，总需收 10：不可行
    p = dict(sleeve_len=100, armhole_len=90, sleeve_points=[50],
             regions=[{"lo": 0, "hi": 100, "cap": 5}], locks={})
    with pytest.raises(SolveError):
        solve(p)
    # 上限 10：可行，且两段共用同一上限
    p2 = dict(p)
    p2["regions"] = [{"lo": 0, "hi": 100, "cap": 10}]
    r = solve(p2)
    verify_result(r)
    assert r.region_totals[0] == 10


def test_endpoint_locks_are_fixed():
    p = base_payload(locks={0: 5})
    with pytest.raises(SolveError) as ei:
        solve(p)
    assert any("起点" in m for m in ei.value.messages)


def test_storage_roundtrip(tmp_path):
    store = ResultStore(str(tmp_path / "sub" / "last.json"))
    assert store.load() is None
    r = solve(base_payload())
    store.save(r, base_payload())
    loaded = store.load()
    assert loaded["result"]["armhole_points"] == r.armhole_points
    store.clear()
    assert store.load() is None
