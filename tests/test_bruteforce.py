"""小规模随机例：求解器结果与暴力枚举对拍。"""
import itertools
import random

import pytest

from app.solver import SolveError, solve


def brute_feasible(payload):
    """枚举所有整数袖窿内部定位点，并逐段枚举区收量，返回全部可行 y 元组。"""
    Ls = payload["sleeve_len"]
    La = payload["armhole_len"]
    pts = [0, *sorted(set(payload["sleeve_points"])), Ls]
    n = len(pts) - 1
    seg = [pts[i] - pts[i - 1] for i in range(1, n + 1)]
    regions = payload["regions"]
    locks = dict(payload.get("locks") or {})
    locks[0] = 0
    locks[Ls] = La

    overlaps = []
    for i in range(n):
        row = []
        for rg in regions:
            row.append(max(0, min(pts[i + 1], rg["hi"]) - max(pts[i], rg["lo"])))
        overlaps.append(row)
    region_caps = [min(rg["cap"], rg["hi"] - rg["lo"]) for rg in regions]

    # 锁点合法性
    for sp, ap in locks.items():
        if sp not in pts:
            return []
        if not (0 <= ap <= La):
            return []

    lock_by_idx = {pts.index(sp): ap for sp, ap in locks.items()}
    options = []
    for i in range(1, n):
        if i in lock_by_idx:
            options.append([lock_by_idx[i]])
        else:
            options.append(list(range(1, La)))

    feasible = []

    def can_distribute(i, need, caps):
        """段 i 能否在 caps 限制下从各区收走 need。"""
        results = []

        def rec(k, remaining, pick):
            if k == len(regions):
                if remaining == 0:
                    results.append(tuple(pick))
                return
            upper = min(remaining, overlaps[i][k], caps[k])
            for take in range(upper + 1):
                pick.append(take)
                rec(k + 1, remaining - take, pick)
                pick.pop()

        rec(0, need, [])
        return results

    for combo in itertools.product(*options):
        ys = [0] * (n + 1)
        ys[0], ys[n] = 0, La
        for j, i in enumerate(range(1, n)):
            ys[i] = combo[j]
        if any(ys[i] <= ys[i - 1] for i in range(1, n + 1)):
            continue
        f = [seg[i] - (ys[i + 1] - ys[i]) for i in range(n)]
        if any(v < 0 or v > seg[i] - 1 for i, v in enumerate(f)):
            continue

        # 逐段枚举区分配，维护区全局余量
        caps = region_caps[:]

        def walk_seg(i):
            if i == n:
                return True
            for pick in can_distribute(i, f[i], caps):
                saved = caps[:]
                for k in range(len(regions)):
                    caps[k] -= pick[k]
                if all(c >= 0 for c in caps) and walk_seg(i + 1):
                    return True
                for k in range(len(regions)):
                    caps[k] = saved[k]
            return False

        if walk_seg(0):
            feasible.append(tuple(ys))
    return feasible


def random_payload(rng):
    La = rng.randint(4, 12)
    Ls = La + rng.randint(0, 8)
    n_int = rng.randint(0, 2)
    sleeve_points = sorted(rng.sample(range(1, Ls), min(n_int, Ls - 1)))
    nreg = rng.randint(0, 2)
    cuts = sorted(rng.sample(range(0, Ls + 1), 2 * nreg))
    regions = []
    for k in range(nreg):
        lo, hi = cuts[2 * k], cuts[2 * k + 1]
        if hi <= lo:
            continue
        cap = rng.randint(0, hi - lo + 2)
        regions.append({"lo": lo, "hi": hi, "cap": cap})
    locks = {}
    for sp in sleeve_points:
        if rng.random() < 0.4:
            locks[sp] = rng.randint(1, La - 1)
    return dict(sleeve_len=Ls, armhole_len=La,
                sleeve_points=sleeve_points, regions=regions, locks=locks)


@pytest.mark.parametrize("seed", range(150))
def test_brute_force_agreement(seed):
    rng = random.Random(seed)
    payload = random_payload(rng)
    try:
        r = solve(payload)
    except SolveError:
        assert brute_feasible(payload) == []
        return
    feasible = brute_feasible(payload)
    assert tuple(r.armhole_points) in feasible
