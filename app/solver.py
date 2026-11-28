"""纸样对位核心算法。

模型（所有量均为整数毫米）：
- 袖片缝线按缝合方向从 0 到 Ls，袖窿缝线从 0 到 La，两端对齐（0、L 两端）。
- 袖片定位点把袖片分成 n 段，第 i 段长 s_i。
- 每个袖片定位点（含两端）对应一个袖窿位置 y_i，待求（端点固定为 0 与 La）。
- 第 i 段袖窿段长 a_i = y_i - y_{i-1}，收短量 f_i = s_i - a_i。
- 收褶区 k 是袖片上的区间 [rlo, rhi]，上限 u_k 毫米；互不重叠。
- f_i 只能来自与本段重合的收褶区，记 z_ik 为第 i 段从第 k 个区收走的量：
    0 <= z_ik <= 段 i 与区 k 的重合长度
    对每个区: sum_i z_ik <= u_k
    f_i = sum_k z_ik
- 对位点依序互不重合：a_i >= 1，即 f_i <= s_i - 1；且 a_i <= s_i。

求解方法：把累计收量 F_i = sum_{j<=i} f_j 作为链上的流，
每个收褶区作为共享容量节点，构造带下界的环流并用 Dinic 判定可行性。
整数容量保证得到整数解。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

INF = 10**9

# 每个段只保留“实际与该段重合”的收褶区，条目为
# (收褶区下标, 本段与该区的重合长度, 本段从该区实际收走的量)。
# 重合长度为 0 的区不进入列表；重合但本段收量为 0 的区仍保留，
# 供对位页原样列出（版师需要看到“有重合、但本次没从这里收”）。
RegionSlice = tuple[int, int, int]


class SolveError(Exception):
    """对位冲突，messages 为面向用户的中文说明。"""

    def __init__(self, messages: str | list[str]):
        if isinstance(messages, str):
            messages = [messages]
        self.messages = messages
        super().__init__("；".join(messages))


@dataclass
class Region:
    lo: int
    hi: int
    cap: int


@dataclass
class Input:
    sleeve_len: int
    armhole_len: int
    sleeve_points: list[int]
    regions: list[Region]
    locks: dict[int, int] = field(default_factory=dict)  # 袖片定位 -> 锁定的袖窿位置


@dataclass
class SolveResult:
    sleeve_len: int
    armhole_len: int
    sleeve_points: list[int]          # 含两端 0, Ls
    armhole_points: list[int]         # 对应袖窿位置（含两端）
    segment_sleeve: list[int]         # 各段袖片长度 s_i
    segment_armhole: list[int]        # 各段袖窿段长 a_i
    segment_ease: list[int]           # 各段收短量 f_i
    regions: list[Region]
    # region_ease[i][k]：第 i 段在第 k 区的收量（稠密矩阵，供旧接口/旧数据使用）
    region_ease: list[list[int]]
    region_totals: list[int]          # 各区合计收量
    warnings: list[str]
    # segment_regions[i]：第 i 段实际重合的收褶区（按区下标升序），
    # 布局为 (k, 重合长度, 本段收量)，只含重合长度 > 0 的区。
    # 这是对位页的规范数据源，大小与“实际重合数”成正比。
    segment_regions: list[list[RegionSlice]] = field(default_factory=list)

    def region_ease_at(self, i: int, k: int) -> int:
        """第 i 段在第 k 区的收量（先查稀疏数据，缺失回退到稠密矩阵）。"""
        for kk, _ov, z in self.segment_regions[i]:
            if kk == k:
                return z
        return self.region_ease[i][k]


def make_result(obj: dict) -> SolveResult:
    """从 dict（存储的 JSON / 旧数据卷）还原 SolveResult。

    旧数据卷里没有 segment_regions，此时从稠密 region_ease 就地重建，
    region_ease 本身保持原样（仍是 list[list[int]]），由调用方按需使用。
    """
    data = dict(obj)
    regions = [r if isinstance(r, Region) else Region(**r)
               for r in data.get("regions", [])]
    data["regions"] = regions
    segment_regions = data.get("segment_regions")
    if segment_regions is None:
        # v1 旧数据卷：从稠密 region_ease 重建稀疏结构（双指针，避免 n×m）
        segment_regions = []
        k0 = 0
        for i, row in enumerate(data.get("region_ease") or []):
            seg_lo = data["sleeve_points"][i]
            seg_hi = data["sleeve_points"][i + 1]
            slices: list[RegionSlice] = []
            k = k0
            while k < len(regions) and regions[k].lo < seg_hi:
                rg = regions[k]
                if rg.hi > seg_lo:
                    z = int(row[k]) if k < len(row) else 0
                    slices.append((k, min(seg_hi, rg.hi) - max(seg_lo, rg.lo), z))
                k += 1
            segment_regions.append(slices)
            while k0 < len(regions) and regions[k0].hi <= seg_hi:
                k0 += 1
    data["segment_regions"] = [list(map(tuple, row)) for row in segment_regions]
    if not data.get("region_ease"):
        # v2 存储不含稠密矩阵：构造惰性视图，旧字段按需展开。
        data["region_ease"] = _LazyDenseRegionEase(
            len(regions), data["segment_regions"])
    data.setdefault("warnings", [])
    known = set(SolveResult.__dataclass_fields__)
    return SolveResult(**{k: v for k, v in data.items() if k in known})


# --------------------------------------------------------------------------- #
# 输入校验
# --------------------------------------------------------------------------- #
def _as_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        # 字符串数字也接受，便于表单传输
        if isinstance(value, str):
            try:
                return int(value.strip())
            except ValueError:
                raise SolveError(f"{name} 必须是整数毫米")
        raise SolveError(f"{name} 必须是整数毫米")
    if isinstance(value, float):
        if not value.is_integer():
            raise SolveError(f"{name} 必须是整数毫米")
        return int(value)
    return int(value)


def parse_input(payload: dict) -> Input:
    errors: list[str] = []

    def need(name):
        if name not in payload or payload[name] in (None, ""):
            raise SolveError(f"缺少字段：{name}")
        return payload[name]

    sleeve_len = _as_int(need("sleeve_len"), "袖片缝线长度")
    armhole_len = _as_int(need("armhole_len"), "袖窿缝线长度")
    if sleeve_len <= 0 or armhole_len <= 0:
        errors.append("两条缝线长度都必须是正整数")
    elif sleeve_len < armhole_len:
        errors.append(
            f"袖片缝线（{sleeve_len}mm）短于袖窿缝线（{armhole_len}mm），"
            "无法通过收褶把袖片收短到袖窿长度"
        )

    raw_points = payload.get("sleeve_points") or []
    if not isinstance(raw_points, list):
        raise SolveError("袖片定位点必须是列表")
    points: list[int] = []
    for idx, p in enumerate(raw_points):
        points.append(_as_int(p, f"第 {idx + 1} 个袖片定位点"))
    points = sorted(set(points))
    if any(p <= 0 or p >= sleeve_len for p in points):
        errors.append("袖片定位点必须严格位于缝线两端之间（0 与缝线长度之间）")
    if len(points) != len(raw_points):
        errors.append("袖片定位点存在重复，已去重；对位点必须互不重合")
    full_points = [0, *points, sleeve_len]
    point_set = set(full_points)  # 锁点校验 O(1)，避免上千点时的平方级查找

    raw_regions = payload.get("regions") or []
    if not isinstance(raw_regions, list):
        raise SolveError("收褶区必须是列表")
    regions: list[Region] = []
    for idx, r in enumerate(raw_regions):
        label = f"收褶区 {idx + 1}"
        if not isinstance(r, dict):
            errors.append(f"{label} 格式不正确")
            continue
        try:
            lo = _as_int(r.get("lo"), f"{label} 起点")
            hi = _as_int(r.get("hi"), f"{label} 终点")
            cap = _as_int(r.get("cap"), f"{label} 上限")
        except SolveError as exc:
            errors.extend(exc.messages)
            continue
        if lo < 0 or hi > sleeve_len or lo >= hi:
            errors.append(f"{label}（{lo}~{hi}mm）无效：需满足 0 ≤ 起点 < 终点 ≤ {sleeve_len}")
            continue
        if cap < 0:
            errors.append(f"{label} 的上限不能为负数")
            continue
        regions.append(Region(lo=lo, hi=hi, cap=cap))

    regions.sort(key=lambda r: r.lo)
    for idx in range(1, len(regions)):
        if regions[idx].lo < regions[idx - 1].hi:
            errors.append(
                f"收褶区 {idx}（{regions[idx - 1].lo}~{regions[idx - 1].hi}mm）与"
                f"收褶区 {idx + 1}（{regions[idx].lo}~{regions[idx].hi}mm）互相重叠"
            )

    raw_locks = payload.get("locks") or {}
    locks: dict[int, int] = {}
    if not isinstance(raw_locks, dict):
        raise SolveError("锁点必须是 袖片定位 -> 袖窿位置 的映射")
    for key, val in raw_locks.items():
        if val in (None, ""):
            continue
        try:
            sp = _as_int(key, "锁点的袖片位置")
            ap = _as_int(val, "锁点的袖窿位置")
        except SolveError as exc:
            errors.extend(exc.messages)
            continue
        if sp not in point_set:
            errors.append(f"锁点袖片位置 {sp}mm 不是已录入的袖片定位点（含两端）")
            continue
        locks[sp] = ap
    # 端点固定：若用户显式给了端点锁点，必须与自动对齐值一致，否则报错
    if 0 in locks and locks[0] != 0:
        errors.append("缝线起点锁点必须对齐袖窿起点 0mm")
    if sleeve_len in locks and locks[sleeve_len] != armhole_len:
        errors.append(f"缝线终点锁点必须对齐袖窿终点 {armhole_len}mm")
    locks[0] = 0
    locks[sleeve_len] = armhole_len
    for sp, ap in locks.items():
        if ap < 0 or ap > armhole_len:
            errors.append(f"锁点（袖片 {sp}mm → 袖窿 {ap}mm）超出袖窿长度 {armhole_len}mm")

    if errors:
        raise SolveError(errors)
    return Input(sleeve_len, armhole_len, full_points, regions, locks)


# --------------------------------------------------------------------------- #
# Dinic 最大流
# --------------------------------------------------------------------------- #
class _Edge:
    __slots__ = ("to", "rev", "cap", "orig", "tag")

    def __init__(self, to: int, rev: int, cap: int, tag: str):
        self.to = to
        self.rev = rev
        self.cap = cap
        self.orig = cap  # 原始容量；实际流量 = orig - cap（反向边 orig=0 时为负值）
        self.tag = tag


class Dinic:
    def __init__(self, n: int):
        self.n = n
        self.g: list[list[_Edge]] = [[] for _ in range(n)]
        self.level = [-1] * n
        self.it = [0] * n

    def add(self, u: int, v: int, cap: int, tag: str = "") -> int:
        """加边，返回正向边在 g[u] 中的下标，便于事后读流量。"""
        idx = len(self.g[u])
        self.g[u].append(_Edge(v, len(self.g[v]), cap, tag))
        self.g[v].append(_Edge(u, idx, 0, "rev:" + tag))
        return idx

    def bfs(self, s: int, t: int) -> bool:
        self.level = [-1] * self.n
        self.level[s] = 0
        q = [s]
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            for e in self.g[u]:
                if e.cap > 0 and self.level[e.to] < 0:
                    self.level[e.to] = self.level[u] + 1
                    q.append(e.to)
        return self.level[t] >= 0

    def dfs(self, u: int, t: int, f: int) -> int:
        if u == t:
            return f
        while self.it[u] < len(self.g[u]):
            e = self.g[u][self.it[u]]
            if e.cap > 0 and self.level[e.to] == self.level[u] + 1:
                d = self.dfs(e.to, t, min(f, e.cap))
                if d > 0:
                    e.cap -= d
                    self.g[e.to][e.rev].cap += d
                    return d
            self.it[u] += 1
        return 0

    def max_flow(self, s: int, t: int) -> int:
        flow = 0
        while self.bfs(s, t):
            self.it = [0] * self.n
            while True:
                f = self.dfs(s, t, INF)
                if f == 0:
                    break
                flow += f
        return flow


# --------------------------------------------------------------------------- #
# 求解
# --------------------------------------------------------------------------- #
def solve(payload: dict) -> SolveResult:
    data = parse_input(payload)
    Ls, La = data.sleeve_len, data.armhole_len
    pts = data.sleeve_points
    n = len(pts) - 1
    seg_len = [pts[i] - pts[i - 1] for i in range(1, n + 1)]
    E = Ls - La  # 总收短量
    pos_of = {p: i for i, p in enumerate(pts)}  # 锁点查找 O(1)，避免逐点扫描

    warnings: list[str] = []
    for k, r in enumerate(data.regions):
        if r.cap > r.hi - r.lo:
            warnings.append(
                f"收褶区 {k + 1} 上限 {r.cap}mm 超过区间长度 {r.hi - r.lo}mm，"
                "实际可用量已按区间长度封顶"
            )

    # 每段的锁点信息 ---------------------------------------------------------
    # 段 i 的累计 F_i（i 从 1..n）；F_0 = 0。
    # 锁点给出 y_i：由 F_i = x_i - y_i（累计收短 = 袖片坐标 - 袖窿坐标）
    locked_F: dict[int, int] = {}
    for sp, ap in data.locks.items():
        i = pos_of[sp]  # 定位点下标，0..n
        if i == 0:
            if ap != 0:
                raise SolveError("缝线起点锁点必须对齐袖窿起点 0mm")
            continue
        if i == n:
            if ap != La:
                raise SolveError(f"缝线终点锁点必须对齐袖窿终点 {La}mm")
            continue
        f_val = sp - ap
        locked_F[i] = f_val

    # 自然界：内部点 1 <= y_i <= La-1，而 F_i = x_i - y_i，
    # 故 F_i ∈ [x_i-(La-1), x_i-1]，再与累计量范围 [0, E] 取交集。
    lo: list[int] = [0] * (n + 1)   # lo[i] 为 F_i 下界
    hi: list[int] = [0] * (n + 1)
    lo[0] = hi[0] = 0
    for i in range(1, n):
        x_i = pts[i]
        l = max(0, x_i - (La - 1))
        h = min(E, x_i - 1)
        if i in locked_F:
            v = locked_F[i]
            if not (l <= v <= h):
                sp = pts[i]
                ap = data.locks[sp]
                raise SolveError(
                    f"锁点冲突：袖片 {sp}mm 锁定到袖窿 {ap}mm 后，"
                    f"该点累计收短量为 {v}mm，超出可行范围 [{l}, {h}]mm"
                )
            l = h = v
        lo[i], hi[i] = l, h
    lo[n] = hi[n] = E

    # 单调性与链可行预检
    prev_lo, prev_hi = 0, 0
    for i in range(1, n + 1):
        if lo[i] < prev_lo:
            lo[i] = prev_lo
        if hi[i] < prev_hi:
            hi[i] = prev_hi
        if lo[i] > hi[i]:
            sp = pts[i]
            raise SolveError(
                f"锁点冲突：到袖片定位点 {sp}mm 为止的累计收短量区间为空，"
                "已锁定的袖窿定位点顺序与收短量矛盾"
            )
        prev_lo, prev_hi = lo[i], hi[i]

    # 段 i（1..n）与区 k 的重合长度，以及 f_i 非锁上界 s_i-1
    #
    # 稀疏化：两个指针扫一遍，只记录每段“实际重合”的区，复杂度
    # O(n + m + 实际重合数)，避免构造 n×m 的稠密矩阵。收褶区互不重叠且已按
    # lo 排序，故每段的候选区是一个连续下标窗口；已在本段结束前结束的区
    # 对后续段也必然没有重合，可直接跳过。
    m = len(data.regions)
    seg_slices: list[list[RegionSlice]] = [[] for _ in range(n)]
    # 反向索引：区 k 实际重合的 (段号, 重合长度)，段号升序。
    # 两者总条目数都等于实际重合数。
    region_segments: list[list[tuple[int, int]]] = [[] for _ in range(m)]
    seg_overlap_total = [0] * n
    max_fi = [seg_len[i - 1] - 1 for i in range(1, n + 1)]
    k_start = 0
    for i in range(1, n + 1):
        seg_lo, seg_hi = pts[i - 1], pts[i]
        total_available = 0
        k = k_start
        while k < m and data.regions[k].lo < seg_hi:
            r = data.regions[k]
            if r.hi > seg_lo:
                ov = min(seg_hi, r.hi) - max(seg_lo, r.lo)
                seg_slices[i - 1].append((k, ov, 0))
                region_segments[k].append((i, ov))
                total_available += ov
            k += 1
        seg_overlap_total[i - 1] = total_available
        while k_start < m and data.regions[k_start].hi <= seg_hi:
            k_start += 1
        if total_available < lo[i] - hi[i - 1]:
            raise SolveError(
                f"第 {i} 段（袖片 {seg_lo}~{seg_hi}mm）与所有收褶区重合部分"
                f"最多只能收 {total_available}mm，但锁点要求该段至少收 "
                f"{lo[i] - hi[i - 1]}mm"
            )
        # 段内最多收 s_i-1（对位点互不重合）已由下方 B_i->D_b 边容量保证

    # ---------------------------------------------------------------------- #
    # 普通 s-t 最大流（多项式复杂度，所有边容量为普通上界，整数流即整数解）
    #
    # 关键认识：对位点互不重合 ⇔ 每段袖窿段长 ≥1 ⇔ f_i ≤ s_i-1（纯段上界）；
    # 锁点只把段分成“块”，并固定每块的总收短量 W_b。因此无需累计下界，
    # 用一张分层最大流即可表达全部约束。
    #
    # 节点：SS 超源、TT 超汇、R_k 收褶区、B_i 段、D_b 块汇
    # 流路：SS -> R_k -> B_i -> D_b -> TT
    #   SS -> R_k   容量 = 区 k 总上限（源端单点受限，跨段/跨块共用同一上限）
    #   R_k -> B_i  容量 = 段 i 与区 k 的重合长度，承载 z_ik
    #   B_i -> D_b  容量 = 段上限 min(s_i-1, 重合产能)，承载 f_i
    #   D_b -> TT   容量 = 块固定总量 W_b（锁点决定）
    # 守恒：B_i 上 sum_k z_ik = f_i；D_b 上块内各段 f_i 之和 = W_b。
    # 各块 W_b 之和恰为 E，故最大流达到 E ⇔ 存在满足全部约束的整数对位方案。
    # ---------------------------------------------------------------------- #
    region_cap = [min(r.cap, r.hi - r.lo) for r in data.regions]
    boundary = sorted({0, n, *locked_F.keys()})
    blocks = [(boundary[b], boundary[b + 1]) for b in range(len(boundary) - 1)]
    block_of_seg = [0] * n
    for bi, (start, end) in enumerate(blocks):
        for i in range(start + 1, end + 1):
            block_of_seg[i - 1] = bi

    R0 = 0
    B0 = R0 + m
    D0 = B0 + n
    SS = D0 + len(blocks)
    TT = SS + 1
    dinic = Dinic(TT + 1)

    z_edges: dict[tuple[int, int], tuple[int, int]] = {}  # (i,k)->(节点,边下标)
    f_edges: dict[int, tuple[int, int]] = {}              # i -> (B节点, 边下标)

    # SS -> R_k：区总上限
    for k in range(m):
        if region_cap[k] > 0:
            dinic.add(SS, R0 + k, region_cap[k], f"SS->R{k}")
    # R_k -> B_i：段-区重合产能（只遍历实际重合的段-区对）。
    # 按“区优先、段号升序”插入，与原实现的边序一致，从而在可行输入上
    # 得到与原版逐位相同的定位点与收量。
    for k in range(m):
        for i, ov in region_segments[k]:
            idx = dinic.add(R0 + k, B0 + i - 1, ov, f"R{k}->B{i}")
            z_edges[(i, k)] = (R0 + k, idx)
    # B_i -> D_b：段上限
    for i in range(1, n + 1):
        cap = min(max_fi[i - 1], seg_overlap_total[i - 1])
        if cap > 0:
            idx = dinic.add(B0 + i - 1, D0 + block_of_seg[i - 1], cap, f"B{i}->D")
            f_edges[i] = (B0 + i - 1, idx)
    # D_b -> TT：块固定总量
    for bi, (start, end) in enumerate(blocks):
        w_b = lo[end] - lo[start]
        if w_b > 0:
            dinic.add(D0 + bi, TT, w_b, f"D{bi}->TT")

    flow = dinic.max_flow(SS, TT)
    if flow != E:
        raise SolveError(_flow_diagnose(data, lo, hi, seg_slices, seg_overlap_total,
                                        max_fi, region_cap, E, boundary))

    # 读解（所有边下界为 0，真实流量 = orig - cap）。
    # 每个段只遍历自己实际重合的区，结果结构天然稀疏。
    f = [0] * n
    for i in range(1, n + 1):
        if i in f_edges:
            node, idx = f_edges[i]
            e = dinic.g[node][idx]
            f[i - 1] = e.orig - e.cap
    seg_region_z: list[list[RegionSlice]] = [[] for _ in range(n)]
    for i in range(n):
        z_sum = 0
        for k, ov, _z in seg_slices[i]:
            node, idx = z_edges[(i + 1, k)]
            e = dinic.g[node][idx]
            z_val = e.orig - e.cap
            if z_val < 0 or z_val > ov:
                raise SolveError("内部错误：段与区的收量越界")
            seg_region_z[i].append((k, ov, z_val))
            z_sum += z_val
        if z_sum != f[i]:
            raise SolveError("内部错误：分段收量与区收量不平")
        if f[i] < 0 or f[i] > max_fi[i]:
            raise SolveError("内部错误：求解器给出的段收短量越界")

    # 每个区从各段实际收走的量：只遍历实际重合的段-区对。
    region_totals = [0] * m
    for i in range(n):
        for k, _ov, z_val in seg_region_z[i]:
            region_totals[k] += z_val
    for k in range(m):
        if region_totals[k] > region_cap[k]:
            raise SolveError("内部错误：收褶区超限")

    F = [0] * (n + 1)
    for i in range(1, n + 1):
        F[i] = F[i - 1] + f[i - 1]
    if F[n] != E:
        raise SolveError("内部错误：总收短量不匹配")
    # 锁点复核：每个锁定定位点的累计收短量必须等于 F_i = x_i - y_i
    for idx_l, fv in locked_F.items():
        if F[idx_l] != fv:
            raise SolveError("内部错误：锁点未被满足")

    armhole_points = [0]
    for i in range(1, n):
        y = pts[i] - F[i]
        armhole_points.append(y)
    armhole_points.append(La)
    # 锁点一致性
    for sp, ap in data.locks.items():
        i = pos_of[sp]
        if armhole_points[i] != ap:
            raise SolveError("内部错误：锁点未被满足")

    seg_arm = [armhole_points[i] - armhole_points[i - 1] for i in range(1, n + 1)]

    # region_ease 只在旧接口路径上按需构造稠密矩阵，避免新页面为 n×m 付费。
    return SolveResult(
        sleeve_len=Ls,
        armhole_len=La,
        sleeve_points=pts,
        armhole_points=armhole_points,
        segment_sleeve=seg_len,
        segment_armhole=seg_arm,
        segment_ease=f,
        regions=data.regions,
        region_ease=_LazyDenseRegionEase(m, seg_region_z),
        region_totals=region_totals,
        warnings=warnings,
        segment_regions=seg_region_z,
    )


class _LazyDenseRegionEase:
    """region_ease 的惰性稠密视图：行为等同 list[list[int]]，但按行缓存。"""

    __slots__ = ("_m", "_slices", "_rows")

    def __init__(self, m: int, slices: list[list[RegionSlice]]):
        self._m = m
        self._slices = slices
        self._rows: list[Optional[list[int]]] = [None] * len(slices)

    def __len__(self) -> int:
        return len(self._slices)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if i < 0 or i >= len(self):
            raise IndexError("region_ease 下标越界")
        row = self._rows[i]
        if row is None:
            row = [0] * self._m
            for k, _ov, z in self._slices[i]:
                row[k] = z
            self._rows[i] = row
        return row

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __eq__(self, other) -> bool:
        if len(self) != len(other):
            return False
        return all(self[i] == other[i] for i in range(len(self)))

    def __repr__(self) -> str:
        return repr([self[i] for i in range(len(self))])


def region_ease_matrix(result: SolveResult) -> list[list[int]]:
    """把稀疏收量展开为旧格式的 n×m 稠密矩阵（只在兼容旧接口时调用）。"""
    m = len(result.regions)
    matrix: list[list[int]] = []
    for row in result.segment_regions:
        dense = [0] * m
        for k, _ov, z in row:
            dense[k] = z
        matrix.append(dense)
    return matrix


def _flow_diagnose(data: Input, lo, hi, seg_slices, seg_overlap_total,
                   max_fi, region_cap, E, boundary) -> list[str]:
    """最大流无法达到 E 时，给出尽量具体的冲突说明。

    只遍历实际重合的段-区对与块边界，复杂度随
    O(段数 + 区数 + 实际重合数 + 块数) 增长。
    """
    n = len(data.sleeve_points) - 1
    msgs: list[str] = []

    # 1) 全部收褶区的总可用上限不足
    if sum(region_cap) < E:
        msgs.append(
            f"全部收褶区可用上限合计仅 {sum(region_cap)}mm，"
            f"但袖片比袖窿长 {E}mm，至少需要收短 {E}mm"
        )
        return msgs

    # 每段产能：min(段长-1, 该段全部重合产能)，并做前缀和供块检查 O(1) 查询
    seg_cap = [min(max_fi[i], seg_overlap_total[i]) for i in range(n)]
    prefix = [0] * (n + 1)
    for i in range(n):
        prefix[i + 1] = prefix[i] + seg_cap[i]

    # 2) 逐段：锁点要求的最小收量 vs 该段重合产能 / 段长约束
    for i in range(1, n + 1):
        must = lo[i] - hi[i - 1]
        if must > seg_cap[i - 1]:
            msgs.append(
                f"第 {i} 段（袖片 {data.sleeve_points[i - 1]}~"
                f"{data.sleeve_points[i]}mm）受锁点约束至少收 {must}mm，"
                f"但该段与收褶区重合部分最多收 {seg_cap[i - 1]}mm，锁点无法满足"
            )
    if msgs:
        return msgs

    # 3) 逐块：块总量 vs 块内各段产能之和
    for b in range(len(boundary) - 1):
        start, end = boundary[b], boundary[b + 1]
        w = lo[end] - lo[start]
        cap_block = prefix[end] - prefix[start]
        if w > cap_block:
            msgs.append(
                f"袖片定位点 {data.sleeve_points[start]}~{data.sleeve_points[end]}mm "
                f"之间的锁点要求共收短 {w}mm，但该范围内各段与收褶区重合部分"
                f"最多只能收 {cap_block}mm"
            )
    if msgs:
        return msgs

    # 4) 逐区：只能靠某一个区收短的段，其需求是否已超过该区上限
    forced_by_region = [0] * len(data.regions)
    for i in range(1, n + 1):
        slices = seg_slices[i - 1]
        if len(slices) == 1:
            k, ov, _z = slices[0]
            forced_by_region[k] += min(lo[i] - hi[i - 1], ov)
    for k, r in enumerate(data.regions):
        if forced_by_region[k] > region_cap[k]:
            msgs.append(
                f"收褶区 {k + 1}（{r.lo}~{r.hi}mm，上限 {region_cap[k]}mm）容量不足："
                f"仅能由该区收短的段就至少需要 {forced_by_region[k]}mm，"
                "上限被跨段共用占满"
            )
            return msgs

    msgs.append(
        "约束相互冲突，无法找到整数对位方案。"
        "请检查锁点位置、收褶区上限及其与各段的重合范围"
    )
    return msgs
