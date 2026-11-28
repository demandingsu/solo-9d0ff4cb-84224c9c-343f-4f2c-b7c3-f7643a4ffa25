# 纸样对位 · 袖片收褶计算

试缝袖子前，帮助版师找准袖片与袖窿上的对位点。按缝合方向录入两条缝线的长度、
袖片定位点、互不重叠的收褶区及各区上限（均为整数毫米），系统在满足全部制版约束
的前提下补齐袖窿定位点，并给出每段在每个收褶区的收量表。

## 约束与建模

设袖片缝线长 `Ls`、袖窿缝线长 `La`，总收短量 `E = Ls - La`。

- 两端对齐：袖片 `0` 与 `Ls` 分别对应袖窿 `0` 与 `La`。
- 袖片定位点（含两端）把袖片分成 n 段，第 i 段袖片段长 `s_i`，
  袖窿段长 `a_i`，本段收短量 `f_i = s_i - a_i`。
- 对位点依序且互不重合 ⇔ 每段袖窿段长 `a_i >= 1` ⇔ `0 <= f_i <= s_i - 1`。
- 收短量只能取自本段与收褶区重合的部分：`z_ik`（第 i 段从第 k 区收走的量）
  不超过段 i 与区 k 的重合长度，且 `f_i = Σ_k z_ik`。
- 跨段的收褶区共用同一个上限：`Σ_i z_ik <= min(区上限, 区长度)`。
- 已剪的袖窿定位点可锁定：锁点 `(袖片 x, 袖窿 y)` 固定该点累计收短量
  `F = x - y`，把段划分成若干“块”，每块的总收短量被锁点确定。

### 求解

建模为一张普通 **s-t 最大流**（多项式复杂度，整数容量保证整数解），流路：

```
超源 SS -> 收褶区 R_k -> 段 B_i -> 块汇 D_b -> 超汇 TT
```

- `SS -> R_k`：区 k 的总上限（源端单点受限，天然跨段/跨块共用）。
- `R_k -> B_i`：段 i 与区 k 的重合长度，承载 `z_ik`。
- `B_i -> D_b`：段上限 `min(s_i-1, 段重合产能)`，承载 `f_i`。
- `D_b -> TT`：该块被锁点固定的总收短量。

各块总量之和恰为 `E`，故最大流达到 `E` 当且仅当存在满足全部约束的整数对位方案；
不可行时按“总上限不足 / 单段产能不足 / 块产能不足 / 区共用上限被占满”分类给出中文冲突说明。

## 运行

### Docker Compose（推荐）

```bash
docker compose up --build
# 浏览器访问 http://localhost:8000
```

结果持久化在命名卷 `pattern-data`（容器内 `/app/data/last_result.json`）。

### 本地直接运行

```bash
pip install -r requirements.txt
python -m flask --app 'app:create_app' run --port 8000
# 或 gunicorn（与容器一致）：
gunicorn --bind 0.0.0.0:8000 'app:create_app()'
```

## 接口

- `GET /`：录入与结果页面。
- `POST /api/solve`：JSON 入参，返回对位结果；冲突时返回 `errors`，并在
  `stale_result` 中带上上次成功结果（页面标为「旧结果」）。
- `GET /api/last`：读取上次成功对位结果。
- `POST /api/clear`：清除保存的结果。

入参示例：

```json
{
  "sleeve_len": 100,
  "armhole_len": 80,
  "sleeve_points": [40, 70],
  "regions": [
    {"lo": 10, "hi": 35, "cap": 8},
    {"lo": 45, "hi": 90, "cap": 15}
  ],
  "locks": {"40": 34}
}
```

`locks` 的键为袖片定位点、值为已剪的袖窿位置；留空的定位点不锁定，由系统补齐。

## 测试

```bash
pip install pytest
python -m pytest tests/ -q
```

- `test_solver.py`：补齐定位、锁点冲突、区上限、互不重合、持久化等。
- `test_bruteforce.py`：150 组小规模随机例，与暴力枚举（穷举定位点 + 区收量）对拍。
- `test_app.py`：Flask 接口、冲突保留旧结果、锁点场景。

## 目录

```
app/
  __init__.py     Flask 应用与 HTTP 接口
  solver.py       输入校验、Dinic 最大流、求解与冲突诊断
  storage.py      上次成功结果的 JSON 持久化
  templates/      单页前端（录入、对位表、旧结果标记）
tests/            单元 / 对拍 / 接口测试
Dockerfile, docker-compose.yml, requirements.txt
```
