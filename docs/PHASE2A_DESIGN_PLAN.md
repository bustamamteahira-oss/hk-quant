# Phase 2A 设计与实施计划

> 状态：设计草案（PR #5 待审查）｜更新日期：2026-12-23
>
> 前置里程碑：PR #4 已合并至 `main`（`a29b32d`）；真实 MacBook Pro 已跑完 `2,815` 只港股普通股 × `2020-01-01 ~ 2026-12-22` 全量实测与 9/9 硬不变量校验。

---

## 1. 背景与目标

基于本地全量实测（总耗时 `7h47m25s`，退出码 `2`）：

- **数据规模**：`tencent_finance` `2,815/2,815`（`3,857,427` 行，0 失败）、`sina_finance` `2,809/2,815`（仅 `6` 只 `029xx` 报 `KeyError: 'date'`）、`sync-factors` `2,815/2,815`（`61,990` 条，库累计 `138,892` 条）、`hkex_daily_quotations` `2026-10-23 ~ 2026-12-22`（`699,666` 行 / `21,848` 只）。
- **下游规模**：`cross_source_audit` `4,688,417` 行、`canonical_daily_bars` `4,581,589` 行、`daily_features` `4,267,998` 行（`15,617` 只含窝轮/牛熊证/ETF）、`forward_labels` `12,803,994` 行。
- **结构性质量现状**：`consistent_active = 66.45%`、`single_provider_only = 26.96%`、`nominal_close_vs_trade_range = 1.80%`、`currency_mismatch_or_non_hkd = 1.72%`、`consistent_zero_trade = 1.64%`、`amount_scale_mismatch = 0.91%`、`confirmed_suspended = 0.29%`（0 泄漏）、`non_session_date = 0.15%`、`price_mismatch = 0.06%`。传统 OHLC 告警 `135,342` 行中 `134,406` 行为合法名义收盘价越界，真正非名义异常仅 `936` 行（`0.022%`）。

**Phase 2A 核心目标**：在不破坏现有 `raw` 不可变账本与 `policy_v1` 可复现基线的前提下，打通**可验证复权总收益口径（`tr_verified`）→ Triple-Barrier 交易标签 → 港股法定交易成本与流动性分层 → Purged/Embargo 验证框架**，同时隔离 `029xx` 临时柜位并提速下游计算。

**明确边界（留待 Phase 2B）**：
- 本阶段样本仍基于当前在市证券名单回溯（存在**幸存者偏差**），不宣称包含已退市历史标的。
- 退市池构建、CCASS 持仓异动、HKEX 披露易公告结构化解析（配股/供股/合股/停牌原因）、Yahoo 实盘替代源及雪球 `08218` 程序化对齐属于 Phase 2B。

---

## 2. GitHub 开源同类项目调研与借鉴

按照“每阶段先调研开源方案再动手设计”的工程纪律，本阶段梳理以下仓库（star 数为调研时实查数据）：

| 领域 | 仓库 | Stars | 关键借鉴点 |
| --- | --- | ---: | --- |
| Triple-Barrier / Meta-Labeling / Purged CV | `hudson-and-thames/mlfinlab` | 4,992 | 经典三重障碍（PT/SL/垂直时间障碍）与样本重叠唯一性权重、Purged K-Fold + Embargo 防标签泄漏设计 |
| Purged 交叉验证轻量实现 | `eslazarev/purged-cross-validation` | 71 | 纯 scikit-learn 兼容接口，按 `[signal_date, window_end_date]` 区间执行 purge，避免引入重依赖 |
| Triple-Barrier 向量化参考 | `mchiuminatto/triple_barrier` | 14 | 清晰的 `first_touch_date`、`barrier_hit` 枚举与可视化回溯结构 |
| 港/A 股策略工程参考 | `xiongcp/stock-skill` | 140 | 小票事件触发与复权口径检查清单 |
| 轻量量化实验结构 | `landtml/quantowl` | 4 | 特征/标签版本化与实验配置解耦模式 |
| 向量化回测与成本模型 | `polakowo/vectorbt` | 10,270 | 固定比例费用 + 滑点矩阵参数化扫描、交易级 PnL 与回撤归因思路 |
| 港股生态（Phase 2B 参考） | `billpwchan/futu_algo` | 633 | 港股每手股数（board lot）、交易日历与券商实盘成本结构 |
| 港股公告抓取（Phase 2B 参考） | `simonmak-ascent/hkex-filing-scraper` | 20 | HKEXnews 公告索引查询接口与限速策略 |
| 港股披露易爬虫（Phase 2B 参考） | `KennethYCK/hkexnews_scrapy` | 11 | 财报/供股/合股公告关键词分类与 PDF 下载归档 |
| CCASS 监控（Phase 2B 参考） | `mhk00123/CCASS_check` / `Ygh2o96/ccass-sentinel` | 8 / 3 | CCASS 持仓集中度与席位异动监测字段设计 |

本仓库坚持 DuckDB + pandas/numpy 轻量闭环，不直接引入 `mlfinlab`（商业授权/重依赖）或 `vectorbt`（重运行时），而是借鉴其**数学定义、区间 purge 接口和成本参数化结构**自行实现精简可测模块。

---

## 3. 源码核查发现与复权避坑（核心设计）

对 `src/hkrocket/providers/sina_factors.py`、`src/hkrocket/providers/tencent_hk.py`、`akshare` `_stock_hk_daily_sina` 及本地缓存 `00005_hfq.js` / `08218_hfq.js` / `08218_qfq.js` 的实查结论如下：

### 3.1 Sina `hfq` 加法累积分红陷阱（禁止直接算收益率）
- `hfq.js` 语义为 **加法累积分红复权**：`P_hfq = P_raw * f + c`。
  - 实查 `00005`（汇丰控股）：`c = 378.639091694 HKD`。若直接用 `hfq` 计算 `return_1d`、`MFE/MAE` 或 Triple-Barrier 收益率，历史分母会因常数加法偏移严重低估波动与收益。
- `qfq.js` 语义为 **纯乘法前复权因子**：`P_qfq = P_raw * f`（同时包含拆合股与现金分红除息折算，无加法常数）。
- **设计决定**：Phase 2A 的总收益复权序列仅基于纯乘法 `qfq` 因子计算，**禁止**将 Sina `hfq` 加法价格直接用于收益/回撤标签。

### 3.2 `sina_factors.py` 丢弃 `1900-01-01` 基础锚点行
- 现状：`src/hkrocket/providers/sina_factors.py` 第 43 行过滤掉 `ex_date.year < 1980` 的行，导致 `08218` 等标的丢失 `1900-01-01` 初始锚点（如 `f = 5.0`），首段除权比值失真。
- **修改方案**：不再丢弃基础锚点行，改为显式写入 `action_type = 'qfq_anchor' / 'hfq_anchor'` 或保留 `is_anchor = TRUE` 字段，供复权还原引擎在首条公司行动日期之前正确回溯乘数。

### 3.3 `tencent_hk.py` 将回购误标为 `bonus_or_rights`
- 现状：`src/hkrocket/providers/tencent_hk.py` 第 57 行将含 `HGcontent` 的回购公告（例如 `00005` `回购240.50万股`）统一标记为 `action_type = 'bonus_or_rights'`。在 10 股基准库中仅回购记录就占 `1,460` 条，会严重干扰跳空归因。
- **修改方案**：解析 `HGcontent` 时优先匹配 `回购`，拆分为独立 `action_type = 'buyback'`；其余保留 `bonus_or_rights`。在离线审计脚本 `scripts/deep_audit_offline.py` 中已先行剔除 `description LIKE '%回购%'`，避免误判极端跳空。

### 3.4 `adjustment_type = 'tr_verified'` 与双口径原则
构造新的派生复权口径 `tr_verified`，通过三方交叉校验后方可进入正式标签与研究：
1. **因子源**：优先采用 Sina 纯乘法 `qfq` 因子（保留锚点、验证 `raw_factor > 0`、`split_ratio > 0` 且最新 `qfq ≈ 1.0`）。
2. **交叉核对**：Tencent 拆合股（`consolidation` / `split`）与 Sina `±5` 天内 `|split_ratio - 1| > 0.01` 匹配率核查；未匹配极端跳空（如涨 `>= +50%` 或跌 `<= -35%`）标记为 `unverified_jump` 并进入审计清单。
3. **双口径隔离原则（硬规则）**：
   - **收益/相对指标**（`return_*`、`volatility_*`、`MFE/MAE`、`Triple-Barrier`、`Purged CV` 评估）：使用 **`tr_verified`**（同时保留 `raw` 对照输出以量化差异）。
   - **绝对金额/可交易性门槛**（股价门槛、日成交额 `median_amount_20`、1 手买入资金门槛、单笔头寸占成交额比例、港股印花税取整）：**必须使用 `raw`**，严禁对复权价做成交额/手数计算。

---

## 4. Triple-Barrier 标签与港股交易成本模型

### 4.1 参数矩阵与固定窗口规则
继续复用 `src/hkrocket/calendar.py` 中的 `HKEXCalendar`（XHKG 交易日历）与 `min_window_coverage = 1.0` 覆盖率门禁，避免稀疏缺口窗口污染标签：

- **止盈障碍（PT）**：`{+20%, +30%, +50%}`
- **止损障碍（SL）**：`{-10%, -15%}`
- **时间障碍（T）**：`{10, 20, 30}` 个 XHKG 交易日
- **入场基准**：信号日 `T+1` 开盘价（沿用 `next_open` 口径，杜绝收盘价前视偏差）
- **同日双触及保守规则**：若未来同一交易日内 `high >= entry * (1 + PT)` 且 `low <= entry * (1 - SL)`（仅有日线无分钟线顺序），**保守标记 `barrier_label = -1`、`touch_status = 'ambiguous_same_day'`**，并在统计报告中单列占比与敏感性区间（乐观上界 vs 保守下界），严禁默认计入止盈。

### 4.2 DuckDB 表结构：`triple_barrier_labels`
按 `(stock_code, signal_date, horizon, pt_pct, sl_pct, adjustment_type, policy_version)` 唯一隔离：

| 列名 | 类型 | 说明 |
| --- | --- | --- |
| `stock_code` / `signal_date` | `VARCHAR` / `DATE` | 证券与信号日 |
| `horizon` / `pt_pct` / `sl_pct` | `INTEGER` / `DOUBLE` / `DOUBLE` | 障碍参数组合 |
| `entry_date` / `entry_price` | `DATE` / `DOUBLE` | `T+1` 开盘日与价格（按 `adjustment_type`） |
| `exit_date` / `exit_price` | `DATE` / `DOUBLE` | 首次触及或到期平仓日/价 |
| `gross_return` / `net_return` | `DOUBLE` / `DOUBLE` | 扣费前/扣费后单笔收益率 |
| `barrier_label` | `SMALLINT` | `+1` 止盈 / `-1` 止损（含 `ambiguous_same_day`） / `0` 到期 |
| `touch_status` | `VARCHAR` | `pt_hit` / `sl_hit` / `vertical_timeout` / `ambiguous_same_day` / `incomplete_window_coverage` / `suspended_exit_delayed` |
| `window_obs_count` / `window_span_sessions` / `window_coverage_ratio` | `INTEGER` / `INTEGER` / `DOUBLE` | 继承固定交易日窗口完整性审计字段 |
| `cost_bps_total` | `DOUBLE` | 本笔计提的双边总摩擦成本（bps） |
| `adjustment_type` / `policy_version` | `VARCHAR` / `VARCHAR` | 版本与口径隔离键 |

### 4.3 2025–2026 HKEX 法定交易费率与微盘股滑点模型
依据 HKEX 现行收费规则（2025 年 6 月取消 HKSCC 交收费上下限后）：

| 费用项目 | 单边费率 | 计费规则 |
| --- | ---: | --- |
| 印花税（Stamp Duty） | `0.10000%` | 买卖双方各付，不足 HK\$1 按 HK\$1 向上取整 |
| 交易所交易费（Trading Fee） | `0.00565%` | 买卖双方各付 |
| SFC 交易征费 | `0.00270%` | 买卖双方各付 |
| AFRC 交易征费 | `0.00015%` | 买卖双方各付 |
| HKSCC 交收费（Settlement Fee） | `0.00420%` | 2025 年 6 月起无最低/最高限额，买卖双方各付 |
| **法定合计（不含佣金与滑点）** | **`0.11270%`** | **双边约 `0.22540%`（22.54 bps）** |

叠加可配置非税成本：
- **券商佣金/平台费**：默认单边 `0.03%`（低佣账户）与 `0.08%`（保守基准）两档对照。
- **盘口价差与冲击滑点**（按 `raw` 股价与 `median_amount_20` 分档）：
  - 高流动（`median_amount_20 >= 500万 HKD`）：双边滑点 `30 bps`
  - 中流动（`100万 ~ 500万 HKD`）：双边滑点 `80 bps`
  - 微盘低流动（`20万 ~ 100万 HKD`）：双边滑点 `150 bps`
  - 极低流动（`< 20万 HKD`）：单独归档，不纳入可实盘主策略结论

---

## 5. 宇宙清洗、流动性分层与性能优化

1. **隔离 `029xx` 临时交易柜位**：
   - 全量实测中 Sina 唯一失败的 6 只证券全部为 `029xx`（`02900, 02976, 02977, 02983, 02987, 02994`），属并股/供股等短期临时柜位（Sina 历史页缺少 `date` 列）。
   - 在证券分类与回补流程中增加 `temporary_counter` 标识（结合代码段 `02900–02999` 与 HKEX `stock_name` 规则，需留审计表而非静默丢弃），与主线 `ordinary_candidate` 隔离。
2. **下游 `--ordinary-only` 提速模式**：
   - 现状：因 `hkex_official_quotes` 镜像全市场，`daily_bars(canonical)` 写入了 `15,617` 只证券（含 `12,800+` 只 HKD 窝轮/牛熊证/ETF/REIT），导致全量 `reconcile-bars` 耗时 `1h48m`、`build-labels` 耗时 `9m27s`。
   - 方案：`reconcile-bars`、`build-features`、`build-labels` 新增 `--ordinary-only`（默认保留兼容，研究流水线显式开启），仅构建 `ordinary` / `ordinary_candidate`，保留全市场 `hkex_official_quotes` 原始归档不受影响，预计下游总耗时可缩短 60%–75%。
3. **流动性与可买性分层（全基于 `raw` 口径）**：
   - `median_amount_20` 分桶（`< 20万` / `20万~100万` / `100万~500万` / `>= 500万 HKD`）。
   - `active_days_20 >= 15`（过滤长期零成交“僵尸股”）。
   - 1 手可买性检查（`1 * board_lot * entry_price_raw <= capital_per_position`）。
   - 单笔冲击上限（`position_notional <= 5% * median_amount_20`）。
4. **历史总股本/市值分阶段路线**：
   - 当前抽样与分层仅基于 `listing_board`（Main Board / GEM），**不冒充历史市值**。
   - Phase 2A 先以 `median_amount_20` 流动性分层替代；历史总股本与点时市值（point-in-time market cap）在 Phase 2B 结合 HKEX 披露易/月报结构化补齐。

---

## 6. 实施里程碑与验收门槛

### 2A-1：因子与公司行动修正 + `tr_verified` 复权层
- 修改 `src/hkrocket/providers/sina_factors.py`：保留 `1900-01-01` 锚点并显式标记 `is_anchor` / `*_anchor`。
- 修改 `src/hkrocket/providers/tencent_hk.py`：将 `回购` 拆分为 `action_type = 'buyback'`。
- 新增 `tr_verified` 构建模块（基于纯乘法 `qfq` + 交叉验证 + 跳空标记），并与 `raw` 双口径写入。
- **验收门槛**：`00005`（高股息无常数偏移）与 `08218`（含锚点 `f=5.0` 与合股）单元测试通过；`tr_verified` 与 `raw` 并行隔离不互覆；`deep_audit_offline.py` 11 项硬不变量全绿。

### 2A-2：Triple-Barrier + 港股费用模型 + Purged/Embargo 验证
- 新增 `src/hkrocket/labels/triple_barrier.py` 与 `triple_barrier_labels` DuckDB 表（严格按 `policy_version` 与 `adjustment_type` 隔离）。
- 新增 HKEX 法定费用（单边 `0.1127%` + 印花税 HK\$1 向上取整）+ 佣金 + 滑点分档计算器。
- 实现基于 `[signal_date, exit_date]` 的 Purged Walk-Forward + Embargo 评估接口。
- **顺带收口 PR #3 非阻断边界**：在 `src/hkrocket/research/event_study.py` 的 `run_event_study()` 中，当调用方传入缺少 `window_coverage_ratio` 列的旧版 DataFrame 时，严格 fail-closed（抛出 `ValueError`），不再静默跳过覆盖率门禁。
- **验收门槛**：覆盖 `pt_hit`、`sl_hit`、`vertical_timeout`、`ambiguous_same_day`、停牌顺延、费用取整、purge/embargo 零泄漏及 `window_coverage_ratio` 缺失报错的单元测试。

### 2A-3：`--ordinary-only`、`029xx` 隔离与分层研究报告
- 为 `reconcile-bars` / `build-features` / `build-labels` 添加 `--ordinary-only`。
- 识别并隔离 `029xx` 临时交易柜位（留审计记录，使 Sina 常规池失败数归零或显式解释）。
- 在本地 Mac 全量库上输出 `raw` vs `tr_verified`、扣费前 vs 扣费后、`median_amount_20` 四档流动性的对比研究报告。
- **验收门槛**：所有统计报告显式标注幸存者偏差、未纳入退市标的、`ambiguous_same_day` 占比及 `029xx` 隔离清单；CI（`ruff` + `pytest` + Bash 3.2 守卫）全绿后开立独立 PR 审查。
