# HK Quant 前端 HTML 分析与监控工作台开发规格（Schema `2.0.0`）

> 本文档面向第三方前端开发者，可直接依据本规格构建零后端依赖的静态 HTML5 研究分析与每日实盘监控工作台。所有统计指标、标签和横截面排名均由 Python 研究引擎预先计算并导出为 CSV，**前端严禁自行重算策略收益、Triple-Barrier 标签或综合评分**。

---

## 1. 项目定位与架构原则

- **定位**：港股小盘股暴涨启动研究分析与**每日收盘后离线候选监控**工作台（不连接券商、不下单、不提供实时行情、不构成投资建议或收益承诺）。
- **推荐技术栈**：
  - **核心框架**：纯静态 HTML5 + CSS3 + JavaScript ES Module（可使用 Vanilla JS，或 Vue 3 / React + Vite 输出纯静态 `dist/`）。若无复杂工程要求，**推荐无构建单页（HTML + JS + CSS）**，便于本地直接双击或用 `http.server` 打开。
  - **CSV 解析**：[PapaParse](https://www.papaparse.com/)（`header: true`, `skipEmptyLines: true`, **禁用全局 `dynamicTyping: true`**，见第 4.4 节）。
  - **图表库**：[Apache ECharts 5](https://echarts.apache.org/)（适合气泡象限图、热力图、折线/分组柱图、甘特时间轴）。
  - **表格组件**：轻量原生排序筛选表格，或 Tabulator / AG Grid Community（支持多条件筛选、导出 CSV、固定表头与首列）。
- **三种数据加载模式（必须实现前两种）**：
  1. **默认静态目录加载**：页面初始化时自动 `fetch('./sample_data/<filename>.csv')`，使用本地静态 HTTP 服务启动即可立即预览全套示例数据。
  2. **本地目录拖入 / 选择刷新（核心交付能力）**：通过 `<input type="file" webkitdirectory multiple>` 或拖放区域，让用户直接选中本地运行的 `reports/phase2a4_surge_study/` 目录（纯浏览器端 `FileReader` + PapaParse 解析），无需重启服务或上传服务器即可刷新全站视图。
  3. **可选扩展**：预留顶部配置项（或 URL 参数 `?dataBase=...`）用于未来对接同源静态 HTTP 目录或轻量 FastAPI。
- **职责边界（红线）**：前端只负责**读取、类型安全解析、筛选、排序、格式化、风险徽章标记、本地备注持久化（`localStorage`）与导出勾选清单 CSV**；不得在前端重新计算 `upper_hit_rate`、`u_over_ul`、`gross_return_mean`、`surge_score` 或复权价格。

---

## 2. 数据生成方式与文件清单

上游研究数据由仓库根目录一键脚本产出（基于已导出的 v1.0.0 Parquet 数据包，默认 `policy_v2`）：

```bash
REFRESH_TR=1 ./scripts/run_phase2a4_local.sh
```

输出目录默认位于 `reports/phase2a4_surge_study/`，包含 **15 个 CSV + 1 个 Markdown 摘要**（注：随 `hk_quant_phase2a4_frontend_handoff.zip` 一并分发的 `sample_data/` 还额外包含 `tr_verified_adjustment_policy_v2.md` 与脱敏日志 `phase2a4_run_sanitized.log`）：

| 文件名 | 全市场基准行数 | 列数 | 所属页面 | 更新频率 / 性质 |
| --- | ---: | ---: | --- | --- |
| `ablation_abcd.csv` | 48 | 30 | Tab 1 / Tab 2 | 全量研究重跑（含 `h=10/20/30` × `scope` × 8 规则） |
| `walk_forward_comparison.csv` | 32 | 33 | Tab 1 / Tab 3 | 全量研究重跑（8 规则 × 4 折严格向前 OOS） |
| `yearly_stability.csv` | 56 | 27 | Tab 3 | 全量研究重跑（8 规则 × 7 年 `2020..2026`，`h=20`） |
| `rv_20_tier_diagnostics.csv` | 30 | 27 | Tab 4 | 全量研究重跑（5 个波动率分档 × 6 规则） |
| `liquidity_tier_diagnostics.csv` | 11 | 27 | Tab 4 | 全量研究重跑（`amt_med20` 6 档 + `raw_close` 5 档） |
| `parameter_grid_vas.csv` | 135 | 32 | Tab 5 | 探索性全样本网格（**非样本外**） |
| `parameter_grid_pvb.csv` | 36 | 29 | Tab 5 | 探索性全样本网格（**非样本外**） |
| `parameter_grid_a2i.csv` | 27 | 29 | Tab 5 | 探索性全样本网格（**非样本外**） |
| `surge_score_topk.csv` | 18 | 29 | Tab 5 | 全量研究重跑（v1/v2 × Top 10/20/50） |
| `raw_vs_tr_attribution.csv` | 3 | 14 | Tab 6 | 全量研究重跑（真实 `raw` vs `tr_verified` 标签对比） |
| `raw_vs_tr_flip_securities.csv` | 30 | 3 | Tab 6 | 全量研究重跑（结果翻转次数 Top 30 证券） |
| `window_coverage_diagnostics.csv` | 4 | 6 | Tab 6 | 全量研究重跑（5/10/20/40 XHKG 交易日窗口覆盖） |
| `tr_verified_status_counts.csv` | 4 | 2 | Tab 1 / Tab 6 | 全量研究重跑（`tr_verified` 证券状态分布） |
| `latest_candidates_full_market.csv` | 37 | 38 | **Tab 7（每日盯盘）** | 每日收盘后刷新（不截断，含 `C/D/F/G/H` 任一通过） |
| `latest_signals_preview.csv` | 50 | 38 | Tab 7（备选视角） | 每日收盘后刷新（按 `surge_rank` v1 排前 50） |
| `surge_study_latest.md` | — | — | 顶部信息弹窗 | 汇总 Markdown 摘要（全市场参考基准） |

> 基准规模说明（`v20261223_p2`）：`2,727` 只纳入 `tr_verified` 的港股普通股、`3,994,989` 行日线（`2020-01-02` ~ `2026-12-22`），主标签周期 `h=20`，止盈 `+30%` / 止损 `-15%`（纯毛收益，无交易成本）。**若用户加载了其他日期或子集的数据目录，UI 中的行数、日期和徽章必须动态从当前 CSV 计算，不可写死基准数字。**

---

## 3. Schema `1.0.0`（Phase 2A-3）→ `2.0.0`（Phase 2A-4）变更速查

若前端曾参考旧版 Phase 2A-3 文档，请务必按以下清单对齐：

| Phase 2A-3（旧） | Phase 2A-4（当前 `2.0.0`） | 变更原因与前端注意 |
| --- | --- | --- |
| `ROWS BETWEEN k PRECEDING` / `LAG(k)` | `RANGE BETWEEN k PRECEDING`（严格 XHKG `session_index`） | 修复停牌跨日拉伸；窗口残缺时特征为 `NULL`，前端显示 `—` |
| `near_ca_5s` | 拆为 **`ca_prev_5s`**（因果）+ **`near_ca_5s_posthoc`**（事后诊断） | **实盘筛选与风险徽章只能用 `ca_prev_5s`**，严禁将事后列当实盘过滤条件 |
| `scope = "ex_ca_resume"` | `scope = "ex_ca_resume_posthoc"`（`scope_note = "posthoc_diagnostic_only"`） | 显式标识该切片含未来公司行动信息，仅作事后稳健性诊断 |
| `raw_vs_tr_diff_summary.csv` | **`tr_verified_status_counts.csv`** | 旧文件名易被误解为策略对比；现仅存证券复权状态计数 |
| `SurgeScore` 缺项补 `0.0` | `score_valid_components`、`score_is_complete`、`score_v2_is_complete` | 缺项记为 `NaN` 且不参与排名，前端不得把空分画成 `0.00` |

**新增 6 个 CSV 文件**：`window_coverage_diagnostics.csv`、`raw_vs_tr_attribution.csv`、`raw_vs_tr_flip_securities.csv`、`tr_verified_status_counts.csv`、`rv_20_tier_diagnostics.csv`、`latest_candidates_full_market.csv`。

**新增规则与核心指标**：新增 `F_PVB_40D_CLEAN`、`G_HYBRID_FRESH_IGNITION`、`H_SURGE_SCORE_V2_TOP20`；汇总表和 Walk-Forward 新增 `u_over_ul`、`barrier_ev_proxy`、`gross_return_mean`、`gross_return_median`、`timeout_return_mean` 以及 `evaluation_scope` 标识列。

---

## 4. 全部 15 个 CSV 完整字段契约

### 4.1 公共统计列（25 列）

以下 8 张汇总表均包含完全相同的 25 个公共列：`ablation_abcd.csv`、`parameter_grid_vas.csv`、`parameter_grid_pvb.csv`、`parameter_grid_a2i.csv`、`surge_score_topk.csv`、`yearly_stability.csv`、`liquidity_tier_diagnostics.csv`、`rv_20_tier_diagnostics.csv`。

| 列名 | 类型 | 含义与前端展示 |
| --- | --- | --- |
| `rule` | string | 规则或参数组合名称 |
| `raw_trigger_rows` | int | 冷却去重前的原始触发行数 |
| `signal_count` | int | 经过冷却（默认 10 个 XHKG 交易日）后的信号数 |
| `signals_per_month` | float | 月均信号数（保留 1–2 位小数） |
| `valid_label_count` | int | 完整有效 Triple-Barrier 标签数（**所有比率与中位数的统一分母**） |
| `incomplete_count` | int | 未完成/停牌缺失/尾端未成熟标签数 |
| `valid_label_coverage` | float (0..1) | `valid_label_count / signal_count`（百分比展示） |
| `baseline_upper_rate` | float (0..1) | 对应切片/周期的无条件基准 `upper_hit` 率 |
| `upper_hit_rate` | float (0..1) | **主成功指标**：先触及 `+30%` 止盈（而非先触 `-15%` 止损）比例 |
| `upper_hit_any_rate` | float (0..1) | **辅助指标**：窗口内曾触及 `+30%`（即使此前先止损），禁当主胜率 |
| `lower_hit_rate` | float (0..1) | 先触及 `-15%` 止损比例（含开盘向下跳空穿障） |
| `ambiguous_rate` | float (0..1) | 同日双触且开盘未提前跳空越线的歧义日比例（保守判负） |
| `timeout_rate` | float (0..1) | 到期未触及上下障的超时比例 |
| `u_over_ul` | float (0..1) | **`upper / (upper + lower)`**；`+30%/-15%` 理论盈亏平衡线固定为 **`33.33%`** |
| `barrier_ev_proxy` | float | 理论障碍期望代理 `0.30 * upper - 0.15 * lower`（带符号百分比） |
| `gross_return_mean` | float | 含超时收益与开盘跳空穿障真实价的**纯毛平均收益**（无费用，带符号百分比） |
| `gross_return_median` | float | 纯毛收益中位数（带符号百分比；暴涨策略常见为小负值） |
| `timeout_return_mean` | float | 超时样本的平均毛收益（带符号百分比） |
| `lift_vs_baseline` | float | `upper_hit_rate / baseline_upper_rate`（展示为倍数，如 `1.32x`） |
| `mfe_median` | float | 窗口内最大有利波动中位数（带符号百分比） |
| `mae_median` | float | 窗口内最大不利波动中位数（带符号百分比） |
| `holding_sessions_median` | float | 持有交易日中位数（整数/1 位小数 + `日`） |
| `hit_10pct_3d_rate` | float (0..1) | 3 个交易日内曾涨 `>=10%` 比例（启动速度） |
| `hit_15pct_5d_rate` | float (0..1) | 5 个交易日内曾涨 `>=15%` 比例 |
| `hit_20pct_10d_rate` | float (0..1) | 10 个交易日内曾涨 `>=20%` 比例 |

> 注意：当某个切片 `valid_label_count == 0` 时（例如 `rv_20_tier_diagnostics.csv` 中 `G_HYBRID_FRESH_IGNITION` 在 `rv20_>=10%` 档），上述所有比率与收益列为空/`NaN`，前端应渲染为 `—`（不得渲染 `0.00%`）。

### 4.2 各表特有列与独立 Schema

#### (1) `ablation_abcd.csv`（48 行，30 列 = 公共 25 列 + 5 列）
- `horizon` (int): `10` / `20` / `30`
- `scope` (string): `all` / `ex_ca_resume_posthoc`
- `z_hkd` (int): 固定成交额门槛（样本为 `1000000`）
- `active_days_min` (int): 最少活跃成交天数（样本为 `10`）
- `scope_note` (string): `causal_universe` / `posthoc_diagnostic_only`

#### (2) `walk_forward_comparison.csv`（32 行，33 列，**独立列名**）

| 列名 | 类型 | 含义 |
| --- | --- | --- |
| `rule` | string | 核心规则名（`A..H`） |
| `fold_id` | int | 折序号（`0..3`，严格按时间向前滚动） |
| `train_start_date` / `train_end_date` | date string | 训练集起止日期 |
| `test_start_date` / `test_end_date` | date string | 测试集起止日期 |
| `train_n` / `train_valid_label_count` | int | 训练集总行数 / 有效完整标签行数 |
| `test_n` | int | 测试集总行数 |
| `purged_count` | int | 因前向标签窗口覆盖 `test_start_date` 被清除的训练行数 |
| `post_test_embargo_window_count` | int | 测试结束后隔离缓冲窗口行数（**仅作诊断展示**） |
| `embargo_applied` | bool | 当前固定为 `false`（严格向前 Walk-Forward 不使用未来训练数据） |
| `excluded_immature_count` | int | 建折前排除的尾端未成熟（`insufficient_future_window`）总行数 |
| `train_baseline_upper_rate` | float (0..1) | 训练集无条件 `upper_hit` 基线 |
| `test_signal_count` | int | 测试集信号数（去冷却） |
| `test_valid_label_count` | int | 测试集有效完整标签数（**所有 `test_*` 指标统一分母**） |
| `test_incomplete_count` | int | 测试集不完整标签数 |
| `test_valid_label_coverage` | float (0..1) | 测试集标签覆盖率 |
| `test_upper_hit_rate` / `test_upper_hit_any_rate` | float (0..1) | 样本外主 / 辅暴涨率 |
| `test_lower_hit_rate` / `test_ambiguous_rate` / `test_timeout_rate` | float (0..1) | 样本外止损 / 歧义 / 超时比例 |
| `lift_vs_train_baseline` | float | `test_upper_hit_rate / train_baseline_upper_rate`（倍） |
| `test_mfe_median` / `test_mae_median` | float | 样本外 MFE / MAE 中位数 |
| `test_holding_sessions_median` | float | 样本外持有交易日中位数 |
| `evaluation_scope` | string | 固定为 `fixed_rule_walk_forward_oos`（固定规则样本外验证） |
| `test_u_over_ul` | float (0..1) | 样本外 `u/(u+l)`（对比 `33.33%`） |
| `test_barrier_ev_proxy` | float | 样本外理论障碍期望代理 |
| `test_gross_return_mean` / `test_gross_return_median` | float | 样本外纯毛收益均值 / 中位数 |
| `test_timeout_return_mean` | float | 样本外超时样本纯毛均收益 |

#### (3) `rv_20_tier_diagnostics.csv`（30 行，27 列 = 公共 25 列 + 2 列）
- `rv20_tier` (string): 固定顺序为 `rv20_<2%`、`rv20_2%_4%`、`rv20_4%_6%`、`rv20_6%_10%`、`rv20_>=10%`（前端请按此顺序排序，勿按字母序）
- `tier_baseline_upper_rate` (float 0..1): 该波动率分档内的全市场基准 `upper_hit` 率（注：当前 schema 暂未导出 `tier_baseline_lower_rate`，不可自行推算）

#### (4) `liquidity_tier_diagnostics.csv`（11 行，27 列 = 公共 25 列 + 2 列）
- `tier` (string): 两组独立维度——成交额中位数档 `amt_med20_<100k`、`amt_med20_100k_500k`、`amt_med20_500k_1m`、`amt_med20_1m_3m`、`amt_med20_3m_10m`、`amt_med20_>=10m`；收盘价档 `raw_close_<0.10`、`raw_close_0.10_0.50`、`raw_close_0.50_1.00`、`raw_close_1.00_5.00`、`raw_close_>=5.00`
- `tier_baseline_upper_rate` (float 0..1): 该流动性/股价分档内的基准 `upper_hit` 率

#### (5) `yearly_stability.csv`（56 行，27 列 = 公共 25 列 + 2 列）
- `year` (int): `2020..2026`（当前 2026 年数据截至 `2026-12-22`，含尾端未成熟行，需标注）
- `horizon` (int): 固定为 `20`

#### (6) `surge_score_topk.csv`（18 行，29 列 = 公共 25 列 + 4 列）
- `score_version` (string): `v1` / `v2`
- `top_k` (int): `10` / `20` / `50`
- `filter` (string): `unfiltered_liq10` / `amt_ge_1m_liq10` / `amt_ge_1m_liq10_raw010`
- `scope` (string): `all` / `ex_ca_resume_posthoc`

#### (7) 探索性参数网格（**强制展示 `exploratory_in_sample_full_period` 警告条**）
- `parameter_grid_vas.csv`（135 行，32 列 = 公共 25 列 + 7 列）：`evaluation_scope`, `lookback` (`5/10/20/40`), `vr_mode` (`mean/median`), `vr_min` (`1.5/2.0/3.0/4.0/5.0`), `ar_min` (`1.5/2.0/3.0`), `z_hkd` (`300000/500000/1000000/3000000/5000000/10000000`), `active_days_min` (`8/10/15`)
- `parameter_grid_pvb.csv`（36 行，29 列 = 公共 25 列 + 4 列）：`evaluation_scope`, `breakout_days` (`10/20/40`), `close_pos_min` (`0.5/0.7/0.8`), `z_hkd` (`500000/1000000/3000000/5000000`)
- `parameter_grid_a2i.csv`（27 行，29 列 = 公共 25 列 + 4 列）：`evaluation_scope`, `range_20_max` (`0.2/0.3/0.4`), `persist_5d_min` (`1/2/3`), `z_hkd` (`500000/1000000/3000000`)

#### (8) `raw_vs_tr_attribution.csv`（3 行，14 列）
| 列名 | 类型 | 含义 |
| --- | --- | --- |
| `slice` | string | `all_common_complete` / `ca_window_20s_posthoc` / `far_from_ca_posthoc` |
| `common_complete_rows` | int | 两者均为完整标签的共同行数 |
| `raw_only_complete_rows` / `tr_only_complete_rows` | int | 仅单侧完整的行数 |
| `raw_upper_hit_rate` / `tr_upper_hit_rate` | float (0..1) | raw 与 tr 主暴涨命中率 |
| `raw_lower_hit_rate` / `tr_lower_hit_rate` | float (0..1) | raw 与 tr 止损命中率 |
| `raw_gross_return_mean` / `tr_gross_return_mean` | float | raw 与 tr 毛均收益（用于展示未复权在 CA 窗口的 `+22.85% → +0.93%` 假象） |
| `outcome_flip_count` / `outcome_flip_rate` | int / float | 结果状态（upper/lower/timeout/ambiguous）发生翻转的行数与比例 |
| `label_flip_count` / `label_flip_rate` | int / float | 二分类 `upper_hit` 标签发生翻转的行数与比例 |

#### (9) `raw_vs_tr_flip_securities.csv`（30 行，3 列）
- `stock_code` (string, 5 位补零), `outcome_flip_rows` (int), `ca_window_flip_rows` (int)

#### (10) `window_coverage_diagnostics.csv`（4 行，6 列）
- `lookback_xhkg_sessions` (float/int: `5/10/20/40`), `total_rows` (int), `full_window_rows` (int), `partial_window_rows` (int), `empty_window_rows` (int), `full_window_rate` (float 0..1)

#### (11) `tr_verified_status_counts.csv`（4 行，2 列）
- `tr_status` (string): `adjusted_qfq`、`stale_raw_on_ex_date`、`missing_sina_factor_for_event`、`no_recorded_events_raw_passthrough`
- `securities` (int)

#### (12) `latest_candidates_full_market.csv`（37 行，38 列）& `latest_signals_preview.csv`（50 行，38 列）
两表列结构完全一致：

| 列名 | 类型 | 含义 / 实盘使用说明 |
| --- | --- | --- |
| `stock_code` | string (5 位补零) | 港股代码，如 `"00517"`（**禁止转数字丢失前导零**） |
| `trade_date` | date string | 信号交易日（收盘后离线扫描基准日） |
| `board` | string | 上市板块（`Main Board` / `GEM`） |
| `raw_close` | float | 未复权 HKD 收盘价（价格过滤必须用此列） |
| `board_lot_notional` | float | 一手最低门槛（HKD，`raw_close * board_lot`） |
| `amount` | float | 当日真实 HKD 成交额 |
| `active_days_20` | int | 前 20 个 XHKG 交易日中有真实成交天数 |
| `win_cov_20_status` | string | `full` / `partial` / `empty` |
| `vr20_mean` / `vr20_med` / `vr40_mean` | float | 成交量放大倍数（均值 / 中位数 / 40 日均值） |
| `ar20_med` | float | 成交额相对前 20 日中位数放大倍数 |
| `ret_5d` / `ret_20d` | float | 近 5 日 / 20 日 `tr_verified` 收益率（小数） |
| `rv_20_prev` | float | 前 20 个交易日日收益标准差（**>=0.06 高波警示**） |
| `close_pos` | float (0..1) | 收盘位置 `(close-low)/(high-low)`（`high==low` 时为空） |
| `breakout_10` / `breakout_20` / `breakout_40` | bool | 是否突破前 10 / 20 / 40 日最高价 |
| `range_20_prev` | float | 前 20 日振幅压缩度 `(maxH - minL) / medianC` |
| `persist_amt_5d` | int (0..5) | 近 5 日内成交额 `>= 1.5 * amt_med_20_prev` 的天数 |
| `ca_prev_5s` | bool | **因果字段**：`[sidx-5, sidx]` 内有真实公司行动（**实盘风险标徽章用此列**） |
| `near_ca_5s_posthoc` | bool | **事后字段**：`[sidx-5, sidx+5]` 内有公司行动（**禁止作实盘过滤**） |
| `is_post_resume` | bool | 停牌复牌首日标识（`prev_gap_sessions > 1`） |
| `surge_score` / `surge_rank` | float | v1 综合评分（0..1）与当日排名（1 最高） |
| `score_valid_components` / `score_is_complete` | int / bool | v1 有效分项数（0..5）与完整性（缺项时 `surge_score` 为空） |
| `surge_score_v2` / `score_v2_is_complete` | float / bool | v2 综合评分（0..1）与完整性 |
| `A_VAS_VR20_AMT` ~ `H_SURGE_SCORE_V2_TOP20` | bool (×8) | 8 套核心规则触发标志位（布尔筛查 chip 数据源） |

### 4.3 数据类型解析与格式化铁律

1. **禁止使用 PapaParse 全局 `dynamicTyping: true`**：否则 `"00517"` 会被转为 `517`。必须按显式列类型字典转换（字符串列、布尔列、数值列、整数列）。
2. **空值语义保护**：`""`、`null`、`undefined`、`NaN` 统一解析为 `null`，渲染为 `—`，**绝对不能转为 `0`**（尤其是 `surge_score`、`vr40_mean`、`close_pos`、`u_over_ul`、`gross_return_mean`）。
3. **布尔值解析**：兼容 Python CSV 输出 `"True"/"False"` 与小写 `"true"/"false"`。
4. **格式化约定**：
   - 无符号比率（`upper_hit_rate`、`lower_hit_rate`、`u_over_ul`、`valid_label_coverage`、`hit_*_rate`、`close_pos`、`range_20_prev`）：`x * 100` 保留 2 位小数 + `%`。
   - 有符号收益/期望/波动（`gross_return_mean`、`gross_return_median`、`timeout_return_mean`、`barrier_ev_proxy`、`mfe_median`、`mae_median`、`ret_5d`、`ret_20d`）：显式正负号 `+1.78%` / `-1.33%`，正绿负红或按金融习惯可切换配色（建议提供红涨绿跌 / 绿涨红跌一键开关，默认港股/A股常见红涨绿跌或中性蓝橙色盲友好）。
   - `lift_vs_baseline` / `lift_vs_train_baseline` / `vr*` / `ar*`：`1.32x`。
   - `amount`（HKD）：`>= 1e8` 显示 `X.XX 亿`，`>= 1e4` 显示 `X 万`，否则原值；`board_lot_notional` 显示 `HK$15,020`。
   - `lookback_xhkg_sessions`：导出可能带 `.0`（如 `5.0`），显示时取整 `5 日`。

---

## 5. 八套策略（A–H）词典与 UI 推荐分级

可直接作为前端策略 Tooltip、说明弹窗及筛选芯片配置：

| 规则 ID | 中文简称 | 核心触发条件（`T` 日收盘后） | UI 分级徽章 | 2A-4 研究定位说明 |
| --- | --- | --- | --- | --- |
| `G_HYBRID_FRESH_IGNITION` | 杂交新鲜点火 | `F` + `persist_amt_5d>=3` + `range_20_prev<=0.40` + `ret_5d<=0.35` | **主推（主力监控）** | 样本外 `u/(u+l)` 与毛均收益双料第一，且在 `<2%`/`2-4%`/`4-6%` 三档波动率内全面领先 |
| `F_PVB_40D_CLEAN` | 40日清洁放量突破 | `amt>=1M` + `act20>=10` + `raw_close>=0.10` + `vr20>=2` + `breakout_40` + `close_pos>=0.70` | **备选（高频补充）** | 全面小幅战胜 20 日版 `C`，频次约为 `G` 的 2 倍，适合作为二线观察池 |
| `D_A2I_RNG30_P2` | 底部吸筹启动 | `B` + `range_20_prev<=0.30` + `close_pos>=0.70` + `close>=0.95*high10` + `persist>=2` | **辅助（低波潜伏）** | 回撤控制好、非对称比高，但绝对暴涨 Lift 接近 `1.04x`，偏稳健潜伏 |
| `C_PVB_20D` | 20日放量突破 | `B` + `breakout_20` + `close_pos>=0.70` | 对照 | 老版突破对照（无 `raw_close>=0.10` 护栏，容易漏进 `<0.10` 仙股与暴涨过热股） |
| `A_VAS_VR20_AMT` | 放量资金异动 | `amt>=1M` + `act20>=10` + `vr20_mean>=2` | 基准 | 宽基放量基准组，信号过多且 `u/(u+l) < 33.33%` |
| `B_VAS_VR20_AR20_AMT` | 双倍量额异动 | `A` + `ar20_med>=2` | 基准 | 验证 `ar20` 相对 `A` 几乎冗余 |
| `E_SURGE_SCORE_TOP20` | 综合评分v1前20 | 每日 `liq_z` 池内按 v1 权（量额/动量/突破/持续）取 Top 20 | **警示（追高陷阱）** | 命中率虽最高，但止损率 `39.7%`、`u/(u+l)=31.7% < 33.3%`，中位亏损 `-5.5%` |
| `H_SURGE_SCORE_V2_TOP20` | 综合评分v2前20 | 每日 `liq_z & raw>=0.10` 池内按 v2 权（含 `calm_fresh`）取 Top 20 | **警示（低波偏航）** | 因缺硬突破/放量门槛，`64%` 信号落在 `rv20<2%` 大盘低波股，Lift 仅 `0.65x` |

---

## 6. 7 个核心页面（Tab）交互与图表规格

### 全局顶栏与常驻声明（所有 Tab 可见）
- **顶栏控件**：数据目录选择/拖入按钮（支持 `reports/phase2a4_surge_study/`）、当前加载状态（文件名计数 + 数据截至日 `trade_date`）、配色主题切换（红涨绿跌 / 绿涨红跌）、`surge_study_latest.md` 摘要弹窗按钮。
- **不可关闭的证据边界横幅**：简洁展示 4 个标签：`纯毛收益（不含佣金/印花税/滑点）`、`存在退市幸存者偏差 (delisting_status_available: false)`、`Schema 2.0.0 严格 XHKG 交易日窗`、`探索网格 ≠ 样本外验证`。

### Tab 1：总览与风险收益象限（Overview）
- **KPI 卡片（4–5 张）**：主基准 `h=20` `upper_hit_rate`、`G` 样本外折均 `u/(u+l)` 与毛均收益、`G` 月均信号数、`tr_verified` 覆盖证券数（读取 `tr_verified_status_counts.csv` 计算比例）、最新候选总数（`latest_candidates_full_market.csv` 行数）。
- **核心必做图 — 风险收益象限气泡图**（`ablation_abcd.csv`, `horizon=20`, `scope=all`）：
  - X 轴：`lower_hit_rate`（止损率），Y 轴：`upper_hit_rate`（先触暴涨率），气泡面积：`signal_count`，颜色：按 `u_over_ul` 映射（`<33.33%` 灰/红，`>=33.33%` 青/绿）。
  - **必画参考斜线**：`y = 0.5 * x`（数学上精确对应 `u / (u + l) = 33.33%` 盈亏平衡线），并标注“线以上 = 正障碍期望，线以下 = 负障碍期望”。

### Tab 2：策略消融与启动速度（Ablation & Speed）
- 筛选器：`horizon` (`10 / 20 / 30`) 与 `scope` (`all / ex_ca_resume_posthoc`)。当选中 `ex_ca_resume_posthoc` 时，必须弹出明显徽章：“含未来 ±5 日公司行动信息，仅作事后稳健性诊断，不可当实盘过滤条件”。
- 图表 1：分组柱状图对比 8 规则的 `upper_hit_rate`、`upper_hit_any_rate`（浅色/虚框区分）、`lower_hit_rate`、`timeout_rate`。
- 图表 2：启动速度折线/柱图（`hit_10pct_3d_rate`、`hit_15pct_5d_rate`、`hit_20pct_10d_rate`）。
- 下方附完整排序对比表（含 `u_over_ul`、`barrier_ev_proxy`、`gross_return_mean`、`gross_return_median`、`timeout_return_mean`、`ambiguous_rate`、`lift_vs_baseline`）。

### Tab 3：样本外 Walk-Forward 与跨年稳定性（OOS & Stability）
- 顶部徽章显式标注：`evaluation_scope = fixed_rule_walk_forward_oos`（固定规则样本外评估，非动态调参）。
- 图表 1：4 折时间轴甘特图（展示每折训练窗、Purge 区间、测试窗起止日期）。
- 图表 2：规则 × Fold `0..3` 折线/分组柱图，可切换 `test_u_over_ul`（画 **`33.33%` 水平虚线**）、`test_gross_return_mean`（画 `0%` 虚线）、`test_upper_hit_rate`、`lift_vs_train_baseline`。
- 审计透明折叠面板：展示 `purged_count`、`excluded_immature_count`、`post_test_embargo_window_count`、`embargo_applied: false`（加注说明：严格向前 Walk-Forward 仅作诊断展示，不涉及未来样本剔除）。
- 图表 3：2020–2026 年度热力/分组柱图（`yearly_stability.csv`），可切换 `u_over_ul` / `gross_return_mean` / `lift_vs_baseline` / `signal_count`，并在 `2026` 年标注“截至最新交易日，含尾端未成熟行”。

### Tab 4：波动率与流动性分层诊断（Volatility & Liquidity Tiers）
- **板块 A（核心亮眼图）**：`rv_20_tier_diagnostics.csv`，按固定顺序展示 5 档波动率（`<2%`、`2%_4%`、`4%_6%`、`6%_10%`、`>=10%`），绘制分组柱图对比 `C/D/E/F/G/H` 的 `u_over_ul`（画 `33.33%` 平衡线）和 `gross_return_mean`，并用淡红色背景高亮 **`rv20 >= 6%` 高波动绞肉机区**。`signal_count=0` 渲染为 `0 样本` 而非错误 `0%`。
- **板块 B**：`liquidity_tier_diagnostics.csv`，拆分为两张子图——`amt_med20` 6 档 vs `raw_close` 5 档，对照 `tier_baseline_upper_rate`、`upper_hit_rate` 与 `u_over_ul`，高亮 **`raw_close < 0.10` 仙股纯噪音档**。

### Tab 5：探索性参数热力图与评分 Top-K（Exploratory Grids）
- **顶部强制醒目黄色警示条**：“以下结果基于全样本探索（`exploratory_in_sample_full_period`），最高格不代表样本外最优参数，严禁直接用于实盘盲目追优。”
- 子切换 1（`VAS`）：固定/下拉筛选 `lookback`、`vr_mode`、`ar_min`、`active_days_min`，展示 `vr_min × z_hkd` 热力图。
- 子切换 2（`PVB`）：下拉筛选 `z_hkd`，展示 `breakout_days × close_pos_min` 热力图。
- 子切换 3（`A2I`）：下拉筛选 `z_hkd`，展示 `range_20_max × persist_5d_min` 热力图。
- 所有热力图支持色阶指标切换：`u_over_ul`（默认）、`barrier_ev_proxy`、`gross_return_mean`、`upper_hit_rate`、`lift_vs_baseline`、`signal_count`。
- 下方展示 `surge_score_topk.csv` 对比图：v1 vs v2 在 Top 10 / 20 / 50 上的 `upper_hit_rate`、`lower_hit_rate`、`u_over_ul` 与 `timeout_rate`（直观揭穿 v1 追高负期望、v2 低波排名倒挂）。

### Tab 6：数据质量与 `raw` vs `tr_verified` 归因（Data Quality）
- 卡片 + 环形图：`tr_verified_status_counts.csv` 展示 `adjusted_qfq`、`stale_raw_on_ex_date`、`missing_sina_factor_for_event`、`no_recorded_events_raw_passthrough` 数量。
- 条形图：`window_coverage_diagnostics.csv` 展示 `5/10/20/40` XHKG 交易日全覆盖率 vs 残缺/空窗行数。
- **核心对照图**：`raw_vs_tr_attribution.csv` 并排对比 `all_common_complete`、`ca_window_20s_posthoc`、`far_from_ca_posthoc` 的 `raw` vs `tr` 毛均收益（直观凸显 CA 窗内 `+22.85%` 假收益被修正至 `+0.93%`）及 `outcome_flip_rate`。
- 表格：`raw_vs_tr_flip_securities.csv` Top 30 翻转证券明细。

### Tab 7：每日实盘监控候选池（Daily Watchlist Screener — **日常盯盘主界面**）
- **数据源切换**：默认读取 `latest_candidates_full_market.csv`（不截断全市场池），右上角可切换 `latest_signals_preview.csv`（v1 Top 50）。
- **顶部时效提示**：醒目显示 `数据截至 {trade_date}（港股收盘后离线扫描，非实时行情；仅作研究监控，非投资建议）`。
- **一键预设筛选 Chips**：
  - `全部候选`
  - `G 主推（新鲜点火）`：`G_HYBRID_FRESH_IGNITION === true`
  - `F 备选（40日清洁突破）`：`F_PVB_40D_CLEAN === true`
  - `D 辅助（底部吸筹）`：`D_A2I_RNG30_P2 === true`
  - `清洁无警示`：`raw_close >= 0.10 && !ca_prev_5s && !is_post_resume && ret_5d <= 0.35 && rv_20_prev < 0.06 && win_cov_20_status === 'full'`
- **高级筛选控件**：板块（`Main Board` / `GEM`）、一手金额上限 `board_lot_notional`、最小 `amount`、最小 `vr20_mean`、最小 `persist_amt_5d`、代码搜索框。
- **逐行自动风险徽章（纯因果判断）**：
  - `ca_prev_5s === true` → 红底徽章 `近5日公司行动`
  - `is_post_resume === true` → 红底徽章 `复牌首日`
  - `raw_close < 0.10` → 橙底徽章 `<0.10仙股噪声`
  - `ret_5d > 0.35` → 橙底徽章 `5日过热`
  - `rv_20_prev >= 0.06` → 橙底徽章 `高波>=6%`
  - `win_cov_20_status !== 'full'` → 灰底徽章 `窗口残缺`
  - `score_is_complete === false` / `score_v2_is_complete === false` → 灰底徽章 `评分缺项`
  - （**严禁**使用 `near_ca_5s_posthoc` 做过滤或实时徽章；如需展示，仅放在折叠明细列中注明“历史事后字段”。）
- **交互增强**：
  - 每行支持勾选自选 + 填写本地盯盘备注（按 `${trade_date}_${stock_code}` 或 `${stock_code}` 持久化在 `localStorage`）。
  - 支持一键「导出勾选标的 CSV」（含代码、收盘价、一手金额、触发规则、风险标签、用户备注）。
  - 表格列默认按 `G → F → D → surge_score_v2` 优先级排序，冻结 `stock_code` 与规则徽章列。

---

## 7. 推荐工程目录与解析模板

```text
hk-quant-dashboard/
├── index.html
├── css/
│   └── style.css
├── js/
│   ├── loader.js        # fetch sample_data + webkitdirectory 本地文件夹解析
│   ├── formatters.js    # 安全类型转换、空值 '—'、百分比/金额/倍数格式化
│   ├── rules.js         # A..H 词典、UI 分级徽章、因果风险检测函数
│   ├── charts.js        # ECharts 各 Tab 图表渲染与 resize 处理
│   └── screener.js      # Tab 7 筛选、排序、localStorage 备注、CSV 导出
├── vendor/              # 可离线内置 papaparse.min.js、echarts.min.js（无外网也可开）
└── sample_data/         # 直接复制自 handoff zip 的 sample_data/ 或 reports/phase2a4_surge_study/
```

**安全 CSV 解析模板（`js/loader.js`）**：

```javascript
const BOOL_COLS = new Set([
  'breakout_10', 'breakout_20', 'breakout_40',
  'ca_prev_5s', 'near_ca_5s_posthoc', 'is_post_resume',
  'score_is_complete', 'score_v2_is_complete', 'embargo_applied',
  'A_VAS_VR20_AMT', 'B_VAS_VR20_AR20_AMT', 'C_PVB_20D', 'D_A2I_RNG30_P2',
  'E_SURGE_SCORE_TOP20', 'F_PVB_40D_CLEAN', 'G_HYBRID_FRESH_IGNITION', 'H_SURGE_SCORE_V2_TOP20',
]);
const STR_COLS = new Set([
  'stock_code', 'trade_date', 'board', 'win_cov_20_status', 'rule',
  'scope', 'scope_note', 'evaluation_scope', 'tier', 'rv20_tier',
  'tr_status', 'slice', 'vr_mode', 'filter', 'score_version',
  'train_start_date', 'train_end_date', 'test_start_date', 'test_end_date',
]);

export function parseCsvText(csvText) {
  const { data } = Papa.parse(csvText, {
    header: true,
    skipEmptyLines: true,
    dynamicTyping: false, // 必须关闭，保留 '00517' 前导零
  });
  return data.map((raw) => {
    const row = {};
    for (const [k, v] of Object.entries(raw)) {
      const s = (v ?? '').trim();
      if (s === '' || s.toLowerCase() === 'nan' || s.toLowerCase() === 'none') {
        row[k] = null;
      } else if (BOOL_COLS.has(k)) {
        row[k] = s.toLowerCase() === 'true';
      } else if (STR_COLS.has(k)) {
        row[k] = s;
      } else {
        const n = Number(s);
        row[k] = Number.isFinite(n) ? n : s;
      }
    }
    return row;
  });
}
```

**本地预览方式**：

```bash
cd hk-quant-dashboard
python3 -m http.server 8080
# 浏览器打开 http://localhost:8080
```

> 若第三方想做到完全离线双击打开（无需 `http.server`），将 `vendor/` 本地图表库内联，并在启动页引导用户直接通过 `<input type="file" webkitdirectory>` 选择本地 `reports/phase2a4_surge_study/` 目录（同时兼容 `http.server` 自动加载 `./sample_data/`）。

---

## 8. 防误导红线与 12 条交付验收清单

交付前请逐项核对以下 12 条：

1. [ ] **代码前导零保护**：`00517`、`00065`、`00762` 等在表格、筛选、导出 CSV 中均为 5 位字符串，无丢失前导零。
2. [ ] **空值零污染**：`rv20_>=10%` 中 `G` 缺失列、`02065` 的 `vr40_mean`/`surge_score_v2` 均渲染为 `—`，未变为 `0` 或 `0.00%`。
3. [ ] **主副指标隔离**：`upper_hit_rate` 与 `upper_hit_any_rate` 明确分开展示，无处把 `upper_hit_any_rate` 标成“暴涨胜率”。
4. [ ] **风险对称披露**：展示 `E`、`F`、`G` 任何策略的 `upper_hit_rate` 时，同屏可见 `lower_hit_rate`、`u_over_ul` 与 `33.33%` 盈亏平衡线。
5. [ ] **象限平衡线正确**：Tab 1 气泡散点图包含 `y = 0.5 * x` 斜线参考基准，并直观区分线上下。
6. [ ] **样本内/外严格隔离**：Tab 5 顶部有不可关闭的黄色 `exploratory_in_sample_full_period` 警告条；Tab 3 明确标注 `fixed_rule_walk_forward_oos` 与 `embargo_applied: false`。
7. [ ] **事后字段禁用警示**：切换到 `ex_ca_resume_posthoc` 有显著事后诊断提示；Tab 7 筛选和徽章只读 `ca_prev_5s`，不用 `near_ca_5s_posthoc`。
8. [ ] **证据边界常驻**：所有 Tab 顶部均可看到“纯毛收益不含成本”“存在退市幸存者偏差”“非实时/非投资建议”。
9. [ ] **无前端重算**：页面中所有指标数字与源 CSV 完全一致（抽查 `G_HYBRID_FRESH_IGNITION` `h=20` `all` 应精确显示 `15.21% / 23.56% / 39.24% / +1.78%`）。
10. [ ] **文件夹动态刷新**：使用 `webkitdirectory` 拖入新目录后，所有 7 个 Tab、日期、行数及最新候选同步刷新且无残留旧数据。
11. [ ] **盯盘工作流可用**：Tab 7 支持一键切 `G 主推` / `清洁无警示`、自动风险徽章、备注保存到 `localStorage` 并可导出勾选 CSV。
12. [ ] **兼容离线与静态托管**：无硬编码绝对路径、无后端 API 依赖；`rv20_tier` 按 `<2% → 2%_4% → 4%_6% → 6%_10% → >=10%` 逻辑顺序渲染。
