# 案例研究：08218 跨源对账与 10 只港股实盘试点报告

**验证日期:** 2026-12-22  
**研究分支:** `feature/phase0-phase1-data-engine`  
**核心标的:** `08218`（ECHO INT HOLD / 毅高国际控股，GEM，HKD，每手 `12,000` 股）及 10 只港股试点集  
**复现范围:** `2024-01-01` 至 `2026-12-21`（另加 `08218` 在 `2020-07-15` 至 `2020-08-20` 的合股窗口）

---

## 1. 试点样本与复现命令

试点集 `reports/pilot_cross_source.csv` 包含 10 只 HKD `ordinary_candidate` 证券（6 只指定重点核查标的 + 4 只从 `prepare-validation-batch --size 50 --seed 20261222` 选取的样本）：

- **重点核查 (6 只):** `08218`（GEM）、`08419`（GEM）、`03395`（主板）、`00004`（主板）、`00005`（主板）、`00700`（主板）
- **抽样补充 (4 只):** `00021`（主板）、`00058`（主板）、`08041`（GEM）、`08191`（GEM）

复现命令：

```bash
.venv/bin/hkrocket sync-universe
.venv/bin/hkrocket sync-hkex-quotations --start 2026-12-14 --end 2026-12-21
.venv/bin/hkrocket backfill-bars --source tencent --start 2024-01-01 --end 2026-12-21 --codes-file reports/pilot_cross_source.csv --force --retry-failed
.venv/bin/hkrocket backfill-bars --source sina    --start 2024-01-01 --end 2026-12-21 --codes-file reports/pilot_cross_source.csv --force --retry-failed
.venv/bin/hkrocket backfill-bars --source yahoo   --start 2024-01-01 --end 2026-12-21 --codes-file reports/pilot_cross_source.csv --force --retry-failed
.venv/bin/hkrocket backfill-bars --source tencent --start 2020-07-15 --end 2020-08-20 --codes-file reports/pilot_08218_2020.csv --force --retry-failed
.venv/bin/hkrocket sync-factors --codes-file reports/pilot_cross_source.csv
.venv/bin/hkrocket reconcile-bars --codes-file reports/pilot_cross_source.csv --start 2024-01-01 --end 2026-12-21 --build-canonical
.venv/bin/hkrocket audit-bars --source tencent --codes-file reports/pilot_cross_source.csv
.venv/bin/hkrocket audit-bars --source canonical --codes-file reports/pilot_cross_source.csv
```

> **验证与复现边界说明：**  
> 1. **Yahoo Finance 实测状态:** 在本次云端 VM 共享出口 IP 上，`query1.finance.yahoo.com` 与 `query2.finance.yahoo.com` 均返回 `HTTP 429 Too Many Requests`（无 `Retry-After`）。`YahooFinanceProvider` 按设计触发 `RateLimitError` 熔断（`status='rate_limited'`，未产生重试风暴）。因此 Yahoo 目前仅通过**适配器与 Mock 单元测试**，**并未完成 10 股实时数据交叉验证**；本轮自动化实盘对账仅由 **HKEX 官方每日报价单（6 个交易日/12 份文件，非完整历史）+ Tencent Finance + AKShare/Sina** 完成。  
> 2. **本地产物未提交 Git:** DuckDB 数据库、原始 HTML/JSON/Parquet、试点 CSV 与报告文件均在 `.gitignore` 中排除；以下数值为本机实测记录，需在可用网络下重跑命令复现（受上游接口及 HKEX ~2 个月滚动窗口限制）。

---

## 2. 整体试点对账结果（7,184 条证券-交易日，本机实测记录）

| 源 / 层 | 行数 | 覆盖证券 | 日期范围 | 备注 |
|---|---:|---:|---|---|
| `hkex_daily_quotations` | 102,274 | 17,473 | `2026-12-14` ~ `2026-12-21` | 12 份官方 HTML（主板+GEM），含 `2,380` 条官方停牌记录；**不构成完整历史官方日 K** |
| `tencent_finance` | 7,211 | 10 | `2020-07-15` ~ `2026-12-21` | `2024-01-02` 起 7,184 行 + `08218` 2020 合股窗口 27 行 |
| `akshare_sina` | 4,942 | 10 | `2024-01-02` ~ `2026-12-21` | 省略零成交与纯碎股交易日 |
| `canonical` (`policy_v1`) | 7,184 | 10 | `2024-01-02` ~ `2026-12-21` | `amount_coverage = 100%`，`non_session_rows = 0` |
| `corporate_action_events` | 1,937 | 10 | — | Sina 因子 418 条（hfq 209 + qfq 209）+ Tencent 事件 1,519 条 |

`cross_source_audit` 分类汇总（`2024-01-02` ~ `2026-12-21`）：

| 分类 (`conflict_type`) | 行数 | 占比 | 最大收盘价相对差 | 原因解释 |
|---|---:|---:|---:|---|
| `consistent_active` | 4,686 | 65.23% | `7.79e-08` | 双源收盘价与成交量/额高度一致 |
| `single_provider_only` | 2,221 | 30.92% | `0.0` | 主要为 Tencent 保留而 Sina 省略的零成交/纯碎股交易日 |
| `nominal_close_vs_trade_range` | 142 | 1.98% | `0.0` | 港交所名义收盘价位于日内成交区间外；Sina 保留真值，Tencent 将 `high`/`low` 截断包含 `close` |
| `amount_scale_mismatch` | 111 | 1.55% | `0.0` | **111/111 全部在 `<= 50 HKD`（含 IEEE-754 浮点误差）内**，系 Tencent `0.01 万港元` 四舍五入量子所致 |
| `consistent_zero_trade` | 24 | 0.33% | `0.0` | 双源均确认为零成交 |
| `activity_conflict_zero_vs_positive` | **0** | **0.00%** | — | **Tencent 与 Sina 之间零起真实整手成交有无冲突** |

按证券拆分明细：

| 代码 | `consistent_active` | `single_provider_only` | `nominal_close_vs_trade_range` | `amount_scale_mismatch` | `consistent_zero_trade` |
|---|---:|---:|---:|---:|---:|
| `00004` | 732 | 0 | 0 | 0 | 0 |
| `00005` | 732 | 0 | 0 | 0 | 0 |
| `00700` | 732 | 0 | 0 | 0 | 0 |
| `08041` | 724 | 1 | 7 | 0 | 0 |
| `08191` | 446 | 175 | 20 | 20 | 1 |
| `00021` | 408 | 253 | 34 | 33 | 4 |
| `00058` | 344 | 336 | 27 | 4 | 5 |
| `03395` | 347 | 319 | 27 | 24 | 3 |
| `08419` | 151 | 543 | 13 | 21 | 4 |
| `08218` | 70 | 594 | 14 | 9 | 7 |

---

## 3. 核查结果与未决边界

### 核查一：所谓“08218 连续 86 天疑似价格填充（2025-12-05 ~ 2026-05-06）”

**准确结论：旧的“连续 86 天”属于统计口径错误；但 86 个疑似无成交日仍然存在，且与雪球（Xueqiu）报告的成交额冲突尚未完成独立验证。**

在 `2025-12-05` 至 `2026-05-06` 的 **99 个 XHKG 官方交易日**内：
- `possible_price_fill = True` 的行数恰为 **86 行**（Tencent 报零成交且 Sina 省略该 86 日）；
- 但同时存在 **13 个正成交量活跃交易日**，且 Tencent 与 Sina 在全部 13 天完全一致！

`2025-12-01` ~ `2026-05-15` 期间全部正成交日对照（共 16 天，其中 `2025-12-05` ~ `2026-05-06` 内占 **13 天**）：

| 交易日 | Tencent 收盘 | Tencent 量 | Tencent 额 (HKD) | Sina 收盘 | Sina 量 | Sina 额 (HKD) |
|---|---:|---:|---:|---:|---:|---:|
| `2025-12-04` | 0.118 | 400 | 0.0 | NaN | NaN | NaN |
| `2025-12-19` | 0.116 | 24,000 | 2,800.0 | 0.116 | 24,000 | 2,784.0 |
| `2025-12-29` | 0.113 | 24,000 | 2,700.0 | 0.113 | 24,000 | 2,736.0 |
| `2026-01-20` | 0.106 | 64,400 | 7,000.0 | 0.106 | 64,400 | 6,954.0 |
| `2026-01-26` | 0.095 | 12,600 | 1,200.0 | 0.095 | 12,600 | 1,188.0 |
| `2026-01-27` | 0.100 | 180,000 | 18,200.0 | 0.100 | 180,000 | 18,156.0 |
| `2026-03-17` | 0.198 | 750,800 | 158,700.0 | 0.198 | 750,800 | 158,680.0 |
| `2026-03-18` | 0.150 | 72,000 | 11,500.0 | 0.150 | 72,000 | 11,460.0 |
| `2026-03-19` | 0.125 | 60,000 | 7,900.0 | 0.125 | 60,000 | 7,872.0 |
| `2026-03-20` | 0.114 | 132,000 | 15,000.0 | 0.114 | 132,000 | 15,048.0 |
| `2026-03-25` | 0.110 | 12,000 | 1,300.0 | 0.110 | 12,000 | 1,320.0 |
| `2026-04-16` | 0.138 | 660,000 | 113,000.0 | 0.138 | 660,000 | 112,956.0 |
| `2026-04-17` | 0.168 | 444,000 | 74,100.0 | 0.168 | 444,000 | 74,064.0 |
| `2026-04-20` | 0.165 | 29,800 | 4,800.0 | 0.165 | 29,800 | 4,773.0 |
| `2026-05-11` | 0.130 | 47,000 | 6,200.0 | 0.130 | 47,000 | 6,185.0 |
| `2026-05-12` | 0.103 | 288,000 | 30,900.0 | 0.103 | 288,000 | 30,936.0 |

`PROJECT_HANDOFF.md` 旧统计之所以得出“连续 86 行”，是因为它直接在**已经 SQL 过滤掉正成交日的 `bar_quality_flags_*.csv`** 上按相邻行分组，把多段不相连的无成交期拼接在了一起。  
在完整未过滤的 `08218` 序列（2024-01-01 ~ 2026-12-21）上，真正最长的连续 `possible_price_fill` 区间仅为 **37 个交易日**（`2024-10-24` ~ `2024-12-13`），其次为 31 日（`2025-05-12` ~ `2025-06-23` 与 `2026-01-28` ~ `2026-03-16`）。

> **尚未解决的边界：** 旧交接文档记载用户曾在雪球页面观察到该区间“每天都有成交额”。由于目前**没有可机读的雪球逐日导出**，本报告**并未**完成雪球 vs Tencent/Sina 的程序化逐日对齐，因此**不能宣称雪球跨源冲突已经解决**。待获取雪球导出文件或该区间的第三方历史报价后需继续核验这 86 个日期。

---

### 核查二：Tencent 中 `amount_suspect_zero`（`volume > 0 AND amount == 0`）成因

**结论：在 10 股试点全部 14 条记录中，均系超小额碎股成交被 Tencent `0.01 万港元`（100 HKD）精度四舍五入为 `0.00` 所致。**

整个 10 股试点 3 年间共出现 **14 条** `amount_suspect_zero`（**100% 为低于每手股数的碎股交易**，且 Sina 全部未收录这些纯碎股日）：

| 代码 | 每手股数 | 交易日 | 收盘 | 成交股数 | 估算名义额 (HKD) | Tencent 额 | Sina 额 |
|---|---:|---|---:|---:|---:|---:|---:|
| `00021` | 5,000 | `2026-08-03` | 0.064 | 300 | 19.20 | 0.0 | NaN |
| `00058` | 20,000 | `2024-02-19` | 0.069 | 200 | 13.80 | 0.0 | NaN |
| `00058` | 20,000 | `2024-06-28` | 0.071 | 80 | 5.68 | 0.0 | NaN |
| `00058` | 20,000 | `2024-07-09` | 0.071 | 40 | 2.84 | 0.0 | NaN |
| `00058` | 20,000 | `2024-09-02` | 0.051 | 800 | 40.80 | 0.0 | NaN |
| `00058` | 20,000 | `2025-03-10` | 0.255 | 200 | 51.00 | 0.0 | NaN |
| `00058` | 20,000 | `2025-11-19` | 0.160 | 240 | 38.40 | 0.0 | NaN |
| `00058` | 20,000 | `2026-02-20` | 0.190 | 200 | 38.00 | 0.0 | NaN |
| `00058` | 20,000 | `2026-06-03` | 0.250 | 100 | 25.00 | 0.0 | NaN |
| `00058` | 20,000 | `2026-12-01` | 0.199 | 40 | 7.96 | 0.0 | NaN |
| `08218` | 12,000 | `2025-04-08` | 0.085 | 44 | 3.74 | 0.0 | NaN |
| `08218` | 12,000 | `2025-09-04` | 0.070 | 600 | 42.00 | 0.0 | NaN |
| `08218` | 12,000 | `2025-12-04` | 0.118 | 400 | 47.20 | 0.0 | NaN |
| `08218` | 12,000 | `2026-05-22` | 0.110 | 200 | 22.00 | 0.0 | NaN |

此外，交叉对账中 **111/111** 条 `amount_scale_mismatch` 的最大绝对差值恰好为 **`50.0 HKD`**（例如 `00021` 于 `2025-06-02`：Sina 精确成交额 `550.0 HKD`，Tencent 四舍五入为 `0.06 万港元 = 600.0 HKD`），从数学上证明了 Tencent 成交额的真实单位就是 `10,000 HKD` 保留 2 位小数。

---

### 核查三：港交所名义收盘价（Nominal Close）与三源逐字对照

**结论：Sina 与 HKEX 官方报价单逐位一致；Tencent 会截断 `high`/`low` 以强制满足 `low <= close <= high`，并对 `amount` 取整。**

以 `08419` 在 `2026-12-15` ~ `2026-12-17` 的三源实测为例：

| 交易日 | 数据源 | `open` | `high` | `low` | `close` | `volume` | `amount (HKD)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `2026-12-15` | `hkex_daily_quotations` | 0.072 | 0.076 | 0.064 | 0.073 | 25,000 | **1,785.0** |
| `2026-12-15` | `akshare_sina` | 0.072 | 0.076 | 0.064 | 0.073 | 25,000 | **1,785.0** |
| `2026-12-15` | `tencent_finance` | 0.072 | 0.076 | 0.064 | 0.073 | 25,000 | 1,800.0 |
| `2026-12-16` | **`hkex_daily_quotations`** | **0.066** | **0.066** | **0.066** | **0.068** | **25,000** | **1,650.0** |
| `2026-12-16` | **`akshare_sina`** | **0.066** | **0.066** | **0.066** | **0.068** | **25,000** | **1,650.0** |
| `2026-12-16` | `tencent_finance` | 0.066 | *0.068* | 0.066 | 0.068 | 25,000 | *1,700.0* |
| `2026-12-17` | `hkex_daily_quotations` | 0.068 | 0.068 | 0.063 | 0.064 | 35,000 | **2,355.0** |
| `2026-12-17` | `akshare_sina` | 0.068 | 0.068 | 0.063 | 0.064 | 35,000 | **2,355.0** |
| `2026-12-17` | `tencent_finance` | 0.068 | 0.068 | 0.063 | 0.064 | 35,000 | 2,400.0 |

`2026-12-16` 当日 `08419` 官方买一挂单 `bid = 0.068`，25,000 股全部成交在 `0.066`（`25,000 × 0.066 = 1,650.0 HKD`），港交所按名义价规则发布收盘 `0.068`（高于 `high = 0.066`）。这同时解释了为何 `canonical` 审计出现 **162 行 `nominal_close_outside_hl_rows`**（且 100% 与 `invalid_ohlc_rows` 重合）——这是**正确保留交易所微观结构真值**的表现，而非数据损坏。

---

### 核查四：HKEX 官方 GEM 报价单对停牌与活跃零成交的权威区分

`2026-12-14` ~ `2026-12-21` 连续 6 个交易日的 HKEX 官方记录证明：

| 代码 | 交易日 | `suspended` | `prev_close` | `open/high/low` | `close` | `bid` | `volume` | 判定 |
|---|---|---|---:|---|---:|---:|---:|---|
| `08052` | `2026-12-14..21` | **`True`** | `NULL` | `NULL` | `NULL` | `NULL` | 0 | **官方确认停牌**（`TRADING SUSPENDED`） |
| `08218` | `2026-12-14..21` | **`False`** | `0.070` | `NULL` | `0.070` | `0.066` | 0 | **活跃但无成交**（有买一挂单 `0.066`） |

`tencent_finance` 在同期把 `08218` 的 `open/high/low/close` 全部填成 `0.070`，因此**不能仅凭零成交或价格不变判断停牌**；必须依赖 `hkex_official_quotes.suspended`。

---

### 核查五：`08218` 2020-08-03「20 合 1」合股事件跨源核验

`corporate_action_events` 与原始未复权价格互相印证：

| 数据源 | 除权/生效日 | `action_type` | `raw_factor` | `split_ratio` | 说明 |
|---|---|---|---:|---:|---|
| `sina_finance` | `2015-07-15` | `hfq_factor` | 4.0 | 4.00 | `prev=1.0` |
| `sina_finance` | `2015-07-15` | `qfq_factor` | 20.0 | 20.00 | `prev=1.0` |
| `tencent_finance` | `2015-07-15` | `notice` | — | — | `每1股拆分成4股` |
| `sina_finance` | **`2020-08-03`** | **`hfq_factor`** | **0.2** | **0.05** | `prev=4.0`（`0.2 / 4.0 = 0.05`） |
| `sina_finance` | **`2020-08-03`** | **`qfq_factor`** | **1.0** | **0.05** | `prev=20.0`（`1.0 / 20.0 = 0.05`） |
| `tencent_finance` | **`2020-08-03`** | **`consolidation`** | — | **0.05** | `每20股合并为1股` |

Tencent 原始未复权价格序列：`2020-07-31` 收盘 `0.027`（80,000 股）→ **`2020-08-03` 收盘 `0.540`（恰好 20×，200 股）** → `2020-08-04` 收盘 `0.420` → `2020-08-05` 收盘 `0.400`。  
（附注：前期直连探测 Yahoo Finance 时，`2020-08-03` 当日被 Yahoo 错误双重调整为 `0.027`，而 `2020-07-31` 为 `0.54`、`2020-08-05` 为 `0.40`；因此后续构建复权序列必须以 Sina `hfq.js` + Tencent `row[6]` / HKEX 官方公告为主基准。）

---

## 4. 下游研究管线闭环验证

在 `canonical/raw`（`policy_v1`）口径下，完整研究管线已跑通并完成第三轮外部审计加固（`policy_version` 贯通 `daily_bars` / `daily_features` / `forward_labels` / `audit-bars` / `event-study` / `scan`，`reconcile-bars` 与 `build-labels` 严格拒绝非 `XHKG` 交易日，`build-labels` 与 `event-study` 默认强制 `min_window_coverage=1.0`，`event-study` 使用完整 `XHKG` 官方日历计算 cooldown）：
- `daily_features`: **7,184** 行（10 只证券，`policy_version='policy_v1'`，0 空值）
- `forward_labels`: **21,552** 行（`window_mode='xhkg_sessions'`，`window_span_sessions` 严格等于 `horizon`，`policy_version='policy_v1'`，0 空值）：
  - `horizon=10`: `complete_raw_unadjusted=4,954`（`window_coverage_status='full'`, 严格 `10/10`），`incomplete_window_coverage=21`（`sparse`, `5..9` 条 / `0.500..0.900`），`suspended_or_gap_window=4`，`suspended_or_gap_entry=3`，`insufficient_future_window=100`
  - `horizon=20`: `complete_raw_unadjusted=4,856`（`full`, 严格 `20/20`），`incomplete_window_coverage=31`（`sparse`, `15..19` 条 / `0.750..0.950`），`suspended_or_gap_window=17`，`suspended_or_gap_entry=3`，`insufficient_future_window=200`
  - `horizon=30`: `complete_raw_unadjusted=4,771`（`full`, 严格 `30/30`），`incomplete_window_coverage=47`（`sparse`, `26..29` 条 / `0.867..0.967`），`suspended_or_gap_window=25`，`suspended_or_gap_entry=3`，`insufficient_future_window=300`
- `event-study --source canonical --policy-version policy_v1 --horizon 20`: 输出 `reports/event_study_latest.csv` 与 `.md`（9 组阈值配置，显式记录 `policy_v1`、`min_window_coverage=100.00%`、`Cooldown calendar: exchange_calendars:XHKG`）
- `scan --source canonical --policy-version policy_v1`: 输出 `reports/daily_candidates_latest.csv`（最新日无满足默认阈值候选，正常导出 0 行表头）
- 本轮试点 7,184 行对账结果与前轮一致：`skipped_non_hkd=0`、`skipped_non_session=0`、新增 `amount_conflict_zero_vs_positive` 为 **0**（14 条 `amount_suspect_zero` 均为 `< 100 HKD` 单源碎股日）。
