# 港股免费零 Key 专属数据架构（Phase 0 & Phase 1）

**更新日期:** 2026-12-22  
**适用分支:** `feature/phase0-phase1-data-engine`  
**核心原则:** 100% 免费、零 API Key、原始观测不可变（Immutable Raw）、全链路溯源（Provenance）、禁止伪造 OHLC 或 `amount = close × volume`。

---

## 1. 五支柱免费数据体系

基于本仓库的开源调研与实盘接口核验，项目不再依赖单一数据源，而是构建了五层互补、零授权成本的港股数据底座：

| 支柱 | 数据源 | 接入模块 | 核心字段 / 能力 | 实测限制与边界 |
|---|---|---|---|---|
| **1. 证券主表与元数据** | HKEX 官方 `ListOfSecurities.xlsx`（新浪列表作兜底） | [`hkex_securities_list`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/providers/hkex_securities.py) | 5 位代码、中英文名、Category、Board（主板/GEM）、Board Lot（每手股数）、ISIN、Currency | 仅当前在市快照（`current_survivors_backfill`），存在幸存者偏差；非 HKD 双币柜台在校验批次中过滤。实测拉取 **17,101** 条证券，含 **2,815** 只 `ordinary_candidate`。 |
| **2. 官方交易日历** | `exchange_calendars` (`XHKG`) | [`calendar.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/calendar.py) | `trading_calendar`（`trade_date`、`session_index`、`prev_trade_date`、`next_trade_date`、`calendar_source`、`is_approximate`） | 当前安装版本权威覆盖范围为 **`2006-12-22` ~ `2027-12-22`**；超出范围时打警告并标记 `calendar_source='approx_mon_fri'`、`is_approximate=True`（或传入 `allow_approx=False` 抛异常），**不得将近似工作日视为权威港交所假日日历**。 |
| **3. 交易所官方真值与滚动归档** | HKEX 公开每日报价单 `d{YYMMDD}e.htm`（主板）与 `GEM/e_G{YYMMDD}.htm`（GEM） | [`hkex_daily_quotations.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/providers/hkex_daily_quotations.py) | **官方 `TRADING SUSPENDED` / `TRADING HALTED` 标志**、前收、名义收盘价、买卖盘口（`bid`/`ask`）、精确成交额与成交股数；从 `<a name = "sales_all">` 解析**真实整手开盘价 `open`** 与 **`D` 前缀碎股成交量 `odd_lot_volume`** | 官方网页仅保留约 **2 个月滚动窗口**（更早日期返回 HTTP 404）。归档使用 `write_bytes(raw_bytes)` 保存原始响应字节，与 `.meta.json` 中的 `sha256` 严格一致；`--force` 若检测到字节变更会保存为 `<stem>__<sha12>.htm` 版本文件并记录 `supersedes`，不覆盖旧归档。2026-12-14 至 2026-12-21 实测仅归档 12 份文件（**102,274** 行、**2,380** 条官方停牌），不构成完整历史官方日 K。 |
| **4. 多源历史日 K** | **主力 A:** Tencent Finance (`newfqkline`)<br>**主力 B:** AKShare / Sina (`klc_kl.js`)<br>**交叉源:** Yahoo Finance v8 Chart JSON<br>**备用:** Eastmoney / TickFlow / Stooq 本地归档 | [`tencent_hk.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/providers/tencent_hk.py)、[`akshare_eastmoney.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/providers/akshare_eastmoney.py)、[`yahoo_hk.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/providers/yahoo_hk.py) | **Tencent:** 完整连续日期序列（含零成交与碎股日），`row[8]` 为万元成交额（×10,000 转港元，精度 `0.01 万港元 = 100 HKD`），`row[7]` 为换手率，`row[6]` 含合股/派息/送转元数据。<br>**Sina:** 精确到 **1 HKD** 的成交额，并保留真实港交所名义收盘价（可能位于 `[low, high]` 之外），但会省略零成交与纯碎股日。<br>**Yahoo:** 独立 OHLCV + `events=div,splits`，`amount` 保持 `NULL`；`< 10000` 必须用 4 位代码（`8218.HK`），`>= 10000` 用 5 位（`80700.HK`）。 | **Tencent** 在极小碎股日（`< 50 HKD`）成交额会四舍五入为 `0.00`，并可能将 `close` 截断回 `[low, high]`。<br>**Yahoo** 在共享云端 IP 上实测触发 `HTTP 429` 限流（适配器仅通过 Mock 测试，尚未完成云端 10 股实时交叉验证）；且拆合股当日存在双重调整 quirk。<br>**Eastmoney / Stooq** 在本云端 VM 实测连接不稳定/超时，仅作降级备用。 |
| **5. 公司行动与复权因子层** | Sina `hfq.js` / `qfq.js` + Tencent `row[6]` + Yahoo `events=div,splits` | [`sina_factors.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/providers/sina_factors.py) + 各日 K 适配器 | 统一写入 `corporate_action_events`（`provider_name`、`ex_date`、`action_type`、`raw_factor`、`split_ratio`、`cash_dividend`、`description`），解析并跳过 Sina `1900-01-01` 虚拟锚点与尾部 `/* ... */` 注释。 | 10 只试点股票实测共采集 **1,937** 条公司行动记录（Sina `hfq_factor`/`qfq_factor` 418 条 + Tencent `bonus_or_rights`/`dividend`/`consolidation`/`notice` 1,519 条）。 |

---

## 2. 数据流与 DuckDB 分层表结构

所有原始响应与标准化数据严格分层，互不覆盖：

```text
HKEX ListOfSecurities.xlsx ─────────► security_master / universe_snapshot
exchange_calendars (XHKG) ──────────► trading_calendar (含 calendar_source, is_approximate)
HKEX Daily Quotations HTML ─────────► data/raw/hkex_daily_quotations/<YYYY>/*.htm (+.meta.json 原始字节 SHA-256)
                                      └─► hkex_official_quotes ─┐
Tencent / Sina / Yahoo / 备用源 ────► data/raw/<provider>/       │
                                      ├─► provider_daily_bars (append-only 版本账本)
                                      │     └─► VIEW: provider_daily_bars_latest
                                      └─► corporate_action_events│        │
                                                                 ▼        ▼
                                                           cross_source_audit
                                                                      │
                                                                      ▼
                                                           canonical_daily_bars (policy_v1, 仅限 HKD)
                                                                      │ (事务性清理范围后同步)
                                                                      ▼
                                                     daily_bars (source='canonical', 含 currency)
                                                                      │
                                                                      ▼
                                          daily_features / forward_labels (按 source + adjustment_type 隔离;
                                                                           build-labels 接入 XHKG session gap)
```

核心新增表与视图（均位于 [`duckdb_store.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/storage/duckdb_store.py)）：

1. **`trading_calendar`**: 主键 `(exchange, trade_date)`，存储交易日索引、前后交易日、`calendar_source` 与 `is_approximate`。
2. **`provider_daily_bars`（append-only 版本账本）+ `provider_daily_bars_latest` 视图**: 主键 `observation_id`（SHA-256）。包含 `version_num`、`content_hash`、`currency`、`raw_file_path`、`raw_file_sha256`、`pulled_at`。**严禁 `DELETE` 或 `UPDATE`**：内容完全相同的重复抓取为 no-op（保留原始 `pulled_at`）；任何上游修订（包括改回旧值）都会追加新的不可变版本记录。对账与最新统计读取 `provider_daily_bars_latest` 视图。支持旧表自动无损迁移。
3. **`hkex_official_quotes`**: 主键 `(trade_date, stock_code)`。区分 `suspended=TRUE` 与活跃零成交（`high/low/open=NULL`、`close=名义收盘价`、保留 `bid`/`ask` 与 `odd_lot_volume`）。
4. **`corporate_action_events`**: 主键 `(provider_name, stock_code, ex_date, action_type)`。汇总 Sina 复权因子、Tencent `row[6]` 事件（含 `每(\d+)股合并为(\d+)股` 合股解析）与 Yahoo 分红拆股事件。
5. **`cross_source_audit`**: 主键 `(stock_code, trade_date)`。记录跨源对账分类（`consistent_active`、`consistent_zero_trade`、`single_provider_only`、`nominal_close_vs_trade_range`、`amount_scale_mismatch`、`odd_lot_or_sub50hkd_rounding`、`confirmed_suspended`、`currency_mismatch_or_non_hkd`、`activity_conflict_zero_vs_positive`、`price_mismatch` 等）及极差指标。
6. **`canonical_daily_bars`**: 主键 `(stock_code, trade_date, adjustment_type)`。按 **`policy_v1`** 挑选研究主线，显式记录 `primary_provider`、`amount_provider`、`selection_reason`、`suspended`、`is_zero_trade`、`is_odd_lot_only`、`nominal_close_outside_hl`。

---

## 3. `policy_v1` 主线选择规则（[`reconcile.py`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/ingestion/reconcile.py)）

对每个 `(stock_code, trade_date)` 组合：

1. **币种严格拦截**: 联合检查 `security_master.currency`、各供应商 `currency` 与 `hkex_official_quotes.currency`。任何非 HKD 或币种冲突记录仅记入 `cross_source_audit`（`currency_mismatch_or_non_hkd`），**严禁进入 `canonical_daily_bars` 与 `daily_bars`**。
2. **停牌判定与旧记录清理**: 仅当 `hkex_official_quotes.suspended = TRUE` 时才标记 `suspended = TRUE`；`save_canonical_bars()` 在同一事务内先按 `purge_scope`（及输入帧全部键值）清理 `canonical_daily_bars` 与 `daily_bars (source='canonical')`，再写入符合条件（非停牌、OHLCV 完整、HKD）的记录，防止活跃转停牌或转为非 HKD 后遗留脏数据。
3. **OHLC 主源优先级**: `hkex_daily_quotations`（仅当存在真实整手 `open/high/low`）→ `akshare_sina`（保留精确成交额与港交所真实名义收盘价）→ `tencent_finance`（补齐零成交与纯碎股交易日）→ `yahoo_finance` → 其余可用源。
4. **成交额补全**: 若主源 `amount` 为空，仅在成交量匹配时从 `_AMOUNT_PROVIDER_ORDER`（`hkex_daily_quotations` → `akshare_sina` → `tencent_finance`）选取；**严禁使用 `close × volume` 合成成交额**。
5. **合法名义收盘价保护**: 港股允许名义收盘价（依据收市时最优买/卖盘）落在日内成交区间 `[low, high]` 之外（实测 `08419` 于 2026-12-16 成交区间为 `0.066`，官方名义收盘为 `0.068`）。`policy_v1` 和 [`audit-bars`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/ingestion/quality.py) 将其单独标为 `nominal_close_outside_hl_rows`，不再与错误 OHLC 混为一谈。

---

## 4. 标准化、标签日历接线与数据安全防护

- **五位代码严格校验**: [`normalize_stock_code`](file:///home/antigravity/bustamamteahira-oss/hk-quant/src/hkrocket/normalization.py) 剥离 `.HK` 后缀与 `^HK` 前缀，拒绝超过 5 位（如 A 股 `600519`）或 `<= 0` 的代码，不再静默截取 `raw[-5:]`。
- **CLI 标签构建接入 XHKG 交易日历**: `hkrocket build-labels` 显式实例化 `HKEXCalendar()`、同步 `trading_calendar` 并传入 `max_entry_session_gap`（配置项 `features.max_entry_session_gap`，默认 `5` 个交易日，支持 `--max-entry-session-gap` 覆盖），且输出日历是否处于权威范围。
- **Parquet 原始元数据安全序列化**: `save_raw_frame()` 会将已独立落盘的大体积/含 `date` 对象的 `raw_payload`、`raw_payloads`、`corporate_actions` 从 Parquet metadata 中剥离，并对其余 attrs 执行 JSON 安全序列化。
- **按 `(source, adjustment_type)` 严格隔离衍生表**: `daily_features` 与 `forward_labels` 均包含 `source` 与 `adjustment_type` 列；`daily_bars` 新增并同步 `currency` 字段。
- **完整交易序列上的连续停摆统计**: `audit-bars` 在过滤任何 flag 之前先在完整交易日序列上计算 `max_possible_fill_run_len`。

---

## 5. 日常零成本运维命令

> **重要提示：** 由于港交所公开每日报价单仅保留约 2 个月滚动窗口，建议每周或每交易日收盘后运行一次 `sync-hkex-quotations` 以永久留存官方真值原始字节 HTML 与 SHA-256 校验元数据。

```bash
# 1. 更新当前证券主表
hkrocket sync-universe

# 2. 归档近 7 日 HKEX 主板与 GEM 官方每日报价单（永久留存 data/raw/hkex_daily_quotations/）
hkrocket sync-hkex-quotations --start 2026-12-14 --end 2026-12-21

# 3. 回补多源历史日 K（append-only 版本账本写入 provider_daily_bars）
hkrocket backfill-bars --source tencent --start 2024-01-01 --end 2026-12-21 --codes-file reports/pilot_cross_source.csv --force --retry-failed
hkrocket backfill-bars --source sina    --start 2024-01-01 --end 2026-12-21 --codes-file reports/pilot_cross_source.csv --force --retry-failed
# 在非云端限流 IP 环境下可补充 Yahoo 独立交叉验证：
hkrocket backfill-bars --source yahoo   --start 2024-01-01 --end 2026-12-21 --codes-file reports/pilot_cross_source.csv --force --retry-failed

# 4. 同步新浪复权因子序列（hfq.js / qfq.js）
hkrocket sync-factors --codes-file reports/pilot_cross_source.csv

# 5. 交叉对账并构建 canonical 主线（严格剔除非 HKD / 币种冲突，并清理过期研究 bar）
hkrocket reconcile-bars --codes-file reports/pilot_cross_source.csv --start 2024-01-01 --end 2026-12-21 --build-canonical

# 6. 审计、特征、前瞻标签（启用 XHKG session gap）与描述性事件研究
hkrocket audit-bars --source canonical --codes-file reports/pilot_cross_source.csv
hkrocket build-features --source canonical
hkrocket build-labels --source canonical --horizons 10,20,30 --max-entry-session-gap 5
hkrocket event-study --source canonical --horizon 20
hkrocket scan --source canonical
hkrocket status
```

离线重放已归档的 HKEX 每日报价单 HTML（按原始 ISO-8859-1 字节解码）：

```bash
hkrocket sync-hkex-quotations --from-dir data/raw/hkex_daily_quotations --boards main,gem
```
