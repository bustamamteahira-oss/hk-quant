# HK Microcap Rocket Hunter

港股小盘股事件驱动量化研究工具。v0.1 重点解决免费日线数据入库、量价特征、未来 MFE/MAE 标签和放量事件统计。不连接券商、不下单、不承诺收益。

> **数据口径声明**：默认股票池来自当前在市证券清单，再向前回补其可获得的历史数据，universe mode 为 current survivors backfill。它不是包含所有历史退市证券的点时股票池，存在幸存者偏差。第一版标签使用未复权 OHLC，尚未处理完整公司行动；结果只能用于探索，不可当作真实可执行回测。

## 功能

- HKEX 官方当前证券清单 + `XHKG` 官方交易日历（`exchange_calendars`）+ HKEX 公开每日报价单 HTML 滚动归档（区分官方停牌与活跃零成交，提取真实整手开盘价与碎股成交量）。
- 多源不可变历史日 K：Tencent Finance + AKShare/Sina + Yahoo Finance v8（4/5 位 `.HK` 规则）+ 备用 Eastmoney/TickFlow/Stooq；配合 Sina `hfq.js`/`qfq.js` 与 Tencent `row[6]` 公司行动因子层。
- 跨源对账引擎（`cross_source_audit`）与版本化主线选择策略（`canonical_daily_bars`, `policy_v1`）。
- 原始响应按 JSON/Parquet 安全留档，标准化数据写入 DuckDB，衍生特征/标签按 `(source, adjustment_type)` 隔离。
- 严格五位证券代码校验、简繁体证券类型提示、非 HKD 柜台保护、限流熔断与断点续跑。
- 完整交易序列上的数据质量审计（区分 `nominal_close_outside_hl` 与异常 OHLC，以及准确的无断层 `max_possible_fill_run_len`）。
- 量价特征、次日开盘入场 10/20/30 日 MFE/MAE 标签与描述性放量事件统计。
- 可选 Stooq 本地历史归档、TickFlow SDK、369 API 与 Webb-site 离线导入 adapter。

## 安装

建议 Python 3.11（支持 Python 3.10+）。

\`\`\`bash
git clone https://github.com/bustamamteahira-oss/hk-quant.git
cd hk-quant
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
# 可选：启用 TickFlow 无 Key 历史日 K 备用源
pip install -e ".[dev,tickflow]"
\`\`\`

## 首次运行

先获取当前证券清单，再用 5 只证券做 smoke test：

\`\`\`bash
hkrocket sync-universe
hkrocket backfill-bars --start 2000-01-01 --limit 5
hkrocket status
hkrocket audit-bars
\`\`\`

检查数据质量报告后再回补整个当前证券池：

\`\`\`bash
hkrocket backfill-bars --start 2000-01-01
hkrocket audit-bars
hkrocket build-features
hkrocket build-labels --horizons 10,20,30
hkrocket event-study --horizon 20
hkrocket scan --min-amount-ratio 2 --min-return-1d 0.03
hkrocket status
\`\`\`

可以使用 \`python -m hkrocket.cli\` 代替 \`hkrocket\`。

## CLI

| 命令 | 用途 |
|---|---|
| `sync-universe` | 获取当期 HKEX 官方证券清单快照（含 Category/Board/Board Lot/ISIN/Currency） |
| `sync-hkex-quotations` | 下载或离线重放（`--from-dir`，按 `.meta.json` `retrieved_at` 顺序）HKEX 主板与 GEM 每日报价单 HTML，留存原始字节 SHA-256 与带 UTC 时间戳的修订版本 |
| `sync-factors` | 同步新浪港股复权因子序列（`hfq.js` / `qfq.js`）至 `corporate_action_events` |
| `prepare-validation-batch` | 生成可复现、按板块分层的普通股验证清单 CSV |
| `backfill-bars` | 历史日 K 回补，支持断点续跑、`--codes-file`、`--allow-unlisted`、`--force`、`--retry-failed` |
| `update-daily` | 更新当前股票池和最近日 K |
| `reconcile-bars` | 对 `provider_daily_bars` 执行跨源对账（按 `adjustment_type` 隔离），可选 `--build-canonical` 与 `--policy-version` 构建版本化研究主线 |
| `audit-bars` | 基于 `XHKG` 官方交易日历输出数据覆盖、质量标记、名义收盘价偏离与最大连续疑似填充时长（支持 `--policy-version`） |
| `build-features` | 按 `(source, adjustment_type, policy_version)` 隔离生成量价特征 |
| `build-labels` | 按 `(source, adjustment_type, policy_version)` 隔离生成前瞻 MFE/MAE 标签（严格按 `XHKG` 固定交易日窗口切片，`window_mode='xhkg_sessions'`，默认 `--min-window-coverage 1.0`，支持 `--max-entry-session-gap`） |
| `event-study --horizon N` | 统计指定 N 日标签与数据源的放量异动条件（cooldown 直接使用 `XHKG` 官方日历，支持 `--policy-version` 与 `--min-window-coverage`） |
| `scan` | 导出指定数据源最新交易日的规则型候选 CSV（支持 `--policy-version`，不是模型概率） |
| `status` | 查看本地库各层表（含版本账本 `provider_daily_bars`、官方报价单、公司行动、跨源对账、`canonical` 与 `policy_version`）覆盖状态 |
| `import-webbsite-registry --file PATH` | 导入用户提供的 Webb-site stockListings CSV（先用 `--dry-run`） |
| `import-webbsite-quotes --file PATH --issue-id ID` | 导入单只历史证券的 Webb-site 日线 CSV（不含开盘价） |

所有数据命令接受 `--source auto`、`canonical`、`tencent`、`yahoo`、`sina`、`eastmoney`、`tickflow`、`stooq`、`369`，也兼容 provider 全名。`auto` 模式按 Sina → Eastmoney → TickFlow → Tencent 顺序回退；**推荐研究工作流为独立回补 `tencent` + `sina`（及可用网络下的 `yahoo`）+ `sync-hkex-quotations` + `sync-factors` 后，运行 `reconcile-bars --build-canonical` 并基于 `--source canonical` 开展特征与标签计算**。TickFlow 是可选依赖；Stooq 只读取本地归档。

`sync-universe` 默认下载 HKEX 官方当前证券清单；如官方表格不可用，则退回 Sina 当前证券列表。HKEX 表格里出现的 Category、Board、Board Lot、ISIN、Currency 字段会保留。

`auto` 模式的逻辑来源记为 `hk_auto`，实际 provider 记录在 `daily_bars.provider_used`，同时所有单源观测会自动追加到 append-only 版本账本 `provider_daily_bars`（配合 `provider_daily_bars_latest` 视图查询最新观测；标准化值或 `raw_file_sha256` 任一变化都会追加新版本）。币种检查为 **fail-closed**：非 HKD、未知（`NULL`/空/`UNKNOWN`）、币种冲突以及**非 `XHKG` 交易日（`non_session_date`）**记录均严禁进入 `canonical_daily_bars` 与 `daily_bars`；`cross_source_audit` 按 `(stock_code, trade_date, adjustment_type)` 隔离，`canonical_daily_bars` 按 `(stock_code, trade_date, adjustment_type, policy_version)` 隔离并保留 `primary_observation_id`/`amount_observation_id`，且 `policy_version` 已贯通至 `daily_bars`、`daily_features`、`forward_labels`、`event-study` 与 `scan`（非 `canonical` 源使用 `''`）。重算时即便标的缺失或为空也会事务性清理该 `policy_version` 范围内过期研究 bar。遇到 403/429 或明确限流时，该 provider 在本次批处理中熔断（Yahoo 在共享云端 IP 实测会返回 HTTP 429 并立即熔断），不会继续重试。

配置 `provider.adjustment` 可选择 provider 支持的价格口径。空字符串在库中统一记为 `raw`；`daily_features` 与 `forward_labels` 按 `(source, adjustment_type, policy_version)` 严格隔离。369 adapter 仅支持 `raw`。

可以通过 `HKROCKET_DATA_DIR` 一次性迁移数据库、raw 和 reports 默认目录；也可以分别设置 `HKROCKET_DB_PATH`、`HKROCKET_RAW_DIR`、`HKROCKET_REPORTS_DIR`。

## 目录结构

```text
config/                 YAML 配置
src/hkrocket/           Python 源码
data/raw/               原始 provider 响应及 HKEX 原始字节 HTML 归档（本地保存，不提交 Git）
data/research.duckdb    DuckDB 分析库（本地保存，不提交 Git）
reports/                数据质量、跨源对账、回补进度、事件研究报告（本地保存，不提交 Git）
docs/                   免费数据架构、08218 案例研究与数据方法文档
tests/                  单元与集成测试
```

核心表/视图：`security_master`、`universe_snapshot`、`trading_calendar`、`daily_bars`、`provider_daily_bars`（append-only）、`provider_daily_bars_latest`、`hkex_official_quotes`、`corporate_action_events`、`cross_source_audit`、`canonical_daily_bars`、`ingestion_state`、`daily_features`、`forward_labels`。

## 时间与标签定义

- 信号：交易日 `t` 收盘后。
- 入场：下一条观测日线的开盘价，且入场日有正成交量。
- 交易日历已接入 `exchange_calendars`（`XHKG`），写入 `trading_calendar`（含全局稳定 `session_index`、真实边界 `prev_trade_date`/`next_trade_date`、`calendar_source`、`is_approximate`）；当前版本权威覆盖 **`2006-12-22` ~ `2027-12-22`**，范围外明确标记为 `approx_mon_fri`。审计在完整未过滤序列上计算 `max_possible_fill_run_len`。
- `hkrocket build-labels` 默认接入 `XHKG` 交易日历并严格按固定交易日窗口 `[entry_session, entry_session + horizon - 1]` 切片（`window_mode='xhkg_sessions'`，拒绝非交易日与重复日期，同时记录 `window_end_date`、`window_obs_count`、`window_span_sessions`、`window_coverage_ratio` 与 `window_coverage_status`）。配置项 `features.max_entry_session_gap` 默认 `5`（支持 `--max-entry-session-gap` 覆盖），`features.min_window_coverage` 默认 **`1.0`**（支持 `--min-window-coverage` 覆盖）；窗口已走完但观测覆盖率不足时标为 `incomplete_window_coverage`（`mfe`/`mae` 留空），不得混入 `complete_*`。`event-study` 同样按 `min_window_coverage` 过滤并使用完整 `XHKG` 日历计算 cooldown。无日历直接调用函数时回退为按后续观测条数计算（`window_mode='observations'`）。
- `MFE_N = max(high[entry_session : entry_session + N - 1]) / entry_open - 1`。
- `MAE_N = min(low[entry_session : entry_session + N - 1]) / entry_open - 1`。
- 未完成的未来窗口标记为 `insufficient_future_window`，不误记为负样本。
- 成交额/成交量历史均线排除当日；3日异动以紧邻但不重叠的此前20日作为基准。

## 网页工作台（免命令行）

```bash
# macOS 可直接双击根目录 start_workbench.command
hkrocket serve --host 127.0.0.1 --port 8080 --open
```

仅绑定 `127.0.0.1`，集成 8 个研究与运维模块（数据拉取、对账复权、Parquet 导出、Phase 2A-5 研究与真嵌套验证、秒级收盘扫描、自动纸面台账与人工盘口观察）。详见 [网页工作台说明](docs/WEB_WORKBENCH.md)。

## 测试

```bash
ruff check src tests
pytest
```

## 当前限制

1. Tencent、Sina、Yahoo、Eastmoney、TickFlow 都是公开接口，没有交易所级 SLA；Yahoo 在共享云端 IP 下可能触发 HTTP 429 限流。
2. HKEX 公开每日报价单仅保留约 2 个月滚动窗口，需要定期运行 `sync-hkex-quotations` 归档以留存官方停牌、盘口与碎股真值。
3. 当前默认股票池仍来自 HKEX 当前证券清单，回补模式有幸存者偏差。Webb-site 离线导入命令已就绪，但尚未接入全量历史退市行情并完成 `issueID` 级面板拼接。
4. Tencent 的 `amount` 字段单位为 `10,000 HKD`（两位小数，精度 `±50 HKD`）；在极小碎股成交（`< 50 HKD`）时会四舍五入为 `0.00`，并可能将 `close` 截断进 `[low, high]`。Sina 提供精确到 `1 HKD` 的成交额并保留真实名义收盘价，但会省略零成交与纯碎股日。Yahoo 不提供港币成交额，`amount` 保留 `NULL`。严禁以 `close × volume` 合成成交额。
5. 复权因子已接入 `corporate_action_events`（Sina `hfq.js`/`qfq.js` + Tencent `row[6]`），但尚未将其全量应用生成复权/全收益标签序列。
6. MFE/MAE 是路径机会指标，不是保证能按目标价成交的利润；未建模价差、滑点、先触止盈还是先触止损（Phase 2 待引入 Triple-Barrier 与 `MFE-first`/`MAE-first` 判定）。
7. `update-daily` 面向当前股票池，建议收盘后运行，不是实时行情服务。
8. 事件研究是描述性样本内统计，不是 walk-forward 模型验证。

更多设计与实证见 [项目综合交接报告](docs/PROJECT_HANDOFF.md)、[看板指标与缩写白话说明书](docs/DASHBOARD_METRICS_GUIDE.md)、[免费数据架构说明](docs/FREE_DATA_ARCHITECTURE.md)、[08218 跨源对账案例研究](docs/CASE_STUDY_08218_RECONCILIATION.md)、[验证批次操作说明](docs/VALIDATION_BATCH.md)、[开发规格](docs/DEVELOPMENT_SPEC_v0.1.md)、[数据方法](docs/DATA_METHODOLOGY.md)、[Phase 2A-4 口径变更说明](docs/PHASE2A4_STUDY_CHANGES.md)、[HTML 前端开发规格文档](docs/FRONTEND_HTML_DEV_SPEC.md)、[网页工作台说明](docs/WEB_WORKBENCH.md) 和 [更智能模型路线图](docs/ML_MODEL_ROADMAP.md)。
