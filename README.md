# HK Quant（HK Microcap Rocket Hunter）

港股普通股事件驱动量化研究与日常监控工作台。覆盖多源日 K 入库、跨源对账（`policy_v2`）、纯乘法前复权（`tr_verified`）、独立只读 Parquet 数据包（`v1.0.0`）、爆发规则挖掘（Phase 2A-5 研究套件、Triple-Barrier 蒙特卡洛、`x<30天内曾涨+y%` 触达概率矩阵）、秒级每日扫描、自动纸面跟踪台账与零依赖本地网页工作台（`hkrocket serve`）。**不连接券商、不自动下单、不承诺收益。**

> **新研发 / 第三方接手必读**：[深度自审与 v3.0 升级报告](docs/SELF_DEEP_AUDIT_20261225.md) · [项目综合交接报告](docs/PROJECT_HANDOFF.md) · [看板指标与缩写白话说明书](docs/DASHBOARD_METRICS_GUIDE.md) · [数据产品规格](docs/DATA_PRODUCT_SPEC.md) · [网页工作台说明](docs/WEB_WORKBENCH.md)  
> **数据口径声明**：默认股票池来自当前在市 HKEX 证券清单再向前回补（`current_survivors_backfill`），存在**幸存者偏差**；所有回测与台账指标均为**纯毛收益**（不含佣金、印花税、滑点，按研究目标忽略交易成本），不可直接等同实盘净收益。`data/`、`dist/`、`reports/` 均为本地数据目录（已 `.gitignore`），Clone 后不含原始行情数据。

## 功能

- HKEX 官方当前证券清单 + `XHKG` 官方交易日历（`exchange_calendars`）+ HKEX 公开每日报价单 HTML 滚动归档（区分官方停牌与活跃零成交，提取真实整手开盘价与碎股成交量）。
- 多源不可变历史日 K：Tencent Finance + AKShare/Sina + Yahoo Finance v8（4/5 位 `.HK` 规则）+ 备用 Eastmoney/TickFlow/Stooq；配合 Sina `hfq.js`/`qfq.js` 与 Tencent `row[6]` 公司行动因子层。
- 跨源对账引擎（`cross_source_audit`）、版本化主线选择策略（`canonical_daily_bars`, `policy_v2`）与纯乘法前复权 `tr_verified`。
- 独立只读 ZSTD Parquet 数据包（`export-data-product`）：下游研究、ML 或外部项目无需接触 DuckDB 写锁。
- 研究、AI 与挖掘：`surge-study`（`A–J`、池内排序器 `I5/J10`、双重市场开关、自适应止损、真嵌套 WF）、`monte-carlo`（Triple-Barrier 3 段净化挖掘）、`touch-study`（`x<30天内曾涨+y%` 向量化触达矩阵）、`pullback-study`（v2.4 无收盘前视回调确认对照）、`ml-alpha` v2（默认 `--backend all` 跑齐全部可用后端 + 等权融合、日线 OHLC 诚实棘轮/吊灯移动止盈、逐日盯市 MTM、流动性分层与完整交易审计）。
- 每日监控与台账：`daily-scan`（秒级扫描，内置 `G` / `I5` / `F` 与两条 30 日宽退出平行对照 `G宽30` / `MC200万`）与 `paper-track`（按规则独立 10 日冷却 + 按障碍分档并行记账）。
- 集成化本地网页工作台（`hkrocket serve`，Quant Terminal **v3.0**）：**9 个 Tab**、Obsidian Slate / Light 双主题、滑出式 K 线抽屉、`⌘K` 命令面板、零构建链/无外部 CDN、腾讯快照中文名/雪球链接/PE/PB/股息率/市值参考、一键把蒙特卡洛或触达概率参数载入 Tab 07 盯盘。
- 严格五位证券代码校验、简繁体证券类型提示、非 HKD 柜台保护、限流熔断与断点续跑。
- 可选 Stooq 本地历史归档、TickFlow SDK、369 API 与 Webb-site 离线导入 adapter。

## 第三方 Clone 快速上手

建议 Python 3.11（支持 Python 3.10+）。

```bash
git clone https://github.com/bustamamteahira-oss/hk-quant.git
cd hk-quant
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
# 可选：启用 TickFlow 无 Key 历史日 K 备用源或 LightGBM/sklearn ML 后端
pip install -e ".[dev,tickflow]"
pip install -e ".[dev,ml]"

# 无需外网即可验证环境与全部单元测试
ruff check src tests scripts
pytest
bash -n scripts/*.sh start_workbench.command
node --check src/hkrocket/web/static/app.js
```

## 常用运行流程

### 1. 首次 smoke test（5 只证券）
```bash
hkrocket sync-universe
hkrocket backfill-bars --start 2000-01-01 --limit 5
hkrocket status
hkrocket audit-bars
```

### 2. 对账、复权并导出独立数据包
```bash
hkrocket reconcile-bars --build-canonical --policy-version policy_v2 --ordinary-only
hkrocket build-adjusted-bars --policy-version policy_v2 --ordinary-only
hkrocket export-data-product --output-dir dist/hk_market_data --version v20261224_p2 --policy-version policy_v2
```

### 3. 一键研究 / 触达矩阵 / 日常盯盘 / 网页工作台
```bash
# 短中线暴涨触达概率矩阵（x<30天内曾涨+y%，默认 24万组，可调 N_SIGNALS=10000）
./scripts/run_touch_study_local.sh

# 回调挂单 vs 次日开盘追高对照（v2.4 无收盘前视，含机会调整均益）
hkrocket pullback-study --bundle dist/hk_market_data/v20261224_p2 --output-dir reports/pullback_study_latest

# AI 多头暴涨预测 v4（严格 T+1、剔尾部右删失、200 种子 MTM 基准、日内置换重要性、排除审计、双轨台账）
./scripts/run_ml_alpha_all_local.sh
# 加 RECORD_PAPER=1 可将最新 Top-5 以 live_recorded 写入 paper_track_ledger.csv 累计真实前向跟踪
# RECORD_PAPER=1 ./scripts/run_ml_alpha_all_local.sh
# 若 macOS 上提示跳过 LightGBM（常见原因缺 libomp）：brew install libomp && pip install -e ".[dev,ml]"

# 每日秒级扫描并更新纸面台账（所有研究/本地脚本均已内置进度条与心跳提示）
./scripts/run_daily_monitor_local.sh
UPDATE_DATA=1 ./scripts/run_daily_monitor_local.sh              # 含日线增量同步 + 新日期包导出
UPDATE_DATA=1 SKIP_BARS=1 ./scripts/run_daily_monitor_local.sh  # 跳过 Tencent/Sina 从 HKEX 续跑

# 启动本地网页工作台（仅绑定 127.0.0.1；macOS 可直接双击 start_workbench.command）
hkrocket serve --host 127.0.0.1 --port 8080 --open
```

可以使用 `python -m hkrocket.cli` 代替 `hkrocket`。

## CLI（共 26 个子命令）

| 命令 | 用途 |
|---|---|
| `sync-universe` | 获取当期 HKEX 官方证券清单快照（含 Category/Board/Board Lot/ISIN/Currency） |
| `sync-hkex-quotations` | 下载或离线重放（`--from-dir`）HKEX 主板与 GEM 每日报价单 HTML；线上传 `--start` 未传 `--end` 时默认 `hong_kong_today()` |
| `sync-factors` | 同步新浪港股复权因子序列（`hfq.js` / `qfq.js`）至 `corporate_action_events` |
| `prepare-validation-batch` | 生成可复现、按板块分层的普通股验证清单 CSV |
| `backfill-bars` | 历史日 K 回补，支持断点续跑、`--codes-file`、`--allow-unlisted`、`--force`、`--retry-failed` |
| `update-daily` | 更新当前股票池和最近日 K |
| `reconcile-bars` | 对 `provider_daily_bars` 执行跨源对账（按 `adjustment_type` 隔离），可选 `--build-canonical` 与 `--policy-version` |
| `build-adjusted-bars` | 构建纯乘法 `tr_verified` 前复权序列并输出异常除权覆盖审计 |
| `export-data-product` | 导出独立只读 ZSTD Parquet 数据包（`v1.0.0`，含 SHA-256 `manifest.json`） |
| `audit-bars` | 基于 `XHKG` 官方交易日历输出数据覆盖、质量标记与连续疑似填充时长 |
| `build-features` | 按 `(source, adjustment_type, policy_version)` 隔离生成严格 `XHKG` 对齐的量价特征 |
| `build-labels` | 按 `(source, adjustment_type, policy_version)` 隔离生成严格 `XHKG` 固定窗口前瞻 MFE/MAE 标签 |
| `build-triple-barrier` | 生成三重障碍毛收益标签（开盘跳空穿障按实际开盘价结算，同日双触保守判负） |
| `event-study --horizon N` | 统计指定 N 日标签与数据源的放量异动条件 |
| `surge-study` | 运行 Phase 2A-5 全量研究套件（`A–J`、池内排序器、状态开关、自适应止损、真嵌套 WF，含进度条） |
| `monte-carlo` | 运行 2 阶段向量化蒙特卡洛（默认严格 `T+1`、Stage 2 同 `(z_hkd, active_days_min)` 冷却匹配基准、重叠校正补集 SE + 启发式 Bonferroni 初筛 + 精确截断配对区块 Bootstrap CI，含进度条） |
| `touch-study` | 运行高速向量化 `MFE_x >= y` 触达概率蒙特卡洛（默认严格 `T+1`、同 `(z_hkd, active_days_min)` 冷却匹配基准 + 精确截断配对区块 Bootstrap CI + 无泄漏 Train/Val 选优，含进度条） |
| `pullback-study` | 对比追高、无收盘前视限价回踩敏感性区间与真「突破→缩量回踩→守住支撑→收回确认→次日开盘」v2.4 策略（fail-closed、有效观察分母、`until_exit` 无退出日极值污染，含进度条） |
| `ml-alpha` | 运行多头 ML Alpha **v4.1**（共用 `exits.py` 单一状态机、严格 `T+1`、200 种子精确重放中位随机分布 + 区块 `b=30` Bootstrap CI、全策略 `ml_daily_position_pnl.csv` NAV 桥、市场状态与 Ensemble 逐模型拆解、`--record-paper` 双轨写入独立 10 日冷却的 `ML_CH_*` / `ML_TB_*` 并隔离 `live`/`replay`/`legacy` 汇总） |
| `daily-scan` | 秒级收盘后候选扫描（内置 `G`/`I5`/`F`/`G宽30`/`MC200万` 及 `TOUCH_*`），可选同步更新纸面台账 |
| `paper-track` | 自动追加/回填纸面跟踪台账（记录信号与重算双版本溯源，按规则独立冷却，按障碍分档并行记账） |
| `serve` | 启动仅绑定 `127.0.0.1` 的 Quant Terminal v3.0 网页工作台（Tab 01–09 + K 线抽屉 + `⌘K` 命令面板） |
| `scan` | 导出指定数据源最新交易日的规则型候选 CSV（基础 v0.1 扫描） |
| `status` | 查看本地 DuckDB 各层表覆盖状态 |
| `import-webbsite-registry --file PATH` | 导入用户提供的 Webb-site stockListings CSV（先用 `--dry-run`） |
| `import-webbsite-quotes --file PATH --issue-id ID` | 导入单只历史证券的 Webb-site 日线 CSV（不含开盘价） |

所有数据命令接受 `--source auto`、`canonical`、`tencent`、`yahoo`、`sina`、`eastmoney`、`tickflow`、`stooq`、`369`。`auto` 模式按 Sina → Eastmoney → TickFlow → Tencent 顺序回退。遇到 403/429 限流时自动熔断。可通过 `HKROCKET_DATA_DIR`、`HKROCKET_DB_PATH`、`HKROCKET_RAW_DIR`、`HKROCKET_REPORTS_DIR`、`HKROCKET_REQUEST_INTERVAL` 配置路径和间隔。

## 目录结构

```text
config/                 YAML 配置（settings.yaml）
scripts/                本地一键脚本（macOS Bash 3.2 兼容）
src/hkrocket/           Python 核心包（providers / ingestion / labels / research / web）
data/raw/               原始响应与 HKEX HTML 归档（本地保存，不提交 Git）
data/research.duckdb    DuckDB 分析库（本地保存，不提交 Git）
dist/hk_market_data/    独立只读 Parquet 数据包（本地保存，不提交 Git）
reports/                研究报告、触达矩阵、蒙特卡洛、扫描与纸面台账（本地保存，不提交 Git）
docs/                   完整交接、指标说明书、架构与方法论文档
tests/                  26 个单元与集成测试文件（mock 无外网依赖）
```

## 当前限制

1. 公开接口无交易所级 SLA；`AkShareSinaProvider` 拉全量历史且默认间隔 `2.0s`，日常全源更新较慢（可适度调整 `HKROCKET_REQUEST_INTERVAL` 或结合 HKEX 报价单续跑）。
2. HKEX 公开每日报价单仅保留约 2 个月滚动窗口，需定期运行 `sync-hkex-quotations` 归档。
3. 股票池存在幸存者偏差（未拼接完整历史退市行情）。
4. 所有回测与台账指标均为**纯毛收益**，不含佣金、印花税与滑点；`30万` 档小成交额策略与 `rv20=None` 高波策略需严防流动性陷阱与回撤风险。
5. 腾讯行情快照 `PE/PB/股息率/市值` 仅作实时人工参考，**严禁**作为历史回测特征。

## 文档索引

- [全仓库逐行深度自审与 v3.0 升级报告](docs/SELF_DEEP_AUDIT_20261225.md)
- [项目综合交接报告](docs/PROJECT_HANDOFF.md)
- [看板指标与缩写白话说明书](docs/DASHBOARD_METRICS_GUIDE.md)
- [数据产品规格 v1.0.0](docs/DATA_PRODUCT_SPEC.md)
- [网页工作台说明](docs/WEB_WORKBENCH.md)
- [更智能模型路线图](docs/ML_MODEL_ROADMAP.md)
- [免费数据架构说明](docs/FREE_DATA_ARCHITECTURE.md)
- [数据方法论](docs/DATA_METHODOLOGY.md)
- [08218 跨源对账案例研究](docs/CASE_STUDY_08218_RECONCILIATION.md)
- [Phase 2A-4 口径变更说明](docs/PHASE2A4_STUDY_CHANGES.md)
- [Phase 2A-5 口径变更说明](docs/PHASE2A5_CHANGES.md)
- [HTML 前端开发规格文档](docs/FRONTEND_HTML_DEV_SPEC.md)
- [验证批次操作说明](docs/VALIDATION_BATCH.md)
