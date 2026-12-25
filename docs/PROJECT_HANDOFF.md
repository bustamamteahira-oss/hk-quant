# HK Quant（港股小盘股启动研究平台）项目综合交接报告

> **更新日期**：2026-12-25（基线：`main`，完成全仓库逐行深度自审 + `ml-alpha` 多头暴涨预测与棘轮/吊灯止盈止损引擎 + Quant Terminal **v3.0** 前端升级）  
> **仓库**：`bustamamteahira-oss/hk-quant`  
> **定位**：面向港股普通股的离线数据工程、复权研究、爆发规则与触达概率挖掘、AI 多头排序与移动止盈止损研究、样本外验证、每日候选扫描与自动纸面跟踪台账系统。**目标明确为忽略交易成本、最大化捕获暴涨与纯毛收益；不连接券商、不自动下单、不承诺收益。**  
> **配套阅读**：指标缩写白话解释见 [DASHBOARD_METRICS_GUIDE.md](DASHBOARD_METRICS_GUIDE.md)；本轮逐行深度审计报告见 [SELF_DEEP_AUDIT_20261225.md](SELF_DEEP_AUDIT_20261225.md)。

---

## 1. 一页纸速览

| 维度 | 当前状态 |
| --- | --- |
| **核心能力** | 多源日 K 采集 → 跨源对账主线（`policy_v2`）→ 纯乘法 `tr_verified` 复权 → 独立只读 Parquet 数据包（`v1.0.0`）→ Phase 2A-5 研究套件（`A–J` + 真嵌套 WF + 市场开关 + 20+ 因果特征）→ Triple-Barrier 蒙特卡洛 → `x<30天内曾涨+y%` 触达概率矩阵 → **回调 vs 追高对照（`pullback-study v2.4`）** → **AI 多头暴涨预测与棘轮/吊灯退出引擎（`ml-alpha`）** → 秒级 `daily-scan` 与自动纸面台账 → **Quant Terminal v3.0（9-Tab + K 线抽屉 + `⌘K` 命令面板）** |
| **代码规模** | Python 3.10+（推荐 3.11），`src/hkrocket/` 单包架构，**26 个 CLI 子命令**、**26 个 pytest 测试文件**，前端为纯原生 HTML/CSS/JS（无 Node 构建链、无外部 CDN） |
| **测试 & CI** | `pytest` + `ruff check src tests scripts` + `bash -n` + Bash 3.2 静态守卫 + `node --check` + 路径扫描（Ubuntu CI 全绿；`shell-macos` 仅手动 `workflow_dispatch` 触发） |
| **已交付数据范围** | 本地实跑约 `2,727–2,748` 只在市普通股、`2020–2026` 约 `399.8 万` 行日线（注：本地 `data/`、`dist/`、`reports/` 均被 `.gitignore` 忽略，不在 Git 仓库中） |
| **关键研究结论** | ① `G_HYBRID_FRESH_IGNITION` + `rv20 < 6%` + `dual_b45_ma60` 是已验证最稳健低回撤锚点（`h20 +30/-15` 测毛均 `+1.75%`，`MAE中位 -4.9% ~ -8.4%`）；② 蒙特卡洛提示 **宽退出（`h30_pt50_sl20`/`h40_pt60_sl25`）+ `p5≥3..4` + 市场开关** 方向一致（建议用修复后代码复跑）；③ **`touch_study_20261224` 旧结论已因测试集泄漏与去重参数反序撤回**，请重跑新版 `touch-study`、`pullback-study` 与 `ml-alpha` |
| **最核心已知边界** | ① **纯毛收益**（按用户指令忽略佣金/印花税/滑点，聚焦暴涨捕获与毛利最大化）；② **幸存者偏差**（仅含当前在市普通股，缺退市历史）；③ 公开免费源无交易所级 SLA；④ 腾讯快照 `PE/PB/股息率/市值` 仅作实时人工参考，**严禁**作为历史回测特征 |

---

## 2. 端到端系统架构

```text
[外部免费数据源]
  HKEX 官方证券清单 (.xlsx)
  Tencent Finance 日 K (raw, amount 单位万元) + 快照估值 (实时参考)
  AKShare / Sina 日 K (raw, 精确到 1 HKD, 无服务端日期切片) + 复权因子 (qfq.js / hfq.js)
  HKEX 公开每日报价单 HTML (主板/GEM, 滚动约 2 个月窗口)
  Yahoo Finance v8 / Eastmoney / TickFlow / Stooq / Webb-site (备用或离线导入)
                │
                ▼
[1. 不可变采集与账本层 — data/research.duckdb]
  provider_daily_bars (append-only)  +  provider_daily_bars_latest (VIEW)
  hkex_official_quotes (SHA-256)     +  corporate_action_events (Sina/Tencent)
  trading_calendar (XHKG, exchange_calendars, 2006-12-22 ~ 2027-12-22 权威覆盖)
                │
                ▼
[2. 对账、主线与纯乘法复权层]
  reconcile-bars      ──▶ cross_source_audit (按 adjustment_type 隔离)
                      ──▶ canonical_daily_bars (按 adjustment_type, policy_version 隔离, fail-closed HKD & XHKG)
  build-adjusted-bars ──▶ daily_bars (tr_verified 纯乘法前复权 OHLC + 原始 raw volume/amount)
                      ──▶ tr_verified_coverage (剔除滞后除权等脏数据)
                │
                ▼
[3. 独立只读数据产品 — dist/hk_market_data/<dataset_version>/]
  export-data-product ──▶ manifest.json (SHA-256) + 6 张 ZSTD Parquet + 动态 README.md
  (下游研究/ML/外部项目无需接触 DuckDB 写锁，详见 docs/DATA_PRODUCT_SPEC.md)
                │
        ┌───────┴───────────────────┬──────────────────────────┐
        ▼                           ▼                          ▼
[4a. 全量研究与嵌套验证]     [4b. 蒙特卡洛参数挖掘]      [4c. 日常监控与纸面台账]
  surge-study (Phase 2A-5)    monte-carlo (3段Purge)     daily-scan (秒级)
  → reports/phase2a5_*/       → reports/monte_carlo_*/   paper-track (独立冷却)
    (20+ CSV + 摘要 MD)         (5 个输出文件)            → reports/daily_monitor/
        │                           │                          │
        └───────────────────────────┴──────────────────────────┘
                                    │
                                    ▼
[5. 集成化本地网页工作台 — hkrocket serve (127.0.0.1:8080)]
  Tab 01–07: 离线/在线研究可视化、候选盯盘（中文名/雪球链接/估值快照）、纸面台账
  Tab 08:    零命令行任务编排器（白名单 argv + 单活动进程锁 + fcntl 文件锁）
```

---

## 3. 版本演进与 PR 里程碑（PR #1–#17 + main 集成）

| PR / 提交 | 合并提交 | 阶段 / 核心交付 |
| --- | --- | --- |
| **#1–#2** | 早期基线 | 多源采集路由、DuckDB 连接修复、OHLC 质量诊断、44/50 只分层验证批与 `08218` 疑点发现 |
| **#3–#6** | Phase 0 / 1 | `XHKG` 官方日历、append-only 版本账本、HKEX 报价单字节级 SHA-256 归档、Sina 因子、`cross_source_audit`、`canonical_daily_bars`、`policy_v2`（普通股口径） |
| **#7** | Phase 2A-1 | 纯乘法 `tr_verified` 前复权（严禁 Sina 加法 `hfq.js`），识别并隔离 `stale_raw_on_ex_date` 等异常 |
| **#8** | Phase 2A-2 | Triple-Barrier 标签（区分跳空穿障与同日双触、`upper_hit_any`）、Purged Walk-Forward 统一有效分母、独立 Parquet 数据产品 `v1.0.0` |
| **#9** | Phase 2A-3 | 向量化暴涨研究套件（VAS / PVB / A2I / SurgeScore v1、参数网格、年度稳定性） |
| **#10** | Phase 2A-4 | 严格 `XHKG` 交易日 `RANGE` 回看窗口、因果/事后公司行动拆离（`ca_prev_5s` vs `near_ca_5s_posthoc`）、`raw` vs `tr_verified` 真实归因、挑战策略 `F/G/H` |
| **#11** | Phase 2A-5 | `F_CALM_POOL` 池内排序器 `I5/J10`、严格因果市场状态开关、波动率自适应止损、真嵌套 Walk-Forward、秒级 `daily-scan` 与 `paper-track` |
| **#12** | Phase 2A-6 | 集成化本地网页工作台 `hkrocket serve`、`start_workbench.command`、Tab 01–08，修复前端 v1.0.0 12 项缺陷 |
| **#13** | 审计加固 | 纸面台账**分规则独立冷却**、非覆盖日期版本目录、台账溯源字段（数据集/策略/代码 commit）、严格 loopback `Host` + 端口感知 `Origin`、`fcntl.flock` 跨进程锁、修正统计文案、递归 `.gitignore` |
| **#14** | 盯盘增强 | 候选与台账接入中文名、雪球跳转链接（`https://xueqiu.com/S/{code}`）、腾讯 HK 实时快照（6h TTL 缓存）、`股息率`/`PE(TTM)`/`PB`/`市值(亿)`/`最高RV20` 排序筛选 |
| **#15** | Phase 2A-7 | 2 阶段向量化蒙特卡洛参数挖掘（`hkrocket monte-carlo`，Purged 3 段切分 + `√(2·ln N)` 多重检验门槛），Tab 08 启动卡片与 Tab 05 展示面板，新增 `ML_MODEL_ROADMAP.md` |
| **#16** | `6476546` | 修复 `sync-hkex-quotations` 漏传 `--end` 崩溃（脚本/CLI/Web 任务三端齐修）、脚本支持 `SKIP_BARS=1` 续跑与非覆盖日期版本、修复硬编码时间戳导致 TTL 单测过期、Tab 05 蒙特卡洛新增通俗说明/悬停提示/`成交额≥`列并修复参数边际贡献表截断问题 |
| **#17** | `1c2953c` | 刷新 `PROJECT_HANDOFF.md`、新增 `DASHBOARD_METRICS_GUIDE.md` 并在 `README.md` 挂接文档索引 |
| **main** | `419094a` | `daily-scan` / `paper-track` 新增平行 30 日对照规则 `G_DUAL_RV6_H30_P50_S20`（`G宽30`）与 `MC_2M_BRK10_P4_H30_P50_S20`（`MC200万`），台账按障碍档位独立建账并补 `ret_30d_fwd`；Tab 05 支持一键 `载入看板` 联动 Tab 07 |
| **main** | `d4111bd` | 新增极速向量化 `x<30天内曾涨+y%` 触达概率引擎 `touch_study.py`、CLI `hkrocket touch-study` 与 `scripts/run_touch_study_local.sh` |
| **main** | 本次提交 | 将 `touch-study` 接入 Tab 05 交互式热力图/最优榜单/特征贡献表/一键 `载入看板` 与 Tab 08 启动卡片；补齐 `/api/workspace` `touch_dirs` 与 `run_touch_study` 任务；统一刷新可克隆文档 |

> **分支状态说明**：截至 2026-12-24，GitHub 上 **PR #1–#17 已全部 `MERGED`，开放 PR 为 0**。全部本地分支及 `origin/feature/validation-batch-50` 均已完全包含在 `main` 中（`ahead=0`）；仅 `origin/feature/rocket-hunter-v0.1` 因 PR #1 采用 squash merge 显示 `ahead=107`，**切勿反向合并回 `main`**。  
> 历史 PR #1–#2 阶段的详细验证批与 `08218` 问题原始记录见 [CASE_STUDY_08218_RECONCILIATION.md](CASE_STUDY_08218_RECONCILIATION.md) 和 [VALIDATION_BATCH.md](VALIDATION_BATCH.md)。

---

## 4. 代码目录与核心模块职责

```text
hk-quant/
├── config/settings.yaml              # 默认路径、限流间隔 (request_interval_seconds=2.0)、窗口与特征参数
├── pyproject.toml                    # 依赖声明、CLI 入口 hkrocket、pytest/ruff 配置
├── Makefile                          # install / test / lint / smoke
├── start_workbench.command           # macOS 双击启动网页工作台
├── scripts/
│   ├── run_daily_monitor_local.sh    # 每日扫描/续跑脚本（支持 UPDATE_DATA=1 / SKIP_BARS=1 / OVERWRITE=1）
│   ├── run_full_local.sh / .command  # 全量历史回补与初始化脚本（含 Bash 3.2 静态守卫）
│   ├── run_phase2a{3,4,5}_local.sh   # 各阶段研究复跑脚本
│   ├── run_touch_study_local.sh      # x<30天内曾涨+y% 触达概率矩阵脚本（兼容 Bash 3.2）
│   └── deep_audit_offline.py         # 离线深度数据审计脚本
├── src/hkrocket/
│   ├── cli.py                        # 26 个 CLI 子命令统一入口
│   ├── config.py                     # YAML/环境变量加载、hong_kong_today()、completed_hk_date()
│   ├── calendar.py                   # XHKG 官方交易日历封装（session_index 稳定全局索引 + singleton 缓存）
│   ├── normalization.py              # 5 位证券代码补零、币种/字段标准化
│   ├── adjustment.py                 # 纯乘法 tr_verified 前复权与异常除权隔离
│   ├── data_product.py               # 独立 Parquet 数据包导出（ZSTD + staging/backup 切换 + SHA-256）
│   ├── storage/duckdb_store.py       # DuckDB 全部建表、幂等迁移与查询接口
│   ├── providers/                    # 数据源适配器
│   │   ├── hkex_securities_list.py   # HKEX 当前证券清单 (.xlsx)
│   │   ├── hkex_daily_quotations.py  # HKEX 每日报价单 HTML 抓取/解析
│   │   ├── tencent_hk.py             # Tencent 日 K + 公司行动元数据
│   │   ├── tencent_fundamentals.py   # Tencent 78 字段 HK 实时快照（中文名/PE/PB/股息率/市值）
│   │   ├── akshare_sina.py           # AKShare/Sina 日 K（注意：无服务端日期参数，拉全量历史）
│   │   ├── sina_factors.py           # Sina qfq.js / hfq.js 复权因子
│   │   ├── yahoo_hk.py               # Yahoo v8 备用适配器
│   │   ├── akshare_eastmoney.py      # Eastmoney 备用
│   │   ├── tickflow_hk.py            # TickFlow 可选备用
│   │   ├── stooq_archive.py          # 本地 Stooq 离线导入
│   │   ├── provider_369.py           # 369 API 备用
│   │   ├── fallback.py               # AutoFallbackProvider 熔断回退链
│   │   └── base.py                   # RateLimitError / ProviderChainError / normalize_provider_adjustment
│   ├── ingestion/                    # 采集编排与对账
│   │   ├── common.py                 # 源名归一化、重试、universe 同步、单股抓取落库
│   │   ├── backfill.py               # 断点续跑历史回补 backfill_bars & 增量 update_daily
│   │   ├── reconcile.py              # HKEX 报价单同步、Sina 因子同步、跨源对账 reconcile_bars
│   │   ├── quality.py                # 质量标记与覆盖率审计报表
│   │   ├── registry.py               # Webb-site 历史证券/行情离线导入
│   │   └── validation.py             # 验证清单读取与代码校验
│   ├── features/price_volume.py      # 基础量价特征生成
│   ├── labels/
│   │   ├── mfe_mae.py                # 固定 XHKG 窗口 MFE/MAE 前瞻标签
│   │   └── triple_barrier.py         # 严格开盘跳空优先 + 同日双触保守判负的三重障碍标签
│   ├── research/
│   │   ├── event_study.py            # 描述性放量事件研究
│   │   ├── validation.py             # Purged Walk-Forward 切分与统一分母评估
│   │   ├── surge_study.py            # Phase 2A-5 全量研究引擎（A–J、状态开关、自适应障碍、真嵌套 WF）
│   │   ├── daily_monitor.py          # 秒级 daily-scan（含 G宽30/MC200万）与按障碍档位独立建账的 paper-track
│   │   ├── monte_carlo.py            # 2 阶段向量化蒙特卡洛（信号 × 退出）3 段净化挖掘
│   │   ├── touch_study.py            # 向量化 MFE_x >= y 触达概率矩阵挖掘引擎
│   │   ├── pullback_study.py         # 突破回调 vs 追高对照引擎（v2.4 无收盘前视挂单）
│   │   └── ml_alpha.py               # ml_alpha v4：双轨台账(ML_CH_*/ML_TB_*)、剔尾部右删失、200种子MTM基准、日内置换重要性、完整PnL桥与停牌排除审计
│   └── web/
│       ├── server.py                 # 零依赖 HTTP 服务（HKQuantWorkbench/3.0、/api/bars、分批 POST 基本面）
│       ├── jobs.py                   # 白名单子进程编排器、进程组清理、参数正则校验、fcntl.flock 锁
│       └── static/{index.html,app.js,app.css}  # 9-Tab 纯原生 Quant Terminal v3.0（K 线抽屉 + ⌘K 命令面板）
└── tests/                            # 26 个 pytest 测试文件（mock 无外网依赖）
```

---

## 5. 存储与数据产品契约

### 5.1 DuckDB 核心表（`data/research.duckdb`）
`ingestion_state`、`provider_daily_bars`（append-only 版本账本）、`provider_daily_bars_latest`（视图）、`hkex_official_quotes`、`corporate_action_events`、`trading_calendar`、`security_master`、`universe_snapshot`、`cross_source_audit`、`canonical_daily_bars`、`daily_bars`、`daily_features`、`forward_labels`、`triple_barrier_labels`、`historical_security_listing`、`historical_security_quote`。

### 5.2 Parquet 独立数据产品（`dist/hk_market_data/<version>/`）
下游研究脚本（`surge-study`、`monte-carlo`、`daily-scan`、`paper-track`）**只读消费数据包**，不占用 DuckDB 写锁。包含：`manifest.json`、`README.md`、`securities.parquet`、`trading_calendar.parquet`、`daily_bars_raw.parquet`、`daily_bars_tr_verified.parquet`、`corporate_actions.parquet`、`tr_verified_coverage.parquet`。

**铁律（接手开发必须遵守）：**
1. 收益率、动量、突破、波动率、MFE/MAE、Triple-Barrier **必须用 `tr_verified`**。
2. 股价绝对门槛（如 `raw_close >= 0.10`）、成交额（`amount`）、成交量（`volume`）、每手金额（`board_lot_notional`）**必须用 `raw`**。港股高频合股会导致 `qfq` 历史仙股伪装成正常股。
3. **严禁** 用 `close × volume` 合成缺失成交额；**严禁** 使用 Sina 加法 `hfq.js` 复权。
4. `stock_code` 全程按 **5 位补零字符串** 处理（如 `"00517"`）。
5. 特征窗口必须严格使用 `XHKG` 交易日 `session_index` `RANGE` 窗口，不能用 `ROWS BETWEEN` 跨停牌凑数。
6. 实时筛选与预警仅允许因果字段（如 `ca_prev_5s`）；`near_ca_5s_posthoc` 仅允许做历史稳健性诊断。

---

## 6. CLI 命令与 Web API 速查

### 6.1 CLI 子命令（`hkrocket <cmd>` 或 `python -m hkrocket.cli <cmd>`，共 26 个）
- **采集与维护**：`sync-universe`、`sync-hkex-quotations`（线上传 `--start` 未传 `--end` 时默认 `hong_kong_today()`）、`sync-factors`、`prepare-validation-batch`、`backfill-bars`、`update-daily`、`import-webbsite-registry`、`import-webbsite-quotes`、`status`
- **对账与导出**：`reconcile-bars`、`audit-bars`、`build-adjusted-bars`、`export-data-product`
- **基础特征与标签**：`build-features`、`build-labels`、`build-triple-barrier`、`event-study`、`scan`
- **研究、挖掘、AI 与工作台**：`surge-study`、`monte-carlo`、`touch-study`、`pullback-study`、`ml-alpha`、`daily-scan`、`paper-track`、`serve`

### 6.2 Web 工作台接口（`src/hkrocket/web/server.py`，`HKQuantWorkbench/3.0`）
- **GET**（全部受严格 loopback `Host` 校验 + 安全响应头保护）：`/api/health`、`/api/workspace`（含 `bundles` / `study_dirs` / `mc_dirs` / `touch_dirs` / `pullback_dirs` / `ml_dirs` / `daily_monitor`）、`/api/jobs`（及 `/api/jobs/<id>`）、`/api/files`、`/api/study-bundle`、`/api/bars`（DuckDB `read_parquet` 返回 OHLCV + `MA5/20/60` + 纸面台账标记 + 缓存中文名）、`/api/fundamentals`（腾讯快照，支持 `mode=intraday` 30s TTL）、`/api/paper-ledger`（含 `daily_scan`）
- **POST**（均受严格同源 `Host`/`Origin` 端口级校验保护）：`/api/jobs/run`、`/api/jobs/<id>/cancel`、`/api/fundamentals`（最高 1,000 只按 200 分批）、`/api/custom-eval`、`/api/notes`、`/api/manual-paper`、`/api/manual-paper/clear`
- **任务白名单（`ACTION_LABELS`）**：`daily_sync_and_scan`、`daily_scan_only`、`paper_track_backfill`、`run_surge_study`、`run_monte_carlo`、`run_touch_study`、`run_pullback_study`、`run_ml_alpha`、`export_bundle`、`backfill_bars`、`sync_universe`、`sync_factors`、`sync_hkex_quotations`（全参数正则/边界校验，`subprocess` 参数列表执行，禁用 `shell=True`）。

### 6.3 环境变量
`HKROCKET_DATA_DIR`、`HKROCKET_DB_PATH`、`HKROCKET_RAW_DIR`、`HKROCKET_REPORTS_DIR`、`HKROCKET_REQUEST_INTERVAL`（覆盖 `settings.yaml` 中的默认 `2.0s`）。

---

## 7. 开发环境、测试与日常运维

```bash
# 1. 安装（推荐 Python 3.11）
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. 运行全部质量门禁
ruff check src tests scripts
pytest
bash -n scripts/*.sh start_workbench.command
node --check src/hkrocket/web/static/app.js

# 3. 启动本地网页工作台（推荐）
hkrocket serve --host 127.0.0.1 --port 8080 --open
# macOS 可直接双击根目录 start_workbench.command

# 4. 每日收盘运维（命令行等价）
./scripts/run_daily_monitor_local.sh                        # 秒级扫描已有最新数据包并更新台账
UPDATE_DATA=1 ./scripts/run_daily_monitor_local.sh          # 全量增量同步 + 导出新日期版 + 扫描
UPDATE_DATA=1 SKIP_BARS=1 ./scripts/run_daily_monitor_local.sh  # 跳过 Tencent/Sina 日线从 HKEX 报价单续跑
```

> **CI 注意事项**：`.github/workflows/tests.yml` 在 Ubuntu 自动执行 `ruff`、`pytest` 和 `run_full_local.{sh,command}` 的 Bash 3.2 静态守卫；新增或修改 shell 脚本时必须保持兼容 **macOS 自带 Bash 3.2**（禁 `declare -A`、`mapfile`、`${var,,}` 等）。`shell-macos` job 目前仅 `workflow_dispatch` 手动触发。

---

## 8. 实证结论摘要（本地实跑快照，非仓库数据）

> 以下数字源自本地导出数据包 `v20261223_p2`（`policy_v2`，约 `3,994,989` 行日线、`1,706,917` 行合格样本）的蒙特卡洛两次对照实验（`code_commit: 5cc738e`），**全部为纯毛收益（不含税费滑点）且存在幸存者偏差**，Git 仓库内不含原始数据，后续研发复核请以各自本地跑出的 `reports/` 为准。

### 8.1 两次蒙特卡洛大规模搜索对照

| 实验 | 规模（信号 × 退出） | 训练集最小信号 `min_train_signals` | 实际评估 | 耗时 | 测试毛均 > 0 占比（Top 200） | 中位测试毛均 | 关键发现 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `monte_carlo_20261223` | `10,000 × 50 = 500,000` | `1,500` | `433,510` | `736.23s` | `44 / 200` | `-0.84%` | 稀疏高质量组合浮现：`h30_pt50_sl20` + `p5≥3..4` + `dual_b45_ma60`，且 **`z≥100万` 有 4 组测试毛均达 `+1.76% ~ +2.35%`**（优于 `ANCHOR_G_DUAL_REGIME_RV6` 的 `+1.75%`） |
| `monte_carlo_20261224` | `10,000 × 70 = 700,000` | `10,000` | `224,047` | `631.25s` | `5 / 200` | `-1.04%` | 强制高频（去掉 `VR`/`AR`/`p5` 门槛）直接把测试毛均稀释回负值（最优仅 `+0.87%` 且在 `30万` 档）；但退出前沿延伸至 **`h40_pt60_sl25`（`+1.51%`）** 与 **`h30_pt50_sl20`（`+1.49%`）** |

**跨两次实验稳固不变的 3 条结构规律：**
1. **`z_hkd` 流动性陷阱极大**：`30万` 档在两次实验中都领先 `1000万` 档 `0.69–0.74pp`——千万不要盲目追小成交额回测曲线，必须按 `≥ 100万` / `≥ 200万` 分层评估。
2. **`regime_filter` 是最干净的硬增益**：`dual_b45_ma60` 稳定领先不开开关 `+0.59–0.64pp`。
3. **港股爆发形态需要更宽退出空间**：均值超额从 `h=5 (+0.29%)` 单调上升至 `h=30 (+1.06%~+1.49%)` 乃至 `h=40 (+1.51%)`；窄止损（`-10%/-15%`）容易在主升前被洗出。

**参考固定锚点（`h20_pt30_sl15`，同一三段切分：训练 `≤ 2024-03-07`，验证 `2024-03-08 ~ 2025-08-01`，测试 `≥ 2025-08-04`）：**
- `ANCHOR_D_LOW_VOL_BRK`：测试 `n=4,140` / 毛均 `-0.25%`（超额 `+1.20%`，`u/(u+l)=30.26%`）
- `ANCHOR_F_CALM_POOL`：测试 `n=2,391` / 毛均 `+0.50%`（超额 `+1.95%`，`u/(u+l)=33.27%`）
- `ANCHOR_G_HYBRID`：测试 `n=1,159` / 毛均 `+0.91%`（超额 `+2.36%`，`u/(u+l)=35.76%`）
- **`ANCHOR_G_DUAL_REGIME_RV6`**：测试 `n=556` / 毛均 **`+1.75%`**（超额 `+3.20%`，`u/(u+l)=38.61%`，`6/7` 年正收益）

### 8.2 短中线触达概率矩阵（`touch_study_20261224` — **⚠️ 已因审计缺陷撤回，待重跑**）

> **重要撤回声明（2026-12-25 深度审计）：** 对基线 `767ae1b` 的复核确认旧版 `touch_study.py` 存在 **3 项实质缺陷**：
> 1. **留出测试集泄漏（Holdout Leakage）**：`best_liq_by_xy`、`top_df` 排序与 `robust_liquid_discovered_count` 均读取了 Test 表现。
> 2. **因果去重参数反序 bug**：`deduplicate_causal_mask(full_m, code_id, sidx, ...)` 实参顺序错误，破坏了 Stage 2 去重。
> 3. **基准未按流动性分档 + 渐近阈值替代精确 Bonferroni + Stage 1 未去重**。
>
> 因此，此前报告的 **`43.4% / 46.9% / 28.1%`、`349` 组通过、`7/7` 年跑赢** 等旧数字**全部作废**，不再作为独立样本外证据。请使用修复后的最新代码重新运行 `hkrocket touch-study` 与 `hkrocket pullback-study` 获取真实无泄漏结果。

**已落地的全链路修复清单（2026-12-25）：**
- **盘中未收盘日 K 截断**：`completed_hk_date()` 改为回退到最近一个已完成 `XHKG` 交易日；`fetch_and_store_one()` 在写入 DuckDB 前按 `trade_date <= req_end` 截断。
- **纸面台账缺口结算与双版本溯源**：`_evaluate_ledger_row_forward()` 在障未结算前遇缺口/坏 K 立即返回 `suspended_or_gap_window` / `invalid_future_prices`（仅保留已提前干净结算的记录）；台账新增 `evaluation_dataset_version`、`evaluation_policy_version`、`evaluation_code_commit`、`evaluation_as_of_date`；摘要与 Tab 07 分列统计 `live_recorded` 与 `seeded_replay`。
- **`touch_study.py` 与 `monte_carlo.py` 统计加固**：修正 `deduplicate_causal_mask(code_id, sidx, full_m)` 参数顺序；Stage 1 与 Stage 2 同步去重；全流程严格仅用 Train+Val 排序选优（Test 只跑一次）；默认启用 `strict_t1_only=True`（并单独记录 `delayed_resume_excluded_count`）；基准升级为**同 `(z_hkd, active_days_min)` 且同冷却去重**的匹配基准，测试段采用**精确截断至原样本长度 `n_d`、默认 `n_boot=2000`** 的配对移动区块 Bootstrap 95% CI。
- **旧版 `features/price_volume.py` 与关键日历路径 fail-closed**：重索引至连续 `XHKG` 交易日（或 `session_index`）后再算滞后收益与滚动窗口；`config.py`、`price_volume.py`、`reconcile.py`、`backfill.py` 与 `duckdb_store.py` 均显式使用 `allow_approx=False`，超出权威 `XHKG` 日历范围即报错而非静默回退 Mon–Fri 近似日历。
- **新增无未来函数 `pullback-study` v2.3（严格回踩确认 + 同队列 + 有效分母）**：支持 `A` 次日开盘追高、`B` 突破位限价回踩（保守/基准为 **`assumed_fill_sensitivity_range`**，乐观档 `trig_px > limit_px` 单独标注为 **`assumed_fill_proxy_above_limit` 接近限价代理成交，非实际限价成交率**）、`C` **缩量回踩突破位 + 支撑不破 + 止跌收复关键位 + 次日开盘价入场**（高开 `>+3%`、低开破支撑或失守突破位均取消；`C_struct` 止损 `<1%` 直接取消不退回宽止损）、`D` 缩量未确认 + **次日开盘价入场**（消除收盘前视）、`E` 跌破支撑反例；缺失突破位/ATR/前 20 日均量/成交额一律 fail-closed，ATR TR 校验完整正 OHLC（`low <= O/C <= high`，至少 `10/14`），前 20 日均量仅纳入**正成交量**（排除零成交日，至少 `15/20`）；退出前缺口/坏 K 返回 `gap_or_bad`，已干净退出后遇缺口/截断/坏 K **保留成交记录**并标记 `gap_after_exit` / `partial_after_exit` / `bad_bar_after_exit`；`hv_down_after_retest` 在支撑破位退出**之前**记录，`hv_down_after_retest_rate_all_retests` 覆盖全部有效回踩（含放量跌破支撑取消，`retest_seen_n`），`*_filled` 保留已成交条件口径。
- **退出当日无污染 MAE/MFE 与数据层加固**：`daily_monitor.py` 与 `pullback_study.py` 的 `mfe_until_exit` / `mae_until_exit` / `upper_hit_any_so_far` 仅包含**退出日前完整 K 线极值 + 确认退出价**（开盘跳空退出不计盘后高低；日内触障退出不计无法排序的退出日高低极值），并同步加固 `daily_monitor._bar_is_valid`（含 `low <= O/C <= high`）、拆分 `entry_timing="invalid_entry_data"` 与 `"gap_entry"`、新增 `full_window_status` 并在退出后遇缺口/零量/坏 K 即停止 `full_contiguous`；`triple_barrier.py` 新增 `entry_timing` 字段；`reconcile.py` 全部日历调用（`build_calendar_frame` / `session_distance` / `is_session`）显式 `allow_approx=False`，`_is_hkex_nominal_only` 的 odd-lot 分支追加 `vol is None or vol == 0`，非官方源仅在 `>=2` 源一致确认 `nominal_close_vs_trade_range` 时例外。
- **统计推断诚实化（Round-4 后续闭环）**：`touch_study.py` Stage 1 基准回退采用 `_select_stage1_baseline_and_se` 原子切换 `(b_row, nb_v)`，并将 `stage1_baseline_scope_counts` 写入 `touch_summary.json`、`stage1_baseline_scope` 写入明细 CSV；**Stage 2 彻底移除逐切分静默回退宽基准**，显式输出 `baseline_scope_train/val/test` 与 `*_matched_base_n`，仅允许 Train+Val 均为 `matched` 的候选参与筛选/排名，Test 缺少匹配基准时返回 `NaN` 与 `unavailable_matched_baseline`；`monte_carlo.py` Stage 2 的 `passes_mt_bar`、`train_val_pos_splits`、排序与 `robust_discovered_count` 统一基于**匹配 `(z_hkd, active_days_min)` 冷却去重基准**与 Welch 双样本 SE（保留宽基准列作对照）；`_paired_moving_block_bootstrap_diff` 强制要求 `n_d >= 2 * block_len`，否则返回 NaN 并标记 `insufficient_test_span`（杜绝零宽区间）。
- **CI 覆盖补齐**：`.github/workflows/tests.yml` 已纳入全部 `scripts/*.sh`、`start_workbench.command` 的 `bash -n` 与 Bash 3.2 静态守卫、`node --check src/hkrocket/web/static/app.js` 及文档/UI 个人路径扫描。

---

## 9. 已知缺陷、技术债与风险红线

| 优先级 | 问题 | 说明与建议 |
| --- | --- | --- |
| **高** | `update-daily` 耗时过长（双源约 6.6 小时） | `config/settings.yaml` 默认 `request_interval_seconds=2.0`，且 `AkShareSinaProvider` 无服务端日期过滤、每只股都拉全量历史。建议：① 针对腾讯接口增加增量日线并发或安全降间隔开关；② 评估用 HKEX 官方每日报价单替代 Sina 做日常增量主源 |
| **高** | 幸存者偏差 | 默认股票池来自当期 HKEX 在市清单，未拼接退市历史与 `issueID` 级点时面板（`historical_security_*` 表结构已备，需外部完整退市数据源） |
| **高** | 未建模交易成本与盘口滑点 | 港股印花税、佣金、买卖价差与跳空冲击成本均未扣除；低流动性（`30万–50万` HKD）回测毛均极易失真 |
| **中** | `touch_study` 高波动与 `MAE` 尾部风险 | 触达概率矩阵默认放宽波动过滤，虽有正到期毛均代表，但 `MAE P10` 可达 `-31% ~ -46%`；不能仅凭 `曾摸到 +y%` 判断可实盘盈利 |
| **中** | `touch_study` 新规则尚未固化为日常独立台账规则 | `daily-scan`/`paper-track` 已内置 `G宽30`（`G_DUAL_RV6_H30_P50_S20`）与 `MC200万`（`MC_2M_BRK10_P4_H30_P50_S20`）；若验证 `VR≥5 + p5≥4 + brk_40` 长期稳定，可再独立接入平行对照 |
| **中** | CI 缺 macOS 自动实跑与浏览器 E2E | `shell-macos` 为手动触发；前端改动目前依赖 `node --check` 与手工/浏览器代理验证 |
| **中** | 腾讯/Sina 快照接口无 SLA | `tencent_fundamentals.py` 依赖公开行情接口字段下标，未来需留意字段漂移风险 |
| **低** | 跨源差异历史遗留 | `08218` 曾报告腾讯零成交与雪球有成交的冲突，尚未导入雪球机读文件完成最终对齐 |

---

## 10. 接手研发的建议下一步（按 ROI 排序）

1. **P0 — 积累真实前向样本（`live_recorded`）**：持续运行 `G_DUAL_RV6`、`G宽30` 与 `MC200万` 平行对照台账，严格区分 `live_recorded` 与历史 `seeded_replay`；按需把 `touch_study` 中的 `VR≥5 + p5≥4 + brk_40` 强放量规则加入额外对照并严控仓位与回撤。
2. **P0 — 加速日常增量更新**：日常已归档 HKEX 每日报价单，评估 `UPDATE_DATA=1` 时跳过 Sina 全历史拉取或引入按日期增量方案，将 6.6 小时压到数分钟级别。
3. **P1 — 引入交易成本敏感性模块**：在 `surge_study`、`touch_study` 和 `paper-track` 增加可选净收益视图（如单边 `0.15%` 税费 + 按成交额分档滑点假设），避免研发误判 `30万` 小盘股收益。
4. **P1 — 进入轻量 ML 实验（按 [ML_MODEL_ROADMAP.md](ML_MODEL_ROADMAP.md)）**：在可选 `[ml]` 依赖下用 **LightGBM 二分类（带样本唯一性权重 + Purged WF）** 与 **LambdaRank 横截面排序** 对比现有固定规则 `I5/G` 与高放量 `VR≥4..5` 规则。
5. **P2 — 自动化质量与历史池**：补充 Playwright 烟雾测试、自动化的 macOS 壳脚本 CI 检查，并在获取退市数据源后推进 PIT 股票池拼接。

---

## 11. 关联文档索引

- [SELF_DEEP_AUDIT_20261225.md](SELF_DEEP_AUDIT_20261225.md) — 全仓库逐行深度自审、`ml-alpha` 棘轮/吊灯引擎与 Quant Terminal v3.0 升级报告
- [DASHBOARD_METRICS_GUIDE.md](DASHBOARD_METRICS_GUIDE.md) — 看板全部 9 个 Tab 的指标、缩写、公式与避坑指南
- [DATA_PRODUCT_SPEC.md](DATA_PRODUCT_SPEC.md) — `v1.0.0` Parquet 数据包 Schema 与消费约束
- [WEB_WORKBENCH.md](WEB_WORKBENCH.md) — 本地网页工作台架构、安全模型与 API 说明
- [ML_MODEL_ROADMAP.md](ML_MODEL_ROADMAP.md) — 后续机器学习模型选型与防过拟合清单
- [FREE_DATA_ARCHITECTURE.md](FREE_DATA_ARCHITECTURE.md) — 免费多源数据采集与对账设计
- [DATA_METHODOLOGY.md](DATA_METHODOLOGY.md) — 交易日历、复权、标签与样本方法论
- [PHASE2A4_STUDY_CHANGES.md](PHASE2A4_STUDY_CHANGES.md) / [PHASE2A5_CHANGES.md](PHASE2A5_CHANGES.md) — Phase 2A-4 / 2A-5 口径变更记录
- [FRONTEND_HTML_DEV_SPEC.md](FRONTEND_HTML_DEV_SPEC.md) — 前端开发契约规格
- [CASE_STUDY_08218_RECONCILIATION.md](CASE_STUDY_08218_RECONCILIATION.md) — `08218` 跨源对账案例
- [VALIDATION_BATCH.md](VALIDATION_BATCH.md) — 早期分层验证批操作说明
