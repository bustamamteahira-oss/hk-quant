# HK Microcap Rocket Hunter

港股小盘股事件驱动量化研究工具。v0.1 重点解决免费日线数据入库、量价特征、未来 MFE/MAE 标签和放量事件统计。不连接券商、不下单、不承诺收益。

> **数据口径声明**：默认股票池来自当前在市证券清单，再向前回补其可获得的历史数据，universe mode 为 current survivors backfill。它不是包含所有历史退市证券的点时股票池，存在幸存者偏差。第一版标签使用未复权 OHLC，尚未处理完整公司行动；结果只能用于探索，不可当作真实可执行回测。

## 功能

- HKEX 官方当前证券清单 + 多源日 K：Tencent → Sina → Eastmoney → TickFlow。
- 原始响应按 Parquet 留档，标准化数据写入 DuckDB。
- 五位证券代码标准化、简繁体证券类型提示、未知证券类型保留、失败状态和断点续跑。
- 数据覆盖与 OHLC、成交额、零成交、重复记录审计。
- 量价特征：成交额/成交量异动、历史均量、收益、波动、活跃交易日、前高距离等。
- 次日开盘入场的 10/20/30 日 MFE、MAE 标签；长停牌跳空和窗口内异常间隔单独标记。
- 放量事件统计，输出事件频率、目标涨幅命中率、Lift、MFE/MAE 分布。
- 可选 Stooq 本地历史归档、TickFlow SDK 和 369 API adapter。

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
| \`sync-universe\` | 获取当期证券清单快照 |
| \`backfill-bars\` | 历史日 K 回补，支持断点续跑、限量和失败重试 |
| \`update-daily\` | 更新当前股票池和最近日 K |
| \`audit-bars\` | 写数据覆盖和质量报告 |
| \`build-features\` | 生成量价特征 |
| \`build-labels\` | 生成前瞻 MFE/MAE 标签 |
| \`event-study --horizon N\` | 统计指定 N 日标签的放量异动条件 |
| \`scan\` | 导出全市场最新数据日期的规则型候选 CSV（不是模型概率） |
| \`status\` | 查看本地库状态 |
| `import-webbsite-registry --file PATH` | 导入用户提供的 Webb-site stockListings CSV（先用 `--dry-run`） |
| `import-webbsite-quotes --file PATH --issue-id ID` | 导入单只历史证券的 Webb-site 日线 CSV（不含开盘价） |

所有数据命令接受 --source auto、tencent、sina、eastmoney、tickflow、stooq、369，也兼容 provider 全名。默认来源为 auto，按 Sina → Eastmoney → TickFlow → Tencent 顺序自动回退；候选源均须先通过 OHLC 校验，成交额缺失时保留 NULL。TickFlow 是可选依赖；不安装时会自动跳过。Stooq 只读取本地归档，不访问网络。

sync-universe 默认下载 HKEX 官方当前证券清单；如官方表格不可用，则退回 Sina 当前证券列表。HKEX 表格里出现的 Category、Board、Board Lot、ISIN、Currency 字段会保留。

auto 模式的逻辑来源记为 hk_auto，实际 provider 记录在 daily_bars.provider_used，原始响应按实际 provider 分目录归档。遇到 403/429 或明确限流时，该 provider 在本次批处理中熔断，不会继续重试。默认请求间隔 2 秒。成功证券会跳过，--force 强制重抓，--retry-failed 重试失败项。

配置 \`provider.adjustment\` 可选择 provider 支持的价格口径。空字符串在库中统一记为 \`raw\`；设置复权方式后，采集、增量更新、审计、特征和标签查询都会使用同一个 adjustment type。369 adapter 仅支持 raw。

可以通过 \`HKROCKET_DATA_DIR\` 一次性迁移数据库、raw 和 reports 默认目录；也可以分别设置 \`HKROCKET_DB_PATH\`、\`HKROCKET_RAW_DIR\`、\`HKROCKET_REPORTS_DIR\`。

## 目录结构

\`\`\`text
config/                 YAML 配置
src/hkrocket/           Python 源码
data/raw/               原始 provider 响应（本地保存，不提交 Git）
data/research.duckdb    DuckDB 分析库（本地保存，不提交 Git）
reports/                数据质量、回补进度、事件研究报告
docs/                   数据方法与完整开发规格
tests/                  单元与集成测试
\`\`\`

核心表：\`security_master\`、\`universe_snapshot\`、\`daily_bars\`、\`ingestion_state\`、\`daily_features\`、\`forward_labels\`。

## 时间与标签定义

- 信号：交易日 \`t\` 收盘后。
- 入场：下一条观测日线的开盘价，且入场日有正成交量。
- 如果入场日期比信号日超过 7 个自然日，标为 \`suspended_or_gap_entry\`。
- 如果预测窗口内部出现超过 7 个自然日的数据间隔，标为 \`suspended_or_gap_window\`。
- \`MFE_N = max(high[t+1:t+N]) / entry_open - 1\`。
- \`MAE_N = min(low[t+1:t+N]) / entry_open - 1\`。
- 未完成的未来窗口标记为 \`insufficient_future_window\`，不误记为负样本。
- 成交额/成交量历史均线排除当日；3日异动以紧邻但不重叠的此前20日作为基准。

停牌识别使用 7 个自然日的保守启发式，不等同港交所官方交易日历。交易日历接入后应替换此规则。

## 测试

\`\`\`bash
ruff check src tests
pytest
\`\`\`

## 当前限制

1. Tencent、Sina、Eastmoney、TickFlow 都是公开服务或网站接口，没有交易所级 SLA；自动切源降低单点故障，但不保证全市场覆盖或零缺失。
2. 当前默认股票池仍来自 HKEX 当前证券清单，回补模式有幸存者偏差。Renavon/Webb-site 的历史发行/退市登记表和 issueID 日线 CSV 已支持离线导入，但需先取得完整数据导出，且历史报价尚未与当前日线标签打通。
3. 证券类型分类是简繁体名称规则提示；仅依赖代码段会误伤普通股，因此代码不会单独触发剔除。无法确认的证券仍需权威主数据核验。
4. Tencent 未提供经验证的成交额时，amount 保留 NULL；不以 close × volume 合成。
5. Webb-site 的 issueID 历史登记表和日线 CSV 均有离线导入命令，但完整数据库 dump 需联系运营方；其价格 CSV 没有开盘价，单独不能生成次日开盘 MFE/MAE 标签。线上 CSV 下载尚未在本环境验证。
6. MFE/MAE 是路径机会指标，不是保证能按目标价成交的利润；未建模价差、滑点、停牌复牌的全部细节和订单冲击。
7. \`update-daily\` 面向当前股票池，建议收盘后运行，不是实时行情服务。
8. 事件研究是描述性样本内统计，不是 walk-forward 模型验证。

50 只证券独立验证批次的生成、清单回填和批次级审计见 [验证批次操作说明](docs/VALIDATION_BATCH.md)。更多设计见 [开发规格](docs/DEVELOPMENT_SPEC_v0.1.md) 和 [数据方法](docs/DATA_METHODOLOGY.md)。
