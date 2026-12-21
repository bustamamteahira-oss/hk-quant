# HK Microcap Rocket Hunter

港股小盘股事件驱动量化研究工具。v0.1 重点解决免费日线数据入库、量价特征、未来 MFE/MAE 标签和放量事件统计。不连接券商、不下单、不承诺收益。

> **数据口径声明**：默认股票池来自当前在市证券清单，再向前回补其可获得的历史数据，`universe_mode=current_survivors_backfill`。它不是包含所有历史退市证券的点时股票池，存在幸存者偏差。第一版标签使用未复权 OHLC，尚未处理完整公司行动；结果只能用于探索，不可当作真实可执行回测。

## 功能

- AKShare / 东方财富当前港股证券清单与日 K 获取。
- 原始响应按 Parquet 留档，标准化数据写入 DuckDB。
- 五位证券代码标准化、未知证券类型保留、失败状态和断点续跑。
- 数据覆盖与 OHLC、成交额、零成交、重复记录审计。
- 量价特征：成交额/成交量异动、历史均量、收益、波动、活跃交易日、前高距离等。
- 次日开盘价入场的 10/20/30 日 MFE、MAE 标签。
- 放量事件统计，输出事件频率、目标涨幅命中率、Lift、MFE/MAE 分布。
- 可选 369 数据源 adapter；需自行注册并配置 API Key，默认不调用。

## 安装

建议 Python 3.11（支持 Python 3.10+）。

```bash
git clone https://github.com/bustamamteahira-oss/hk-quant.git
cd hk-quant
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env  # 可选，AKShare 不需要 API Key
```

## 首次运行

先获取当前证券清单，再用 5 只证券做 smoke test：

```bash
hkrocket sync-universe
hkrocket backfill-bars --start 2000-01-01 --limit 5
hkrocket status
hkrocket audit-bars --sample-size 5
```

检查数据质量报告后再回补整个当前证券池：

```bash
hkrocket backfill-bars --start 2000-01-01
hkrocket audit-bars --sample-size 50
hkrocket build-features
hkrocket build-labels --horizons 10,20,30
hkrocket event-study
hkrocket scan --min-amount-ratio 2 --min-return-1d 0.03
hkrocket status
```

可以使用 `python -m hkrocket.cli` 代替 `hkrocket`。

## CLI

| 命令 | 用途 |
|---|---|
| `sync-universe` | 获取当期证券清单快照 |
| `backfill-bars` | 全量历史日 K 回补，支持断点续跑、限量和失败重试 |
| `update-daily` | 更新当前股票池和最近日 K |
| `audit-bars` | 写数据覆盖和质量报告 |
| `build-features` | 生成量价特征 |
| `build-labels` | 生成前瞻 MFE/MAE 标签 |
| `event-study` | 统计放量异动条件的未来上涨分布 |
| `scan` | 导出最近交易日规则型候选 CSV（不是模型概率） |
| `status` | 查看本地库状态 |

网络或重计算命令都支持 `--dry-run`。回补默认每个证券请求间隔 1 秒；成功证券会跳过，`--force` 强制重抓，`--retry-failed` 重试之前失败的证券。

## 目录结构

```text
config/                 YAML 配置
src/hkrocket/           Python 源码
data/raw/               原始 provider 响应（本地保存，不提交 Git）
data/research.duckdb    DuckDB 分析库（本地保存，不提交 Git）
reports/                数据质量、回补进度、事件研究报告
docs/                   数据方法与完整开发规格
tests/                  单元与集成测试
```

核心表：`security_master`、`universe_snapshot`、`daily_bars`、`ingestion_state`、`daily_features`、`forward_labels`。

## 时间与标签定义

- 信号：交易日 `t` 收盘后。
- 入场：`t+1` 日开盘价，且入场日有正成交量。
- `MFE_N = max(high[t+1:t+N]) / entry_open - 1`。
- `MAE_N = min(low[t+1:t+N]) / entry_open - 1`。
- 未完成的未来窗口标记为 `insufficient_future_window`，不误记为负样本。
- 成交额/成交量历史均线排除当日；当日成交数据作为异动输入。

标签 `price_basis=raw_unadjusted`。完整公司行动处理之前，不应直接据此评估真实收益。日线也不能确定同一交易日内止盈与止损的触发顺序。

## 当前限制

1. 免费主源是 AKShare 封装的东方财富接口，非 SLA 数据源，可能限流、字段变化或暂时不可用。
2. 当前证券清单回补不包含完整退市证券历史，因此有幸存者偏差。
3. 证券类型分类是名称规则提示；无法确认的证券标为 `ordinary_candidate` 并保留，正式研究前需人工/权威主数据核验。
4. 换手率在 v0.1 保留 provider 原始单位，不进入核心特征；确认单位后方可使用。
5. 尚未接入历史自由流通股本、公告点时数据、估值、股息、回购和公司行动。
6. MFE/MAE 是路径机会指标，不是保证能按目标价成交的利润；未建模价差、滑点、停牌复牌和订单冲击。
7. `update-daily` 面向当前股票池，建议收盘后运行，不是实时行情服务。

## 测试

```bash
pytest
ruff check src tests
```

更多设计见 [开发规格](docs/DEVELOPMENT_SPEC_v0.1.md) 和 [数据方法](docs/DATA_METHODOLOGY.md)。
