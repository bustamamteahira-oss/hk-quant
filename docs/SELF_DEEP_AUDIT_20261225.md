# HK Quant 全仓库逐行深度自审与 v3.0 升级报告（2026-12-25）

> 审查范围：基线 `2e26a9d` 起，覆盖核心配置/日历、存储与对账、11 个数据源适配器、标签层、6 个研究引擎（含新增 `ml_alpha.py`）、Web 后端与工作进程管理器、Shell 脚本/打包配置、以及前端 `index.html` / `app.css` / `app.js`。  
> 目标约束：**忽略交易成本，唯一研究目标为捕获暴涨与最大化纯毛收益；同时严守严格因果（零前视）与零留出测试集泄漏。**

---

## 1. 核心工程与算法修复总览

### 1.1 核心配置、日历、复权与存储层
- **`src/hkrocket/config.py` / `config/settings.yaml`**：`default_start_date` 对齐权威 `XHKG` 范围（`2007-01-02`）；`load_settings` 显式路径缺失时 fail-closed 报错；`HKROCKET_*` 空字符串回退默认值；`completed_hk_date()` 复用单例 `get_hkex_calendar()`。
- **`src/hkrocket/calendar.py`**：新增 `get_hkex_calendar()` 缓存；`_global_session_index` 拒绝权威范围内非交易日与周末；`sessions_in_range` 改用 `bisect_left`/`bisect_right` 加速；权威边界处严格返回 `None` 避免近似猜假期。
- **`src/hkrocket/adjustment.py`**：`latest_qfq` 取值范围限定在 `ex_date <= bar_max_date`，防止未来除权因子污染历史截止日快照。
- **`src/hkrocket/normalization.py` & `src/hkrocket/storage/duckdb_store.py`**：支持只读连接 `read_only`、`version_on_raw_sha_change=True` 默认值保护历史版本账本、补充 `latest_bar_dates_map` / `_coerce_opt_date` / `get_hkex_calendar()`。

### 1.2 数据源适配器与采集/对账层
- **`src/hkrocket/providers/base.py`**：新增 `normalize_provider_adjustment()` 统一 `""` 与 `"raw"` 语义；收紧 HTTP `429` 正则匹配（`_RATE_LIMIT_429_RE`），防止把股价/代码里的 `"429"` 误判为限流。
- **`akshare_eastmoney.py` / `akshare_sina.py` / `fallback.py` / `hkex_daily_quotations.py` / `hkex_securities_list.py` / `provider_369.py` / `sina_factors.py` / `stooq_archive.py` / `tencent_hk.py` / `tickflow_hk.py`**：统一 `normalize_provider_adjustment`；`fallback.py` 排除官方 `nominal_close_outside_hl_mask` 误杀正常股（保持 `TencentHKProvider` 默认 `req_count=2000` 兼容契约）。
- **`src/hkrocket/ingestion/reconcile.py`**：补齐缺失的 `from ..providers.base import RateLimitError` 导入（`ruff F821` 捕获）；`backfill.py` / `common.py` 同步收口日历与截止日逻辑。

### 1.3 研究与标签引擎（零前视 / 统计诚实）
- **`src/hkrocket/research/pullback_study.py`（`pullback_study_v2_4_causal_limit_audited`）**：
  - 向量化重构 `_compute_causal_structural_arrays` 并严格排除 `vols <= 0` 的零成交日（ATR 仅接受完整正 OHLC）。
  - **修复 Mode B 盘中收盘前视**：先判开盘是否跳空跌破支撑（`opens[p] < support_floor` 立即取消），再判盘中触价成交（`fill_px` 钳制于 `[low, open]`），仅在**未成交**时才检查收盘跌破支撑。
  - 补齐成交日同时触及止盈止损时的保守歧义判定（`OUTCOME_AMBIGUOUS`）及 `signal_mid` 锚点。
  - 保留已干净退出后遇缺口/坏 K 的成交记录（`gap_after_exit` / `partial_after_exit` / `bad_bar_after_exit`），并新增 `bad_bar_after_exit` 与 Mode B 回归测试。
- **`src/hkrocket/research/daily_monitor.py`**：
  - 优先采用同数据包 `signal_date` 的 `tr_close`，杜绝前复权缩放引发伪 `entry_gap_pct`。
  - 入场 K 线全面校验 `_bar_is_valid(O, H, L, C)` + `raw_volume > 0`。
  - `latest_date` / `latest_ret` / `ret_*d_fwd` 严格限制在连续有效可交易前缀内。
  - 回填冷却改用 `bisect_left` 仅查严格早于当前信号的 `sidx < s_i`，防止未来信号反压历史信号。
  - **历史 `as_of` 回放保护**：若既有记录的 `evaluation_as_of_date > eff_max_date`，拒绝回退覆盖。
  - 补齐 `ar20_med` 列、PID 唯一 `mkstemp` 原子写、市场级 `eff_max_date` 与同退出档位新规则合并逻辑。
- **`src/hkrocket/research/surge_study.py`**：扩充 20+ 严格因果特征、修复公司行动连接语义、PID 唯一原子写 Parquet、补齐 `OUTCOME_AMBIGUOUS` 率统计及 `compute_ignition_ranker` 确定性平局打破。
- **`src/hkrocket/research/touch_study.py` & `monte_carlo.py`**：`touch_study` 清理未用变量 `p_c` 并补充 `train/val/test_matched_base_n_raw`；`monte_carlo` 显式输出 `baseline_scope_train/val/test`，并强制 `>= 2` 匹配样本才允许进入 `train_val_pos_splits` / `all_pos_splits` / `passes_mt_bar`。

### 1.4 新增：AI 多头暴涨预测与棘轮/吊灯退出引擎（`src/hkrocket/research/ml_alpha.py`）
- **CLI 入口**：`hkrocket ml-alpha`（`pyproject.toml` 新增可选依赖组 `ml = ["lightgbm>=4.0.0", "scikit-learn>=1.4.0"]`）。
- **三档自动后端**：`lightgbm` → `sklearn`（`HistGradientBoosting`）→ **零外部依赖 `numpy_linear`**（纯 NumPy L2 Ridge + IRLS Logistic；Rank IC 改用纯 pandas `rank(method="average").corr(...)`，彻底移除对 `scipy` 的隐性依赖）。
- **严格因果特征白名单（`ALLOWED_ML_FEATURES`，48 项）**：覆盖复权/原始量比、资金流（`CMF10` / 阳线放量占比）、波动率与振幅收敛比（VCP）、蜡烛微观结构、突破幅度、流动性和严格因果市场宽度/相对强弱；硬编码拒绝 `posthoc` / `fwd` / `mfe` / `mae` / `barrier` 等禁止词元。
- **日线 OHLC 诚实棘轮/吊灯止盈止损（`compute_ratchet_chandelier_exits`）**：第 `k` 天仅使用 `[entry, k-1]` 已收盘 K 线的历史峰值 `peak_high` 更新保护线，避免盘中极值先后顺序前视。
- **关键自审修复**：
  - 修复 `_simulate_slot_portfolio` 提前记账 bug：在 `ex_i <= di` 真实退出日才兑现盈亏，在途仓位按成本计价，循环结束后统一结算未平仓位。
  - 新增 `_by_date_xs_zscore`：测试折仅按**单日截面**标准化，杜绝跨日期测试集分布泄漏。
  - 修复 Python 3.10 f-string 兼容语法与未使用局部变量。

### 1.5 打包、Shell 脚本与 Web 工作台后端（`HKQuantWorkbench/3.0`）
- **`pyproject.toml` / `Makefile`**：补齐 `package-data` 打包静态资源、`ml` 可选依赖组、`make lint` 纳入 `scripts`。
- **Shell 脚本（Bash 3.2 安全）**：`start_workbench.command` 捕获退出码并暂停提示错误；`run_touch_study_local.sh` 修复显式 `OUTPUT_DIR` 递增逻辑；`run_phase2a{3,4,5}_local.sh` 与 `run_full_local.sh` 在 `cd` 前锁定绝对 `SCRIPT_PATH`。
- **`src/hkrocket/web/jobs.py`**：
  - **修复 P0 取消死锁**：`_append_log` 移出 `self._lock`。
  - 独立进程组启动（`start_new_session=True`）+ `SIGTERM → SIGKILL` 清理、取消与 `Popen` 竞争态检查、`shutdown()` 钩子、港时日期目录、自然排序、以及新增白名单动作 `run_pullback_study` 与 `run_ml_alpha`。
- **`src/hkrocket/web/server.py`**：
  - 按路径加锁的 `mkstemp` 原子 JSON 写入、关闭泄漏的台账文件句柄、安全响应头（`nosniff` / `no-referrer` / `SAMEORIGIN`）、`GET` 请求 `Host` 校验、负 `Content-Length` 拒绝、`.json` MIME 类型。
  - 新增 `GET /api/bars`（DuckDB `read_parquet` + `MA5/20/60` + 纸面标记 + 中文名）、`POST /api/manual-paper/clear`、`POST /api/fundamentals`（最高 1,000 只按 200 分批，支持 `mode=intraday` 30s TTL，保留 `GET` 向后兼容）；`/api/workspace` 发现 `pullback_dirs` / `ml_dirs`；`/api/paper-ledger` 附带 `daily_scan`。

### 1.6 前端升级：Quant Terminal v3.0（Obsidian Slate + Light 双主题）
- **视觉重塑**：Obsidian Slate 深色终端（`#070b12` / `#0d1522` / `#131f30`，祖母绿/青色/天蓝/琥珀/玫瑰语义色，**彻底清除紫色 `#a78bfa`**）+ 清晰浅色主题对齐 + `:focus-visible` + 等宽表格数字对齐。
- **15 项前端缺陷修复**：分离 `activeJobId` 与 `inspectedJobId`、清空人工台账调用持久化接口、三态 `ascDefault` 排序、目标包选择器解耦同步开关、`resetCustomEvalState()`、蒙特卡洛默认展示匹配超额与 `95%CI(分块)`、触达矩阵优先 `test_matched_excess_pp` / `test_matched_lift`、无研究目录时自动兜底载入 `daily_scan`、基本面分批 `POST` 且仅成功时标记 `fundAttempted`、防 CSV 公式注入、保留字面 `"none"`、`drawBubbleChart` 改用 `globalAlpha`、默认每页 100 行 + 150ms 防抖搜索、加载 `ml_dirs` / `pullback_dirs`。
- **新交互能力**：顶部运行状态胶囊、`⌘K` / `Ctrl+K` 命令面板与快捷键（`1`–`9` 切 Tab、`/` 搜索、`Esc` 关闭）、**Tab 09 AI 多头预测面板**（净值曲线 + 特征重要性条形图 + AI 信号 + Pullback v2.4 表）、纸面净值曲线、以及**右侧滑出式交互 K 线抽屉**（蜡烛图 + 成交量 + `MA5/20/60` + 买卖标记 + 十字准星 + 快捷备注）。

---

## 2. 仍需诚实说明的已知边界
1. **纯毛收益**：按用户指令未扣除佣金、印花税、买卖价差与滑点。
2. **幸存者偏差**：股票池基于在市普通股，尚未拼入完整退市历史。
3. **无本地行情数据**：Git 仓库不含 `data/`、`dist/`、`reports/`，请在本机用修复后代码重跑 `touch-study`、`pullback-study` 与 `ml-alpha` 获取最新真实市场统计。
4. **CI 覆盖边界**：GitHub Actions 的 `shell-macos` job 仅在 `workflow_dispatch` 手动触发，push 事件上显示 `skipped`。
