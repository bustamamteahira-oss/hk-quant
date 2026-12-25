(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // Constants & metadata (Schema 2.1.0, zero client-side strategy recalculation)
  // ---------------------------------------------------------------------------
  const RULE_META = {
    TOUCH_10D_P15_VR5_P3: { short: "10天+15%", name: "10天冲+15% (5日巨量+突破40日高+市场≥40%·高波动)", role: "短线触达", cls: "t1" },
    TOUCH_15D_P15_VR4_P4: { short: "15天+15%", name: "15天冲+15% (5日放量4倍+近5日≥4天放量·高波动)", role: "短中线触达", cls: "t2" },
    TOUCH_15D_P30_VR5_P4: { short: "15天+30%", name: "15天冲+30% (20日巨量5倍+突破40日高·高波动)", role: "大波段触达", cls: "t3" },
    G_DUAL_RV6_H30_P50_S20: { short: "稳健30天", name: "稳健长波30天 (+50%/-20%, 原G宽30)", role: "低回撤对照", cls: "w" },
    MC_2M_BRK10_P4_H30_P50_S20: { short: "200万30天", name: "200万突破30天 (+50%/-20%, 原MC200万)", role: "高流动对照", cls: "m" },
    G_HYBRID_FRESH_IGNITION: { short: "主推20天", name: "主推低波点火20天 (+30%/-15%, 原G)", role: "稳健主推", cls: "g" },
    I_IGNITION_RANK_TOP5: { short: "低波Top5", name: "低波动突破池排名前5 (原I5)", role: "池内排序", cls: "i" },
    J_IGNITION_RANK_TOP10: { short: "低波Top10", name: "低波动突破池排名前10 (原J10)", role: "池内排序", cls: "i" },
    F_PVB_40D_CLEAN: { short: "40日突破", name: "40日放量突破 (原F)", role: "备选", cls: "f" },
    F_CALM_POOL: { short: "冷静突破池", name: "40日突破且波动<6% (原F冷静)", role: "候选池", cls: "f" },
    D_A2I_RNG30_P2: { short: "低位整理", name: "低波整理突破 (原D)", role: "辅助", cls: "d" },
    C_PVB_20D: { short: "20日突破", name: "20日放量突破 (原C)", role: "突破", cls: "" },
    B_VAS_VR20_AR20_AMT: { short: "放量放额", name: "放量+成交额放大 (原B)", role: "基准", cls: "" },
    A_VAS_VR20_AMT: { short: "放量成交", name: "放量+成交额达标 (原A)", role: "基准", cls: "" },
    E_SURGE_SCORE_TOP20: { short: "旧评分v1", name: "全局评分v1前20 (原E)", role: "旧排名", cls: "" },
    H_SURGE_SCORE_V2_TOP20: { short: "旧评分v2", name: "全局评分v2前20 (原H)", role: "旧排名", cls: "" },
  };

  const RULE_ORDER = [
    "TOUCH_10D_P15_VR5_P3",
    "TOUCH_15D_P15_VR4_P4",
    "TOUCH_15D_P30_VR5_P4",
    "G_DUAL_RV6_H30_P50_S20",
    "MC_2M_BRK10_P4_H30_P50_S20",
    "G_HYBRID_FRESH_IGNITION",
    "I_IGNITION_RANK_TOP5",
    "J_IGNITION_RANK_TOP10",
    "F_PVB_40D_CLEAN",
    "F_CALM_POOL",
    "D_A2I_RNG30_P2",
    "C_PVB_20D",
    "B_VAS_VR20_AR20_AMT",
    "A_VAS_VR20_AMT",
    "E_SURGE_SCORE_TOP20",
    "H_SURGE_SCORE_V2_TOP20",
  ];

  const STUDY_CSV_NAMES = [
    "ablation_abcd.csv",
    "walk_forward_comparison.csv",
    "yearly_stability.csv",
    "rv_20_tier_diagnostics.csv",
    "liquidity_tier_diagnostics.csv",
    "parameter_grid_vas.csv",
    "parameter_grid_pvb.csv",
    "parameter_grid_a2i.csv",
    "surge_score_topk.csv",
    "raw_vs_tr_attribution.csv",
    "raw_vs_tr_flip_securities.csv",
    "window_coverage_diagnostics.csv",
    "tr_verified_status_counts.csv",
    "latest_candidates_full_market.csv",
    "latest_signals_preview.csv",
    "ignition_ranker_comparison.csv",
    "market_regime_daily.csv",
    "regime_diagnostics.csv",
    "barrier_sensitivity.csv",
    "nested_walk_forward_g.csv",
    "daily_scan_latest.csv",
    "paper_track_ledger.csv",
    "paper_track_summary.csv",
    "mc_top_strategies.csv",
    "mc_exit_frontier.csv",
    "mc_feature_importance.csv",
    "touch_xy_frontier.csv",
    "touch_best_by_xy.csv",
    "touch_top_strategies.csv",
    "touch_feature_importance.csv",
    "pullback_comparison.csv",
    "ml_model_comparison.csv",
    "ml_fold_metrics.csv",
    "ml_feature_importance.csv",
    "ml_latest_signals.csv",
    "ml_equity_curve.csv",
    "ml_oos_trades.csv",
    "ml_daily_attribution.csv",
    "ml_data_exclusion_audit.csv",
    "ml_liquidity_tiers.csv",
  ];

  const OOS_RULES = [
    "G_HYBRID_FRESH_IGNITION",
    "I_IGNITION_RANK_TOP5",
    "F_PVB_40D_CLEAN",
    "F_CALM_POOL",
    "D_A2I_RNG30_P2",
    "C_PVB_20D",
  ];

  const TIER_RULES = [
    "G_HYBRID_FRESH_IGNITION",
    "I_IGNITION_RANK_TOP5",
    "F_PVB_40D_CLEAN",
    "D_A2I_RNG30_P2",
  ];

  const STORAGE_NOTES_KEY = "hkq_wb_notes_v2";
  const STORAGE_MANUAL_KEY = "hkq_wb_manual_paper_v2";
  const STORAGE_THEME_KEY = "hkq_wb_theme";
  const STORAGE_MC_PRESET_KEY = "hkq_wb_active_mc_preset_v1";

  const BOOL_COLS = new Set([
    "breakout_10", "breakout_20", "breakout_40",
    "ca_prev_5s", "near_ca_5s_posthoc", "is_post_resume",
    "score_is_complete", "score_v2_is_complete", "ignition_score_is_complete",
    "regime_breadth_40", "regime_breadth_50", "regime_ew_ma60", "regime_on_dual",
    "clean_only", "passes_mt_bar", "all_pos_splits", "all_pos_excess_splits",
    "embargo_applied", "is_adaptive", "in_cooldown_10s", "upper_hit_any_so_far",
    "upper_hit_any_full_window", "exit_day_path_ambiguous", "is_rule_g", "mtm_applied",
    ...RULE_ORDER,
  ]);

  const STR_COLS = new Set([
    "stock_code", "trade_date", "signal_date", "entry_date", "exit_date", "latest_date", "tb_exit_date",
    "train_start_date", "train_end_date", "test_start_date", "test_end_date", "train_end", "test_start", "test_end",
    "board", "win_cov_20_status", "rule", "scope", "scope_note", "tier", "rv20_tier",
    "tr_status", "slice", "evaluation_scope", "score_version", "filter", "vr_mode",
    "config", "selector", "regime_filter", "regime_state", "pool_scope", "record_mode",
    "rules_triggered", "fresh_rules", "hit_reason", "entry_status", "entry_timing", "full_window_status", "tb_status",
    "source_tag", "exit_label", "breakout_mode", "param", "value", "params_json",
    "xy_label", "liquidity_tier", "rule_desc", "best_liq1m_rule_desc",
    "baseline_scope_train", "baseline_scope_val", "baseline_scope_test", "test_matched_ci_status", "test_ci_status",
    "strategy", "label_zh", "feature", "feature_scope", "importance_method", "entry_route", "ml_backend",
    "model", "model_zh", "exit_reason", "top_contrib_code", "active_codes",
    "mode", "mode_label", "fill_assumption", "split",
    "rule_label_zh", "entry_mode", "entry_label_zh", "breakout_level_col",
  ]);

  const state = {
    backendOnline: false,
    workspace: null,
    targetBundle: "",
    activeStudyDir: "",
    activeMcDir: "",
    mcData: {},
    mcSummary: null,
    activeTouchDir: "",
    touchData: {},
    touchSummary: null,
    activeMlDir: "",
    mlData: {},
    mlSummary: null,
    activePullbackDir: "",
    pbData: {},
    pbSummary: null,
    activeMcPreset: loadJsonStorage(STORAGE_MC_PRESET_KEY, null),
    ignoreMcRegime: false,
    activeTab: "overview",
    data: {},
    dailyData: {},
    summaryMd: "",
    notes: loadJsonStorage(STORAGE_NOTES_KEY, {}),
    manualObs: loadJsonStorage(STORAGE_MANUAL_KEY, {}),
    selectedCodes: new Set(),
    watchPreset: loadJsonStorage(STORAGE_MC_PRESET_KEY, null) ? "mc_custom" : "all",
    watchSource: "daily_scan_latest.csv",
    watchSort: { key: "default", dir: "desc" },
    ledPage: 1,
    ledFilteredRows: [],
    mlPosOffset: 0,
    customEval: null,
    autoQuoteTimer: null,
    fundamentals: {},
    fundLoading: false,
    fundAttempted: new Set(),
    gridFilters: {},
    activeJobId: null,
    inspectedJobId: null,
    jobsList: [],
    pollTimer: null,
    hitAreas: new WeakMap(),
    klineCode: "",
    klineDays: 120,
    klineExtraRow: null,
    klinePayload: null,
    klineHoverIdx: -1,
    cmdItems: [],
    cmdSelectedIdx: 0,
  };

  // ---------------------------------------------------------------------------
  // Utilities & CSV parser (preserves leading zeros, maps blanks to null)
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function loadJsonStorage(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJsonStorage(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Ignore storage quota errors in private mode.
    }
  }

  function esc(val) {
    return String(val ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    }[ch]));
  }

  function toast(msg) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.remove("show"), 2800);
  }

  function isFiniteNum(v) {
    return typeof v === "number" && Number.isFinite(v);
  }

  function finiteMin(arr, fallback = 0) {
    const nums = arr.filter(isFiniteNum);
    return nums.length ? Math.min(...nums) : fallback;
  }

  function finiteMax(arr, fallback = 1) {
    const nums = arr.filter(isFiniteNum);
    return nums.length ? Math.max(...nums) : fallback;
  }

  function cssVar(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }

  function seriesPalette() {
    return [
      cssVar("--cyan", "#22d3ee"),
      cssVar("--blue", "#3b82f6"),
      cssVar("--sky", "#38bdf8"),
      cssVar("--amber", "#f59e0b"),
      cssVar("--green", "#10b981"),
      cssVar("--red", "#f43f5e"),
    ];
  }

  function fmtPct(v, digits = 2, signed = false) {
    if (!isFiniteNum(v)) return "—";
    const s = (v * 100).toFixed(digits) + "%";
    return signed && v > 0 ? `+${s}` : s;
  }

  function fmtPp(v, digits = 2) {
    if (!isFiniteNum(v)) return "—";
    const pp = v * 100;
    return `${pp > 0 ? "+" : ""}${pp.toFixed(digits)}pp`;
  }

  function fmtNum(v, digits = 2) {
    if (!isFiniteNum(v)) return "—";
    return v.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtInt(v) {
    if (!isFiniteNum(v)) return "—";
    return Math.round(v).toLocaleString("en-US");
  }

  function fmtHkd(v) {
    if (!isFiniteNum(v)) return "—";
    if (Math.abs(v) >= 1e8) return `${(v / 1e8).toFixed(2)}亿`;
    if (Math.abs(v) >= 1e4) return `${(v / 1e4).toFixed(0)}万`;
    return fmtInt(v);
  }

  function fmtVal(v, type = "text") {
    if (v === null || v === undefined || v === "") return "—";
    if (type === "pct") return fmtPct(v);
    if (type === "spct") return fmtPct(v, 2, true);
    if (type === "pp") return fmtPp(v);
    if (type === "int") return fmtInt(v);
    if (type === "hkd") return fmtHkd(v);
    if (type === "num2") return fmtNum(v, 2);
    if (type === "num4") return fmtNum(v, 4);
    if (type === "bool") return v === true ? "是" : v === false ? "否" : "—";
    return String(v);
  }

  function ruleShort(code) {
    return RULE_META[code]?.short || code;
  }

  function rulePill(code) {
    const m = RULE_META[code] || { short: code, name: code, cls: "" };
    return `<span class="rule-pill ${esc(m.cls)}" title="${esc(m.name)} (${esc(code)})">${esc(m.short)}</span>`;
  }

  function formatSliceLabel(slice) {
    const s = String(slice || "");
    if (s === "ALL_TRACKED_FRESH") return "全部策略合并（新信号去重）";
    if (s === "ALL_TRACKED_INCL_COOLDOWN") return "全部策略合并（含冷却重复）";
    if (s === "LIVE_RECORDED_FRESH") return "仅实盘前向（新信号去重）";
    if (s === "LIVE_RECORDED_INCL_COOLDOWN") return "仅实盘前向（含冷却重复）";
    if (s === "SEEDED_REPLAY_FRESH") return "仅历史回放（新信号去重）";
    if (s === "SEEDED_REPLAY_INCL_COOLDOWN") return "仅历史回放（含冷却重复）";
    if (s === "ML_CH_LIVE_FORWARD") return "ML移动止盈（实盘前向·去重）";
    if (s === "ML_CH_LIVE_ALL") return "ML移动止盈（实盘前向·含冷却）";
    if (s === "ML_CH_REPLAY") return "ML移动止盈（历史回放）";
    if (s === "ML_TB_LIVE_FORWARD") return "ML固定障碍（实盘前向·去重）";
    if (s === "ML_TB_LIVE_ALL") return "ML固定障碍（实盘前向·含冷却）";
    if (s === "ML_TB_REPLAY") return "ML固定障碍（历史回放）";
    if (s === "ML_LEGACY_FIXED_TB_LIVE") return "ML旧版固定（实盘遗留）";
    if (s === "ML_LEGACY_FIXED_TB_REPLAY") return "ML旧版固定（回放遗留）";
    let suffix = "";
    let base = s;
    if (s.endsWith("_LIVE_FRESH")) { base = s.slice(0, -11); suffix = "（实盘前向·去重）"; }
    else if (s.endsWith("_REPLAY_FRESH")) { base = s.slice(0, -13); suffix = "（历史回放·去重）"; }
    else if (s.endsWith("_INCL_COOLDOWN")) { base = s.slice(0, -14); suffix = "（含冷却重复）"; }
    else if (s.endsWith("_FRESH")) { base = s.slice(0, -6); suffix = "（新信号去重）"; }
    const m = RULE_META[base];
    return m ? `${m.short}${suffix}` : s;
  }

  function formatRecordMode(mode) {
    if (mode === "live_recorded") return `<span class="badge badge-good" title="真实日常扫描新记录">实盘前向</span>`;
    if (mode === "seeded_replay") return `<span class="badge badge-blue" title="历史回放预热，仅用于校验算法一致性">历史回放</span>`;
    return esc(mode || "—");
  }

  function formatTbStatus(st) {
    const map = {
      pending_entry: ["待入场", "badge-blue"],
      open: ["持仓中", "badge-blue"],
      complete_upper_hit: ["触及止盈", "badge-good"],
      complete_chandelier_exit: ["移动止盈退出", "badge-good"],
      complete_ratchet_exit: ["棘轮锁利退出", "badge-good"],
      complete_initial_stop: ["初始止损退出", "badge-bad"],
      complete_lower_hit: ["触及止损", "badge-bad"],
      complete_ambiguous_same_day: ["同日双触(按止损)", "badge-warning"],
      complete_timeout: ["到期结算", ""],
      entry_not_tradable_or_invalid: ["次日无法成交", "badge-warning"],
      suspended_or_gap_entry: ["停牌/缺行情超时", "badge-warning"],
      suspended_or_gap_window: ["持有期停牌/缺数据", "badge-warning"],
      incomplete_window_coverage: ["窗口数据不全", "badge-warning"],
      invalid_future_prices: ["未来K线异常", "badge-warning"],
    };
    const hit = map[st];
    if (!hit) return esc(st || "—");
    return hit[1] ? `<span class="badge ${hit[1]}" title="${esc(st)}">${esc(hit[0])}</span>` : `<span class="badge" title="${esc(st)}">${esc(hit[0])}</span>`;
  }

  function buildHitReasonFallback(r, rulesOverride) {
    if (r.hit_reason && String(r.hit_reason).trim()) return String(r.hit_reason).trim();
    const rules = rulesOverride || String(r.rules_triggered || "").split("|").filter(Boolean);
    const amt = isFiniteNum(r.amount) ? r.amount : (isFiniteNum(r.amount_sig) ? r.amount_sig : null);
    const amtS = amt !== null ? `${Math.round(amt / 1e4)}万` : "—";
    const vr5S = isFiniteNum(r.vr5_mean) ? `${r.vr5_mean.toFixed(1)}倍` : "—";
    const vr20S = isFiniteNum(r.vr20_mean) ? `${r.vr20_mean.toFixed(1)}倍` : "—";
    const ar5S = isFiniteNum(r.ar5_med) ? `${r.ar5_med.toFixed(1)}倍` : "—";
    const p5S = isFiniteNum(r.persist_amt_5d) ? `${Math.round(r.persist_amt_5d)}天` : "—";
    const cpS = isFiniteNum(r.close_pos) ? `${Math.round(r.close_pos * 100)}%` : "—";
    const rvS = isFiniteNum(r.rv_20_prev) ? `${(r.rv_20_prev * 100).toFixed(1)}%` : "—";
    const brS = isFiniteNum(r.mkt_breadth_above_ma20) ? `${Math.round(r.mkt_breadth_above_ma20 * 100)}%` : "—";
    const ret5 = isFiniteNum(r.ret_5d) ? r.ret_5d : (isFiniteNum(r.ret_5d_sig) ? r.ret_5d_sig : null);
    const ret5S = ret5 !== null ? `${ret5 >= 0 ? "+" : ""}${(ret5 * 100).toFixed(1)}%` : "—";
    const ret20 = isFiniteNum(r.ret_20d) ? r.ret_20d : (isFiniteNum(r.ret_20d_sig) ? r.ret_20d_sig : null);
    const ret20S = ret20 !== null ? `${ret20 >= 0 ? "+" : ""}${(ret20 * 100).toFixed(1)}%` : "—";
    const cleanS = (r.ca_prev_5s === true || r.is_post_resume === true) ? "含复牌或近5日公告" : "无复牌/公告";
    const out = [];
    rules.forEach((rn) => {
      if (rn === "TOUCH_10D_P15_VR5_P3") out.push(`【10天冲+15%】成交额${amtS}(≥200万) · 5日量比${vr5S}(≥5) · 5日额比${ar5S}(≥3) · 突破40日高 · 收盘位置${cpS}(≥80%) · 5日内${p5S}放量(≥3) · 市场MA20占比${brS}(≥40%) · ${cleanS}`);
      else if (rn === "TOUCH_15D_P15_VR4_P4") out.push(`【15天冲+15%】成交额${amtS}(≥100万) · 5日量比${vr5S}(≥4) · 收盘位置${cpS}(≥70%) · 5日内${p5S}放量(≥4) · 20日涨${ret20S}(≥+5%)`);
      else if (rn === "TOUCH_15D_P30_VR5_P4") out.push(`【15天冲+30%】成交额${amtS}(≥300万) · 20日量比${vr20S}(≥5) · 突破40日高 · 5日内${p5S}放量(≥4) · ${cleanS}`);
      else if (rn === "G_DUAL_RV6_H30_P50_S20") out.push(`【稳健30天】成交额${amtS} · 20日量比${vr20S} · 波动率${rvS}(<6%) · 5日涨${ret5S}(≤35%) · 5日内${p5S}放量`);
      else if (rn === "MC_2M_BRK10_P4_H30_P50_S20") out.push(`【200万30天】成交额${amtS}(≥200万) · 突破10日高 · 5日内${p5S}放量(≥4) · 5日涨${ret5S}(≤25%)`);
      else if (rn === "G_HYBRID_FRESH_IGNITION") out.push(`【主推20天】成交额${amtS} · 20日量比${vr20S} · 突破40日高 · 收盘位置${cpS}(≥70%) · 5日内${p5S}放量(≥3)`);
      else out.push(RULE_META[rn]?.name || rn);
    });
    return out.length ? out.join("；") : "—";
  }

  function parseCsv(text) {
    const rows = [];
    let row = [];
    let cur = "";
    let inQuotes = false;
    const s = String(text || "").replace(/^\uFEFF/, "");
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      if (inQuotes) {
        if (ch === '"' && s[i + 1] === '"') {
          cur += '"';
          i++;
        } else if (ch === '"') {
          inQuotes = false;
        } else {
          cur += ch;
        }
      } else if (ch === '"') {
        inQuotes = true;
      } else if (ch === ",") {
        row.push(cur);
        cur = "";
      } else if (ch === "\n") {
        row.push(cur);
        if (row.some((cell) => cell !== "")) rows.push(row);
        row = [];
        cur = "";
      } else if (ch !== "\r") {
        cur += ch;
      }
    }
    row.push(cur);
    if (row.some((cell) => cell !== "")) rows.push(row);
    if (!rows.length) return [];

    const headers = rows[0].map((h) => h.trim());
    return rows.slice(1).map((cells) => {
      const obj = {};
      headers.forEach((h, idx) => {
        const raw = (cells[idx] ?? "").trim();
        const low = raw.toLowerCase();
        if (raw === "" || low === "nan" || low === "null" || (low === "none" && !STR_COLS.has(h))) {
          obj[h] = null;
        } else if (BOOL_COLS.has(h) && (low === "true" || low === "false")) {
          obj[h] = low === "true";
        } else if (STR_COLS.has(h)) {
          obj[h] = h === "stock_code" && /^\d+$/.test(raw) ? raw.padStart(5, "0") : raw;
        } else if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(raw)) {
          obj[h] = Number(raw);
        } else if (low === "true" || low === "false") {
          obj[h] = low === "true";
        } else {
          obj[h] = raw;
        }
      });
      return obj;
    });
  }

  function csvEscape(v) {
    let s = String(v ?? "");
    if (/^[=+\-@\t\r]/.test(s)) {
      s = `'${s}`;
    }
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function debounce(fn, delayMs = 150) {
    let t = null;
    return (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...args), delayMs);
    };
  }

  function downloadCsv(filename, cols, rows) {
    const lines = [cols.map(csvEscape).join(",")];
    rows.forEach((r) => lines.push(cols.map((c) => csvEscape(r[c])).join(",")));
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  // XSS-safe table builder (always escapes non-custom HTML values).
  function tableHtml(rows, cols, emptyMsg = "暂无数据", sortState = null) {
    if (!rows || !rows.length) {
      return `<div class="empty-note">${esc(emptyMsg)}</div>`;
    }
    const head = cols.map((c) => {
      const tipAttr = c.title ? ` title="${esc(c.title)}"` : "";
      if (c.sortable) {
        const sk = c.sortKey || c.key;
        const active = sortState && sortState.key === sk;
        const ind = active ? (sortState.dir === "asc" ? "▲" : "▼") : "↕";
        const sTip = c.title ? `${c.title}（点击排序）` : "点击排序";
        return `<th class="sortable" data-sort-key="${esc(sk)}" title="${esc(sTip)}">${esc(c.label)}<span class="sort-ind ${active ? "active" : ""}">${ind}</span></th>`;
      }
      return `<th${tipAttr}>${esc(c.label)}</th>`;
    }).join("");
    const body = rows.map((r, idx) => {
      const tds = cols.map((c) => {
        if (c.render) return `<td>${c.render(r[c.key], r, idx)}</td>`;
        const raw = r[c.key];
        const cls = typeof c.cls === "function" ? c.cls(raw, r) : (c.cls || "");
        const txt = c.type ? fmtVal(raw, c.type) : (raw === null || raw === undefined || raw === "" ? "—" : String(raw));
        return `<td class="${esc(cls)}">${esc(txt)}</td>`;
      }).join("");
      return `<tr>${tds}</tr>`;
    }).join("");
    return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function renderHtmlLegend(elId, items) {
    const el = $(elId);
    if (!el) return;
    el.innerHTML = (items || []).map((it) => {
      const swatch = it.dashed
        ? `<span class="legend-line" style="border-top-color:${esc(it.color)}"></span>`
        : `<i class="legend-dot" style="background:${esc(it.color)}"></i>`;
      return `<span class="legend-item">${swatch}<span>${esc(it.label)}</span></span>`;
    }).join("");
  }

  // ---------------------------------------------------------------------------
  // Canvas chart helpers with HiDPI scaling, auto Y-range & hover tooltips
  // ---------------------------------------------------------------------------
  function setupCanvas(canvas, emptyEl, hasData) {
    if (!canvas) return null;
    if (emptyEl) emptyEl.classList.toggle("show", !hasData);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(260, Math.round(rect.width || canvas.parentElement?.clientWidth || 500));
    const h = Math.max(180, Math.round(rect.height || canvas.parentElement?.clientHeight || 260));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    state.hitAreas.set(canvas, []);
    bindCanvasHover(canvas);
    return { ctx, w, h };
  }

  function bindCanvasHover(canvas) {
    if (canvas._hoverBound) return;
    canvas._hoverBound = true;
    canvas.addEventListener("mousemove", (ev) => {
      const areas = state.hitAreas.get(canvas) || [];
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const my = ev.clientY - rect.top;
      let hit = null;
      for (let i = areas.length - 1; i >= 0; i--) {
        const a = areas[i];
        if (a.type === "circle") {
          const dx = mx - a.x;
          const dy = my - a.y;
          if (dx * dx + dy * dy <= (a.r + 5) * (a.r + 5)) { hit = a; break; }
        } else if (mx >= a.x && mx <= a.x + a.w && my >= a.y && my <= a.y + a.h) {
          hit = a;
          break;
        }
      }
      const tip = $("chartTooltip");
      if (!tip) return;
      if (!hit) {
        tip.classList.add("hidden");
        return;
      }
      tip.innerHTML = hit.html;
      tip.classList.remove("hidden");
      const tw = Math.min(280, tip.offsetWidth || 200);
      const th = tip.offsetHeight || 60;
      let lx = ev.clientX + 14;
      let ly = ev.clientY + 14;
      if (lx + tw > window.innerWidth - 10) lx = ev.clientX - tw - 14;
      if (ly + th > window.innerHeight - 10) ly = ev.clientY - th - 14;
      tip.style.left = `${Math.max(8, lx)}px`;
      tip.style.top = `${Math.max(8, ly)}px`;
    });
    canvas.addEventListener("mouseleave", () => {
      $("chartTooltip")?.classList.add("hidden");
    });
  }

  function addHitArea(canvas, area) {
    const arr = state.hitAreas.get(canvas) || [];
    arr.push(area);
    state.hitAreas.set(canvas, arr);
  }

  function drawAxes(ctx, w, h, pad, yMin, yMax, fmtY) {
    const lineCol = cssVar("--line", "#26374a");
    const mutedCol = cssVar("--muted", "#91a1b4");
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    ctx.font = "10px Inter, system-ui, sans-serif";
    ctx.strokeStyle = lineCol;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      const y = pad.t + ph * (1 - t);
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();
      ctx.fillStyle = mutedCol;
      ctx.textAlign = "right";
      ctx.fillText(fmtY(yMin + (yMax - yMin) * t), pad.l - 7, y + 3);
    }
    return {
      pw,
      ph,
      yToPx: (v) => pad.t + ph * (1 - (v - yMin) / Math.max(1e-9, yMax - yMin)),
    };
  }

  function drawRefLine(ctx, w, pad, yPx, label, color) {
    ctx.save();
    ctx.strokeStyle = color || cssVar("--amber", "#e9b65e");
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(pad.l, yPx);
    ctx.lineTo(w - pad.r, yPx);
    ctx.stroke();
    if (label) {
      ctx.font = "10px Inter, system-ui, sans-serif";
      const tw = ctx.measureText(label).width;
      const rx = w - pad.r - tw - 10;
      const ry = Math.max(2, yPx - 16);
      ctx.setLineDash([]);
      ctx.fillStyle = cssVar("--surface", "#111a26");
      ctx.globalAlpha = 0.88;
      ctx.fillRect(rx, ry, tw + 8, 13);
      ctx.globalAlpha = 1;
      ctx.fillStyle = color || cssVar("--amber", "#e9b65e");
      ctx.textAlign = "right";
      ctx.fillText(label, w - pad.r - 6, ry + 10);
    }
    ctx.restore();
  }

  function drawGroupedBars(canvas, emptyEl, legendId, cats, series, opts = {}) {
    const valid = cats.length > 0 && series.some((s) => s.values.some(isFiniteNum));
    const setup = setupCanvas(canvas, emptyEl, valid);
    renderHtmlLegend(legendId, [
      ...series.map((s) => ({ label: s.label, color: s.color })),
      ...(opts.refLine ? [{ label: opts.refLine.label, color: opts.refLine.color || cssVar("--amber", "#e9b65e"), dashed: true }] : []),
    ]);
    if (!setup || !valid) return;
    const { ctx, w, h } = setup;
    const allVals = series.flatMap((s) => s.values.filter(isFiniteNum));
    if (opts.refLine && isFiniteNum(opts.refLine.value)) allVals.push(opts.refLine.value);
    let yMin = opts.min !== undefined ? opts.min : Math.min(0, finiteMin(allVals, 0));
    let yMax = opts.max !== undefined ? opts.max : finiteMax(allVals, 0.1);
    const span = Math.max(1e-6, yMax - yMin);
    if (opts.min === undefined && yMin < 0) yMin -= span * 0.12;
    if (opts.max === undefined) yMax += span * 0.16;

    const pad = { l: 50, r: 16, t: 16, b: 44 };
    const fmtY = opts.fmtY || ((v) => fmtPct(v, 0));
    const { pw, ph, yToPx } = drawAxes(ctx, w, h, pad, yMin, yMax, fmtY);
    if (yMin < 0 && yMax > 0) drawRefLine(ctx, w, pad, yToPx(0), "", cssVar("--line2", "#34485d"));
    if (opts.refLine && isFiniteNum(opts.refLine.value)) {
      drawRefLine(ctx, w, pad, yToPx(opts.refLine.value), opts.refLine.label, opts.refLine.color);
    }

    const groupW = pw / cats.length;
    const barGap = 2;
    const barW = Math.max(4, Math.min(28, (groupW * 0.78 - barGap * (series.length - 1)) / Math.max(1, series.length)));
    const zeroY = yToPx(Math.max(yMin, Math.min(yMax, 0)));
    const mutedCol = cssVar("--muted", "#91a1b4");

    cats.forEach((cat, ci) => {
      const totalW = series.length * barW + (series.length - 1) * barGap;
      const startX = pad.l + ci * groupW + (groupW - totalW) / 2;
      series.forEach((s, si) => {
        const val = s.values[ci];
        if (!isFiniteNum(val)) return;
        const x = startX + si * (barW + barGap);
        const y = yToPx(val);
        const top = Math.min(y, zeroY);
        const bh = Math.max(1, Math.abs(zeroY - y));
        ctx.fillStyle = s.color;
        ctx.fillRect(x, top, barW, bh);
        addHitArea(canvas, {
          type: "rect",
          x: x - 1,
          y: Math.min(top, pad.t + ph - 14),
          w: barW + 2,
          h: Math.max(bh, 14),
          html: `<b>${esc(cat)}</b><br>${esc(s.label)}: <b>${esc(fmtY(val))}</b>`,
        });
      });
      ctx.fillStyle = mutedCol;
      ctx.font = "9.5px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      const lbl = String(cat).length > 14 ? String(cat).slice(0, 13) + "…" : String(cat);
      ctx.fillText(lbl, pad.l + ci * groupW + groupW / 2, h - 16);
    });
  }

  function drawLineChart(canvas, emptyEl, legendId, xLabels, series, opts = {}) {
    const valid = xLabels.length > 0 && series.some((s) => s.values.some(isFiniteNum));
    const setup = setupCanvas(canvas, emptyEl, valid);
    renderHtmlLegend(legendId, [
      ...series.map((s) => ({ label: s.label, color: s.color })),
      ...(opts.refLine ? [{ label: opts.refLine.label, color: opts.refLine.color || cssVar("--amber", "#e9b65e"), dashed: true }] : []),
    ]);
    if (!setup || !valid) return;
    const { ctx, w, h } = setup;
    const allVals = series.flatMap((s) => s.values.filter(isFiniteNum));
    if (opts.refLine && isFiniteNum(opts.refLine.value)) allVals.push(opts.refLine.value);
    let yMin = opts.min !== undefined ? opts.min : finiteMin(allVals, 0);
    let yMax = opts.max !== undefined ? opts.max : finiteMax(allVals, 1);
    const span = Math.max(1e-6, yMax - yMin);
    if (opts.min === undefined) yMin -= span * 0.14;
    if (opts.max === undefined) yMax += span * 0.16;

    const pad = { l: 52, r: 18, t: 16, b: 36 };
    const fmtY = opts.fmtY || ((v) => fmtPct(v, 1));
    const { pw, yToPx } = drawAxes(ctx, w, h, pad, yMin, yMax, fmtY);
    if (opts.refLine && isFiniteNum(opts.refLine.value)) {
      drawRefLine(ctx, w, pad, yToPx(opts.refLine.value), opts.refLine.label, opts.refLine.color);
    }

    const xToPx = (i) => xLabels.length === 1 ? pad.l + pw / 2 : pad.l + (pw * i) / (xLabels.length - 1);
    series.forEach((s) => {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2.1;
      ctx.beginPath();
      let started = false;
      s.values.forEach((v, i) => {
        if (!isFiniteNum(v)) { started = false; return; }
        const x = xToPx(i);
        const y = yToPx(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
      });
      ctx.stroke();

      if (xLabels.length <= 40) {
        s.values.forEach((v, i) => {
          if (!isFiniteNum(v)) return;
          const x = xToPx(i);
          const y = yToPx(v);
          ctx.fillStyle = s.color;
          ctx.beginPath();
          ctx.arc(x, y, 3.2, 0, Math.PI * 2);
          ctx.fill();
          addHitArea(canvas, {
            type: "circle",
            x,
            y,
            r: 5,
            html: `<b>${esc(s.label)}</b><br>${esc(xLabels[i])}: <b>${esc(fmtY(v))}</b>`,
          });
        });
      } else {
        // Subsample hover hit areas for dense daily regime lines.
        const step = Math.max(1, Math.floor(xLabels.length / 80));
        for (let i = 0; i < xLabels.length; i += step) {
          const v = s.values[i];
          if (!isFiniteNum(v)) continue;
          addHitArea(canvas, {
            type: "circle",
            x: xToPx(i),
            y: yToPx(v),
            r: 6,
            html: `<b>${esc(s.label)}</b><br>${esc(xLabels[i])}: <b>${esc(fmtY(v))}</b>`,
          });
        }
      }
    });

    // Sparse X tick labels.
    ctx.fillStyle = cssVar("--muted", "#91a1b4");
    ctx.font = "9.5px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    const maxTicks = Math.min(xLabels.length, 8);
    const tickStep = Math.max(1, Math.ceil((xLabels.length - 1) / Math.max(1, maxTicks - 1)));
    for (let i = 0; i < xLabels.length; i += tickStep) {
      ctx.fillText(String(xLabels[i]), xToPx(i), h - 13);
    }
    if ((xLabels.length - 1) % tickStep !== 0 && xLabels.length > 1) {
      ctx.fillText(String(xLabels[xLabels.length - 1]), xToPx(xLabels.length - 1), h - 13);
    }
  }

  function drawBubbleChart(canvas, emptyEl, rows) {
    const pts = rows.filter((r) => isFiniteNum(r.lower_hit_rate) && isFiniteNum(r.upper_hit_rate));
    const setup = setupCanvas(canvas, emptyEl, pts.length > 0);
    if (!setup || !pts.length) return;
    const { ctx, w, h } = setup;
    const pad = { l: 48, r: 22, t: 18, b: 36 };
    const xMax = Math.max(0.32, finiteMax(pts.map((p) => p.lower_hit_rate), 0.3) * 1.15);
    const yMax = Math.max(0.20, finiteMax(pts.map((p) => p.upper_hit_rate), 0.2) * 1.18);
    const { pw, ph, yToPx } = drawAxes(ctx, w, h, pad, 0, yMax, (v) => fmtPct(v, 0));
    const xToPx = (v) => pad.l + (pw * v) / xMax;

    // X ticks
    ctx.fillStyle = cssVar("--muted", "#91a1b4");
    ctx.font = "10px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const xv = (xMax * i) / 4;
      ctx.fillText(fmtPct(xv, 0), xToPx(xv), h - 13);
    }

    // Break-even diagonal y = 0.5x (+30% / -15% => 33.33% u/(u+l))
    ctx.save();
    ctx.strokeStyle = cssVar("--amber", "#e9b65e");
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(xToPx(0), yToPx(0));
    const endX = Math.min(xMax, yMax * 2);
    ctx.lineTo(xToPx(endX), yToPx(endX * 0.5));
    ctx.stroke();
    ctx.restore();

    const maxSig = Math.max(1, finiteMax(pts.map((p) => p.signal_count), 1));
    const goodCol = cssVar("--cyan", "#42d5c4");
    const badCol = cssVar("--red", "#f07878");
    const textCol = cssVar("--text", "#e8eef5");

    const placed = [];
    pts.forEach((p) => {
      const x = xToPx(p.lower_hit_rate);
      const y = yToPx(p.upper_hit_rate);
      const r = 7 + 16 * Math.sqrt(Math.max(0, p.signal_count || 0) / maxSig);
      const good = isFiniteNum(p.u_over_ul) && p.u_over_ul >= 1 / 3;
      const col = good ? goodCol : badCol;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.save();
      ctx.fillStyle = col;
      ctx.globalAlpha = 0.30;
      ctx.fill();
      ctx.restore();
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      // Collision-avoidant label placement
      const lbl = ruleShort(p.rule);
      let lx = x;
      let ly = y - r - 5;
      const offsets = [
        [0, -r - 6], [0, r + 14], [r + 34, 4], [-r - 34, 4],
        [r + 28, -r - 4], [-r - 28, r + 12], [-r - 28, -r - 4], [r + 28, r + 12],
        [0, -r - 22], [0, r + 30], [r + 48, -14], [-r - 48, -14],
        [r + 48, 20], [-r - 48, 20], [0, -r - 38], [0, r + 44],
      ];
      for (const [ox, oy] of offsets) {
        const cx = Math.max(pad.l + 24, Math.min(w - pad.r - 24, x + ox));
        const cy = Math.max(pad.t + 12, Math.min(pad.t + ph - 4, y + oy));
        if (!placed.some((q) => Math.abs(q.x - cx) < 54 && Math.abs(q.y - cy) < 15)) {
          lx = cx;
          ly = cy;
          break;
        }
      }
      placed.push({ x: lx, y: ly });
      ctx.fillStyle = textCol;
      ctx.font = "bold 10px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(lbl, lx, ly);

      addHitArea(canvas, {
        type: "circle",
        x,
        y,
        r,
        html: [
          `<b>${esc(RULE_META[p.rule]?.name || p.rule)}</b>`,
          `信号数: ${esc(fmtInt(p.signal_count))} · 有效: ${esc(fmtInt(p.valid_label_count))}`,
          `先止盈: ${esc(fmtPct(p.upper_hit_rate))} · 先止损: ${esc(fmtPct(p.lower_hit_rate))}`,
          `u/(u+l): <b>${esc(fmtPct(p.u_over_ul))}</b> · 毛均收益: <b>${esc(fmtPct(p.gross_return_mean, 2, true))}</b>`,
          `Lift: ${esc(fmtNum(p.lift_vs_baseline, 2))}x`,
        ].join("<br>"),
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Tab switching & theme
  // ---------------------------------------------------------------------------
  function activateTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    renderActiveTab();
  }

  function applyTheme(theme) {
    document.documentElement.classList.toggle("light", theme === "light");
    saveJsonStorage(STORAGE_THEME_KEY, theme);
    renderActiveTab();
  }

  // ---------------------------------------------------------------------------
  // Data loading: Backend API mode & Offline folder / recursive drag-drop
  // ---------------------------------------------------------------------------
  function resetCustomEvalState() {
    state.customEval = null;
    $("customEvalResetBtn")?.classList.add("hidden");
    const stEl = $("customEvalStatus");
    if (stEl) {
      stEl.innerHTML = "说明：仅改变<strong>卖出/验证标准</strong>（如 5% / 5天），<strong>不会改变筛选出的股票池</strong>；选股由上方「筛选策略」决定，不改原台账";
    }
  }

  function ingestFilesMap(filesMap, dailyMap = {}, label = "本地目录") {
    state.data = {};
    state.dailyData = {};
    resetCustomEvalState();
    Object.entries(filesMap || {}).forEach(([name, text]) => {
      if (name === "surge_study_latest.md") {
        state.summaryMd = text;
      } else if (name.endsWith(".csv")) {
        state.data[name] = parseCsv(text);
      }
    });
    Object.entries(dailyMap || {}).forEach(([name, text]) => {
      if (name.endsWith(".csv")) state.dailyData[name] = parseCsv(text);
    });
    // Also support daily/ML/pullback files dropped directly inside a flat folder.
    ["daily_scan_latest.csv", "paper_track_ledger.csv", "paper_track_summary.csv"].forEach((k) => {
      if (!state.dailyData[k] && state.data[k]) state.dailyData[k] = state.data[k];
    });
    ["ml_model_comparison.csv", "ml_fold_metrics.csv", "ml_feature_importance.csv", "ml_latest_signals.csv", "ml_equity_curve.csv", "ml_oos_trades.csv", "ml_daily_attribution.csv", "ml_data_exclusion_audit.csv", "ml_liquidity_tiers.csv"].forEach((k) => {
      if (state.data[k] && !hasRows(state.mlData[k])) state.mlData[k] = state.data[k];
    });
    if (state.data["pullback_comparison.csv"] && !hasRows(state.pbData["pullback_comparison.csv"])) {
      state.pbData["pullback_comparison.csv"] = state.data["pullback_comparison.csv"];
    }

    // Smart default candidate source (daily scan > full market > preview)
    const sel = $("candidateSource");
    if (sel) {
      if (hasRows(state.dailyData["daily_scan_latest.csv"])) {
        state.watchSource = "daily_scan_latest.csv";
      } else if (hasRows(state.data["latest_candidates_full_market.csv"])) {
        state.watchSource = "latest_candidates_full_market.csv";
      } else if (hasRows(state.data["latest_signals_preview.csv"])) {
        state.watchSource = "latest_signals_preview.csv";
      }
      sel.value = state.watchSource;
    }

    const loadedCount = Object.keys(state.data).length + Object.keys(state.dailyData).length;
    setLoadState(true, `${label} · ${loadedCount} 张表`);
    $("summaryBtn").disabled = !state.summaryMd;
    $("summaryText").textContent = state.summaryMd || "未找到 surge_study_latest.md";
    const schemaTxt = hasRows(state.data["ignition_ranker_comparison.csv"]) ? "2.1.0" : "2.0.0";
    $("schemaBadge").textContent = schemaTxt;
    renderAll();
  }

  function hasRows(arr) {
    return Array.isArray(arr) && arr.length > 0;
  }

  function setLoadState(ok, text) {
    const el = $("loadState");
    if (!el) return;
    el.innerHTML = `<i class="dot ${ok ? "good" : ""}"></i><span>${esc(text)}</span>`;
  }

  function updateBackendUi() {
    $("backendModeLabel").textContent = state.backendOnline ? "在线 API" : "离线静态";
    $("opsOfflineWarn").classList.toggle("hidden", state.backendOnline);
    $("quickScanBtn").classList.toggle("hidden", !state.backendOnline);
    $("refreshFundamentalsBtn")?.classList.toggle("hidden", !state.backendOnline);
    $("autoQuoteInterval")?.classList.toggle("hidden", !state.backendOnline);
    $("backfillDaysSelect")?.classList.toggle("hidden", !state.backendOnline);
    $("backfill40Btn").classList.toggle("hidden", !state.backendOnline);
    if ($("customEvalBtn")) $("customEvalBtn").disabled = !state.backendOnline;
    if ($("runMlQuickBtn")) $("runMlQuickBtn").disabled = !state.backendOnline || Boolean(state.activeJobId);
    if ($("runPbQuickBtn")) $("runPbQuickBtn").disabled = !state.backendOnline || Boolean(state.activeJobId);
    $("notesSyncTag").textContent = state.backendOnline ? "备注自动同步至本地 JSON" : "备注保存在浏览器 localStorage";
    document.querySelectorAll("[data-job]").forEach((btn) => {
      btn.disabled = !state.backendOnline || Boolean(state.activeJobId);
    });
  }

  async function apiGet(url) {
    const resp = await fetch(url, { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
  }

  async function apiPost(url, body) {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  function populateTargetBundleSelect(bundles) {
    const sel = $("opTargetBundle");
    if (!sel) return;
    if (!bundles || !bundles.length) {
      sel.innerHTML = `<option value="">（尚无 Parquet 数据包）</option>`;
      state.targetBundle = "";
      return;
    }
    sel.innerHTML = bundles.map((b) =>
      `<option value="${esc(b.version)}">${esc(b.version)}${b.policy_version ? ` (${esc(b.policy_version)})` : ""}</option>`
    ).join("");
    if (state.targetBundle && bundles.some((b) => b.version === state.targetBundle)) {
      sel.value = state.targetBundle;
    } else {
      state.targetBundle = bundles[0].version;
      sel.value = state.targetBundle;
    }
  }

  async function bootstrapBackend() {
    try {
      const ws = await apiGet("/api/workspace");
      state.backendOnline = true;
      state.workspace = ws;
      resetCustomEvalState();
      populateTargetBundleSelect(ws.bundles || []);
      updateBackendUi();
      populateStudyDirSelect(ws.study_dirs || []);
      populateMcDirSelect(ws.mc_dirs || []);
      populateTouchDirSelect(ws.touch_dirs || []);
      populateMlDirSelect(ws.ml_dirs || []);
      populatePullbackDirSelect(ws.pullback_dirs || []);
      renderOps();

      const tasks = [];
      if ((ws.mc_dirs || []).length) {
        tasks.push(loadMcDirFromBackend(state.activeMcDir || ws.mc_dirs[0].name));
      }
      if ((ws.touch_dirs || []).length) {
        tasks.push(loadTouchDirFromBackend(state.activeTouchDir || ws.touch_dirs[0].name));
      }
      if ((ws.ml_dirs || []).length) {
        tasks.push(loadMlDirFromBackend(state.activeMlDir || ws.ml_dirs[0].name));
      }
      if ((ws.pullback_dirs || []).length) {
        tasks.push(loadPullbackDirFromBackend(state.activePullbackDir || ws.pullback_dirs[0].name));
      }
      await Promise.all(tasks);

      // Resume polling if a job is currently running.
      if (ws.active_job && ws.active_job.job_id) {
        state.activeJobId = ws.active_job.job_id;
        state.inspectedJobId = ws.active_job.job_id;
        updateTopJobPill(ws.active_job);
        startJobPolling();
      } else {
        updateTopJobPill(null);
      }
      await refreshJobsList();

      const dirs = ws.study_dirs || [];
      if (dirs.length) {
        const preferred = dirs.find((d) => d.has_2a5)?.name || dirs[0].name;
        await loadStudyDirFromBackend(state.activeStudyDir || preferred);
      } else {
        const ledger = await apiGet("/api/paper-ledger").catch(() => null);
        if (ledger) {
          state.notes = ledger.notes || state.notes;
          state.manualObs = ledger.manual_observations || state.manualObs;
          if (ledger.fundamentals && typeof ledger.fundamentals === "object") {
            state.fundamentals = { ...state.fundamentals, ...ledger.fundamentals };
          }
          state.dailyData["daily_scan_latest.csv"] = (ledger.daily_scan || []).map((r) => parseCsvRowObject(r));
          state.dailyData["paper_track_ledger.csv"] = (ledger.ledger || []).map((r) => parseCsvRowObject(r));
          state.dailyData["paper_track_summary.csv"] = (ledger.summary || []).map((r) => parseCsvRowObject(r));
          if (hasRows(state.dailyData["daily_scan_latest.csv"])) {
            state.watchSource = "daily_scan_latest.csv";
            if ($("candidateSource")) $("candidateSource").value = state.watchSource;
          }
        }
        const scanN = (state.dailyData["daily_scan_latest.csv"] || []).length;
        setLoadState(scanN > 0 || (ws.ml_dirs || []).length > 0, scanN > 0 ? `服务在线 · 每日候选 ${scanN} 条` : "服务在线 · 尚无研究输出目录");
        renderAll();
      }
    } catch {
      state.backendOnline = false;
      updateBackendUi();
      updateTopJobPill(null);
      setLoadState(false, "离线静态模式 · 请载入本地目录");
      renderAll();
    }
  }

  function parseCsvRowObject(rawObj) {
    const out = {};
    Object.entries(rawObj || {}).forEach(([h, raw0]) => {
      const raw = String(raw0 ?? "").trim();
      const low = raw.toLowerCase();
      if (raw === "" || low === "nan" || low === "null" || (low === "none" && !STR_COLS.has(h))) {
        out[h] = null;
      } else if (BOOL_COLS.has(h) && (low === "true" || low === "false")) {
        out[h] = low === "true";
      } else if (STR_COLS.has(h)) {
        out[h] = h === "stock_code" && /^\d+$/.test(raw) ? raw.padStart(5, "0") : raw;
      } else if (/^-?\d+(\.\d+)?([eE][+-]?\d+)?$/.test(raw)) {
        out[h] = Number(raw);
      } else if (low === "true" || low === "false") {
        out[h] = low === "true";
      } else {
        out[h] = raw;
      }
    });
    return out;
  }

  function populateStudyDirSelect(dirs) {
    const sel = $("studyDirSelect");
    if (!sel) return;
    if (!dirs.length) {
      sel.classList.add("hidden");
      return;
    }
    sel.classList.remove("hidden");
    sel.innerHTML = dirs.map((d) =>
      `<option value="${esc(d.name)}">${esc(d.name)} (${d.csv_count} CSV${d.has_2a5 ? " · 2A-5" : ""})</option>`
    ).join("");
    if (state.activeStudyDir && dirs.some((d) => d.name === state.activeStudyDir)) {
      sel.value = state.activeStudyDir;
    }
  }

  function populateMcDirSelect(dirs) {
    const sel = $("mcDirSelect");
    if (!sel) return;
    if (!dirs.length) {
      sel.classList.add("hidden");
      return;
    }
    sel.classList.remove("hidden");
    sel.innerHTML = dirs.map((d) =>
      `<option value="${esc(d.name)}">${esc(d.name)} (${fmtInt(d.n_trials_evaluated || d.n_trials_total)} 组)</option>`
    ).join("");
    if (state.activeMcDir && dirs.some((d) => d.name === state.activeMcDir)) {
      sel.value = state.activeMcDir;
    }
  }

  async function loadMcDirFromBackend(dirName) {
    try {
      const bundle = await apiGet(`/api/study-bundle?dir=${encodeURIComponent(dirName)}`);
      state.activeMcDir = bundle.dir;
      if ($("mcDirSelect")) $("mcDirSelect").value = bundle.dir;
      const files = bundle.files || {};
      state.mcData = {};
      ["mc_top_strategies.csv", "mc_exit_frontier.csv", "mc_feature_importance.csv"].forEach((k) => {
        if (files[k]) state.mcData[k] = parseCsv(files[k]);
      });
      try {
        state.mcSummary = files["mc_summary.json"] ? JSON.parse(files["mc_summary.json"]) : null;
      } catch {
        state.mcSummary = null;
      }
      if (state.activeTab === "grids") renderMonteCarlo();
    } catch (err) {
      toast(`加载蒙特卡洛目录失败: ${err.message}`);
    }
  }

  function populateTouchDirSelect(dirs) {
    const sel = $("touchDirSelect");
    if (!sel) return;
    if (!dirs.length) {
      sel.classList.add("hidden");
      return;
    }
    sel.classList.remove("hidden");
    sel.innerHTML = dirs.map((d) =>
      `<option value="${esc(d.name)}">${esc(d.name)} (${fmtInt(d.n_trials_evaluated || d.n_trials_total)} 组)</option>`
    ).join("");
    if (state.activeTouchDir && dirs.some((d) => d.name === state.activeTouchDir)) {
      sel.value = state.activeTouchDir;
    }
  }

  async function loadTouchDirFromBackend(dirName) {
    try {
      const bundle = await apiGet(`/api/study-bundle?dir=${encodeURIComponent(dirName)}`);
      state.activeTouchDir = bundle.dir;
      if ($("touchDirSelect")) $("touchDirSelect").value = bundle.dir;
      const files = bundle.files || {};
      state.touchData = {};
      ["touch_xy_frontier.csv", "touch_best_by_xy.csv", "touch_top_strategies.csv", "touch_feature_importance.csv"].forEach((k) => {
        if (files[k]) state.touchData[k] = parseCsv(files[k]);
      });
      try {
        state.touchSummary = files["touch_summary.json"] ? JSON.parse(files["touch_summary.json"]) : null;
      } catch {
        state.touchSummary = null;
      }
      if (state.activeTab === "grids") renderTouchStudy();
    } catch (err) {
      toast(`加载触达概率目录失败: ${err.message}`);
    }
  }

  function populateMlDirSelect(dirs) {
    const sel = $("mlDirSelect");
    if (!sel) return;
    if (!dirs.length) {
      sel.classList.add("hidden");
      return;
    }
    sel.classList.remove("hidden");
    sel.innerHTML = dirs.map((d) => {
      const tag = Array.isArray(d.models_run) && d.models_run.length > 1
        ? `${d.backend || "ensemble"} · ${d.models_run.length}模型`
        : (d.backend || "");
      return `<option value="${esc(d.name)}">${esc(d.name)}${tag ? ` (${esc(tag)})` : ""}</option>`;
    }).join("");
    if (state.activeMlDir && dirs.some((d) => d.name === state.activeMlDir)) {
      sel.value = state.activeMlDir;
    }
  }

  async function loadMlDirFromBackend(dirName) {
    try {
      const bundle = await apiGet(`/api/study-bundle?dir=${encodeURIComponent(dirName)}`);
      state.activeMlDir = bundle.dir;
      state.mlPosOffset = 0;
      if ($("mlPosStratSelect")) $("mlPosStratSelect").innerHTML = `<option value="">全部策略</option>`;
      $("mlPosPager")?.classList.add("hidden");
      if ($("mlDirSelect")) $("mlDirSelect").value = bundle.dir;
      const files = bundle.files || {};
      state.mlData = {};
      ["ml_model_comparison.csv", "ml_fold_metrics.csv", "ml_feature_importance.csv", "ml_latest_signals.csv", "ml_equity_curve.csv", "ml_oos_trades.csv", "ml_daily_attribution.csv", "ml_data_exclusion_audit.csv", "ml_liquidity_tiers.csv"].forEach((k) => {
        if (files[k]) state.mlData[k] = parseCsv(files[k]);
      });
      try {
        state.mlSummary = files["ml_alpha_summary.json"] ? JSON.parse(files["ml_alpha_summary.json"]) : null;
      } catch {
        state.mlSummary = null;
      }
      if (state.activeTab === "ai") renderAiTab();
    } catch (err) {
      toast(`加载 AI 模型目录失败: ${err.message}`);
    }
  }

  function populatePullbackDirSelect(dirs) {
    const sel = $("pullbackDirSelect");
    if (!sel) return;
    if (!dirs.length) {
      sel.classList.add("hidden");
      return;
    }
    sel.classList.remove("hidden");
    sel.innerHTML = dirs.map((d) => `<option value="${esc(d.name)}">${esc(d.name)}</option>`).join("");
    if (state.activePullbackDir && dirs.some((d) => d.name === state.activePullbackDir)) {
      sel.value = state.activePullbackDir;
    }
  }

  async function loadPullbackDirFromBackend(dirName) {
    try {
      const bundle = await apiGet(`/api/study-bundle?dir=${encodeURIComponent(dirName)}`);
      state.activePullbackDir = bundle.dir;
      if ($("pullbackDirSelect")) $("pullbackDirSelect").value = bundle.dir;
      const files = bundle.files || {};
      state.pbData = {};
      if (files["pullback_comparison.csv"]) {
        state.pbData["pullback_comparison.csv"] = parseCsv(files["pullback_comparison.csv"]);
      }
      try {
        state.pbSummary = files["pullback_summary.json"] ? JSON.parse(files["pullback_summary.json"]) : null;
      } catch {
        state.pbSummary = null;
      }
      if (state.activeTab === "ai") renderPullbackSection();
    } catch (err) {
      toast(`加载回踩研究目录失败: ${err.message}`);
    }
  }

  async function loadStudyDirFromBackend(dirName) {
    try {
      const bundle = await apiGet(`/api/study-bundle?dir=${encodeURIComponent(dirName)}`);
      state.activeStudyDir = bundle.dir;
      if ($("studyDirSelect")) $("studyDirSelect").value = bundle.dir;
      if (bundle.notes && typeof bundle.notes === "object") state.notes = bundle.notes;
      if (bundle.manual_observations && typeof bundle.manual_observations === "object") {
        state.manualObs = bundle.manual_observations;
      }
      if (bundle.fundamentals && typeof bundle.fundamentals === "object") {
        state.fundamentals = { ...state.fundamentals, ...bundle.fundamentals };
      }
      ingestFilesMap(bundle.files || {}, bundle.daily_files || {}, bundle.dir);
    } catch (err) {
      toast(`加载目录失败: ${err.message}`);
    }
  }

  async function loadFileList(files) {
    const filesMap = {};
    for (const f of files) {
      const name = f.name;
      if (STUDY_CSV_NAMES.includes(name) || name === "surge_study_latest.md") {
        filesMap[name] = await f.text();
      } else if (name === "ml_alpha_summary.json") {
        try { state.mlSummary = JSON.parse(await f.text()); } catch { /* ignore */ }
      } else if (name === "pullback_summary.json") {
        try { state.pbSummary = JSON.parse(await f.text()); } catch { /* ignore */ }
      } else if (name === "mc_summary.json") {
        try { state.mcSummary = JSON.parse(await f.text()); } catch { /* ignore */ }
      } else if (name === "touch_summary.json") {
        try { state.touchSummary = JSON.parse(await f.text()); } catch { /* ignore */ }
      }
    }
    if (!Object.keys(filesMap).length) {
      toast("未找到可识别的研究 CSV 文件");
      return;
    }
    ingestFilesMap(filesMap, {}, `离线目录 (${Object.keys(filesMap).length})`);
    toast(`已载入 ${Object.keys(filesMap).length} 个文件`);
  }

  async function readDroppedEntries(dataTransfer) {
    const collected = [];
    async function walk(entry) {
      if (entry.isFile) {
        const file = await new Promise((res, rej) => entry.file(res, rej));
        collected.push(file);
      } else if (entry.isDirectory) {
        const reader = entry.createReader();
        let batch;
        do {
          batch = await new Promise((res, rej) => reader.readEntries(res, rej));
          for (const child of batch) await walk(child);
        } while (batch.length > 0);
      }
    }
    const items = Array.from(dataTransfer.items || []);
    const entries = items.map((it) => it.webkitGetAsEntry?.()).filter(Boolean);
    if (entries.length) {
      for (const e of entries) await walk(e);
      return collected;
    }
    return Array.from(dataTransfer.files || []);
  }

  // ---------------------------------------------------------------------------
  // Render helpers for all 9 tabs
  // ---------------------------------------------------------------------------
  function renderAll() {
    if ($("ruleCountTag")) $("ruleCountTag").textContent = `${RULE_ORDER.length} Rules`;
    renderRegimeBadges();
    renderOverview();
    renderAblation();
    renderOos();
    renderTiers();
    renderGrids();
    renderQuality();
    renderWatchlist();
    renderAutoPaper();
    renderManualPaper();
    renderOps();
    renderAiTab();
  }

  function renderActiveTab() {
    switch (state.activeTab) {
      case "overview": renderOverview(); break;
      case "ablation": renderAblation(); break;
      case "oos": renderOos(); break;
      case "tiers": renderTiers(); break;
      case "grids": renderGrids(); break;
      case "quality": renderQuality(); break;
      case "watchlist": renderWatchlist(); renderAutoPaper(); renderManualPaper(); break;
      case "ops": renderOps(); break;
      case "ai": renderAiTab(); break;
      default: break;
    }
  }

  function latestRegimeRow() {
    const reg = state.data["market_regime_daily.csv"] || [];
    for (let i = reg.length - 1; i >= 0; i--) {
      if (isFiniteNum(reg[i].mkt_breadth_above_ma20)) return reg[i];
    }
    return null;
  }

  function renderRegimeBadges() {
    const row = latestRegimeRow();
    const scanRows = getCandidateRows();
    const sr = scanRows.find((r) => isFiniteNum(r.mkt_breadth_above_ma20));
    const useFull = row && (!sr || String(row.trade_date || "") >= String(sr.trade_date || ""));
    const chosen = useFull ? row : (sr || row);
    const breadth = chosen?.mkt_breadth_above_ma20;
    const dual = chosen?.regime_on_dual;
    const date = chosen?.trade_date || scanRows[0]?.trade_date || "—";

    const cls = dual === true ? "regime-pill on" : dual === false ? "regime-pill off" : "regime-pill";
    const label = dual === true
      ? `市场状态 ON · 宽度 ${fmtPct(breadth, 1)}`
      : dual === false
        ? `市场状态 OFF (偏弱防守) · 宽度 ${fmtPct(breadth, 1)}`
        : "市场状态：—";

    ["overviewRegime", "watchRegime"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.className = cls;
        el.textContent = label;
      }
    });
    if ($("overviewDate")) $("overviewDate").textContent = date !== "—" ? `数据截至 ${date}` : "尚未载入数据";
    if ($("watchDate")) $("watchDate").textContent = `数据日期：${date}`;
  }

  function getAblationRows(horizon = 20, scope = "all") {
    const rows = (state.data["ablation_abcd.csv"] || []).filter(
      (r) => Number(r.horizon) === Number(horizon) && (r.scope || "all") === scope
    );
    return rows.sort((a, b) => {
      const ia = RULE_ORDER.indexOf(a.rule);
      const ib = RULE_ORDER.indexOf(b.rule);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }

  function renderKpis(elId, items) {
    const el = $(elId);
    if (!el) return;
    el.innerHTML = items.map((it) => `
      <div class="kpi ${it.val === "—" ? "empty" : ""}">
        <span>${esc(it.label)}</span>
        <strong class="${esc(it.cls || "")}">${esc(it.val)}</strong>
        <small>${esc(it.sub || "")}</small>
      </div>
    `).join("");
  }

  // Tab 01 Overview
  function renderOverview() {
    const rows = getAblationRows(20, "all");
    const byRule = Object.fromEntries(rows.map((r) => [r.rule, r]));
    const g = byRule["G_HYBRID_FRESH_IGNITION"];
    const i5 = byRule["I_IGNITION_RANK_TOP5"];
    const regOn = (state.data["regime_diagnostics.csv"] || []).find(
      (r) => r.rule === "G_HYBRID_FRESH_IGNITION" && r.regime_filter === "dual_b45_and_ma60" && r.regime_state === "ON"
    );
    const cands = getCandidateRows();
    const gCnt = cands.filter((r) => r.G_HYBRID_FRESH_IGNITION === true).length;

    renderKpis("overviewKpis", [
      {
        label: "G 主推 · u/(u+l)条件比",
        val: fmtPct(g?.u_over_ul),
        cls: isFiniteNum(g?.u_over_ul) ? (g.u_over_ul >= 1 / 3 ? "pos" : "neg") : "",
        sub: g ? `纯二元参考 33.33%（不含超时） · ${fmtInt(g.valid_label_count)} 样本` : "等待 ablation_abcd.csv",
      },
      {
        label: "G 主推 · 毛均收益",
        val: fmtPct(g?.gross_return_mean, 2, true),
        cls: isFiniteNum(g?.gross_return_mean) ? (g.gross_return_mean >= 0 ? "pos" : "neg") : "",
        sub: g ? `Lift ${fmtNum(g.lift_vs_baseline, 2)}x · 月均 ${fmtNum(g.signals_per_month, 1)}` : "纯毛收益",
      },
      {
        label: "I5 池内Top5 · u/(u+l)",
        val: fmtPct(i5?.u_over_ul),
        cls: isFiniteNum(i5?.u_over_ul) ? (i5.u_over_ul >= 1 / 3 ? "pos" : "neg") : "",
        sub: i5 ? `毛均 ${fmtPct(i5.gross_return_mean, 2, true)} · ${fmtInt(i5.valid_label_count)} 样本` : "Phase 2A-5 P0-1",
      },
      {
        label: "G + 状态开关 ON",
        val: fmtPct(regOn?.u_over_ul),
        cls: isFiniteNum(regOn?.u_over_ul) ? "pos" : "",
        sub: regOn ? `毛均 ${fmtPct(regOn.gross_return_mean, 2, true)} · 保留 ${fmtPct(regOn.signal_retention_rate, 0)}` : "dual_b45_and_ma60",
      },
      {
        label: "最新候选 / G 主推",
        val: cands.length ? `${cands.length} / ${gCnt}` : "—",
        sub: cands.length ? `${cands[0].trade_date || ""} 收盘扫描` : "等待候选文件",
      },
    ]);

    drawBubbleChart($("bubbleChart"), $("bubbleEmpty"), rows);

    const cardHost = $("strategyCards");
    if (cardHost) {
      cardHost.innerHTML = RULE_ORDER.map((code) => {
        const m = RULE_META[code];
        const r = byRule[code];
        return `<div class="strategy-row">
          <div class="strategy-letter">${esc(m.short)}</div>
          <div>
            <div class="strategy-name">${esc(m.name)}</div>
            <div class="strategy-desc">${r ? `u/(u+l) ${fmtPct(r.u_over_ul)} · 毛均 ${fmtPct(r.gross_return_mean, 2, true)} · 信号 ${fmtInt(r.signal_count)}` : "暂无本轮数据"}</div>
          </div>
          <span class="tag">${esc(m.role)}</span>
        </div>`;
      }).join("");
    }

    $("overviewTable").innerHTML = tableHtml(rows, [
      { key: "rule", label: "规则", render: (v) => `${rulePill(v)} <span class="table-code">${esc(v)}</span>` },
      { key: "signal_count", label: "信号数", type: "int" },
      { key: "signals_per_month", label: "月均", type: "num2" },
      { key: "upper_hit_rate", label: "先止盈", type: "pct" },
      { key: "upper_hit_any_rate", label: "曾触止盈", type: "pct" },
      { key: "lower_hit_rate", label: "先止损", type: "pct" },
      { key: "u_over_ul", label: "u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "gross_return_mean", label: "毛均收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "lift_vs_baseline", label: "Lift", type: "num2" },
      { key: "valid_label_coverage", label: "完整率", type: "pct" },
    ], "载入研究目录后显示 A–J 总览");
  }

  // Tab 02 Ablation & Barrier Sensitivity
  function renderAblation() {
    const h = Number($("horizonSelect")?.value || 20);
    const scope = $("scopeSelect")?.value || "all";
    $("posthocWarning")?.classList.toggle("hidden", scope !== "ex_ca_resume_posthoc");
    const rows = getAblationRows(h, scope);
    $("ablationCount").textContent = `${rows.length} 条规则 · h=${h} · ${scope}`;

    const pal = seriesPalette();
    const cats = rows.map((r) => ruleShort(r.rule));
    drawGroupedBars($("ablationChart"), $("ablationEmpty"), "ablationLegend", cats, [
      { label: "先止盈", color: pal[0], values: rows.map((r) => r.upper_hit_rate) },
      { label: "曾触止盈", color: pal[1], values: rows.map((r) => r.upper_hit_any_rate) },
      { label: "先止损", color: pal[5], values: rows.map((r) => r.lower_hit_rate) },
      { label: "超时", color: pal[3], values: rows.map((r) => r.timeout_rate) },
    ]);

    drawGroupedBars($("speedChart"), $("speedEmpty"), "speedLegend", cats, [
      { label: "3日+10%", color: pal[2], values: rows.map((r) => r.hit_10pct_3d_rate) },
      { label: "5日+15%", color: pal[1], values: rows.map((r) => r.hit_15pct_5d_rate) },
      { label: "10日+20%", color: pal[0], values: rows.map((r) => r.hit_20pct_10d_rate) },
    ]);

    $("ablationTable").innerHTML = tableHtml(rows, [
      { key: "rule", label: "规则", render: (v) => `${rulePill(v)} ${esc(v)}` },
      { key: "signal_count", label: "信号数", type: "int" },
      { key: "valid_label_count", label: "有效标签", type: "int" },
      { key: "valid_label_coverage", label: "覆盖率", type: "pct" },
      { key: "upper_hit_rate", label: "先止盈", type: "pct" },
      { key: "upper_hit_any_rate", label: "曾触止盈", type: "pct" },
      { key: "lower_hit_rate", label: "先止损", type: "pct" },
      { key: "ambiguous_rate", label: "模糊日", type: "pct" },
      { key: "u_over_ul", label: "u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "gross_return_mean", label: "毛均收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "mfe_median", label: "MFE中位", type: "spct" },
      { key: "mae_median", label: "MAE中位", type: "spct" },
      { key: "holding_sessions_median", label: "持有中位(日)", type: "num2" },
    ]);

    const bRule = $("barrierRuleFilter")?.value || "G_HYBRID_FRESH_IGNITION";
    const bRows = (state.data["barrier_sensitivity.csv"] || []).filter((r) => r.rule === bRule);
    $("barrierTable").innerHTML = tableHtml(bRows, [
      { key: "config", label: "障碍配置", render: (v) => `<span class="table-code">${esc(v)}</span>` },
      { key: "horizon", label: "周期", type: "int" },
      { key: "is_adaptive", label: "自适应", type: "bool" },
      { key: "valid_label_count", label: "有效样本", type: "int" },
      { key: "avg_pt_pct", label: "平均止盈", type: "spct" },
      { key: "avg_sl_pct", label: "平均止损", type: "spct" },
      { key: "breakeven_u_over_ul", label: "纯二元参考线", type: "pct" },
      { key: "upper_hit_rate", label: "先止盈", type: "pct" },
      { key: "lower_hit_rate", label: "先止损", type: "pct" },
      { key: "u_over_ul", label: "u/(u+l)", type: "pct" },
      { key: "edge_vs_breakeven_pp", label: "超参考线", type: "pp", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "gross_return_mean", label: "毛均收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "holding_sessions_median", label: "持有中位(日)", type: "num2" },
    ], "未载入 barrier_sensitivity.csv（Phase 2A-5 P1-1）");
  }

  // Tab 03 OOS & Nested Walk-Forward
  function renderOos() {
    const wf = state.data["walk_forward_comparison.csv"] || [];
    const folds = [...new Set(wf.map((r) => String(r.fold_id)))].sort((a, b) => Number(a) - Number(b));
    const gWf = wf.filter((r) => r.rule === "G_HYBRID_FRESH_IGNITION");
    const avg = (arr) => {
      const nums = arr.filter(isFiniteNum);
      return nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : null;
    };

    renderKpis("oosKpis", [
      { label: "Walk-Forward 折数", val: folds.length ? String(folds.length) : "—", sub: "严格向前 Purged WF" },
      {
        label: "G 折均 u/(u+l)",
        val: fmtPct(avg(gWf.map((r) => r.test_u_over_ul))),
        cls: isFiniteNum(avg(gWf.map((r) => r.test_u_over_ul))) ? (avg(gWf.map((r) => r.test_u_over_ul)) >= 1 / 3 ? "pos" : "neg") : "",
        sub: "固定规则 OOS 评估",
      },
      {
        label: "G 折均毛收益",
        val: fmtPct(avg(gWf.map((r) => r.test_gross_return_mean)), 2, true),
        cls: isFiniteNum(avg(gWf.map((r) => r.test_gross_return_mean))) ? (avg(gWf.map((r) => r.test_gross_return_mean)) >= 0 ? "pos" : "neg") : "",
        sub: "纯毛收益，不含费用",
      },
      {
        label: "G 折均 Lift(同折基准)",
        val: fmtNum(avg(gWf.map((r) => r.lift_vs_test_baseline)), 2),
        sub: "vs test_baseline_upper_rate",
      },
    ]);

    // Timeline
    const tl = $("foldTimeline");
    if (tl) {
      const byFold = folds.map((f) => wf.find((r) => String(r.fold_id) === f)).filter(Boolean);
      const tStarts = byFold.map((r) => Date.parse(r.train_start_date)).filter(isFiniteNum);
      const tEnds = byFold.map((r) => Date.parse(r.test_end_date)).filter(isFiniteNum);
      const minT = tStarts.length ? Math.min(...tStarts) : 0;
      const maxT = tEnds.length ? Math.max(...tEnds) : 1;
      const spanT = Math.max(1, maxT - minT);
      tl.innerHTML = byFold.length ? byFold.map((r) => {
        const trS = ((Date.parse(r.train_start_date) - minT) / spanT) * 100;
        const trE = ((Date.parse(r.train_end_date) - minT) / spanT) * 100;
        const teS = ((Date.parse(r.test_start_date) - minT) / spanT) * 100;
        const teE = ((Date.parse(r.test_end_date) - minT) / spanT) * 100;
        return `<div class="timeline-row">
          <div class="timeline-id">Fold ${esc(r.fold_id)}</div>
          <div>
            <div class="timeline-dates"><span>训练 ${esc(r.train_start_date)} → ${esc(r.train_end_date)}</span><span>测试 ${esc(r.test_start_date)} → ${esc(r.test_end_date)}</span></div>
            <div class="timeline-track">
              <div class="timeline-train" style="left:${trS}%;width:${Math.max(1, trE - trS)}%"></div>
              <div class="timeline-purge" style="left:${trE}%;width:${Math.max(0.8, teS - trE)}%"></div>
              <div class="timeline-test" style="left:${teS}%;width:${Math.max(1, teE - teS)}%"></div>
            </div>
          </div>
        </div>`;
      }).join("") : `<div class="empty-note">等待 walk_forward_comparison.csv</div>`;
    }

    const pal = seriesPalette();
    const wfMetric = $("wfMetric")?.value || "test_u_over_ul";
    const wfPresentRules = OOS_RULES.filter((code) => wf.some((r) => r.rule === code));
    const wfSeries = wfPresentRules.map((code, i) => ({
      label: ruleShort(code),
      color: pal[i % pal.length],
      values: folds.map((f) => wf.find((r) => r.rule === code && String(r.fold_id) === f)?.[wfMetric] ?? null),
    }));
    const wfRef = wfMetric === "test_u_over_ul"
      ? { value: 1 / 3, label: "33.33% 二元参考线" }
      : wfMetric === "test_gross_return_mean"
        ? { value: 0, label: "0% 基准" }
        : wfMetric.startsWith("lift_")
          ? { value: 1, label: "1.0x 无Lift" }
          : null;
    drawLineChart(
      $("wfChart"),
      $("wfEmpty"),
      "wfLegend",
      folds.map((f) => `F${f}`),
      wfSeries,
      {
        refLine: wfRef,
        fmtY: (v) => wfMetric.startsWith("lift_") ? `${v.toFixed(2)}x` : fmtPct(v, 1, wfMetric === "test_gross_return_mean"),
      }
    );

    const ys = (state.data["yearly_stability.csv"] || []).filter((r) => !r.horizon || Number(r.horizon) === 20);
    const years = [...new Set(ys.map((r) => String(r.year)))].sort();
    const yMetric = $("yearMetric")?.value || "u_over_ul";
    const yPresent = OOS_RULES.filter((code) => ys.some((r) => r.rule === code));
    const ySeries = yPresent.map((code, i) => ({
      label: ruleShort(code),
      color: pal[i % pal.length],
      values: years.map((yr) => ys.find((r) => r.rule === code && String(r.year) === yr)?.[yMetric] ?? null),
    }));
    const yRef = yMetric === "u_over_ul"
      ? { value: 1 / 3, label: "33.33%" }
      : yMetric === "gross_return_mean"
        ? { value: 0, label: "0%" }
        : yMetric === "lift_vs_baseline"
          ? { value: 1, label: "1.0x" }
          : null;
    drawLineChart(
      $("yearChart"),
      $("yearEmpty"),
      "yearLegend",
      years,
      ySeries,
      {
        refLine: yRef,
        fmtY: (v) => yMetric === "signal_count" ? fmtInt(v) : yMetric === "lift_vs_baseline" ? `${v.toFixed(2)}x` : fmtPct(v, 1, yMetric === "gross_return_mean"),
      }
    );

    // Nested WF table
    const nested = state.data["nested_walk_forward_g.csv"] || [];
    $("nestedWfTable").innerHTML = tableHtml(nested, [
      { key: "fold_id", label: "Fold", render: (v) => `F${esc(v)}` },
      { key: "selector", label: "选择器", render: (v) => `<span class="table-code">${esc(v)}</span>` },
      { key: "selected_breakout_days", label: "突破日", type: "int" },
      { key: "selected_range_20_max", label: "振幅上限", type: "pct" },
      { key: "selected_persist_5d_min", label: "5日放量≥天", type: "int" },
      { key: "selected_ret_5d_max", label: "5日涨上限", type: "pct" },
      { key: "train_u_over_ul", label: "训练 u/(u+l)", type: "pct" },
      { key: "test_valid_signals", label: "测试信号", type: "int" },
      { key: "test_u_over_ul", label: "测试 u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "test_gross_return_mean", label: "测试毛均", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "test_baseline_u_over_ul", label: "同折基准", type: "pct" },
      { key: "train_to_test_u_over_ul_gap", label: "过拟合差", type: "spct" },
    ], "未载入 nested_walk_forward_g.csv（Phase 2A-5 P1-2）");

    // Audit table
    const gAudit = wf.filter((r) => r.rule === "G_HYBRID_FRESH_IGNITION");
    $("wfAudit").innerHTML = tableHtml(gAudit.length ? gAudit : wf.slice(0, 12), [
      { key: "fold_id", label: "Fold", render: (v) => `F${esc(v)}` },
      { key: "train_n", label: "训练行", type: "int" },
      { key: "purged_count", label: "Purge行", type: "int" },
      { key: "excluded_immature_count", label: "排除尾端", type: "int" },
      { key: "post_test_embargo_window_count", label: "Embargo诊断", type: "int" },
      { key: "embargo_applied", label: "应用Embargo", type: "bool" },
      { key: "test_signal_count", label: "测试信号", type: "int" },
      { key: "test_valid_label_count", label: "测试有效", type: "int" },
      { key: "test_valid_label_coverage", label: "覆盖率", type: "pct" },
      { key: "test_baseline_upper_rate", label: "测试基准先止盈", type: "pct" },
      { key: "test_baseline_u_over_ul", label: "测试基准u/(u+l)", type: "pct" },
    ]);
  }

  // Tab 04 Regime & Tiers
  function renderTiers() {
    const pal = seriesPalette();
    const regDaily = (state.data["market_regime_daily.csv"] || []).filter((r) => isFiniteNum(r.mkt_breadth_above_ma20));
    // Subsample gracefully for fast rendering across 1,700+ days.
    const step = Math.max(1, Math.floor(regDaily.length / 260));
    const sampled = regDaily.filter((_, i) => i % step === 0 || i === regDaily.length - 1);
    drawLineChart(
      $("regimeChart"),
      $("regimeEmpty"),
      "regimeLegend",
      sampled.map((r) => String(r.trade_date || "").slice(0, 7)),
      [
        { label: "站上 MA20 宽度", color: pal[0], values: sampled.map((r) => r.mkt_breadth_above_ma20), width: 1.8 },
        { label: "20日正收益宽度", color: pal[1], values: sampled.map((r) => r.mkt_breadth_pos20), width: 1.3 },
      ],
      {
        min: 0,
        max: 1,
        refLine: { value: 0.45, label: "45% 开关阈值", color: pal[3] },
        fmtY: (v) => fmtPct(v, 0),
      }
    );

    const regRule = $("regimeRuleFilter")?.value || "G_HYBRID_FRESH_IGNITION";
    const regRows = (state.data["regime_diagnostics.csv"] || []).filter((r) => r.rule === regRule);
    $("regimeTable").innerHTML = tableHtml(regRows, [
      { key: "regime_filter", label: "状态过滤器", render: (v) => `<span class="table-code">${esc(v)}</span>` },
      { key: "regime_state", label: "状态", render: (v) => `<span class="badge ${v === "ON" ? "badge-good" : "badge-warning"}">${esc(v)}</span>` },
      { key: "signal_count", label: "信号数", type: "int" },
      { key: "signal_retention_rate", label: "信号保留率", type: "pct" },
      { key: "u_over_ul", label: "u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "gross_return_mean", label: "毛均收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "weak_yrs_valid_n", label: "弱市有效数", type: "int" },
      { key: "weak_yrs_u_over_ul", label: "弱市 u/(u+l)", type: "pct" },
      { key: "weak_yrs_gross_return_mean", label: "弱市毛均", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
    ], "未载入 regime_diagnostics.csv（Phase 2A-5 P1-1）");

    // RV20 chart & baseline comparison
    const rvAll = state.data["rv_20_tier_diagnostics.csv"] || [];
    const rvOrder = ["rv20_<2%", "rv20_2%_4%", "rv20_4%_6%", "rv20_6%_10%", "rv20_>=10%"];
    const rvCats = rvOrder.filter((t) => rvAll.some((r) => r.rv20_tier === t));
    const rvSeries = TIER_RULES.filter((c) => rvAll.some((r) => r.rule === c)).map((code, i) => ({
      label: ruleShort(code),
      color: pal[i % pal.length],
      values: rvCats.map((t) => rvAll.find((r) => r.rule === code && r.rv20_tier === t)?.u_over_ul ?? null),
    }));
    if (rvAll.some((r) => isFiniteNum(r.tier_baseline_u_over_ul))) {
      rvSeries.push({
        label: "同档全市场基准",
        color: cssVar("--muted", "#91a1b4"),
        values: rvCats.map((t) => rvAll.find((r) => r.rv20_tier === t && isFiniteNum(r.tier_baseline_u_over_ul))?.tier_baseline_u_over_ul ?? null),
      });
    }
    drawGroupedBars($("rvChart"), $("rvEmpty"), "rvLegend", rvCats, rvSeries, {
      min: 0,
      refLine: { value: 1 / 3, label: "33.33% 二元参考线", color: pal[3] },
    });

    const rvFocus = rvAll.filter((r) => r.rule === "G_HYBRID_FRESH_IGNITION" || r.rule === "I_IGNITION_RANK_TOP5");
    $("rvTierTable").innerHTML = tableHtml(rvFocus.length ? rvFocus : rvAll, [
      { key: "rule", label: "规则", render: (v) => rulePill(v) },
      { key: "rv20_tier", label: "RV20 分档" },
      { key: "valid_label_count", label: "有效数", type: "int" },
      { key: "u_over_ul", label: "策略 u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "tier_baseline_u_over_ul", label: "同档基准", type: "pct" },
      { key: "gross_return_mean", label: "毛均收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "tier_baseline_gross_return_mean", label: "基准毛均", type: "spct" },
    ], "等待 rv_20_tier_diagnostics.csv");

    // Liquidity & price tiers separated cleanly
    const liq = state.data["liquidity_tier_diagnostics.csv"] || [];
    const amtRows = liq.filter((r) => String(r.tier || "").startsWith("amt_"));
    const priceRows = liq.filter((r) => String(r.tier || "").startsWith("raw_close_"));
    drawGroupedBars($("amountTierChart"), $("amountTierEmpty"), "amountTierLegend",
      amtRows.map((r) => String(r.tier).replace("amt_med20_", "")),
      [
        { label: "u/(u+l)", color: pal[0], values: amtRows.map((r) => r.u_over_ul) },
        { label: "先止盈", color: pal[1], values: amtRows.map((r) => r.upper_hit_rate) },
      ],
      { refLine: { value: 1 / 3, label: "33.33%", color: pal[3] } }
    );
    drawGroupedBars($("priceTierChart"), $("priceTierEmpty"), "priceTierLegend",
      priceRows.map((r) => String(r.tier).replace("raw_close_", "")),
      [
        { label: "u/(u+l)", color: pal[2], values: priceRows.map((r) => r.u_over_ul) },
        { label: "先止盈", color: pal[0], values: priceRows.map((r) => r.upper_hit_rate) },
      ],
      { refLine: { value: 1 / 3, label: "33.33%", color: pal[3] } }
    );
    $("liqTierTable").innerHTML = tableHtml(liq, [
      { key: "tier", label: "分档" },
      { key: "valid_label_count", label: "有效数", type: "int" },
      { key: "upper_hit_rate", label: "先止盈", type: "pct" },
      { key: "u_over_ul", label: "u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "gross_return_mean", label: "毛均收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "tier_baseline_upper_rate", label: "基准先止盈", type: "pct" },
    ], "等待 liquidity_tier_diagnostics.csv");
  }

  // Tab 05 Grids & Ignition Ranker
  function renderGrids() {
    const rankRows = state.data["ignition_ranker_comparison.csv"] || [];
    $("rankerTable").innerHTML = tableHtml(rankRows, [
      { key: "rule", label: "规则", render: (v) => `${rulePill(v)} ${esc(v)}` },
      { key: "pool_scope", label: "候选池口径" },
      { key: "valid_label_count", label: "全样本有效", type: "int" },
      { key: "u_over_ul", label: "全样本 u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "gross_return_mean", label: "全样本毛均", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "oos_valid_signals", label: "OOS 信号", type: "int" },
      { key: "oos_u_over_ul_mean", label: "OOS 折均u/(u+l)", type: "pct" },
      { key: "oos_gross_return_mean", label: "OOS 折均毛收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "oos_u_over_ul_weighted", label: "OOS 加权u/(u+l)", type: "pct" },
      { key: "oos_gross_return_weighted", label: "OOS 加权毛收益", type: "spct" },
    ], "未载入 ignition_ranker_comparison.csv（Phase 2A-5 P0-1）");

    const algo = $("gridAlgo")?.value || "vas";
    const metric = $("gridMetric")?.value || "u_over_ul";
    const fileMap = {
      vas: "parameter_grid_vas.csv",
      pvb: "parameter_grid_pvb.csv",
      a2i: "parameter_grid_a2i.csv",
    };
    const cfgMap = {
      vas: { title: "VAS 参数热力图", sub: "VR 倍数 × 成交金额门槛", xKey: "z_hkd", yKey: "vr_min", filters: ["lookback", "vr_mode", "ar_min", "active_days_min"] },
      pvb: { title: "PVB 参数热力图", sub: "突破周期 × 成交金额门槛", xKey: "z_hkd", yKey: "breakout_days", filters: ["close_pos_min"] },
      a2i: { title: "A2I 参数热力图", sub: "振幅上限 × 5日放量天数(≥1.5x中位)", xKey: "persist_5d_min", yKey: "range_20_max", filters: ["z_hkd"] },
    };
    const cfg = cfgMap[algo];
    const rows = state.data[fileMap[algo]] || [];
    $("gridTitle").textContent = cfg.title;
    $("gridSubtitle").textContent = cfg.sub;

    // Render slice filters; for sparse grids seed from the richest valid combination.
    const filterHost = $("gridFilters");
    const stateKey = `${algo}:`;
    if (rows.length && cfg.filters.some((fk) => state.gridFilters[stateKey + fk] === undefined)) {
      const counts = new Map();
      rows.forEach((r) => {
        const tuple = cfg.filters.map((fk) => String(r[fk] ?? ""));
        const sig = tuple.join("\x1f");
        counts.set(sig, (counts.get(sig) || 0) + 1);
      });
      const preferred = { lookback: "20", vr_mode: "mean", ar_min: "2", active_days_min: "10" };
      const bestSig = [...counts.entries()].sort((a, b) => {
        const ta = a[0].split("\x1f");
        const tb = b[0].split("\x1f");
        const pa = cfg.filters.reduce((s, fk, i) => s + (preferred[fk] && String(Number(ta[i]) || ta[i]) === preferred[fk] ? 1 : 0), 0);
        const pb = cfg.filters.reduce((s, fk, i) => s + (preferred[fk] && String(Number(tb[i]) || tb[i]) === preferred[fk] ? 1 : 0), 0);
        return (b[1] - a[1]) || (pb - pa);
      })[0][0].split("\x1f");
      cfg.filters.forEach((fk, i) => {
        if (state.gridFilters[stateKey + fk] === undefined) {
          state.gridFilters[stateKey + fk] = bestSig[i];
        }
      });
    }
    filterHost.innerHTML = cfg.filters.map((fk) => {
      const vals = [...new Set(rows.map((r) => String(r[fk] ?? "")).filter((v) => v !== ""))].sort((a, b) => Number(a) - Number(b) || a.localeCompare(b));
      const cur = state.gridFilters[stateKey + fk] ?? (vals.length ? vals[0] : "");
      state.gridFilters[stateKey + fk] = cur;
      return `<label>${esc(fk)} <select data-gf="${esc(fk)}">
        <option value="__ALL__" ${cur === "__ALL__" ? "selected" : ""}>全部</option>
        ${vals.map((v) => `<option value="${esc(v)}" ${cur === v ? "selected" : ""}>${esc(v)}</option>`).join("")}
      </select></label>`;
    }).join("");
    filterHost.querySelectorAll("select[data-gf]").forEach((sel) => {
      sel.addEventListener("change", () => {
        state.gridFilters[stateKey + sel.dataset.gf] = sel.value;
        renderGrids();
      });
    });

    const filtered = rows.filter((r) => cfg.filters.every((fk) => {
      const fv = state.gridFilters[stateKey + fk];
      return !fv || fv === "__ALL__" || String(r[fk] ?? "") === fv;
    }));

    const xVals = [...new Set(filtered.map((r) => r[cfg.xKey]).filter((v) => v !== null && v !== ""))].sort((a, b) => Number(a) - Number(b));
    const yVals = [...new Set(filtered.map((r) => r[cfg.yKey]).filter((v) => v !== null && v !== ""))].sort((a, b) => Number(a) - Number(b));
    const buckets = new Map();
    let hasCollision = false;
    filtered.forEach((r) => {
      const k = `${r[cfg.yKey]}|${r[cfg.xKey]}`;
      if (!buckets.has(k)) buckets.set(k, []);
      buckets.get(k).push(r[metric]);
      if (buckets.get(k).length > 1) hasCollision = true;
    });
    $("gridCollisionWarn")?.classList.toggle("hidden", !hasCollision);

    const cellVals = [];
    buckets.forEach((arr) => {
      const nums = arr.filter(isFiniteNum);
      if (nums.length) cellVals.push(nums.reduce((a, b) => a + b, 0) / nums.length);
    });
    const lo = finiteMin(cellVals, 0);
    const hi = finiteMax(cellVals, 1);

    const heat = $("heatmap");
    if (!filtered.length || !xVals.length || !yVals.length) {
      heat.innerHTML = `<div class="empty-note">暂无 ${esc(fileMap[algo])} 数据</div>`;
    } else {
      heat.style.setProperty("--cols", String(xVals.length));
      const fmtCell = (v) => {
        if (!isFiniteNum(v)) return "—";
        if (metric === "signal_count") return fmtInt(v);
        if (metric === "lift_vs_baseline") return `${v.toFixed(2)}x`;
        return fmtPct(v, 1, metric === "gross_return_mean");
      };
      const fmtAxis = (k, v) => k === "z_hkd" ? fmtHkd(Number(v)) : String(v);
      let html = `<div class="heat-row"><div class="heat-cell header">${esc(cfg.yKey)} \\ ${esc(cfg.xKey)}</div>${xVals.map((x) => `<div class="heat-cell header">${esc(fmtAxis(cfg.xKey, x))}</div>`).join("")}</div>`;
      yVals.forEach((y) => {
        html += `<div class="heat-row"><div class="heat-cell row-head">${esc(fmtAxis(cfg.yKey, y))}</div>`;
        xVals.forEach((x) => {
          const arr = (buckets.get(`${y}|${x}`) || []).filter(isFiniteNum);
          if (!arr.length) {
            html += `<div class="heat-cell empty">—</div>`;
          } else {
            const val = arr.reduce((a, b) => a + b, 0) / arr.length;
            const t = hi === lo ? 0.5 : (val - lo) / (hi - lo);
            const r = Math.round(185 - 144 * t);
            const g = Math.round(79 + 79 * t);
            const b = Math.round(95 + 50 * t);
            const title = arr.length > 1 ? `${arr.length} 行均值` : "单格精确值";
            html += `<div class="heat-cell" title="${esc(title)}" style="background:rgba(${r},${g},${b},0.65);color:#fff">${esc(fmtCell(val))}</div>`;
          }
        });
        html += `</div>`;
      });
      heat.innerHTML = html;
    }

    $("scoreTopkTable").innerHTML = tableHtml(state.data["surge_score_topk.csv"] || [], [
      { key: "rule", label: "规则", render: (v) => `<span class="table-code">${esc(v)}</span>` },
      { key: "score_version", label: "版本" },
      { key: "top_k", label: "TopK", type: "int" },
      { key: "filter", label: "过滤" },
      { key: "valid_label_count", label: "有效样本", type: "int" },
      { key: "u_over_ul", label: "u/(u+l)", type: "pct", cls: (v) => isFiniteNum(v) ? (v >= 1 / 3 ? "pos" : "neg") : "neutral" },
      { key: "gross_return_mean", label: "毛均收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "lift_vs_baseline", label: "Lift", type: "num2" },
    ]);
    renderTouchStudy();
    renderMonteCarlo();
  }

  function renderTouchStudy() {
    const s = state.touchSummary;
    const frontier = state.touchData["touch_xy_frontier.csv"] || state.data["touch_xy_frontier.csv"] || [];
    const bestRows = state.touchData["touch_best_by_xy.csv"] || state.data["touch_best_by_xy.csv"] || [];
    const imp = state.touchData["touch_feature_importance.csv"] || state.data["touch_feature_importance.csv"] || [];

    const bestPos = bestRows.filter((r) => isFiniteNum(r.test_end_ret_mean) && r.test_end_ret_mean > 0 && (isFiniteNum(r.test_matched_excess_pp) || isFiniteNum(r.test_excess_pp)));
    const starRow = [...bestPos].sort((a, b) => {
      const av = isFiniteNum(a.test_matched_excess_pp) ? a.test_matched_excess_pp : (a.test_excess_pp ?? -9);
      const bv = isFiniteNum(b.test_matched_excess_pp) ? b.test_matched_excess_pp : (b.test_excess_pp ?? -9);
      return bv - av;
    })[0];
    renderKpis("touchSummaryKpis", [
      { label: "理论 / 实际评估组合", val: s ? `${fmtInt(s.n_trials_total)} / ${fmtInt(s.n_trials_evaluated)}` : "—", sub: s ? `${fmtInt(s.n_signals)} 信号 × ${s.horizons?.length || 0}x × ${s.targets?.length || 0}y` : "在 Tab 08 或脚本运行 touch-study" },
      { label: "Train/Val 选出 (≥100万)", val: s ? String(s.robust_liquid_discovered_count ?? 0) : "—", sub: s ? `z_bar=${Number(s.bonferroni_z_bar || 0).toFixed(2)} · 测段正超额 ${s.robust_liquid_test_positive_count ?? "—"}` : "仅用 Train/Val 选优" },
      { label: "明星甜点 (到期毛均>0)", val: starRow ? `${starRow.xy_label} · ${fmtPct(starRow.test_hit_rate, 1)}` : "—", sub: starRow ? `匹配Lift ${Number(starRow.test_matched_lift ?? starRow.test_lift ?? 0).toFixed(2)}x · 到期毛均 ${fmtPct(starRow.test_end_ret_mean, 1, true)}` : "同时看匹配超额与到期收益" },
      { label: "留出测试段起点", val: s?.test_start_date || "—", sub: s ? `clean 阈值 ${Math.round((s.clean_stop ?? -0.15) * 100)}%` : "严格净化 Purge" },
    ]);

    const heat = $("touchHeatmap");
    if (heat) {
      if (!frontier.length) {
        heat.innerHTML = `<div class="empty-note">尚未加载 touch_study 结果：请在 Tab 08 点击「开始触达概率挖掘」或命令行运行 ./scripts/run_touch_study_local.sh</div>`;
      } else {
        const mode = $("touchMatrixMode")?.value || "best_liq1m";
        const metric = $("touchMatrixMetric")?.value || "test_matched_excess_pp";
        const hs = [...new Set(frontier.map((r) => Number(r.horizon)).filter(isFiniteNum))].sort((a, b) => a - b);
        const ys = [...new Set(frontier.map((r) => Number(r.target_y)).filter(isFiniteNum))].sort((a, b) => a - b);
        const lookup = new Map();
        frontier.forEach((r) => lookup.set(`${Number(r.horizon)}|${Number(r.target_y)}`, r));

        const getVal = (r) => {
          if (!r) return null;
          if (mode === "base") return metric === "test_hit" ? r.base_test_hit_rate : null;
          const prefix = mode === "g_dual_rv6" ? "g_dual_rv6_" : "best_liq1m_";
          if (metric === "test_matched_excess_pp") {
            return isFiniteNum(r[`${prefix}test_matched_excess_pp`]) ? r[`${prefix}test_matched_excess_pp`] : r[`${prefix}test_excess_pp`];
          }
          if (metric === "test_matched_lift") {
            return isFiniteNum(r[`${prefix}test_matched_lift`]) ? r[`${prefix}test_matched_lift`] : r[`${prefix}test_lift`];
          }
          if (metric === "test_hit") return r[`${prefix}test_hit`];
          if (metric === "test_lift") return r[`${prefix}test_lift`];
          if (metric === "test_excess_pp") return r[`${prefix}test_excess_pp`];
          if (metric === "test_mae_med") return r[`${prefix}test_mae_med`];
          return null;
        };
        const allVals = frontier.map(getVal).filter(isFiniteNum);
        const lo = allVals.length ? Math.min(...allVals) : 0;
        const hi = allVals.length ? Math.max(...allVals) : 1;
        heat.style.setProperty("--cols", String(ys.length));
        const fmtCell = (v, r) => {
          if (!isFiniteNum(v)) return "—";
          if (metric === "test_lift" || metric === "test_matched_lift") return `${v.toFixed(2)}x`;
          if (metric === "test_excess_pp" || metric === "test_matched_excess_pp") return `${(v * 100 > 0 ? "+" : "")}${(v * 100).toFixed(1)}pp`;
          if (metric === "test_mae_med") return `${(v * 100).toFixed(1)}%`;
          if (mode !== "base") {
            const pfx = mode === "g_dual_rv6" ? "g_dual_rv6_" : "best_liq1m_";
            const lf = isFiniteNum(r?.[`${pfx}test_matched_lift`]) ? r?.[`${pfx}test_matched_lift`] : r?.[`${pfx}test_lift`];
            return `${(v * 100).toFixed(1)}%${isFiniteNum(lf) ? ` (${lf.toFixed(1)}x)` : ""}`;
          }
          return `${(v * 100).toFixed(1)}%`;
        };
        let html = `<div class="heat-row"><div class="heat-cell header">x天 \\ 目标y</div>${ys.map((y) => `<div class="heat-cell header">+${Math.round(y * 100)}%</div>`).join("")}</div>`;
        hs.forEach((h) => {
          html += `<div class="heat-row"><div class="heat-cell row-head">${h}日</div>`;
          ys.forEach((y) => {
            const r = lookup.get(`${h}|${y}`);
            const v = getVal(r);
            if (!isFiniteNum(v)) {
              html += `<div class="heat-cell empty">—</div>`;
            } else {
              const t = hi === lo ? 0.5 : (v - lo) / (hi - lo);
              const cr = Math.round(225 - 220 * t);
              const cg = Math.round(29 + 121 * t);
              const cb = Math.round(72 + 33 * t);
              const tip = mode === "best_liq1m" && r?.best_liq1m_rule_desc ? `规则: ${r.best_liq1m_rule_desc}` : "";
              html += `<div class="heat-cell" title="${esc(tip)}" style="background:rgba(${cr},${cg},${cb},0.68);color:#fff">${esc(fmtCell(v, r))}</div>`;
            }
          });
          html += `</div>`;
        });
        heat.innerHTML = html;
      }
    }

    $("touchBestTable").innerHTML = tableHtml(bestRows, [
      {
        key: "xy_label",
        label: "操作",
        title: "一键将该组参数带入 Tab 07 候选看板",
        render: (_, __, idx) => `<button class="mini-btn mc-apply-btn" data-touch-apply="${idx}">载入看板</button>`,
      },
      { key: "xy_label", label: "组合(x,y)" },
      { key: "z_hkd", label: "成交额≥", type: "hkd" },
      { key: "test_n", label: "测n", type: "int" },
      { key: "test_hit_rate", label: "命中率", type: "pct", title: "x 个交易日内盘中最高曾≥+y%" },
      { key: "test_matched_base_rate", label: "同档基准", type: "pct", title: "同成交额分档随机入场命中率（旧版CSV无此列则显示—）" },
      { key: "test_matched_excess_pp", label: "匹配超额", type: "pp", cls: (v) => isFiniteNum(v) ? (v > 0 ? "pos" : "neg") : "neutral", title: "相对同成交额分档基准的超额（旧版CSV显示—）" },
      {
        key: "test_ci_lo",
        label: "95%CI(分块)",
        title: "按交易日分块 Bootstrap 的匹配超额 95% 置信区间",
        render: (_, r) => (isFiniteNum(r.test_ci_lo) && isFiniteNum(r.test_ci_hi))
          ? esc(`[${(r.test_ci_lo * 100 >= 0 ? "+" : "")}${(r.test_ci_lo * 100).toFixed(1)}, ${(r.test_ci_hi * 100 >= 0 ? "+" : "")}${(r.test_ci_hi * 100).toFixed(1)}]pp`)
          : esc(r.test_ci_status && r.test_ci_status !== "ok" ? r.test_ci_status : "—"),
      },
      { key: "test_matched_lift", label: "匹配Lift", render: (v, r) => {
        const val = isFiniteNum(v) ? v : r.test_lift;
        return esc(isFiniteNum(val) ? `${val.toFixed(2)}x` : "—");
      } },
      { key: "test_base_rate", label: "全池基准", type: "pct", title: "全合格池随机入场命中率" },
      { key: "test_close_hit_rate", label: "收盘触达", type: "pct", title: "过滤盘中瞬间插针" },
      { key: "test_clean_hit_rate", label: "稳稳触达", type: "pct", title: "摸+y%前未跌破止损阈值" },
      { key: "test_days_to_hit_med", label: "中位天数", render: (v) => esc(isFiniteNum(v) ? `${v.toFixed(1)}d` : "—") },
      { key: "test_mae_med", label: "MAE中位", type: "pct" },
      { key: "test_mae_p10", label: "MAE P10", type: "pct", title: "最差 10% 样本最大回撤" },
      { key: "test_end_ret_mean", label: "到期毛均", type: "spct", title: "拿到第x天收盘的平均毛收益（鉴别纯高波赌博）", cls: (v) => isFiniteNum(v) ? (v > 0 ? "pos" : "neg") : "neutral" },
      { key: "yearly_pos_count", label: "正年", render: (_, r) => esc(`${r.yearly_pos_count ?? "—"}/${r.yearly_total_count ?? "—"}`) },
      { key: "rule_desc", label: "规则条件" },
    ], "等待 touch_best_by_xy.csv");

    $("touchBestTable").querySelectorAll("[data-touch-apply]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const row = bestRows[Number(btn.dataset.touchApply)];
        if (row) {
          applyMcPresetToWatchlist({
            ...row,
            exit_label: row.xy_label,
            profit_take: row.target_y,
            stop_loss: state.touchSummary?.clean_stop ?? -0.15,
          });
        }
      });
    });

    const tParamLabels = {
      range_20_max: "20日振幅上限", ret_5d_max: "近5日涨幅上限", rv20_max: "波动率上限(RV20≤)",
      vr_min: "成交量倍数(VR≥)", persist_5d_min: "5日放量天数", breakout_mode: "价格突破模式",
      ar_min: "成交额倍数(AR≥)", ret_20d_min: "20日涨幅下限", regime_filter: "市场状态开关",
      z_hkd: "成交额门槛(z)", lookback: "回看窗口(x日)", close_pos_min: "收盘位置下限",
      vr_mode: "VR基准口径", clean_only: "仅干净日线", active_days_min: "20日活跃天数",
    };
    $("touchImportanceTable").innerHTML = tableHtml(imp.slice(0, 60), [
      { key: "param", label: "参数", render: (v) => esc(tParamLabels[v] || v) },
      { key: "spread_pp", label: "组内差幅", type: "pp" },
      { key: "value", label: "取值", render: (v, r) => esc(r.param === "z_hkd" && isFiniteNum(Number(v)) ? fmtHkd(Number(v)) : (v === null || v === undefined || v === "" ? "不限" : String(v))) },
      { key: "signal_count", label: "次数", type: "int" },
      { key: "mean_excess_pp", label: "平均匹配超额", type: "pp", cls: (v) => isFiniteNum(v) ? (v > 0 ? "pos" : "neg") : "neutral" },
      { key: "positive_cell_rate", label: "正超额格率", type: "pct" },
    ], "等待 touch_feature_importance.csv");
  }

  function renderMonteCarlo() {
    const s = state.mcSummary;
    const topRows = state.mcData["mc_top_strategies.csv"] || state.data["mc_top_strategies.csv"] || [];
    const frontier = state.mcData["mc_exit_frontier.csv"] || state.data["mc_exit_frontier.csv"] || [];
    const imp = state.mcData["mc_feature_importance.csv"] || state.data["mc_feature_importance.csv"] || [];

    renderKpis("mcSummaryKpis", [
      { label: "理论 / 实际评估组合", val: s ? `${fmtInt(s.n_trials_total)} / ${fmtInt(s.n_trials_evaluated)}` : "—", sub: s ? `${fmtInt(s.n_signals)} 信号 × ${fmtInt(s.n_exits)} 退出` : "点击 Tab 08 启动挖掘" },
      { label: "启发式 Bonferroni 门槛", val: s && isFiniteNum(s.bonferroni_z_bar) ? s.bonferroni_z_bar.toFixed(2) : "—", sub: "启发式初筛 + 精确截断区块 Bootstrap" },
      { label: "Train/Val 双正且过门槛", val: s ? String(s.robust_discovered_count ?? 0) : "—", sub: s ? `测段正超额 ${s.robust_test_positive_count ?? "—"} · 耗时 ${s.elapsed_seconds}s` : "仅用 Train/Val 排序选优" },
      { label: "测试留出段起点", val: s?.test_start_date || "—", sub: s ? `训练至 ${s.train_end_date}` : "严格净化 Purge" },
    ]);

    const shownTopRows = topRows.slice(0, 60);
    $("mcTopTable").innerHTML = tableHtml(shownTopRows, [
      {
        key: "exit_label",
        label: "操作",
        title: "一键把该行参数载入 Tab 07 候选看板进行筛选与盯盘",
        render: (_, __, idx) => `<button class="mini-btn mc-apply-btn" data-mc-apply="${idx}">载入看板</button>`,
      },
      { key: "source_tag", label: "来源", title: "锚点对照策略或蒙特卡洛新发现", render: (v) => `<span class="badge ${v === "mc_discovered" ? "badge-sky" : "badge-blue"}">${esc(v)}</span>` },
      { key: "exit_label", label: "退出障碍", title: "h=持有交易日，pt=止盈%，sl=止损%" },
      { key: "z_hkd", label: "成交额≥", type: "hkd", title: "当日原始港元成交额门槛（30万为极低流动性，注意实盘滑点）" },
      { key: "lookback", label: "回看x", type: "int", title: "量额放大的回看 XHKG 交易日窗口" },
      { key: "vr_mode", label: "口径", title: "VR 基准口径：mean=均值 / median=中位数" },
      { key: "vr_min", label: "VR≥", type: "num2", title: "成交量相对前 x 日均/中位倍数" },
      { key: "ar_min", label: "AR≥", type: "num2", title: "港元成交额相对前 x 日倍数" },
      { key: "breakout_mode", label: "突破", title: "价格突破条件" },
      { key: "persist_5d_min", label: "5日≥天", type: "int", title: "近 5 个交易日中成交额达到前 20 日中位数 1.5 倍的天数" },
      { key: "ret_5d_max", label: "5日涨≤", type: "pct", title: "近 5 日累计涨幅上限（防追高）" },
      { key: "range_20_max", label: "振幅≤", type: "pct", title: "过去 20 日高低振幅上限" },
      { key: "rv20_max", label: "RV20≤", type: "pct", title: "过去 20 日实现日波动率上限" },
      { key: "regime_filter", label: "状态开关", title: "因果市场状态过滤：dual_b45_ma60=广度+合成均线双开，ew_ma60=合成均线" },
      { key: "train_n", label: "训n", type: "int", title: "训练段有效去重信号数" },
      { key: "train_matched_excess_gross", label: "训匹配超额", render: (v, r) => {
        const val = isFiniteNum(v) ? v : r.train_excess_gross;
        return `<span class="${isFiniteNum(val) ? (val > 0 ? "pos" : "neg") : "neutral"}">${esc(fmtPct(val, 2, true))}</span>`;
      }, title: "优先显示同 (z_hkd, active_days_min) 冷却匹配超额" },
      { key: "train_t_stat_excess", label: "训t值", type: "num2", title: "训练段超额 t 统计量，需大于 z 门槛" },
      { key: "passes_mt_bar", label: "过门槛", type: "bool", title: "训t值是否通过 √(2·ln N) 多重检验门槛" },
      { key: "val_n", label: "验n", type: "int", title: "验证段有效信号数" },
      { key: "val_matched_excess_gross", label: "验匹配超额", render: (v, r) => {
        const val = isFiniteNum(v) ? v : r.val_excess_gross;
        return `<span class="${isFiniteNum(val) ? (val > 0 ? "pos" : "neg") : "neutral"}">${esc(fmtPct(val, 2, true))}</span>`;
      }, title: "优先显示验证段冷却匹配超额" },
      { key: "test_n", label: "测n", type: "int", title: "留出测试段有效信号数（最干净样本外）" },
      { key: "test_matched_excess_gross", label: "测匹配超额", render: (v, r) => {
        const val = isFiniteNum(v) ? v : r.test_excess_gross;
        return `<span class="${isFiniteNum(val) ? (val > 0 ? "pos" : "neg") : "neutral"}">${esc(fmtPct(val, 2, true))}</span>`;
      }, title: "优先显示留出测试段冷却匹配超额" },
      {
        key: "test_matched_ci_lo",
        label: "95%CI(分块)",
        title: "匹配基准精确截断配对区块 Bootstrap 95% 置信区间",
        render: (_, r) => (isFiniteNum(r.test_matched_ci_lo) && isFiniteNum(r.test_matched_ci_hi))
          ? esc(`[${fmtPct(r.test_matched_ci_lo, 2, true)}, ${fmtPct(r.test_matched_ci_hi, 2, true)}]`)
          : esc(r.test_matched_ci_status && r.test_matched_ci_status !== "ok" ? r.test_matched_ci_status : "—"),
      },
      { key: "test_gross_mean", label: "测毛均", type: "spct", title: "测试段未扣费/滑点的真实平均毛收益", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "test_u_over_ul", label: "测u/(u+l)比", type: "pct", title: "仅统计先止盈/先止损的条件比例（剔除了超时单，非总胜率）" },
      { key: "all_pos_splits", label: "三段同正", type: "bool", title: "训练 / 验证 / 测试三段匹配超额是否全为正" },
    ], "尚未运行蒙特卡洛挖掘：请在 Tab 08 点击「开始 10 万组挖掘」或命令行运行 hkrocket monte-carlo");

    $("mcTopTable").querySelectorAll("[data-mc-apply]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.mcApply);
        const row = shownTopRows[idx];
        if (row) applyMcPresetToWatchlist(row);
      });
    });

    $("mcFrontierTable").innerHTML = tableHtml(frontier.slice(0, 50), [
      { key: "exit_label", label: "障碍" },
      { key: "horizon", label: "后x日", type: "int" },
      { key: "screened_signals", label: "覆盖信号", type: "int" },
      { key: "train_baseline_gross", label: "训基准", type: "spct", title: "训练段随机入场在该退出障碍下的毛均收益" },
      { key: "mean_excess_across_signals", label: "均值超额", type: "spct", title: "所有筛选信号在该障碍上的平均超额（越大说明退出窗口越适配）", cls: (v) => isFiniteNum(v) ? (v > 0 ? "pos" : "neg") : "neutral" },
      { key: "best_train_excess", label: "最优超额", type: "spct" },
    ], "等待 mc_exit_frontier.csv");

    const paramLabels = {
      z_hkd: "成交额门槛 (z)",
      regime_filter: "市场状态开关",
      persist_5d_min: "5日放量天数",
      ret_5d_max: "近5日涨幅上限",
      vr_min: "成交量倍数 (VR≥)",
      lookback: "回看窗口 (x日)",
      rv20_max: "波动率上限 (RV20≤)",
      breakout_mode: "价格突破模式",
      close_pos_min: "收盘位置下限",
      ar_min: "成交额倍数 (AR≥)",
      range_20_max: "20日振幅上限",
      ret_20d_min: "20日涨幅下限",
      vr_mode: "VR基准口径",
      clean_only: "仅干净日线",
      active_days_min: "20日活跃天数",
    };
    const groupedImp = new Map();
    imp.forEach((r) => {
      const k = r.param || "";
      if (!groupedImp.has(k)) groupedImp.set(k, []);
      groupedImp.get(k).push(r);
    });
    const sortedImp = [];
    Array.from(groupedImp.entries())
      .map(([param, rows]) => {
        const vals = rows.map((r) => r.mean_excess_gross).filter(isFiniteNum);
        const spread = vals.length >= 2 ? Math.max(...vals) - Math.min(...vals) : 0;
        return { param, spread, rows };
      })
      .sort((a, b) => b.spread - a.spread)
      .forEach(({ param, spread, rows }) => {
        rows
          .slice()
          .sort((a, b) => (isFiniteNum(b.mean_excess_gross) ? b.mean_excess_gross : -999) - (isFiniteNum(a.mean_excess_gross) ? a.mean_excess_gross : -999))
          .forEach((r) => sortedImp.push({ ...r, _paramLabel: paramLabels[param] || param, _spread: spread }));
      });

    $("mcImportanceTable").innerHTML = tableHtml(sortedImp, [
      { key: "_paramLabel", label: "参数" },
      { key: "_spread", label: "组内差幅", type: "pp", title: "同一参数最好取值与最差取值的平均超额差（越大说明影响越关键）" },
      { key: "value", label: "取值", render: (v, r) => esc(r.param === "z_hkd" && isFiniteNum(Number(v)) ? fmtHkd(Number(v)) : (v === null || v === undefined || v === "" ? "不限" : String(v))) },
      { key: "signal_count", label: "次数", type: "int" },
      { key: "mean_excess_gross", label: "平均超额", type: "spct", cls: (v) => isFiniteNum(v) ? (v > 0 ? "pos" : "neg") : "neutral" },
      { key: "positive_signal_rate", label: "超额为正率", type: "pct" },
    ], "等待 mc_feature_importance.csv");
  }

  // Tab 06 Quality
  function renderQuality() {
    const pal = seriesPalette();
    const st = state.data["tr_verified_status_counts.csv"] || [];
    drawGroupedBars($("statusChart"), $("statusEmpty"), null, st.map((r) => r.tr_status), [
      { label: "证券数", color: pal[1], values: st.map((r) => r.securities) },
    ], { min: 0, fmtY: (v) => fmtInt(v) });

    const wc = state.data["window_coverage_diagnostics.csv"] || [];
    drawGroupedBars($("coverageChart"), $("coverageEmpty"), null, wc.map((r) => `${r.lookback_xhkg_sessions}日`), [
      { label: "完整覆盖率", color: pal[0], values: wc.map((r) => r.full_window_rate) },
    ], { min: Math.min(0.9, finiteMin(wc.map((r) => r.full_window_rate), 0.9)), max: 1 });

    const attr = state.data["raw_vs_tr_attribution.csv"] || [];
    drawGroupedBars($("attributionChart"), $("attributionEmpty"), "attributionLegend", attr.map((r) => r.slice), [
      { label: "raw 先止盈", color: pal[5], values: attr.map((r) => r.raw_upper_hit_rate) },
      { label: "tr 先止盈", color: pal[0], values: attr.map((r) => r.tr_upper_hit_rate) },
      { label: "raw 毛均", color: pal[3], values: attr.map((r) => r.raw_gross_return_mean) },
      { label: "tr 毛均", color: pal[4], values: attr.map((r) => r.tr_gross_return_mean) },
    ]);

    $("flipTable").innerHTML = tableHtml(state.data["raw_vs_tr_flip_securities.csv"] || [], [
      { key: "stock_code", label: "代码", render: (v) => `<span class="table-code">${esc(v)}</span>` },
      { key: "outcome_flip_rows", label: "结果翻转行数", type: "int" },
      { key: "ca_window_flip_rows", label: "公司行动窗翻转行数", type: "int" },
    ], "等待 raw_vs_tr_flip_securities.csv");
  }

  // Tab 07 Watchlist & Auto/Manual Paper Track
  function getCandidateRows() {
    if (state.watchSource === "daily_scan_latest.csv") {
      return state.dailyData["daily_scan_latest.csv"] || [];
    }
    return state.data[state.watchSource] || [];
  }

  function sourceLabel(src) {
    if (src === "daily_scan_latest.csv") return "每日全市场扫描 (daily_scan_latest.csv)";
    if (src === "latest_candidates_full_market.csv") return "历史全量研究池 (latest_candidates_full_market.csv)";
    if (src === "latest_signals_preview.csv") return "旧版评分前50名 (latest_signals_preview.csv)";
    return src;
  }

  // Causal-only warning badges (never reads near_ca_5s_posthoc).
  function warningBadges(r) {
    const out = [];
    if (r.ca_prev_5s === true) out.push(`<span class="risk red" title="信号前5个交易日内有除权/派息/拆合股记录，需核查公告">近5日除权/公告</span>`);
    if (r.is_post_resume === true) out.push(`<span class="risk red" title="前一日停牌或缺失，今日复牌首日放量可能是积压成交">复牌首日</span>`);
    if (r.win_cov_20_status && r.win_cov_20_status !== "full") out.push(`<span class="risk amber" title="过去20日行情窗口覆盖不完整">窗${esc(r.win_cov_20_status)}</span>`);
    if (isFiniteNum(r.rv_20_prev) && r.rv_20_prev >= 0.06) out.push(`<span class="risk amber" title="过去20日日波动率偏高（≥6%），止损和回撤风险更大">波动率≥6%</span>`);
    if (r.score_is_complete === false) out.push(`<span class="risk gray" title="旧版评分有缺失分项">评分缺项</span>`);
    return out.length ? `<div class="risk-badges">${out.join("")}</div>` : `<span class="risk gray">正常</span>`;
  }

  function hasAnyWarning(r) {
    return r.ca_prev_5s === true || r.is_post_resume === true || (r.win_cov_20_status && r.win_cov_20_status !== "full") || (isFiniteNum(r.rv_20_prev) && r.rv_20_prev >= 0.06);
  }

  function candidatePriority(r) {
    if (r.TOUCH_10D_P15_VR5_P3 === true) return 0;
    if (r.TOUCH_15D_P15_VR4_P4 === true) return 1;
    if (r.TOUCH_15D_P30_VR5_P4 === true) return 2;
    if (r.G_DUAL_RV6_H30_P50_S20 === true) return 3;
    if (r.MC_2M_BRK10_P4_H30_P50_S20 === true) return 4;
    if (r.G_HYBRID_FRESH_IGNITION === true) return 5;
    if (r.I_IGNITION_RANK_TOP5 === true) return 6;
    if (r.F_PVB_40D_CLEAN === true) return 7;
    if (r.D_A2I_RNG30_P2 === true) return 8;
    return 9;
  }

  function _normalizeMcPreset(row) {
    const numOrNull = (v) => (v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v))) ? Number(v) : null;
    const strOrNull = (v) => {
      if (v === null || v === undefined || v === "") return null;
      const s = String(v).trim();
      return (!s || s.toLowerCase() === "none" || s.toLowerCase() === "nan" || s.toLowerCase() === "null") ? null : s;
    };
    return {
      source_tag: strOrNull(row.source_tag) || "mc_discovered",
      exit_label: strOrNull(row.exit_label) || "—",
      horizon: numOrNull(row.horizon),
      profit_take: numOrNull(row.profit_take),
      stop_loss: numOrNull(row.stop_loss),
      lookback: numOrNull(row.lookback),
      vr_mode: strOrNull(row.vr_mode) || "mean",
      vr_min: numOrNull(row.vr_min),
      ar_min: numOrNull(row.ar_min),
      z_hkd: numOrNull(row.z_hkd),
      active_days_min: numOrNull(row.active_days_min),
      breakout_mode: strOrNull(row.breakout_mode),
      close_pos_min: numOrNull(row.close_pos_min),
      range_20_max: numOrNull(row.range_20_max),
      persist_5d_min: numOrNull(row.persist_5d_min),
      ret_5d_max: numOrNull(row.ret_5d_max),
      ret_20d_min: numOrNull(row.ret_20d_min),
      rv20_max: numOrNull(row.rv20_max),
      regime_filter: strOrNull(row.regime_filter),
      clean_only: row.clean_only === true || String(row.clean_only).toLowerCase() === "true",
      test_n: numOrNull(row.test_n),
      test_gross_mean: numOrNull(row.test_gross_mean),
      test_excess_gross: numOrNull(row.test_excess_gross),
    };
  }

  function clearMcPreset(nextPreset = "all") {
    state.activeMcPreset = null;
    state.ignoreMcRegime = false;
    state.watchPreset = nextPreset;
    try { localStorage.removeItem(STORAGE_MC_PRESET_KEY); } catch (_) { /* ignore */ }
    $("watchChips")?.querySelectorAll(".chip").forEach((x) => x.classList.toggle("active", x.dataset.preset === nextPreset));
  }

  function applyMcPresetToWatchlist(row) {
    const preset = _normalizeMcPreset(row);
    state.activeMcPreset = preset;
    state.ignoreMcRegime = false;
    state.watchPreset = "mc_custom";
    saveJsonStorage(STORAGE_MC_PRESET_KEY, preset);

    // Clear unrelated manual filters so preset constraints live strictly in #activeMcBanner without hidden input conflicts.
    ["searchCode", "boardFilter", "minAmount", "minVr", "minPersist", "maxRv20", "minDivYield", "maxPe", "maxPb", "minMcap", "maxMcap", "maxLot"].forEach((id) => {
      if ($(id)) $(id).value = "";
    });
    if ($("hideWarnings")) $("hideWarnings").checked = false;
    if ($("onlyProfitable")) $("onlyProfitable").checked = false;
    $("watchChips")?.querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));

    activateTab("watchlist");
    renderWatchlist();
    window.scrollTo({ top: 0, behavior: "smooth" });
    toast(`已载入参数：${preset.exit_label}${isFiniteNum(preset.z_hkd) ? ` · 成交额≥${fmtHkd(preset.z_hkd)}` : ""}`);
  }

  function rowMatchesMcPreset(r, preset, ignoreRegime, missingCols) {
    const hasCol = (k) => Object.prototype.hasOwnProperty.call(r, k);
    if (isFiniteNum(preset.z_hkd) && !(isFiniteNum(r.amount) && r.amount >= preset.z_hkd)) return false;
    if (isFiniteNum(preset.active_days_min)) {
      if (!hasCol("active_days_20")) missingCols.add("active_days_20");
      else if (!(isFiniteNum(r.active_days_20) && r.active_days_20 >= preset.active_days_min)) return false;
    }
    const lb = preset.lookback || 20;
    const vrCol = `vr${lb}_${preset.vr_mode === "median" ? "med" : "mean"}`;
    if (isFiniteNum(preset.vr_min)) {
      if (!hasCol(vrCol)) missingCols.add(vrCol);
      else if (!(isFiniteNum(r[vrCol]) && r[vrCol] >= preset.vr_min)) return false;
    }
    const arCol = `ar${lb}_med`;
    if (isFiniteNum(preset.ar_min)) {
      if (!hasCol(arCol)) missingCols.add(arCol);
      else if (!(isFiniteNum(r[arCol]) && r[arCol] >= preset.ar_min)) return false;
    }
    if (preset.breakout_mode && preset.breakout_mode !== "none") {
      if (preset.breakout_mode === "brk_10" || preset.breakout_mode === "brk_20" || preset.breakout_mode === "brk_40") {
        const bCol = `breakout_${preset.breakout_mode.split("_")[1]}`;
        if (!hasCol(bCol)) missingCols.add(bCol);
        else if (r[bCol] !== true) return false;
      } else if (preset.breakout_mode === "near_brk_10") {
        if (!hasCol("tr_close") || !hasCol("high_max_10_prev")) missingCols.add("tr_close/high_max_10_prev");
        else if (!(isFiniteNum(r.tr_close) && isFiniteNum(r.high_max_10_prev) && r.high_max_10_prev > 0 && r.tr_close >= 0.95 * r.high_max_10_prev)) return false;
      }
    }
    if (isFiniteNum(preset.close_pos_min)) {
      if (!hasCol("close_pos")) missingCols.add("close_pos");
      else if (!(isFiniteNum(r.close_pos) && r.close_pos >= preset.close_pos_min)) return false;
    }
    if (isFiniteNum(preset.range_20_max)) {
      if (!hasCol("range_20_prev")) missingCols.add("range_20_prev");
      else if (!(isFiniteNum(r.range_20_prev) && r.range_20_prev <= preset.range_20_max)) return false;
    }
    if (isFiniteNum(preset.persist_5d_min) && preset.persist_5d_min > 0) {
      if (!hasCol("persist_amt_5d")) missingCols.add("persist_amt_5d");
      else if (!(isFiniteNum(r.persist_amt_5d) && r.persist_amt_5d >= preset.persist_5d_min)) return false;
    }
    if (isFiniteNum(preset.ret_5d_max)) {
      if (!hasCol("ret_5d")) missingCols.add("ret_5d");
      else if (!(isFiniteNum(r.ret_5d) && r.ret_5d <= preset.ret_5d_max)) return false;
    }
    if (isFiniteNum(preset.ret_20d_min)) {
      if (!hasCol("ret_20d")) missingCols.add("ret_20d");
      else if (!(isFiniteNum(r.ret_20d) && r.ret_20d >= preset.ret_20d_min)) return false;
    }
    if (isFiniteNum(preset.rv20_max)) {
      if (!hasCol("rv_20_prev")) missingCols.add("rv_20_prev");
      else if (!(isFiniteNum(r.rv_20_prev) && r.rv_20_prev <= preset.rv20_max)) return false;
    }
    if (preset.regime_filter && preset.regime_filter !== "none" && !ignoreRegime) {
      if (preset.regime_filter === "dual_b45_ma60") {
        if (!hasCol("regime_on_dual")) missingCols.add("regime_on_dual");
        else if (r.regime_on_dual !== true) return false;
      } else if (preset.regime_filter === "ew_ma60") {
        if (!hasCol("regime_ew_ma60")) missingCols.add("regime_ew_ma60");
        else if (r.regime_ew_ma60 !== true) return false;
      } else if (preset.regime_filter === "breadth_40") {
        if (!hasCol("mkt_breadth_above_ma20")) missingCols.add("mkt_breadth_above_ma20");
        else if (!(isFiniteNum(r.mkt_breadth_above_ma20) && r.mkt_breadth_above_ma20 >= 0.40)) return false;
      } else if (preset.regime_filter === "breadth_50") {
        if (!hasCol("mkt_breadth_above_ma20")) missingCols.add("mkt_breadth_above_ma20");
        else if (!(isFiniteNum(r.mkt_breadth_above_ma20) && r.mkt_breadth_above_ma20 >= 0.50)) return false;
      }
    }
    if (preset.clean_only) {
      if (!hasCol("ca_prev_5s") || !hasCol("is_post_resume")) missingCols.add("ca_prev_5s/is_post_resume");
      else if (r.ca_prev_5s === true || r.is_post_resume === true) return false;
    }
    return true;
  }

  function renderActiveMcBanner(all, missingCols) {
    const el = $("activeMcBanner");
    if (!el) return;
    const p = state.activeMcPreset;
    if (state.watchPreset !== "mc_custom" || !p) {
      el.classList.add("hidden");
      el.innerHTML = "";
      return;
    }
    const chips = [
      `<span class="badge badge-sky">已载入参数筛选</span>`,
      `<span class="mc-param-chip">目标/退出 ${esc(p.exit_label)}</span>`,
    ];
    if (isFiniteNum(p.z_hkd)) chips.push(`<span class="mc-param-chip ${p.z_hkd < 1_000_000 ? "warn" : ""}">成交额≥${esc(fmtHkd(p.z_hkd))}${p.z_hkd < 1_000_000 ? " (低流动性)" : ""}</span>`);
    if (isFiniteNum(p.lookback)) chips.push(`<span class="mc-param-chip">回看${p.lookback}日/${esc(p.vr_mode)}</span>`);
    if (isFiniteNum(p.vr_min)) chips.push(`<span class="mc-param-chip">量比≥${p.vr_min}</span>`);
    if (isFiniteNum(p.ar_min)) chips.push(`<span class="mc-param-chip">额比≥${p.ar_min}</span>`);
    if (p.breakout_mode && p.breakout_mode !== "none") chips.push(`<span class="mc-param-chip">突破 ${esc(p.breakout_mode)}</span>`);
    if (isFiniteNum(p.persist_5d_min) && p.persist_5d_min > 0) chips.push(`<span class="mc-param-chip">5日内≥${p.persist_5d_min}天放量</span>`);
    if (isFiniteNum(p.ret_5d_max)) chips.push(`<span class="mc-param-chip">5日涨≤${(p.ret_5d_max * 100).toFixed(0)}%</span>`);
    if (isFiniteNum(p.ret_20d_min)) chips.push(`<span class="mc-param-chip">20日涨≥${(p.ret_20d_min * 100).toFixed(0)}%</span>`);
    if (isFiniteNum(p.range_20_max)) chips.push(`<span class="mc-param-chip">振幅≤${(p.range_20_max * 100).toFixed(0)}%</span>`);
    if (isFiniteNum(p.rv20_max)) chips.push(`<span class="mc-param-chip">波动率≤${(p.rv20_max * 100).toFixed(1)}%</span>`);
    if (isFiniteNum(p.active_days_min)) chips.push(`<span class="mc-param-chip">20日活跃≥${p.active_days_min}天</span>`);
    if (p.regime_filter && p.regime_filter !== "none") chips.push(`<span class="mc-param-chip">市场开关 ${esc(p.regime_filter)}</span>`);
    if (p.clean_only) chips.push(`<span class="mc-param-chip">排除复牌/近5日公告</span>`);
    if (isFiniteNum(p.test_gross_mean)) chips.push(`<span class="mc-param-chip">历史测毛均 ${esc(fmtPct(p.test_gross_mean, 2, true))}</span>`);
    if (missingCols.size) {
      chips.push(`<span class="mc-param-chip warn">当前文件缺列: ${esc([...missingCols].join(", "))}（请先点「秒级刷新扫描」）</span>`);
    }
    if (state.watchSource === "daily_scan_latest.csv") {
      chips.push(`<span class="muted small">提示：仅在已触发扫描池内匹配，宽松条件可切换「全市场研究候选池」</span>`);
    }

    const latestReg = all[0];
    const regOff = p.regime_filter && p.regime_filter !== "none" && latestReg && (
      (p.regime_filter === "dual_b45_ma60" && latestReg.regime_on_dual === false)
      || (p.regime_filter === "ew_ma60" && latestReg.regime_ew_ma60 === false)
      || (p.regime_filter === "breadth_40" && isFiniteNum(latestReg.mkt_breadth_above_ma20) && latestReg.mkt_breadth_above_ma20 < 0.40)
      || (p.regime_filter === "breadth_50" && isFiniteNum(latestReg.mkt_breadth_above_ma20) && latestReg.mkt_breadth_above_ma20 < 0.50)
    );
    const regToggleBtn = (p.regime_filter && p.regime_filter !== "none" && (regOff || state.ignoreMcRegime))
      ? `<button class="btn btn-quiet" id="toggleMcRegimeBtn">${state.ignoreMcRegime ? "恢复严格开关" : "忽略今日开关预览 (当前 OFF)"}</button>`
      : "";

    el.classList.remove("hidden");
    el.innerHTML = `<div class="mc-meta">${chips.join("")}</div>${regToggleBtn}<button class="btn btn-quiet" id="clearMcPresetBtn">清除参数</button>`;
    $("clearMcPresetBtn")?.addEventListener("click", () => {
      clearMcPreset("all");
      renderWatchlist();
    });
    $("toggleMcRegimeBtn")?.addEventListener("click", () => {
      state.ignoreMcRegime = !state.ignoreMcRegime;
      renderWatchlist();
    });
  }

  function parseOptionalFilterNum(id) {
    const raw = $(id)?.value?.trim();
    if (!raw) return null;
    const n = Number(raw);
    return Number.isFinite(n) ? n : null;
  }

  function xueqiuUrl(code) {
    return `https://xueqiu.com/S/${encodeURIComponent(String(code || "").padStart(5, "0"))}`;
  }

  function enrichRowWithFundamentals(r) {
    const f = state.fundamentals[r.stock_code] || {};
    return {
      ...r,
      name_zh: f.name_zh || null,
      name_en: f.name_en || null,
      pe_ttm: isFiniteNum(f.pe_ttm) ? f.pe_ttm : null,
      pe_static: isFiniteNum(f.pe_static) ? f.pe_static : null,
      pb: isFiniteNum(f.pb) ? f.pb : null,
      dividend_yield_pct: isFiniteNum(f.dividend_yield_pct) ? f.dividend_yield_pct : null,
      dps_hkd: isFiniteNum(f.dps_hkd) ? f.dps_hkd : null,
      market_cap_hkd_yi: isFiniteNum(f.market_cap_hkd_yi) ? f.market_cap_hkd_yi : null,
      week52_high: isFiniteNum(f.week52_high) ? f.week52_high : null,
      week52_low: isFiniteNum(f.week52_low) ? f.week52_low : null,
      quote_price: isFiniteNum(f.quote_price) ? f.quote_price : null,
      quote_prev_close: isFiniteNum(f.quote_prev_close) ? f.quote_prev_close : null,
      quote_open: isFiniteNum(f.quote_open) ? f.quote_open : null,
      quote_high: isFiniteNum(f.quote_high) ? f.quote_high : null,
      quote_low: isFiniteNum(f.quote_low) ? f.quote_low : null,
      quote_volume: isFiniteNum(f.quote_volume) ? f.quote_volume : null,
      quote_amount: isFiniteNum(f.quote_amount) ? f.quote_amount : null,
      quote_pct_chg: isFiniteNum(f.quote_pct_chg) ? f.quote_pct_chg : null,
      intraday_vs_open_pct: (isFiniteNum(f.quote_price) && isFiniteNum(f.quote_open) && f.quote_open > 0) ? (f.quote_price / f.quote_open - 1.0) : null,
      intraday_low_vs_open_pct: (isFiniteNum(f.quote_low) && isFiniteNum(f.quote_open) && f.quote_open > 0) ? (f.quote_low / f.quote_open - 1.0) : null,
      quote_time: f.quote_time || null,
      xueqiu_url: f.xueqiu_url || xueqiuUrl(r.stock_code),
    };
  }

  function xueqiuLinkHtml(code, nameZh) {
    const label = nameZh || code;
    return `<a class="stock-link" href="${esc(xueqiuUrl(code))}" target="_blank" rel="noopener noreferrer" title="在雪球打开 ${esc(code)}">${esc(label)}<small>↗</small></a>`;
  }

  function fmtDivPct(v) {
    return isFiniteNum(v) ? `${v.toFixed(2)}%` : "—";
  }

  function latestQuoteTimeLabel() {
    let best = "";
    Object.values(state.fundamentals || {}).forEach((f) => {
      const t = String(f?.quote_time || "");
      if (t && t > best) best = t;
    });
    return best ? `最新报价 ${best}（免费延迟参考）` : "";
  }

  async function ensureFundamentals(codes, forceRefresh = false) {
    if (!state.backendOnline || state.fundLoading) return;
    const uniq = [...new Set((codes || []).filter((c) => /^\d{5}$/.test(c)))];
    const target = forceRefresh
      ? uniq
      : uniq.filter((c) => !state.fundamentals[c] && !state.fundAttempted.has(c));
    if (!target.length) {
      if ($("fundStatusText") && !state.fundLoading) $("fundStatusText").textContent = latestQuoteTimeLabel();
      return;
    }
    state.fundLoading = true;
    const statusEl = $("fundStatusText");
    if (statusEl) statusEl.textContent = `正在刷新 ${target.length} 只盘中报价/估值…`;
    let totalFetched = 0;
    let staleFallback = false;
    let lastWarn = "";
    try {
      for (let i = 0; i < target.length; i += 200) {
        const chunk = target.slice(i, i + 200);
        const resp = await apiPost("/api/fundamentals", {
          codes: chunk,
          refresh: forceRefresh,
          mode: forceRefresh ? "intraday" : "default",
        });
        if (resp.items && typeof resp.items === "object") {
          state.fundamentals = { ...state.fundamentals, ...resp.items };
          totalFetched += Object.keys(resp.items).length;
        }
        chunk.forEach((c) => state.fundAttempted.add(c));
        if (resp.stale_fallback) staleFallback = true;
        if (resp.warnings && resp.warnings.length) lastWarn = resp.warnings[0];
      }
      if (lastWarn) {
        toast(lastWarn);
      } else if (forceRefresh) {
        toast(`已刷新 ${totalFetched} 只盘中报价与估值`);
      }
      if (statusEl) {
        statusEl.textContent = staleFallback ? "报价回退本地缓存" : latestQuoteTimeLabel();
      }
      if (state.activeTab === "watchlist") {
        renderWatchlist();
        renderAutoPaper();
      }
    } catch (err) {
      // Do NOT permanently blacklist codes when a transient network error occurs.
      if (statusEl) statusEl.textContent = "报价暂不可用";
      if (forceRefresh) toast(`估值拉取失败: ${err.message}`);
    } finally {
      state.fundLoading = false;
    }
  }

  function sortWatchRows(rows) {
    const { key, dir } = state.watchSort;
    if (!key || key === "default") {
      return rows.sort((a, b) => {
        const pa = candidatePriority(a);
        const pb = candidatePriority(b);
        if (pa !== pb) return pa - pb;
        return (a.ignition_rank ?? 999) - (b.ignition_rank ?? 999) || (b.amount ?? 0) - (a.amount ?? 0);
      });
    }
    const mult = dir === "asc" ? 1 : -1;
    return rows.sort((a, b) => {
      const va = a[key];
      const vb = b[key];
      const aOk = isFiniteNum(va) || (typeof va === "string" && va.length > 0);
      const bOk = isFiniteNum(vb) || (typeof vb === "string" && vb.length > 0);
      // Always sink nulls/blanks to the bottom regardless of sort direction.
      if (!aOk && !bOk) return candidatePriority(a) - candidatePriority(b);
      if (!aOk) return 1;
      if (!bOk) return -1;
      if (isFiniteNum(va) && isFiniteNum(vb)) {
        if (va !== vb) return (va - vb) * mult;
      } else {
        const cmp = String(va).localeCompare(String(vb), "zh-CN");
        if (cmp !== 0) return cmp * mult;
      }
      return candidatePriority(a) - candidatePriority(b);
    });
  }

  function renderWatchlist() {
    const rawAll = getCandidateRows();
    const all = rawAll.map(enrichRowWithFundamentals);
    const dt = all[0]?.trade_date || "—";
    $("watchFreshness").textContent = all.length
      ? `${sourceLabel(state.watchSource)} · ${all.length} 条记录 · 截至 ${dt}`
      : `当前数据源暂无记录：${sourceLabel(state.watchSource)}`;

    // Lazily fetch missing Chinese names & valuation snapshots when online.
    if (state.backendOnline && rawAll.length) {
      const ledgerCodes = (state.dailyData["paper_track_ledger.csv"] || []).map((r) => r.stock_code);
      ensureFundamentals([...rawAll.map((r) => r.stock_code), ...ledgerCodes], false);
    }

    const q = ($("searchCode")?.value || "").trim().toLowerCase();
    const board = $("boardFilter")?.value || "";
    const minAmount = parseOptionalFilterNum("minAmount");
    const minVr = parseOptionalFilterNum("minVr");
    const minPersist = parseOptionalFilterNum("minPersist");
    const maxRv20Pct = parseOptionalFilterNum("maxRv20");
    const minDivYield = parseOptionalFilterNum("minDivYield");
    const maxPe = parseOptionalFilterNum("maxPe");
    const maxPb = parseOptionalFilterNum("maxPb");
    const minMcap = parseOptionalFilterNum("minMcap");
    const maxMcap = parseOptionalFilterNum("maxMcap");
    const maxLot = parseOptionalFilterNum("maxLot");
    const hideWarn = Boolean($("hideWarnings")?.checked);
    const onlyProf = Boolean($("onlyProfitable")?.checked);

    const missingMcCols = new Set();
    const filtered = sortWatchRows(all.filter((r) => {
      if (state.watchPreset === "mc_custom" && state.activeMcPreset) {
        if (!rowMatchesMcPreset(r, state.activeMcPreset, state.ignoreMcRegime, missingMcCols)) return false;
      } else if (state.watchPreset === "clean" && hasAnyWarning(r)) {
        return false;
      } else if (state.watchPreset !== "all" && state.watchPreset !== "clean" && r[state.watchPreset] !== true) {
        return false;
      }
      if (q) {
        const hay = `${r.stock_code || ""} ${r.name_zh || ""} ${r.name_en || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (board && r.board !== board) return false;
      // Null-safe filtering: blank filter never drops null metric rows.
      if (minAmount !== null && !(isFiniteNum(r.amount) && r.amount >= minAmount)) return false;
      if (minVr !== null && !(isFiniteNum(r.vr20_mean) && r.vr20_mean >= minVr)) return false;
      if (minPersist !== null && !(isFiniteNum(r.persist_amt_5d) && r.persist_amt_5d >= minPersist)) return false;
      if (maxRv20Pct !== null && !(isFiniteNum(r.rv_20_prev) && r.rv_20_prev * 100 <= maxRv20Pct)) return false;
      if (minDivYield !== null && !(isFiniteNum(r.dividend_yield_pct) && r.dividend_yield_pct >= minDivYield)) return false;
      if (maxPe !== null && !(isFiniteNum(r.pe_ttm) && r.pe_ttm > 0 && r.pe_ttm <= maxPe)) return false;
      if (maxPb !== null && !(isFiniteNum(r.pb) && r.pb > 0 && r.pb <= maxPb)) return false;
      if (minMcap !== null && !(isFiniteNum(r.market_cap_hkd_yi) && r.market_cap_hkd_yi >= minMcap)) return false;
      if (maxMcap !== null && !(isFiniteNum(r.market_cap_hkd_yi) && r.market_cap_hkd_yi <= maxMcap)) return false;
      if (maxLot !== null && !(isFiniteNum(r.board_lot_notional) && r.board_lot_notional <= maxLot)) return false;
      if (onlyProf && !(isFiniteNum(r.pe_ttm) && r.pe_ttm > 0)) return false;
      if (hideWarn && hasAnyWarning(r)) return false;
      return true;
    }));
    renderActiveMcBanner(all, missingMcCols);
    $("watchChips")?.querySelectorAll(".chip").forEach((x) => {
      x.classList.toggle("active", state.watchPreset !== "mc_custom" && x.dataset.preset === state.watchPreset);
    });

    $("watchCount").textContent = `${filtered.length} / ${all.length} 个候选`;

    const host = $("watchTable");
    host.innerHTML = tableHtml(filtered, [
      {
        key: "stock_code",
        label: "选",
        render: (v) => `<input type="checkbox" class="row-check" data-code="${esc(v)}" ${state.selectedCodes.has(v) ? "checked" : ""}>`,
      },
      {
        key: "stock_code",
        label: "代码",
        sortable: true,
        render: (v) => `<button class="mini-btn" data-detail="${esc(v)}">${esc(v)}</button>`,
      },
      {
        key: "name_zh",
        label: "名称(雪球)",
        sortable: true,
        render: (v, r) => xueqiuLinkHtml(r.stock_code, v),
      },
      {
        key: "G_HYBRID_FRESH_IGNITION",
        label: "触发策略",
        render: (_, r) => {
          const pills = [
            "TOUCH_10D_P15_VR5_P3", "TOUCH_15D_P15_VR4_P4", "TOUCH_15D_P30_VR5_P4",
            "G_DUAL_RV6_H30_P50_S20", "MC_2M_BRK10_P4_H30_P50_S20",
            "G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10",
            "F_PVB_40D_CLEAN", "F_CALM_POOL", "D_A2I_RNG30_P2", "C_PVB_20D",
          ]
            .filter((k) => r[k] === true)
            .map(rulePill)
            .join("");
          return pills || `<span class="muted">评分/其他</span>`;
        },
      },
      { key: "ignition_rank", label: "低波序", type: "int", sortable: true, title: "在低波动40日突破池内的每日综合排名" },
      { key: "dividend_yield_pct", label: "股息率", sortable: true, render: (v) => `<span class="${isFiniteNum(v) && v >= 4 ? "pos" : ""}">${esc(fmtDivPct(v))}</span>` },
      { key: "pe_ttm", label: "市盈率", type: "num2", sortable: true, title: "PE(TTM) 滚动市盈率（来自实时快照，非历史回测）", cls: (v) => isFiniteNum(v) && v < 0 ? "neg" : "" },
      { key: "pb", label: "市净率", type: "num2", sortable: true, title: "PB 市净率" },
      { key: "market_cap_hkd_yi", label: "市值(亿)", type: "num2", sortable: true },
      { key: "raw_close", label: "信号收盘", type: "num2", sortable: true, title: "策略确认日的原始收盘价（港元）" },
      { key: "quote_price", label: "盘中现价", type: "num2", sortable: true, title: "腾讯免费公开行情最新价（可能有延迟，点击右上「盘中刷新报价」更新）" },
      {
        key: "quote_pct_chg",
        label: "今日涨跌",
        sortable: true,
        title: "相对昨收的盘中涨跌幅(%)",
        render: (v) => isFiniteNum(v) ? `<span class="${v >= 0 ? "pos" : "neg"}">${esc(`${v >= 0 ? "+" : ""}${v.toFixed(2)}%`)}</span>` : "—",
      },
      {
        key: "intraday_vs_open_pct",
        label: "相对开盘",
        sortable: true,
        title: "现价相对今日开盘价涨跌（负值=盘中低于开盘价回踩）",
        render: (v) => isFiniteNum(v) ? `<span class="${v < 0 ? "pos" : "muted"}">${esc(fmtPct(v, 2, true))}</span>` : "—",
      },
      {
        key: "intraday_low_vs_open_pct",
        label: "盘中低点",
        sortable: true,
        title: "今日盘中最低价相对开盘价幅度（观察盘中回踩买点深度）",
        render: (v, r) => isFiniteNum(v) ? `<span title="开 ${fmtVal(r.quote_open, "num2")} / 低 ${fmtVal(r.quote_low, "num2")} / 高 ${fmtVal(r.quote_high, "num2")}">${esc(fmtPct(v, 2, true))}</span>` : "—",
      },
      { key: "quote_amount", label: "盘中成交额", type: "hkd", sortable: true, title: "今日盘中累计成交额（港元）" },
      { key: "amount", label: "信号成交额", type: "hkd", sortable: true, title: "策略确认日的全天成交额（港元）" },
      { key: "board_lot_notional", label: "一手金额", type: "hkd", sortable: true, title: "买入1手最低金额（港元）" },
      { key: "vr5_mean", label: "5日量比", type: "num2", sortable: true, title: "今日成交量 ÷ 过去5个交易日均量（10天冲+15% / 15天冲+15% 看此列）" },
      { key: "vr20_mean", label: "20日量比", type: "num2", sortable: true, title: "今日成交量 ÷ 过去20个交易日均量（15天冲+30% 看此列）" },
      { key: "persist_amt_5d", label: "5日放量天", type: "int", sortable: true, title: "近5个交易日内有几天成交额达到20日中位数的1.5倍以上" },
      { key: "rv_20_prev", label: "20日波动率", type: "pct", sortable: true, title: "过去20日日收益率标准差，越高代表回撤与插针风险越大" },
      { key: "ret_5d", label: "5日涨跌", type: "spct", sortable: true },
      { key: "ca_prev_5s", label: "风险提示", render: (_, r) => warningBadges(r) },
      {
        key: "hit_reason",
        label: "触发原因明细",
        render: (_, r) => {
          const hitRules = [
            "TOUCH_10D_P15_VR5_P3", "TOUCH_15D_P15_VR4_P4", "TOUCH_15D_P30_VR5_P4",
            "G_DUAL_RV6_H30_P50_S20", "MC_2M_BRK10_P4_H30_P50_S20",
            "G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5", "J_IGNITION_RANK_TOP10",
            "F_PVB_40D_CLEAN", "D_A2I_RNG30_P2", "C_PVB_20D",
          ].filter((k) => r[k] === true);
          const txt = buildHitReasonFallback(r, hitRules);
          return `<div class="reason-cell" title="${esc(txt)}">${esc(txt)}</div>`;
        },
      },
      {
        key: "stock_code",
        label: "备注",
        render: (v) => `<input class="note-input" data-note-key="${esc(v)}" value="${esc(state.notes[v] || "")}" placeholder="添加观察备注">`,
      },
    ], "无符合条件的候选记录（若刚完成同步可点击「秒级刷新扫描」）", state.watchSort);

    host.querySelectorAll("th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const sk = th.dataset.sortKey;
        const ascDefault = sk === "pe_ttm" || sk === "pb" || sk === "ignition_rank" || sk === "rv_20_prev" || sk === "stock_code" || sk === "name_zh";
        if (state.watchSort.key === sk) {
          if (ascDefault) {
            if (state.watchSort.dir === "asc") state.watchSort.dir = "desc";
            else state.watchSort = { key: "default", dir: "desc" };
          } else {
            if (state.watchSort.dir === "desc") state.watchSort.dir = "asc";
            else state.watchSort = { key: "default", dir: "desc" };
          }
        } else {
          state.watchSort = { key: sk, dir: ascDefault ? "asc" : "desc" };
        }
        renderWatchlist();
      });
    });
    host.querySelectorAll(".row-check").forEach((cb) => {
      cb.addEventListener("change", () => {
        if (cb.checked) state.selectedCodes.add(cb.dataset.code);
        else state.selectedCodes.delete(cb.dataset.code);
      });
    });
    host.querySelectorAll("[data-detail]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const row = all.find((r) => r.stock_code === btn.dataset.detail);
        if (row) openKlineDrawer(row.stock_code, row);
      });
    });
    host.querySelectorAll("[data-note-key]").forEach((inp) => {
      inp.addEventListener("change", () => saveNote(inp.dataset.noteKey, inp.value.trim()));
    });
  }

  function openCandidateModal(r) {
    const titleName = r.name_zh ? ` ${r.name_zh}` : "";
    $("candidateTitle").textContent = `${r.stock_code}${titleName} · ${r.trade_date || ""} (${r.board || ""})`;
    const items = [
      ["雪球主页", xueqiuLinkHtml(r.stock_code, r.name_zh || "打开雪球"), true],
      ["PE(TTM) / PE(静)", `${fmtVal(r.pe_ttm, "num2")} / ${fmtVal(r.pe_static, "num2")}`],
      ["PB 市净率", fmtVal(r.pb, "num2")],
      ["股息率 / 每股派息", `${fmtDivPct(r.dividend_yield_pct)} / ${fmtVal(r.dps_hkd, "num2")}`],
      ["市值(亿HKD)", fmtVal(r.market_cap_hkd_yi, "num2")],
      ["52周高 / 低", `${fmtVal(r.week52_high, "num2")} / ${fmtVal(r.week52_low, "num2")}`],
      ["原始收盘价", fmtVal(r.raw_close, "num2")],
      ["成交额 HKD", fmtVal(r.amount, "hkd")],
      ["一手金额", fmtVal(r.board_lot_notional, "hkd")],
      ["VR20 (mean/med)", `${fmtVal(r.vr20_mean, "num2")} / ${fmtVal(r.vr20_med, "num2")}`],
      ["VR40 / AR20", `${fmtVal(r.vr40_mean, "num2")} / ${fmtVal(r.ar20_med, "num2")}`],
      ["5日 / 20日收益", `${fmtVal(r.ret_5d, "spct")} / ${fmtVal(r.ret_20d, "spct")}`],
      ["前20日波动 RV20", fmtVal(r.rv_20_prev, "pct")],
      ["前20日振幅 Range20", fmtVal(r.range_20_prev, "pct")],
      ["5日放量天数(≥1.5x中位)", fmtVal(r.persist_amt_5d, "int")],
      ["收盘位置 close_pos", fmtVal(r.close_pos, "num2")],
      ["池内排名 / 分数", `${fmtVal(r.ignition_rank, "int")} / ${fmtVal(r.ignition_rank_score, "num4")}`],
      ["因果风险 / 估值时间", `${fmtVal(r.ca_prev_5s, "bool")} · ${r.quote_time || "—"}`],
    ];
    $("candidateDetail").innerHTML = `<div class="detail-grid">${items.map(([k, v, rawHtml]) => `<div class="detail-item"><span>${esc(k)}</span><b>${rawHtml ? v : esc(v)}</b></div>`).join("")}</div>`;
    $("candidateDialog").showModal();
  }

  async function saveNote(key, value) {
    if (value) state.notes[key] = value;
    else delete state.notes[key];
    saveJsonStorage(STORAGE_NOTES_KEY, state.notes);
    if (state.backendOnline) {
      try {
        await apiPost("/api/notes", { key, value });
        toast(`已保存备注: ${key}`);
      } catch (err) {
        toast(`备注仅存本地 (${err.message})`);
      }
    }
  }

  function renderAutoPaper() {
    const sum = state.dailyData["paper_track_summary.csv"] || [];
    const led = state.dailyData["paper_track_ledger.csv"] || [];
    $("autoPaperSummary").innerHTML = tableHtml(sum, [
      { key: "slice", label: "策略分组", render: (v) => `<span title="${esc(v)}">${esc(formatSliceLabel(v))}</span>` },
      { key: "total_rows", label: "总数", type: "int" },
      { key: "pending_entry", label: "待入场", type: "int" },
      { key: "open_count", label: "持仓中", type: "int" },
      { key: "closed_complete_count", label: "已结算", type: "int" },
      { key: "upper_hit_count", label: "止盈", type: "int" },
      { key: "lower_hit_count", label: "止损", type: "int" },
      { key: "timeout_count", label: "到期", type: "int" },
      { key: "closed_u_over_ul", label: "止盈÷(盈+亏)", type: "pct", title: "仅统计触及止盈或止损的样本比例（不含到期单），不是总胜率" },
      { key: "closed_gross_ret_mean", label: "已结平均毛收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "open_unrealized_ret_mean", label: "持仓平均浮盈", type: "spct" },
      { key: "avg_entry_gap_pct", label: "次日平均高开", type: "spct" },
    ], "暂无自动纸面汇总（点击「⚡ 秒级刷新扫描 + 更新台账」或「回填历史并重算走势」）");

    const fRule = $("ledRuleFilter")?.value || "";
    const fMode = $("ledModeFilter")?.value || "";
    const fFresh = $("ledFreshFilter")?.value || "";
    const fStatus = $("ledStatusFilter")?.value || "";
    const fStart = $("ledStartDate")?.value || "";
    const fEnd = $("ledEndDate")?.value || "";
    const fQuery = ($("ledSearch")?.value || "").trim().toLowerCase();
    const pageSize = Number($("ledPageSize")?.value || 0);

    const ceRows = state.customEval?.rows || null;
    const enrichedAll = led.map((r) => {
      const f = state.fundamentals[r.stock_code] || {};
      const reason = buildHitReasonFallback(r);
      const origH = isFiniteNum(r.horizon) ? Math.round(Number(r.horizon)) : 0;
      const origPt = isFiniteNum(r.profit_take) ? Number(r.profit_take).toFixed(4) : "0.0000";
      const origSl = isFiniteNum(r.stop_loss) ? Number(r.stop_loss).toFixed(4) : "0.0000";
      const key = `${r.signal_date}|${r.stock_code}|${origH}|${origPt}|${origSl}`;
      const ov = ceRows ? ceRows[key] : null;
      const base = ov ? { ...r, ...ov } : r;
      return {
        ...base,
        name_zh: f.name_zh || "",
        quote_price: isFiniteNum(f.quote_price) ? f.quote_price : null,
        quote_pct_chg: isFiniteNum(f.quote_pct_chg) ? f.quote_pct_chg : null,
        quote_time: f.quote_time || null,
        _reason_display: reason,
      };
    });

    const filtered = enrichedAll
      .filter((r) => {
        const trigSet = String(r.rules_triggered || "").split("|").filter(Boolean);
        const freshSet = String(r.fresh_rules || "").split("|").filter(Boolean);
        const hasCh = trigSet.some((x) => x.startsWith("ML_CH_"));
        const hasTb = trigSet.some((x) => x.startsWith("ML_TB_"));
        const hasLegacy = trigSet.some((x) => x === "ML_ENSEMBLE_TOP5" || x === "ML_LGBM_TOP5" || x === "ML_SKLEARN_TOP5" || x === "ML_LINEAR_TOP5");
        if (fRule === "ML_CH_GROUP") {
          if (!hasCh || String(r.exit_mode || "") !== "ratchet_chandelier") return false;
        } else if (fRule && fRule.startsWith("ML_CH_")) {
          if (!trigSet.includes(fRule) || String(r.exit_mode || "") !== "ratchet_chandelier") return false;
        } else if (fRule === "ML_TB_GROUP") {
          if (!hasTb || hasLegacy || String(r.exit_mode || "") === "ratchet_chandelier") return false;
        } else if (fRule && fRule.startsWith("ML_TB_")) {
          if (!trigSet.includes(fRule) || hasLegacy || String(r.exit_mode || "") === "ratchet_chandelier") return false;
        } else if (fRule === "ML_LEGACY_GROUP") {
          if (!hasLegacy || String(r.exit_mode || "") === "ratchet_chandelier") return false;
        } else if (fRule && !trigSet.includes(fRule)) {
          return false;
        }
        if (fMode && r.record_mode !== fMode) return false;
        if (fFresh === "fresh") {
          if (fRule && !fRule.endsWith("_GROUP")) {
            if (!freshSet.includes(fRule)) return false;
          } else if (r.in_cooldown_10s === true) {
            return false;
          }
        }
        if (fStatus === "touched_target") {
          if (r.upper_hit_any_so_far !== true) return false;
        } else if (fStatus && r.tb_status !== fStatus) {
          return false;
        }
        const sd = String(r.signal_date || "");
        if (fStart && sd < fStart) return false;
        if (fEnd && sd > fEnd) return false;
        if (fQuery) {
          const hay = `${r.stock_code || ""} ${r.name_zh || ""} ${r._reason_display || ""} ${r.rules_triggered || ""}`.toLowerCase();
          if (!hay.includes(fQuery)) return false;
        }
        return true;
      })
      .sort((a, b) => String(b.signal_date || "").localeCompare(String(a.signal_date || "")) || Number(a.horizon || 20) - Number(b.horizon || 20) || String(a.stock_code || "").localeCompare(String(b.stock_code || "")));

    state.ledFilteredRows = filtered;

    // Separate live_recorded vs seeded_replay verification stats so replay never pollutes live results.
    const closedStatuses = new Set([
      "complete_upper_hit", "complete_lower_hit", "complete_ambiguous_same_day", "complete_timeout",
      "complete_chandelier_exit", "complete_ratchet_exit", "complete_initial_stop",
    ]);
    const winStatuses = new Set(["complete_upper_hit", "complete_chandelier_exit", "complete_ratchet_exit"]);
    const lossStatuses = new Set(["complete_lower_hit", "complete_initial_stop"]);
    const calcSliceStats = (arr) => {
      const closed = arr.filter((r) => closedStatuses.has(r.tb_status));
      const tBase = arr.filter((r) => r.entry_date && r.tb_status !== "pending_entry");
      const tHit = tBase.filter((r) => r.upper_hit_any_so_far === true).length;
      const u = arr.filter((r) => winStatuses.has(r.tb_status)).length;
      const lo = arr.filter((r) => lossStatuses.has(r.tb_status)).length;
      const t = arr.filter((r) => r.tb_status === "complete_timeout").length;
      const amb = arr.filter((r) => r.tb_status === "complete_ambiguous_same_day").length;
      const rv = closed.map((r) => r.tb_exit_ret).filter(isFiniteNum);
      const mean = rv.length ? rv.reduce((s, v) => s + v, 0) / rv.length : null;
      return { n: arr.length, closedN: closed.length, tBaseN: tBase.length, tHit, u, lo, t, amb, mean };
    };
    const liveRows = filtered.filter((r) => r.record_mode === "live_recorded");
    const replayRows = filtered.filter((r) => r.record_mode === "seeded_replay");
    const ls = calcSliceStats(liveRows);
    const rs = calcSliceStats(replayRows);
    const fmtStatsFrag = (label, st) => {
      if (!st.n) return `<b>${label} 0</b>`;
      const meanHtml = isFiniteNum(st.mean) ? `<b class="${st.mean >= 0 ? "pos" : "neg"}">${fmtPct(st.mean, 2, true)}</b>` : "—";
      const touchTxt = st.tBaseN ? `${((st.tHit / st.tBaseN) * 100).toFixed(1)}% (${st.tHit}/${st.tBaseN})` : "—";
      const ambTxt = st.amb ? `/双${st.amb}` : "";
      return `<b>${label} ${st.n}</b>（已结${st.closedN} · 曾摸${touchTxt} · 盈/移止${st.u}/损${st.lo}/期${st.t}${ambTxt} · 毛均${meanHtml}）`;
    };
    const statsEl = $("autoPaperFilterStats");
    if (statsEl) {
      const ceTag = state.customEval
        ? `<span class="badge badge-sky">卖出/验证目标：${state.customEval.horizon}天 / +${(state.customEval.profit_take * 100).toFixed(1)}% / ${state.customEval.stop_loss === null ? "无止损" : `${(state.customEval.stop_loss * 100).toFixed(1)}%`}（股票池不变）</span>`
        : "";
      statsEl.innerHTML = [
        ceTag,
        `当前筛选 <b>${filtered.length}</b> / ${led.length} 条`,
        fmtStatsFrag("实盘前向", ls),
        fmtStatsFrag("历史回放", rs),
        `<span class="muted">（纯毛收益，不含税费滑点；实盘与回放分列统计）</span>`,
      ].filter(Boolean).join(" · ");
    }

    let pageRows = filtered;
    const pagerEl = $("ledPager");
    if (pageSize > 0 && filtered.length > pageSize) {
      const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
      state.ledPage = Math.min(Math.max(1, state.ledPage), totalPages);
      const startIdx = (state.ledPage - 1) * pageSize;
      pageRows = filtered.slice(startIdx, startIdx + pageSize);
      pagerEl?.classList.remove("hidden");
      if ($("ledPageInfo")) $("ledPageInfo").textContent = `第 ${state.ledPage} / ${totalPages} 页（共 ${filtered.length} 条）`;
      if ($("ledPrevBtn")) $("ledPrevBtn").disabled = state.ledPage <= 1;
      if ($("ledNextBtn")) $("ledNextBtn").disabled = state.ledPage >= totalPages;
    } else {
      state.ledPage = 1;
      pagerEl?.classList.add("hidden");
    }

    drawPaperEquityChart(filtered);

    $("autoPaperTable").innerHTML = tableHtml(pageRows, [
      { key: "signal_date", label: "挖出日期" },
      { key: "stock_code", label: "代码 / 名称(雪球)", render: (v, r) => `<button class="mini-btn" data-led-kline="${esc(v)}">${esc(v)}</button> ${xueqiuLinkHtml(v, r.name_zh || "雪球")}` },
      {
        key: "quote_price",
        label: "盘中现价",
        title: "腾讯免费公开行情最新价与今日涨跌（点击上方「盘中刷新报价」更新）",
        render: (v, r) => isFiniteNum(v)
          ? `<span title="报价时间 ${esc(r.quote_time || "—")}">${esc(v.toFixed(2))}${isFiniteNum(r.quote_pct_chg) ? ` <small class="${r.quote_pct_chg >= 0 ? "pos" : "neg"}">${r.quote_pct_chg >= 0 ? "+" : ""}${r.quote_pct_chg.toFixed(2)}%</small>` : ""}</span>`
          : "—",
      },
      { key: "record_mode", label: "来源", render: (v) => formatRecordMode(v) },
      {
        key: "in_cooldown_10s",
        label: "去重",
        title: "同一只股票同一策略 10 个交易日内重复触发时标记为冷却重复",
        render: (v) => v === true ? `<span class="badge">冷却重复</span>` : `<span class="badge badge-good">新信号</span>`,
      },
      {
        key: "rules_triggered",
        label: "触发策略",
        render: (v) => {
          const items = String(v || "").split("|").filter(Boolean);
          return items.length ? items.map(rulePill).join("") : "—";
        },
      },
      {
        key: "horizon",
        label: "目标/止损",
        title: "该行结算使用的持有天数 / 止盈 / 止损",
        render: (_, r) => {
          const h = isFiniteNum(r.horizon) ? `${r.horizon}天` : "—";
          const pt = isFiniteNum(r.profit_take) ? `+${Number((r.profit_take * 100).toFixed(1))}%` : "—";
          const sl = r.stop_loss === null || r.stop_loss === undefined ? "无止损" : (isFiniteNum(r.stop_loss) ? `${Number((r.stop_loss * 100).toFixed(1))}%` : "—");
          const cls = state.customEval ? "badge-sky" : (isFiniteNum(r.horizon) && r.horizon >= 30 ? "badge-warning" : (isFiniteNum(r.horizon) && r.horizon <= 15 ? "badge-sky" : "badge-blue"));
          return `<span class="badge ${cls}">${esc(`${h} ${pt}/${sl}`)}</span>`;
        },
      },
      {
        key: "_reason_display",
        label: "命中原因明细（实际值 vs 门槛）",
        render: (v) => `<div class="reason-cell" title="${esc(v)}">${esc(v || "—")}</div>`,
      },
      { key: "entry_date", label: "次日入场" },
      { key: "entry_raw_open", label: "入场开盘价", type: "num2" },
      { key: "entry_gap_pct", label: "开盘跳空", type: "spct" },
      { key: "elapsed_sessions", label: "已持天", type: "int" },
      { key: "ret_3d_fwd", label: "3日涨跌", type: "spct" },
      { key: "ret_5d_fwd", label: "5日涨跌", type: "spct" },
      { key: "ret_10d_fwd", label: "10日涨跌", type: "spct" },
      { key: "ret_20d_fwd", label: "20日涨跌", type: "spct" },
      { key: "ret_30d_fwd", label: "30日涨跌", type: "spct" },
      { key: "mfe_so_far", label: "持仓最高涨", type: "spct", title: "退出前最大涨幅（mfe_until_exit；开盘跳空退出不含当日盘后极值）" },
      { key: "mae_so_far", label: "持仓最大跌", type: "spct", title: "退出前最大回撤（mae_until_exit；退出后波动不计入持仓风险）" },
      {
        key: "upper_hit_any_so_far",
        label: "持仓曾摸",
        title: "仅统计退出前是否触及目标（止损后反弹不算；退出日模糊单另见标示）",
        render: (v, r) => {
          const base = v === true ? `<span class="badge badge-good">是</span>` : `<span class="muted">否</span>`;
          return r.exit_day_path_ambiguous === true
            ? `${base} <span class="badge badge-warning" title="退出当日日内高低同时跨越盈亏两侧且非开盘跳空，盘中先后顺序不确定">日内模糊</span>`
            : base;
        },
      },
      { key: "tb_status", label: "结算状态", render: (v) => formatTbStatus(v) },
      { key: "tb_exit_date", label: "结算日" },
      { key: "tb_exit_ret", label: "结算毛收益", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
    ], "暂无符合筛选条件的记录（可点右上角「回填历史并重算走势」拉取近 120 / 250 / 500 天历史）");
    $("autoPaperTable").querySelectorAll("[data-led-kline]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const code = btn.dataset.ledKline;
        const row = pageRows.find((r) => r.stock_code === code) || null;
        openKlineDrawer(code, row);
      });
    });
  }

  function renderManualPaper() {
    const entries = Object.entries(state.manualObs || {}).map(([key, v]) => ({ key, ...v }));
    const host = $("paperTable");
    host.innerHTML = tableHtml(entries, [
      { key: "key", label: "标识", render: (v) => `<span class="table-code">${esc(v)}</span>` },
      {
        key: "observed_price",
        label: "观察/委托价",
        render: (v, r) => `<input class="note-input" style="width:92px" data-mp="${esc(r.key)}" data-field="observed_price" value="${esc(v ?? "")}" placeholder="如 7.55">`,
      },
      {
        key: "spread_pct",
        label: "盘口价差%",
        render: (v, r) => `<input class="note-input" style="width:82px" data-mp="${esc(r.key)}" data-field="spread_pct" value="${esc(v ?? "")}" placeholder="如 0.4">`,
      },
      {
        key: "status",
        label: "状态",
        render: (v, r) => `<select class="note-input" style="width:98px" data-mp="${esc(r.key)}" data-field="status">
          ${["观察中", "已模拟介入", "已放弃(价差大)", "已结束"].map((s) => `<option value="${s}" ${v === s ? "selected" : ""}>${s}</option>`).join("")}
        </select>`,
      },
      {
        key: "note",
        label: "笔记",
        render: (v, r) => `<input class="note-input" data-mp="${esc(r.key)}" data-field="note" value="${esc(v ?? "")}" placeholder="记录原因">`,
      },
    ], "勾选上方候选后点击「加入本地手工跟踪」");

    host.querySelectorAll("[data-mp]").forEach((el) => {
      el.addEventListener("change", () => saveManualObs(el.dataset.mp, { [el.dataset.field]: el.value }));
    });
  }

  async function saveManualObs(key, patch) {
    const next = { ...(state.manualObs[key] || { status: "观察中" }), ...patch };
    state.manualObs[key] = next;
    saveJsonStorage(STORAGE_MANUAL_KEY, state.manualObs);
    if (state.backendOnline) {
      try {
        await apiPost("/api/manual-paper", { key, ...patch });
      } catch (err) {
        toast(`手工观察仅存本地 (${err.message})`);
      }
    }
  }

  // Tab 08 Integrated Ops Center
  function renderOps() {
    const ws = state.workspace;
    const dbTables = ws?.db?.tables || [];
    const totalRows = dbTables.reduce((a, r) => a + (Number(r.rows) || 0), 0);
    const maxDate = dbTables.map((r) => r.last_date).filter(Boolean).sort().pop() || "—";
    const latestBundle = ws?.bundles?.[0];

    renderKpis("opsStatusKpis", [
      {
        label: "DuckDB 状态",
        val: ws?.db?.busy ? "写入中" : ws?.db?.exists ? `${fmtHkd(totalRows)} 行` : "未检测",
        sub: maxDate !== "—" ? `最新日期 ${maxDate}` : "离线或空库",
      },
      {
        label: "最新 Parquet 数据包",
        val: latestBundle?.version || "—",
        sub: latestBundle ? `${latestBundle.policy_version || ""} · raw ${fmtHkd(latestBundle.raw_rows)}` : "dist/hk_market_data/",
      },
      {
        label: "研究报告目录",
        val: ws ? String((ws.study_dirs || []).length) : "—",
        sub: state.activeStudyDir || "reports/",
      },
      {
        label: "自动纸面台账",
        val: ws?.daily_monitor ? `${ws.daily_monitor.ledger_rows} 行` : "—",
        sub: ws?.daily_monitor?.has_scan ? "已生成 daily_scan_latest.csv" : "待扫描",
      },
    ]);

    $("dbStatusTable").innerHTML = tableHtml([
      ...dbTables.map((t) => ({ kind: "DuckDB", name: `${t.source} / ${t.adjustment_type}`, detail: `${fmtInt(t.rows)} 行 · ${t.securities} 股`, date: `${t.first_date} → ${t.last_date}` })),
      ...(ws?.bundles || []).map((b) => ({ kind: "Parquet", name: b.version, detail: `${b.policy_version || ""} · tr ${fmtHkd(b.tr_verified_rows)}`, date: (b.created_at || "").slice(0, 10) })),
    ], [
      { key: "kind", label: "类型", render: (v) => `<span class="badge ${v === "Parquet" ? "badge-blue" : ""}">${esc(v)}</span>` },
      { key: "name", label: "名称" },
      { key: "detail", label: "规模" },
      { key: "date", label: "时间范围" },
    ], "离线模式或尚无本地数据库 / 数据包");

    renderJobHistory();
  }

  function renderJobHistory() {
    const host = $("jobHistoryTable");
    if (!host) return;
    host.innerHTML = tableHtml(state.jobsList, [
      { key: "job_id", label: "ID", render: (v) => `<button class="mini-btn" data-inspect-job="${esc(v)}">${esc(v.slice(-6))}</button>` },
      { key: "label", label: "任务" },
      { key: "status", label: "状态", render: (v) => `<span class="badge ${v === "succeeded" ? "badge-good" : v === "failed" ? "badge-bad" : v === "running" ? "badge-blue" : ""}">${esc(v)}</span>` },
      { key: "step_index", label: "步骤", render: (_, r) => `${r.step_index || 0}/${r.step_count || 0}` },
      { key: "created_at", label: "创建时间", render: (v) => esc(String(v || "").slice(11, 19)) },
    ], "本会话尚未启动任务");
    host.querySelectorAll("[data-inspect-job]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        state.inspectedJobId = btn.dataset.inspectJob;
        await pollJobDetail(state.inspectedJobId, false);
      });
    });
  }

  async function refreshJobsList() {
    if (!state.backendOnline) return;
    try {
      const res = await apiGet("/api/jobs");
      state.jobsList = res.jobs || [];
      state.activeJobId = res.active_job?.job_id || null;
      $("sideJobLabel").textContent = res.active_job ? "运行中" : "空闲";
      updateBackendUi();
      renderJobHistory();
    } catch {
      // Ignore transient poll errors.
    }
  }

  function updateTopJobPill(job) {
    const pill = $("topJobPill");
    const txt = $("topJobPillText");
    if (!pill || !txt) return;
    if (job && (job.status === "queued" || job.status === "running")) {
      pill.classList.remove("hidden");
      txt.textContent = `运行中 ${job.step_index || 0}/${job.step_count || 1}`;
    } else {
      pill.classList.add("hidden");
    }
  }

  function currentTargetBundle() {
    return $("opTargetBundle")?.value?.trim() || state.targetBundle || "";
  }

  function collectJobParams(action) {
    const readBundle = currentTargetBundle();
    if (action === "daily_sync_and_scan") {
      return {
        lookback_days: $("opSyncLookback")?.value || 10,
        dataset_version: $("opSyncDataset")?.value?.trim() || "",
      };
    }
    if (action === "daily_scan_only") {
      return {
        as_of: $("opScanDate")?.value || "",
        dataset_version: readBundle,
      };
    }
    if (action === "paper_track_backfill") {
      return {
        backfill_sessions: $("opBackfillN")?.value || 120,
        dataset_version: readBundle,
      };
    }
    if (action === "run_surge_study") {
      return {
        horizons: $("opStudyHorizons")?.value?.trim() || "10,20,30",
        primary_horizon: $("opStudyPrimary")?.value || 20,
        profit_take: $("opStudyPt")?.value || 0.30,
        stop_loss: $("opStudySl")?.value || -0.15,
        cooldown: $("opStudyCd")?.value || 10,
        output_dir: $("opStudyOut")?.value?.trim() || "",
        dataset_version: readBundle,
      };
    }
    if (action === "run_monte_carlo") {
      return {
        n_signals: $("opMcSignals")?.value || 2000,
        n_exits: $("opMcExits")?.value || 50,
        min_train_signals: $("opMcMinN")?.value || 150,
        seed: $("opMcSeed")?.value || 42,
        output_dir: $("opMcOut")?.value?.trim() || "",
        dataset_version: readBundle,
      };
    }
    if (action === "run_touch_study") {
      return {
        n_signals: $("opTouchSignals")?.value || 5000,
        horizons: $("opTouchHorizons")?.value?.trim() || "3,5,10,15,20,25",
        targets: $("opTouchTargets")?.value?.trim() || "0.12,0.15,0.20,0.25,0.30,0.35,0.40,0.50",
        min_train_signals: $("opTouchMinN")?.value || 500,
        output_dir: $("opTouchOut")?.value?.trim() || "",
        dataset_version: readBundle,
      };
    }
    if (action === "run_pullback_study") {
      return {
        cooldown: $("opPbCooldown")?.value || 10,
        output_dir: $("opPbOut")?.value?.trim() || "",
        dataset_version: readBundle,
      };
    }
    if (action === "run_ml_alpha") {
      return {
        backend: $("opMlBackend")?.value || "all",
        horizon: $("opMlHorizon")?.value || 30,
        trail_pct: $("opMlTrailPct")?.value || 0.12,
        top_k: $("opMlTopK")?.value || 5,
        output_dir: $("opMlOut")?.value?.trim() || "",
        dataset_version: readBundle,
      };
    }
    if (action === "backfill_bars") {
      return {
        source: $("opBfSource")?.value || "tencent",
        start: $("opBfStart")?.value || "2020-01-01",
        limit: $("opBfLimit")?.value?.trim() || "",
      };
    }
    if (action === "export_bundle") {
      return { dataset_version: $("opSyncDataset")?.value?.trim() || "" };
    }
    return {};
  }

  async function launchJob(action, overrideParams = null) {
    if (!state.backendOnline) {
      toast("当前为离线模式，无法启动后端任务");
      return;
    }
    const params = overrideParams || collectJobParams(action);
    try {
      const rec = await apiPost("/api/jobs/run", { action, params });
      state.activeJobId = rec.job_id;
      state.inspectedJobId = rec.job_id;
      updateBackendUi();
      updateTopJobPill(rec);
      renderJobConsole(rec);
      toast(`已启动: ${rec.label}`);
      startJobPolling();
    } catch (err) {
      toast(`启动失败: ${err.message}`);
    }
  }

  function renderJobConsole(rec) {
    if (!rec) return;
    $("jobMetaText").textContent = `${rec.label} · 步骤 ${rec.step_index}/${rec.step_count} · ${rec.current_step || ""}`;
    const b = $("jobStatusBadge");
    b.textContent = String(rec.status || "IDLE").toUpperCase();
    b.className = `badge ${rec.status === "succeeded" ? "badge-good" : rec.status === "failed" ? "badge-bad" : rec.status === "running" ? "badge-blue" : ""}`;
    $("cancelJobBtn").disabled = !state.activeJobId || !(rec.job_id === state.activeJobId && (rec.status === "queued" || rec.status === "running"));
    const pre = $("jobConsole");
    pre.textContent = (rec.logs || []).join("\n") || "等待日志输出…";
    pre.scrollTop = pre.scrollHeight;
  }

  async function pollJobDetail(jobId, refreshOnFinish = true) {
    try {
      const rec = await apiGet(`/api/jobs/${encodeURIComponent(jobId)}`);
      const isActivePoll = Boolean(state.activeJobId && jobId === state.activeJobId);
      if (state.inspectedJobId === jobId || isActivePoll) {
        if (!state.inspectedJobId || state.inspectedJobId === jobId) {
          renderJobConsole(rec);
        }
      }
      if (isActivePoll) {
        updateTopJobPill(rec);
      }
      if (rec.status === "queued" || rec.status === "running") return true;
      // Only clear active state & unlock buttons when the ACTUAL active job completes!
      if (isActivePoll) {
        state.activeJobId = null;
        $("sideJobLabel").textContent = "空闲";
        updateTopJobPill(null);
        updateBackendUi();
        await refreshJobsList();
        if (refreshOnFinish && rec.status === "succeeded") {
          toast(`任务完成: ${rec.label}，正在刷新数据`);
          await bootstrapBackend();
        } else if (refreshOnFinish && rec.status === "failed") {
          toast(`任务失败: ${rec.error || rec.label}`);
        }
      }
      return false;
    } catch {
      return false;
    }
  }

  function startJobPolling() {
    clearInterval(state.pollTimer);
    if (!state.activeJobId) return;
    pollJobDetail(state.activeJobId, true);
    state.pollTimer = setInterval(async () => {
      if (!state.activeJobId) {
        clearInterval(state.pollTimer);
        return;
      }
      const stillRunning = await pollJobDetail(state.activeJobId, true);
      if (!stillRunning) clearInterval(state.pollTimer);
    }, 1200);
  }

  // ---------------------------------------------------------------------------
  // v3.0 Charts: Paper-Track Equity Curve, ML Equity Curve, Importance Bars
  // ---------------------------------------------------------------------------
  function drawMultiLineEquityChart(canvas, emptyEl, legendId, seriesList) {
    const validSeries = (seriesList || []).filter((s) => s.points && s.points.length > 0);
    const setup = setupCanvas(canvas, emptyEl, validSeries.length > 0);
    renderHtmlLegend(legendId, validSeries.map((s) => ({ label: s.label, color: s.color, dashed: Boolean(s.dashed) })));
    if (!setup || !validSeries.length) return;
    const { ctx, w, h } = setup;
    const allDates = [...new Set(validSeries.flatMap((s) => s.points.map((p) => p.date)))].sort();
    const allVals = validSeries.flatMap((s) => s.points.map((p) => p.value)).filter(isFiniteNum);
    if (!allDates.length || !allVals.length) return;

    let yMin = Math.min(...allVals);
    let yMax = Math.max(...allVals);
    const span = Math.max(0.02, yMax - yMin);
    yMin -= span * 0.1;
    yMax += span * 0.12;
    const pad = { l: 54, r: 18, t: 16, b: 30 };
    const { pw, ph, yToPx } = drawAxes(ctx, w, h, pad, yMin, yMax, (v) => v.toFixed(2));
    const dateIdx = new Map(allDates.map((d, i) => [d, i]));
    const xToPx = (i) => pad.l + (allDates.length <= 1 ? pw / 2 : (pw * i) / (allDates.length - 1));

    if (yMin <= 1.0 && yMax >= 1.0) {
      drawRefLine(ctx, w, pad, yToPx(1.0), "基准 1.00", cssVar("--line2", "#2f4665"));
    }

    // X date ticks
    ctx.fillStyle = cssVar("--muted", "#8ea2bc");
    ctx.font = "10px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    const step = Math.max(1, Math.floor(allDates.length / 5));
    for (let i = 0; i < allDates.length; i += step) {
      ctx.fillText(allDates[i].slice(2), xToPx(i), h - 10);
    }

    validSeries.forEach((s) => {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      if (s.dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      let started = false;
      s.points.forEach((pt) => {
        const xi = dateIdx.get(pt.date);
        if (xi === undefined || !isFiniteNum(pt.value)) return;
        const px = xToPx(xi);
        const py = yToPx(pt.value);
        if (!started) { ctx.moveTo(px, py); started = true; }
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    });

    // Hover columns across dates
    const colW = Math.max(6, pw / Math.max(1, allDates.length));
    const valueMaps = validSeries.map((s) => new Map(s.points.map((p) => [p.date, p.value])));
    allDates.forEach((d, i) => {
      const lines = [`<b>${esc(d)}</b>`];
      validSeries.forEach((s, si) => {
        const val = valueMaps[si].get(d);
        if (isFiniteNum(val)) {
          lines.push(`<span style="color:${esc(s.color)}">●</span> ${esc(s.label)}: <b>${val.toFixed(3)}</b> (${((val - 1) * 100 >= 0 ? "+" : "")}${((val - 1) * 100).toFixed(2)}%)`);
        }
      });
      addHitArea(canvas, { type: "rect", x: xToPx(i) - colW / 2, y: pad.t, w: colW, h: ph, html: lines.join("<br>") });
    });
  }

  function drawPaperEquityChart(filteredRows) {
    const canvas = $("paperEquityChart");
    const emptyEl = $("paperEquityEmpty");
    if (!canvas) return;
    const closedStatuses = new Set(["complete_upper_hit", "complete_lower_hit", "complete_ambiguous_same_day", "complete_timeout"]);
    const buildCurve = (mode) => {
      const trades = (filteredRows || [])
        .filter((r) => r.record_mode === mode && closedStatuses.has(r.tb_status) && isFiniteNum(r.tb_exit_ret) && r.tb_exit_date)
        .sort((a, b) => String(a.tb_exit_date).localeCompare(String(b.tb_exit_date)));
      if (!trades.length) return [];
      const byDay = new Map();
      trades.forEach((t) => {
        const d = String(t.tb_exit_date).slice(0, 10);
        const cur = byDay.get(d) || [];
        cur.push(t.tb_exit_ret);
        byDay.set(d, cur);
      });
      let eq = 1.0;
      const pts = [];
      [...byDay.keys()].sort().forEach((d) => {
        const rets = byDay.get(d);
        const dayMean = rets.reduce((a, b) => a + b, 0) / rets.length;
        eq *= Math.max(0.05, 1.0 + dayMean * 0.10);
        pts.push({ date: d, value: eq });
      });
      return pts;
    };
    const pal = seriesPalette();
    drawMultiLineEquityChart(canvas, emptyEl, "paperEquityLegend", [
      { label: "实盘前向 (10%/批复合模拟)", color: pal[4], points: buildCurve("live_recorded"), width: 2.2 },
      { label: "历史回放 (10%/批复合模拟)", color: pal[0], points: buildCurve("seeded_replay"), width: 1.8, dashed: true },
    ]);
  }

  function drawHorizontalImportanceBars(canvas, emptyEl, rows, valueKey = "importance", valueLabel = "归一化权重") {
    const items = (rows || []).filter((r) => isFiniteNum(r[valueKey])).slice(0, 15);
    const setup = setupCanvas(canvas, emptyEl, items.length > 0);
    if (!setup || !items.length) return;
    const { ctx, w, h } = setup;
    const pad = { l: 132, r: 46, t: 10, b: 20 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const maxV = Math.max(1e-6, ...items.map((r) => Number(r[valueKey])));
    const rowH = ph / items.length;
    const barH = Math.max(6, Math.min(14, rowH * 0.62));
    const cyan = cssVar("--cyan", "#22d3ee");
    const blue = cssVar("--blue", "#3b82f6");
    const textCol = cssVar("--text", "#eaf0f8");
    const mutedCol = cssVar("--muted", "#8ea2bc");

    items.forEach((r, idx) => {
      const val = Number(r[valueKey]);
      const y = pad.t + idx * rowH + (rowH - barH) / 2;
      const bw = Math.max(2, (val / maxV) * pw);
      ctx.fillStyle = idx < 5 ? cyan : blue;
      ctx.fillRect(pad.l, y, bw, barH);
      ctx.fillStyle = textCol;
      ctx.font = "10.5px Inter, system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(String(r.label_zh || r.feature).slice(0, 14), pad.l - 8, y + barH - 1);
      ctx.fillStyle = mutedCol;
      ctx.textAlign = "left";
      ctx.fillText(`${(val * 100).toFixed(1)}%`, pad.l + bw + 6, y + barH - 1);
      addHitArea(canvas, {
        type: "rect", x: 0, y: pad.t + idx * rowH, w, h: rowH,
        html: `<b>${esc(r.label_zh || r.feature)}</b><br><code>${esc(r.feature)}</code><br>${esc(valueLabel)}: <b>${(val * 100).toFixed(2)}%</b>`,
      });
    });
  }

  // Tab 09 AI Alpha v4 & Pullback
  function renderAiTab() {
    const s = state.mlSummary;
    const comp = state.mlData["ml_model_comparison.csv"] || state.data["ml_model_comparison.csv"] || [];
    const folds = state.mlData["ml_fold_metrics.csv"] || state.data["ml_fold_metrics.csv"] || [];
    const imp = state.mlData["ml_feature_importance.csv"] || state.data["ml_feature_importance.csv"] || [];
    const sigs = state.mlData["ml_latest_signals.csv"] || state.data["ml_latest_signals.csv"] || [];
    const eq = state.mlData["ml_equity_curve.csv"] || state.data["ml_equity_curve.csv"] || [];
    const liq = state.mlData["ml_liquidity_tiers.csv"] || state.data["ml_liquidity_tiers.csv"] || [];
    const trades = state.mlData["ml_oos_trades.csv"] || state.data["ml_oos_trades.csv"] || [];
    const attrs = state.mlData["ml_daily_attribution.csv"] || state.data["ml_daily_attribution.csv"] || [];
    const exclAudit = state.mlData["ml_data_exclusion_audit.csv"] || state.data["ml_data_exclusion_audit.csv"] || [];

    const chRow = comp.find((r) => r.strategy === "ML_TopK_Chandelier");
    const gRow = comp.find((r) => r.strategy === "Rule_G_FixedTB");
    const modelsRun = Array.isArray(s?.models_run) && s.models_run.length ? s.models_run : (s?.backend ? [s.backend] : []);
    const unavailKeys = s?.unavailable_backends ? Object.keys(s.unavailable_backends) : [];
    const mtmTag = s?.mtm_mode ? "MTM 统一盯市" : "平仓结算";
    const icPos = s?.daily_ic_summary?.daily_ic_pos_rate;
    const icBl = s?.daily_ic_summary?.daily_ic_block_len_primary || 30;
    const entryTag = s?.max_entry_session_gap ? `严格T+${s.max_entry_session_gap}` : "T+1";
    const portRealCap = isFiniteNum(s?.portfolio_top1pct_realized_capture_rate) ? s.portfolio_top1pct_realized_capture_rate : s?.top1pct_realized_capture_rate;
    const t10MfeRec = isFiniteNum(s?.top10_daily_potential_mfe_tail_recall) ? s.top10_daily_potential_mfe_tail_recall : s?.top1pct_surge_capture_rate;
    renderKpis("aiKpis", [
      {
        label: "模型阵容 / 入场与净值口径",
        val: s ? `${s.backend} · ${s.n_folds_evaluated}折` : "—",
        sub: s
          ? `${modelsRun.join(" + ")} · ${entryTag} · ${mtmTag}${unavailKeys.length ? ` · 未启用:${unavailKeys.join(",")}` : ""}`
          : "在右上角点击「运行全模型融合」",
      },
      {
        label: s?.daily_ic_summary ? `日均横截面 Rank IC (b=${icBl})` : "样本外 Rank IC 均值",
        val: s && isFiniteNum(s.mean_rank_ic) ? s.mean_rank_ic.toFixed(4) : "—",
        cls: s && isFiniteNum(s.mean_rank_ic) ? (s.mean_rank_ic > 0 ? "pos" : "neg") : "",
        sub: s
          ? (isFiniteNum(icPos) ? `正 IC 日占比 ${fmtPct(icPos, 1)} · 耗时 ${s.elapsed_seconds}s` : `样本外信号 ${fmtInt(s.oos_signal_count)} · 耗时 ${s.elapsed_seconds}s`)
          : "Spearman 截面排序相关性",
      },
      {
        label: "组合 Top-1% 实际捕获 / Top-10 候选召回",
        val: isFiniteNum(portRealCap) ? fmtPct(portRealCap, 1) : "—",
        cls: isFiniteNum(portRealCap) && portRealCap > 0.03 ? "pos" : "",
        sub: isFiniteNum(t10MfeRec)
          ? `Top10潜在MFE召回: ${fmtPct(t10MfeRec, 1)} · 审计 ${fmtInt(s?.oos_audit_trade_count || 0)} 笔`
          : (s?.oos_audit_trade_count ? `审计交易 ${fmtInt(s.oos_audit_trade_count)} 笔` : "真实 10 槽组合命中全池前 1% 收益占比"),
      },
      {
        label: "主模型移动止盈 / 剔1%极值",
        val: chRow ? fmtPct(chRow.event_gross_mean, 2, true) : "—",
        cls: chRow && isFiniteNum(chRow.event_gross_mean) ? (chRow.event_gross_mean >= 0 ? "pos" : "neg") : "",
        sub: chRow && isFiniteNum(chRow.event_gross_trim1_mean)
          ? `剔1%极值: ${fmtPct(chRow.event_gross_trim1_mean, 2, true)} · 规则G固定: ${gRow ? fmtPct(gRow.event_gross_mean, 2, true) : "—"}`
          : (gRow ? `规则 G 固定障碍: ${fmtPct(gRow.event_gross_mean, 2, true)}` : "无封顶吊灯止盈（纯毛收益）"),
      },
    ]);

    const pal = seriesPalette();
    const stratDefs = [
      { key: "ML_TopK_Chandelier", label: "主模型/融合 + 移动止盈", color: pal[4], width: 2.6 },
      { key: "ML_TopK_FixedTB", label: "主模型/融合 + 固定障碍", color: pal[0], width: 1.7 },
      { key: "lightgbm_TopK_Chandelier", label: "LightGBM + 移动止盈", color: pal[2], width: 1.7 },
      { key: "sklearn_TopK_Chandelier", label: "HistGBM + 移动止盈", color: pal[1], width: 1.6 },
      { key: "numpy_linear_TopK_Chandelier", label: "Ridge 线性 + 移动止盈", color: pal[5], width: 1.4, dashed: true },
      { key: "Rule_G_Chandelier", label: "规则 G + 移动止盈", color: pal[3], width: 1.8 },
      { key: "Rule_G_FixedTB", label: "规则 G + 固定障碍", color: cssVar("--amber", "#f59e0b"), width: 1.3, dashed: true },
      { key: "Pool_Random_TopK_Chandelier", label: "随机 Top-K 精确中位种子(200种子分布)", color: cssVar("--muted2", "#637792"), width: 1.4, dashed: true },
      { key: "Pool_Baseline_Chandelier", label: "旧版全流动池基准", color: cssVar("--muted2", "#637792"), width: 1.2, dashed: true },
    ];
    const eqSeries = stratDefs
      .map((d) => ({
        ...d,
        points: eq
          .filter((r) => r.strategy === d.key && r.trade_date && isFiniteNum(r.equity))
          .map((r) => ({ date: String(r.trade_date).slice(0, 10), value: Number(r.equity) })),
      }))
      .filter((d) => d.points.length > 0);
    drawMultiLineEquityChart($("mlEquityChart"), $("mlEquityEmpty"), "mlEquityLegend", eqSeries);

    const xsImp = imp.filter((r) => String(r.feature_scope || "") === "cross_sectional" && isFiniteNum(r.xs_importance));
    if (xsImp.length > 0) {
      const sortedXs = [...xsImp].sort((a, b) => Number(b.xs_importance) - Number(a.xs_importance));
      drawHorizontalImportanceBars($("mlImpChart"), $("mlImpEmpty"), sortedXs, "xs_importance", "日内选股归一化权重");
    } else {
      drawHorizontalImportanceBars($("mlImpChart"), $("mlImpEmpty"), imp, "importance", "归一化权重");
    }

    const compCols = [
      { key: "label_zh", label: "策略" },
      { key: "signal_n", label: "信号数", type: "int" },
      { key: "event_gross_mean", label: "单笔毛均", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      ...(comp.some((r) => isFiniteNum(r.event_gross_trim1_mean)) ? [{ key: "event_gross_trim1_mean", label: "剔1%极值", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" }] : []),
      { key: "event_gross_median", label: "单笔中位", type: "spct" },
      { key: "surge_20_rate", label: "冲+20%率", type: "pct" },
      { key: "surge_30_rate", label: "冲+30%率", type: "pct" },
      { key: "portfolio_trades", label: "组合交易", type: "int" },
      { key: "portfolio_total_gross_ret", label: "累计毛利", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "portfolio_cagr_gross", label: "年化毛利", type: "spct" },
      { key: "portfolio_max_dd", label: "最大回撤", type: "spct" },
      { key: "portfolio_sharpe_approx", label: "Sharpe", type: "num2" },
      ...(comp.some((r) => Object.prototype.hasOwnProperty.call(r, "mtm_applied")) ? [{ key: "mtm_applied", label: "MTM", type: "bool" }] : []),
    ];
    $("mlCompTable").innerHTML = tableHtml(comp, compCols, "等待 ml_model_comparison.csv");

    const hasDailyIc = folds.some((r) => isFiniteNum(r.rank_ic_daily_mean));
    $("mlFoldTable").innerHTML = tableHtml(folds, [
      { key: "fold", label: "折", type: "int" },
      { key: "train_end", label: "训练截止" },
      { key: "test_start", label: "测试起" },
      { key: "test_end", label: "测试止" },
      { key: "test_n", label: "测试n", type: "int" },
      { key: hasDailyIc ? "rank_ic_daily_mean" : "rank_ic_spearman", label: hasDailyIc ? "日均Rank IC" : "Rank IC", render: (v) => isFiniteNum(v) ? `<span class="${v >= 0 ? "pos" : "neg"}">${v.toFixed(4)}</span>` : "—" },
      ...(hasDailyIc ? [{ key: "rank_ic_pos_rate", label: "正IC日%", type: "pct" }] : []),
      { key: "topk_chandelier_gross_mean", label: "TopK移动止盈", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "topk_fixed_tb_gross_mean", label: "TopK固定障碍", type: "spct" },
      { key: "rule_g_fixed_tb_gross_mean", label: "规则G固定", type: "spct" },
      { key: "excess_vs_pool_pp", label: "超额(vs池)", type: "pp", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
    ], "等待 ml_fold_metrics.csv");

    if ($("mlSignalsDateTag")) {
      $("mlSignalsDateTag").textContent = sigs.length ? `${sigs[0].signal_date || ""} · Top ${sigs.length}` : "—";
    }
    const enrichedSigs = sigs.map(enrichRowWithFundamentals);
    const hasConsensus = enrichedSigs.some((r) => isFiniteNum(r.models_top20_hits));
    $("mlSignalsTable").innerHTML = tableHtml(enrichedSigs.slice(0, 60), [
      { key: "ml_rank", label: "#", type: "int" },
      { key: "stock_code", label: "代码 (K线)", render: (v) => `<button class="mini-btn" data-ml-kline="${esc(v)}">${esc(v)}</button>` },
      { key: "name_zh", label: "名称(雪球)", render: (v, r) => xueqiuLinkHtml(r.stock_code, v) },
      ...(hasConsensus ? [{ key: "models_top20_hits", label: "模型共识", render: (v, r) => isFiniteNum(v) ? `<span class="${v >= 2 ? "pos" : ""}">${Math.round(v)}/${Math.round(r.models_run_count || 1)}</span>` : "—" }] : []),
      { key: "entry_route", label: "入场提示", render: (v) => String(v || "").includes("回踩") ? `<span class="route-badge-pullback">${esc(v)}</span>` : `<span class="route-badge-open">${esc(v || "T+1开盘+移动止盈")}</span>` },
      { key: "ml_alpha_score", label: "综合分", type: "num2", cls: (v) => isFiniteNum(v) && v > 0 ? "pos" : "" },
      { key: "pred_chandelier_ret", label: "预测移动毛利", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      { key: "pred_p_surge20", label: "冲+20%概率", type: "pct" },
      { key: "pred_p_crash15", label: "急跌-15%概率", type: "pct", cls: (v) => isFiniteNum(v) && v >= 0.45 ? "neg" : "" },
      { key: "is_rule_g", label: "命中规则G", type: "bool" },
      { key: "raw_close", label: "收盘价", type: "num2" },
      { key: "amount", label: "成交额", type: "hkd" },
      { key: "vr20_mean", label: "20日量比", type: "num2" },
      { key: "ret_5d", label: "5日涨跌", type: "spct" },
    ], "等待 ml_latest_signals.csv");

    $("mlSignalsTable").querySelectorAll("[data-ml-kline]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const code = btn.dataset.mlKline;
        const row = enrichedSigs.find((r) => r.stock_code === code) || null;
        openKlineDrawer(code, row);
      });
    });

    if ($("mlLiqTable")) {
      const hasLiqPort = liq.some((r) => isFiniteNum(r.portfolio_total_gross_ret));
      $("mlLiqTable").innerHTML = tableHtml(liq, [
        { key: "liquidity_tier", label: "流动性档" },
        { key: "model_zh", label: "模型/规则" },
        { key: "signal_n", label: "信号数", type: "int" },
        { key: "chandelier_mean", label: "移动毛均", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
        { key: "chandelier_trim1_mean", label: "剔1%极值", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
        { key: "fixed_tb_mean", label: "固定毛均", type: "spct" },
        ...(hasLiqPort ? [
          { key: "portfolio_total_gross_ret", label: "组合累计", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
          { key: "portfolio_max_dd", label: "组合回撤", type: "spct" },
        ] : [{ key: "surge_30_rate", label: "冲+30%率", type: "pct" }]),
      ], "等待 ml_liquidity_tiers.csv（运行 v4 生成）");
    }

    if ($("mlAuditTradesTable")) {
      const priTrades = trades.filter((r) => r.strategy === "ML_TopK_Chandelier" && isFiniteNum(r.gross_return));
      const winners = [...priTrades].sort((a, b) => Number(b.gross_return) - Number(a.gross_return)).slice(0, 15);
      const losers = [...priTrades].sort((a, b) => Number(a.gross_return) - Number(b.gross_return)).slice(0, 10);
      const seenKey = new Set();
      const auditRows = [...winners, ...losers].filter((r) => {
        const k = `${r.stock_code}|${r.signal_date}|${r.exit_date}`;
        if (seenKey.has(k)) return false;
        seenKey.add(k);
        return true;
      }).map(enrichRowWithFundamentals);
      const hasMaeExit = auditRows.some((r) => isFiniteNum(r.mae_until_exit));
      $("mlAuditTradesTable").innerHTML = tableHtml(auditRows, [
        { key: "stock_code", label: "代码 (K线)", render: (v) => `<button class="mini-btn" data-ml-audit-kline="${esc(v)}">${esc(v)}</button>` },
        { key: "signal_date", label: "信号日" },
        { key: "exit_date", label: "退出日" },
        { key: "amount", label: "成交额", type: "hkd" },
        { key: "exit_reason", label: "退出原因" },
        { key: "gross_return", label: "单笔毛利", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
        ...(hasMaeExit ? [{ key: "mae_until_exit", label: "退出前MAE", type: "spct" }] : []),
        { key: "portfolio_pnl_contrib", label: "组合贡献", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      ], "等待 ml_oos_trades.csv（运行 v4 生成）");
      $("mlAuditTradesTable").querySelectorAll("[data-ml-audit-kline]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const code = btn.dataset.mlAuditKline;
          const row = auditRows.find((r) => r.stock_code === code) || null;
          openKlineDrawer(code, row);
        });
      });
    }

    if ($("mlExclAuditTable")) {
      $("mlExclAuditTable").innerHTML = tableHtml(exclAudit, [
        { key: "dimension", label: "维度" },
        { key: "segment", label: "分层" },
        { key: "pool_rows", label: "池总行", type: "int" },
        { key: "included_rows", label: "纳入行", type: "int" },
        { key: "pre_exit_gap_n", label: "退前断档", type: "int" },
        { key: "pre_exit_bad_bar_n", label: "退前坏K", type: "int" },
        { key: "incomplete_window_n", label: "窗未满", type: "int" },
        { key: "tail_right_censored_n", label: "尾部删失", type: "int" },
        { key: "other_excluded_n", label: "其他", type: "int" },
        { key: "bucket_closure_diff", label: "闭合差", type: "int" },
        { key: "pre_exit_data_excl_rate", label: "退前排除率", type: "pct" },
        { key: "total_excl_rate", label: "总排除率", type: "pct" },
        { key: "post_gap_retained_n", label: "退后停牌保留", type: "int" },
        { key: "post_bad_retained_n", label: "退后坏K保留", type: "int" },
        { key: "resumed_halt_sensitivity_n", label: "复牌敏感性n", type: "int" },
        { key: "strict_cond_gross_mean", label: "严格条件均值", type: "spct" },
        { key: "combined_sensitivity_gross_mean", label: "复牌合并均值", type: "spct" },
      ], "等待 ml_data_exclusion_audit.csv（运行 v4 生成）");
    }

    if ($("mlAttrTable")) {
      const priAttr = attrs.filter((r) => r.strategy === "ML_TopK_Chandelier" && isFiniteNum(r.daily_ret));
      const topJumps = [...priAttr].sort((a, b) => Number(b.daily_ret) - Number(a.daily_ret)).slice(0, 20);
      $("mlAttrTable").innerHTML = tableHtml(topJumps, [
        { key: "trade_date", label: "日期" },
        { key: "daily_ret", label: "单日涨跌", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
        { key: "equity", label: "当日净值", type: "num2" },
        { key: "active_slots", label: "持仓槽", type: "int" },
        { key: "realized_exits_n", label: "当日平仓", type: "int" },
        { key: "top_contrib_code", label: "头号贡献股", render: (v) => v ? `<button class="mini-btn" data-ml-attr-kline="${esc(v)}">${esc(v)}</button>` : "—" },
        { key: "top_contrib_pnl", label: "头号贡献度", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
      ], "等待 ml_daily_attribution.csv（运行 v4 生成）");
      $("mlAttrTable").querySelectorAll("[data-ml-attr-kline]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const code = btn.dataset.mlAttrKline;
          if (code) openKlineDrawer(code, null);
        });
      });
    }

    if ($("mlPosAuditTable")) {
      const nbAudit = state.mlSummary?.nav_bridge_audit || {};
      const nbRows = Object.entries(nbAudit).map(([strategy, d]) => ({
        strategy,
        rows: d.rows,
        max_abs_daily_val_diff: d.max_abs_daily_val_diff,
        max_abs_daily_ret_diff: d.max_abs_daily_ret_diff,
        end_state_diff: d.end_state_diff,
        passed: d.passed ? "PASS" : "FAIL",
      }));
      $("mlPosAuditTable").innerHTML = tableHtml(nbRows, [
        { key: "strategy", label: "策略" },
        { key: "rows", label: "明细行数", type: "int" },
        { key: "max_abs_daily_val_diff", label: "最大净值差额", render: (v) => isFiniteNum(v) ? Number(v).toExponential(2) : "—" },
        { key: "max_abs_daily_ret_diff", label: "最大日收益差", render: (v) => isFiniteNum(v) ? Number(v).toExponential(2) : "—" },
        { key: "end_state_diff", label: "期末核对差", render: (v) => isFiniteNum(v) ? Number(v).toExponential(2) : "—" },
        { key: "passed", label: "状态", render: (v) => v === "PASS" ? `<span class="badge badge-good">通过</span>` : `<span class="badge badge-bad">异常</span>` },
      ], "等待 v4.1 ml_alpha_summary.json（nav_bridge_audit）");
      const sel = $("mlPosStratSelect");
      if (sel && nbRows.length && sel.options.length <= 1) {
        nbRows.forEach((r) => {
          const opt = document.createElement("option");
          opt.value = r.strategy;
          opt.textContent = `${r.strategy} (${r.rows})`;
          sel.appendChild(opt);
        });
      }
    }

    renderPullbackSection();
  }

  async function loadMlPositionPnl(resetOffset = false) {
    const tag = $("mlPosStatusTag");
    const tbl = $("mlPosPnlTable");
    const pagerEl = $("mlPosPager");
    if (!tbl) return;
    if (!state.backendOnline) {
      tbl.innerHTML = `<div class="chart-empty">请通过 hkrocket serve 启动本地工作台以分页查询 ml_daily_position_pnl.csv</div>`;
      pagerEl?.classList.add("hidden");
      return;
    }
    const dirName = state.activeMlDir || $("mlDirSelect")?.value || "";
    if (!dirName) {
      tbl.innerHTML = `<div class="chart-empty">请先选择一个 AI 研究报告目录</div>`;
      pagerEl?.classList.add("hidden");
      return;
    }
    const limit = 200;
    if (resetOffset) state.mlPosOffset = 0;
    const offset = Math.max(0, Number(state.mlPosOffset) || 0);
    const strat = $("mlPosStratSelect")?.value || "";
    const q = ($("mlPosSearch")?.value || "").trim();
    if (tag) tag.textContent = "加载中…";
    try {
      const qs = new URLSearchParams({ dir: dirName, limit: String(limit), offset: String(offset) });
      if (strat) qs.set("strategy", strat);
      if (q) qs.set("q", q);
      const data = await apiGet(`/api/ml-position-pnl?${qs.toString()}`);
      const matched = Number(data.matched_rows) || 0;
      const gotRows = Array.isArray(data.rows) ? data.rows : [];
      const curOffset = Number(data.offset) || 0;
      state.mlPosOffset = curOffset;
      const sel = $("mlPosStratSelect");
      if (sel && Array.isArray(data.strategies)) {
        const cur = sel.value;
        sel.innerHTML = `<option value="">全部策略 (${data.total_rows || 0})</option>`;
        data.strategies.forEach((st) => {
          const opt = document.createElement("option");
          opt.value = st;
          opt.textContent = `${st} (${(data.strategy_counts || {})[st] || 0})`;
          sel.appendChild(opt);
        });
        sel.value = cur;
      }
      const startRow = gotRows.length ? curOffset + 1 : 0;
      const endRow = curOffset + gotRows.length;
      if (tag) tag.textContent = `显示 ${startRow}-${endRow} / 匹配 ${matched}（总 ${data.total_rows || 0}）`;
      const totalPages = Math.max(1, Math.ceil(matched / limit));
      const curPage = Math.min(totalPages, Math.floor(curOffset / limit) + 1);
      if (pagerEl) {
        if (matched > limit || curOffset > 0) pagerEl.classList.remove("hidden");
        else pagerEl.classList.add("hidden");
      }
      if ($("mlPosPageInfo")) $("mlPosPageInfo").textContent = `第 ${curPage} / ${totalPages} 页（匹配 ${matched} 条）`;
      if ($("mlPosPrevBtn")) $("mlPosPrevBtn").disabled = curOffset <= 0;
      if ($("mlPosNextBtn")) $("mlPosNextBtn").disabled = curOffset + limit >= matched;
      tbl.innerHTML = tableHtml(gotRows, [
        { key: "trade_date", label: "估值日" },
        { key: "strategy", label: "策略" },
        { key: "stock_code", label: "代码" },
        { key: "signal_date", label: "信号日" },
        { key: "exit_reason", label: "退出原因" },
        { key: "prev_val", label: "前值", type: "num2" },
        { key: "cur_val", label: "现值", type: "num2" },
        { key: "pnl_delta_val", label: "当日PnL值", render: (v) => isFiniteNum(Number(v)) ? Number(v).toFixed(5) : "—" },
        { key: "pnl_contrib_ret", label: "当日贡献", render: (v) => isFiniteNum(Number(v)) ? fmtPct(Number(v), 3, true) : "—" },
        { key: "portfolio_cash_end", label: "期末现金", type: "num2" },
        { key: "portfolio_nav_end", label: "期末净值", type: "num2" },
        { key: "mtm_data_status", label: "估值状态" },
      ], "无匹配记录");
    } catch (err) {
      if (tag) tag.textContent = "加载失败";
      pagerEl?.classList.add("hidden");
      tbl.innerHTML = `<div class="chart-empty">${esc(err.message)}</div>`;
    }
  }

  function renderPullbackSection() {
    const ps = state.pbSummary;
    const rows = state.pbData["pullback_comparison.csv"] || state.data["pullback_comparison.csv"] || [];
    const testRows = rows.filter((r) => String(r.split || "") === "test" || !r.split);
    const meanOf = (r) => (isFiniteNum(r.filled_gross_mean) ? r.filled_gross_mean : r.event_gross_mean);
    const bestTest = [...testRows].filter((r) => isFiniteNum(meanOf(r))).sort((a, b) => meanOf(b) - meanOf(a))[0];
    const bestMean = bestTest ? meanOf(bestTest) : null;
    renderKpis("pbSummaryKpis", [
      { label: "Pullback 引擎版本", val: ps?.schema_version ? "v2.4 因果挂单" : (rows.length ? "已加载" : "—"), sub: ps?.schema_version || "无收盘前视挂单 + 坏K保留已完成单" },
      { label: "规则 × 模式组合", val: ps ? `${(ps.rules_evaluated || []).length} × ${(ps.entry_modes || []).length}` : (rows.length ? String(rows.length) : "—"), sub: ps ? `耗时 ${ps.elapsed_seconds}s` : "共同母队列对比" },
      { label: "测试段最高单笔毛均", val: isFiniteNum(bestMean) ? fmtPct(bestMean, 2, true) : "—", cls: isFiniteNum(bestMean) && bestMean >= 0 ? "pos" : "", sub: bestTest ? `${bestTest.rule_label_zh || bestTest.rule || ""} · ${bestTest.entry_label_zh || bestTest.entry_mode || ""}` : "等待 pullback_comparison.csv" },
      { label: "成交假设声明", val: bestTest?.fill_assumption ? String(bestTest.fill_assumption).slice(0, 14) : "—", sub: "Mode B 为无收盘前视盘中触价成交" },
    ]);

    const prefCols = rows.length
      ? [
          { key: "rule", label: "规则", render: (v, r) => esc(r.rule_label_zh || v || "—") },
          { key: "split", label: "切分" },
          { key: "entry_mode", label: "入场模式", render: (v, r) => esc(r.entry_label_zh || v || r.mode_label || r.mode || "—") },
          { key: "cohort_signal_n", label: "母队列n", type: "int" },
          { key: "valid_observation_n", label: "有效n", type: "int" },
          { key: "filled_n", label: "成交n", type: "int" },
          { key: "fill_rate_valid", label: "成交率", type: "pct" },
          { key: "filled_gross_mean", label: "成交毛均", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
          { key: "opportunity_adjusted_event_mean", label: "机会成本毛均", type: "spct", cls: (v) => isFiniteNum(v) ? (v >= 0 ? "pos" : "neg") : "neutral" },
          { key: "mae_until_exit_med", label: "退出前MAE中位", type: "spct" },
          { key: "fill_assumption", label: "成交假设" },
        ].filter((c) => Object.prototype.hasOwnProperty.call(rows[0], c.key) || (c.key === "entry_mode" && (Object.prototype.hasOwnProperty.call(rows[0], "mode") || Object.prototype.hasOwnProperty.call(rows[0], "mode_label"))))
      : [];
    $("pbCompTable").innerHTML = tableHtml(rows.slice(0, 120), prefCols, "尚未加载 pullback_comparison.csv，请点击右上角「运行回踩对比研究」");
  }

  // ---------------------------------------------------------------------------
  // Slide-over K-Line Candlestick Drawer
  // ---------------------------------------------------------------------------
  async function openKlineDrawer(code, extraRow = null) {
    const normCode = String(code || "").padStart(5, "0");
    state.klineCode = normCode;
    state.klineExtraRow = extraRow ? enrichRowWithFundamentals(extraRow) : null;
    state.klinePayload = null;
    state.klineHoverIdx = -1;

    $("klineBackdrop")?.classList.add("open");
    const drawer = $("klineDrawer");
    drawer?.classList.add("open");
    drawer?.setAttribute("aria-hidden", "false");

    const f = state.fundamentals[normCode] || {};
    const nameZh = state.klineExtraRow?.name_zh || f.name_zh || "";
    $("klineTitle").textContent = `${normCode}${nameZh ? ` ${nameZh}` : ""}`;
    $("klineSub").textContent = "正在拉取日 K 与信号标记…";
    const xq = $("klineXueqiuLink");
    if (xq) xq.href = `https://xueqiu.com/S/${normCode}`;
    if ($("klineNoteInput")) $("klineNoteInput").value = state.notes[normCode] || "";

    renderKlineMetrics(state.klineExtraRow || { stock_code: normCode, ...f });
    await loadAndDrawKline(normCode, state.klineDays);
  }

  function closeKlineDrawer() {
    $("klineBackdrop")?.classList.remove("open");
    const drawer = $("klineDrawer");
    drawer?.classList.remove("open");
    drawer?.setAttribute("aria-hidden", "true");
  }

  function renderKlineMetrics(r) {
    const host = $("klineMetrics");
    if (!host || !r) return;
    const pairs = [
      ["信号收盘", fmtVal(r.raw_close, "num2")],
      ["成交额", fmtVal(r.amount, "hkd")],
      ["20日量比", fmtVal(r.vr20_mean, "num2")],
      ["5日涨跌", fmtVal(r.ret_5d, "spct")],
      ["20日波动率", fmtVal(r.rv_20_prev, "pct")],
      ["PE(TTM)", fmtVal(r.pe_ttm, "num2")],
      ["PB", fmtVal(r.pb, "num2")],
      ["股息率", fmtDivPct(r.dividend_yield_pct)],
      ["市值(亿)", fmtVal(r.market_cap_hkd_yi, "num2")],
    ];
    host.innerHTML = pairs.map(([k, v]) => `<div class="detail-item"><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
  }

  async function loadAndDrawKline(code, days) {
    const emptyEl = $("klineEmpty");
    if (!state.backendOnline) {
      if (emptyEl) {
        emptyEl.textContent = "离线静态模式不支持读取本地 Parquet K 线，请启动 hkrocket serve。";
        emptyEl.classList.add("show");
      }
      return;
    }
    if (emptyEl) {
      emptyEl.textContent = "正在加载日 K 数据…";
      emptyEl.classList.add("show");
    }
    try {
      const ds = currentTargetBundle();
      const qs = `code=${encodeURIComponent(code)}&days=${encodeURIComponent(days)}${ds ? `&dataset=${encodeURIComponent(ds)}` : ""}`;
      const payload = await apiGet(`/api/bars?${qs}`);
      if (state.klineCode !== code) return;
      state.klinePayload = payload;
      const nm = payload.name_zh || state.klineExtraRow?.name_zh || "";
      $("klineTitle").textContent = `${payload.code}${nm ? ` ${nm}` : ""}`;
      $("klineSub").textContent = `数据包 ${payload.dataset_version} · ${payload.bars?.length || 0} 根 K 线 · 命中标记 ${payload.markers?.length || 0} 条`;
      if ($("klineBasisTag")) $("klineBasisTag").textContent = payload.price_basis || "—";
      drawKlineChart();
    } catch (err) {
      if ($("klineSub")) $("klineSub").textContent = `加载失败：${err.message}`;
      if (emptyEl) {
        emptyEl.textContent = `K 线加载失败：${err.message}`;
        emptyEl.classList.add("show");
      }
    }
  }

  function bindKlineHover(canvas) {
    if (canvas._klineHoverBound) return;
    canvas._klineHoverBound = true;
    canvas.addEventListener("mousemove", (ev) => {
      const bars = state.klinePayload?.bars || [];
      if (!bars.length) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left;
      const padL = 56;
      const padR = 14;
      const pw = Math.max(10, rect.width - padL - padR);
      const idx = Math.max(0, Math.min(bars.length - 1, Math.floor(((mx - padL) / pw) * bars.length)));
      if (idx !== state.klineHoverIdx) {
        state.klineHoverIdx = idx;
        drawKlineChart();
      }
    });
    canvas.addEventListener("mouseleave", () => {
      state.klineHoverIdx = -1;
      drawKlineChart();
    });
  }

  function drawKlineChart() {
    const canvas = $("klineCanvas");
    const emptyEl = $("klineEmpty");
    const bars = state.klinePayload?.bars || [];
    const markers = state.klinePayload?.markers || [];
    const setup = setupCanvas(canvas, emptyEl, bars.length > 0);
    if (!setup || !bars.length) return;
    bindKlineHover(canvas);
    const { ctx, w, h } = setup;

    const padL = 56;
    const padR = 14;
    const padT = 14;
    const volH = 62;
    const gap = 16;
    const padB = 22;
    const priceH = Math.max(120, h - padT - volH - gap - padB);
    const pw = w - padL - padR;

    const highs = bars.map((b) => b.high).filter(isFiniteNum);
    const lows = bars.map((b) => b.low).filter(isFiniteNum);
    const maVals = bars.flatMap((b) => [b.ma5, b.ma20, b.ma60]).filter(isFiniteNum);
    let pMin = Math.min(...lows, ...maVals);
    let pMax = Math.max(...highs, ...maVals);
    const pSpan = Math.max(1e-4, pMax - pMin);
    pMin -= pSpan * 0.06;
    pMax += pSpan * 0.08;
    const pToY = (v) => padT + priceH * (1 - (v - pMin) / Math.max(1e-9, pMax - pMin));

    const vMax = Math.max(1, ...bars.map((b) => b.volume || 0));
    const vTop = padT + priceH + gap;
    const vToY = (v) => vTop + volH * (1 - (v || 0) / vMax);

    // Price grid
    const lineCol = cssVar("--line", "#22344d");
    const mutedCol = cssVar("--muted", "#8ea2bc");
    ctx.strokeStyle = lineCol;
    ctx.lineWidth = 1;
    ctx.font = "10px ui-monospace, monospace";
    for (let i = 0; i <= 4; i++) {
      const t = i / 4;
      const y = padT + priceH * (1 - t);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillStyle = mutedCol;
      ctx.textAlign = "right";
      ctx.fillText((pMin + (pMax - pMin) * t).toFixed(2), padL - 6, y + 3);
    }

    const colW = pw / bars.length;
    const bodyW = Math.max(2, Math.min(10, colW * 0.66));
    const xAt = (i) => padL + (i + 0.5) * colW;
    const upCol = cssVar("--green", "#10b981");
    const dnCol = cssVar("--red", "#f43f5e");

    // Candles & Volume
    bars.forEach((b, i) => {
      if (!isFiniteNum(b.open) || !isFiniteNum(b.close) || !isFiniteNum(b.high) || !isFiniteNum(b.low)) return;
      const x = xAt(i);
      const isUp = b.close >= b.open;
      const col = isUp ? upCol : dnCol;
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = 1.1;
      ctx.beginPath(); ctx.moveTo(x, pToY(b.high)); ctx.lineTo(x, pToY(b.low)); ctx.stroke();
      const yO = pToY(b.open);
      const yC = pToY(b.close);
      const bh = Math.max(1.2, Math.abs(yC - yO));
      ctx.fillRect(x - bodyW / 2, Math.min(yO, yC), bodyW, bh);

      ctx.save();
      ctx.globalAlpha = 0.45;
      const vy = vToY(b.volume);
      ctx.fillRect(x - bodyW / 2, vy, bodyW, vTop + volH - vy);
      ctx.restore();
    });

    // Moving averages
    const drawMa = (key, color) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      let started = false;
      bars.forEach((b, i) => {
        if (!isFiniteNum(b[key])) return;
        const x = xAt(i);
        const y = pToY(b[key]);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };
    drawMa("ma5", cssVar("--amber", "#f59e0b"));
    drawMa("ma20", cssVar("--cyan", "#22d3ee"));
    drawMa("ma60", cssVar("--blue", "#3b82f6"));

    // Paper-track markers
    const dToI = new Map(bars.map((b, i) => [b.date, i]));
    const sky = cssVar("--sky", "#38bdf8");
    markers.forEach((m) => {
      const si = dToI.get(m.signal_date);
      if (si !== undefined && isFiniteNum(bars[si].low)) {
        const x = xAt(si);
        const y = Math.min(padT + priceH - 4, pToY(bars[si].low) + 12);
        ctx.fillStyle = sky;
        ctx.beginPath();
        ctx.moveTo(x, y - 6); ctx.lineTo(x - 4.5, y + 2); ctx.lineTo(x + 4.5, y + 2);
        ctx.closePath(); ctx.fill();
      }
      const xi = dToI.get(m.exit_date);
      if (xi !== undefined && isFiniteNum(bars[xi].high)) {
        const x = xAt(xi);
        const y = Math.max(padT + 6, pToY(bars[xi].high) - 10);
        ctx.fillStyle = String(m.tb_status).includes("upper") ? upCol : dnCol;
        ctx.beginPath(); ctx.arc(x, y, 3.6, 0, Math.PI * 2); ctx.fill();
      }
    });

    // Date ticks
    ctx.fillStyle = mutedCol;
    ctx.textAlign = "center";
    const tStep = Math.max(1, Math.floor(bars.length / 5));
    for (let i = 0; i < bars.length; i += tStep) {
      ctx.fillText(bars[i].date.slice(2), xAt(i), h - 6);
    }

    // Hover crosshair & HUD
    const hi = state.klineHoverIdx >= 0 ? state.klineHoverIdx : bars.length - 1;
    const hb = bars[hi];
    if (state.klineHoverIdx >= 0) {
      const hx = xAt(hi);
      ctx.save();
      ctx.strokeStyle = cssVar("--muted2", "#637792");
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, vTop + volH); ctx.stroke();
      ctx.restore();
    }
    const hud = $("klineHud");
    if (hud && hb) {
      hud.innerHTML = [
        `<b>${esc(hb.date)}</b>`,
        `O <b>${fmtVal(hb.open, "num2")}</b>`,
        `H <b>${fmtVal(hb.high, "num2")}</b>`,
        `L <b>${fmtVal(hb.low, "num2")}</b>`,
        `C <b>${fmtVal(hb.close, "num2")}</b>`,
        `量 <b>${fmtHkd(hb.volume)}</b>`,
        `MA5 ${fmtVal(hb.ma5, "num2")}`,
        `MA20 ${fmtVal(hb.ma20, "num2")}`,
        `MA60 ${fmtVal(hb.ma60, "num2")}`,
      ].join(" ");
    }
  }

  // ---------------------------------------------------------------------------
  // Command Palette (Ctrl+K / Cmd+K)
  // ---------------------------------------------------------------------------
  const TAB_LABELS = [
    ["overview", "01 研究总览", "Overview"],
    ["ablation", "02 策略与障碍", "Rules & Stops"],
    ["oos", "03 样本外验证", "WF & Nested"],
    ["tiers", "04 状态与分层", "Regime & Tiers"],
    ["grids", "05 参数实验室", "MC / Touch / Grids"],
    ["quality", "06 数据质量", "raw vs tr_verified"],
    ["watchlist", "07 每日盯盘台账", "Watchlist & Paper"],
    ["ops", "08 数据与任务", "Sync & Train"],
    ["ai", "09 AI 模型与回踩", "ML Alpha & Pullback"],
  ];

  function collectCmdItems(query) {
    const q = String(query || "").trim().toLowerCase();
    const items = [];
    TAB_LABELS.forEach(([id, title, sub]) => {
      items.push({ group: "页面跳转", label: title, sub, run: () => activateTab(id) });
    });
    items.push({ group: "快捷操作", label: "切换亮 / 暗主题", sub: "Theme", run: () => applyTheme(document.documentElement.classList.contains("light") ? "dark" : "light") });
    if (state.backendOnline) {
      items.push({ group: "快捷操作", label: "秒级收盘扫描 + 更新台账", sub: "daily_scan_only", run: () => { activateTab("ops"); launchJob("daily_scan_only"); } });
      items.push({ group: "快捷操作", label: "运行 AI 多头预测研究", sub: "run_ml_alpha", run: () => { activateTab("ops"); launchJob("run_ml_alpha"); } });
    }
    if (state.summaryMd) {
      items.push({ group: "快捷操作", label: "打开研究摘要报告", sub: "surge_study_latest.md", run: () => $("summaryDialog")?.showModal() });
    }

    // Deduplicated stock universe from watchlist + ML signals + ledger
    const seen = new Set();
    const stockPool = [
      ...getCandidateRows(),
      ...(state.mlData["ml_latest_signals.csv"] || []),
      ...(state.dailyData["paper_track_ledger.csv"] || []).slice(0, 200),
    ];
    stockPool.forEach((r) => {
      const code = String(r.stock_code || "").padStart(5, "0");
      if (!/^\d{5}$/.test(code) || seen.has(code)) return;
      seen.add(code);
      const enr = enrichRowWithFundamentals(r);
      items.push({
        group: "打开个股 K 线抽屉",
        label: `${code} ${enr.name_zh || ""}`.trim(),
        sub: enr.board || "HK",
        run: () => openKlineDrawer(code, enr),
      });
    });

    const filtered = q
      ? items.filter((it) => `${it.label} ${it.sub} ${it.group}`.toLowerCase().includes(q))
      : items;
    return filtered.slice(0, 24);
  }

  function renderCmdList() {
    const listEl = $("cmdList");
    if (!listEl) return;
    const items = state.cmdItems;
    if (!items.length) {
      listEl.innerHTML = `<div class="empty-note" style="margin:8px">未找到匹配项</div>`;
      return;
    }
    let lastGroup = "";
    const html = [];
    items.forEach((it, idx) => {
      if (it.group !== lastGroup) {
        html.push(`<div class="cmd-group-label">${esc(it.group)}</div>`);
        lastGroup = it.group;
      }
      html.push(`<button class="cmd-item ${idx === state.cmdSelectedIdx ? "selected" : ""}" data-cmd-idx="${idx}"><span>${esc(it.label)}</span><small>${esc(it.sub)}</small></button>`);
    });
    listEl.innerHTML = html.join("");
    listEl.querySelectorAll("[data-cmd-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.cmdIdx);
        runCmdItem(idx);
      });
    });
  }

  function runCmdItem(idx) {
    const item = state.cmdItems[idx];
    if (!item) return;
    $("cmdPalette")?.close();
    item.run();
  }

  function openCmdPalette() {
    const dlg = $("cmdPalette");
    if (!dlg) return;
    const inp = $("cmdInput");
    if (inp) inp.value = "";
    state.cmdItems = collectCmdItems("");
    state.cmdSelectedIdx = 0;
    renderCmdList();
    if (!dlg.open) dlg.showModal();
    setTimeout(() => inp?.focus(), 20);
  }

  // ---------------------------------------------------------------------------
  // Event wiring
  // ---------------------------------------------------------------------------
  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.addEventListener("click", () => activateTab(b.dataset.tab));
    });
    document.querySelectorAll("[data-close]").forEach((b) => {
      b.addEventListener("click", () => $(b.dataset.close)?.close());
    });
    $("topJobPill")?.addEventListener("click", () => activateTab("ops"));
    $("cmdPaletteBtn")?.addEventListener("click", openCmdPalette);
    $("cmdInput")?.addEventListener("input", (ev) => {
      state.cmdItems = collectCmdItems(ev.target.value);
      state.cmdSelectedIdx = 0;
      renderCmdList();
    });
    $("cmdInput")?.addEventListener("keydown", (ev) => {
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        if (state.cmdItems.length) {
          state.cmdSelectedIdx = (state.cmdSelectedIdx + 1) % state.cmdItems.length;
          renderCmdList();
        }
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        if (state.cmdItems.length) {
          state.cmdSelectedIdx = (state.cmdSelectedIdx - 1 + state.cmdItems.length) % state.cmdItems.length;
          renderCmdList();
        }
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        runCmdItem(state.cmdSelectedIdx);
      }
    });

    // Global keyboard shortcuts
    window.addEventListener("keydown", (ev) => {
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        openCmdPalette();
        return;
      }
      if (ev.key === "Escape") {
        if ($("klineDrawer")?.classList.contains("open")) closeKlineDrawer();
        return;
      }
      const tag = (document.activeElement?.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || $("cmdPalette")?.open) return;
      if (ev.key === "/") {
        ev.preventDefault();
        activateTab("watchlist");
        setTimeout(() => $("searchCode")?.focus(), 20);
        return;
      }
      const num = Number(ev.key);
      if (num >= 1 && num <= 9) {
        const pair = TAB_LABELS[num - 1];
        if (pair) activateTab(pair[0]);
      }
    });

    // K-Line Drawer events
    $("klineCloseBtn")?.addEventListener("click", closeKlineDrawer);
    $("klineBackdrop")?.addEventListener("click", closeKlineDrawer);
    $("klineTfBtns")?.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const days = Number(btn.dataset.days || 120);
        state.klineDays = days;
        $("klineTfBtns").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.klineCode) loadAndDrawKline(state.klineCode, days);
      });
    });
    $("klineNoteSaveBtn")?.addEventListener("click", async () => {
      if (!state.klineCode) return;
      const val = ($("klineNoteInput")?.value || "").trim();
      await saveNote(state.klineCode, val);
      toast("备注已保存");
    });

    $("summaryBtn")?.addEventListener("click", () => $("summaryDialog").showModal());
    $("themeBtn")?.addEventListener("click", () => {
      const next = document.documentElement.classList.contains("light") ? "dark" : "light";
      applyTheme(next);
    });
    $("chooseFolderBtn")?.addEventListener("click", () => $("folderInput").click());
    $("folderInput")?.addEventListener("change", (ev) => {
      const files = Array.from(ev.target.files || []);
      if (files.length) loadFileList(files);
      ev.target.value = "";
    });
    $("studyDirSelect")?.addEventListener("change", (ev) => {
      if (ev.target.value) loadStudyDirFromBackend(ev.target.value);
    });
    $("mcDirSelect")?.addEventListener("change", (ev) => {
      if (ev.target.value) loadMcDirFromBackend(ev.target.value);
    });
    $("touchDirSelect")?.addEventListener("change", (ev) => {
      if (ev.target.value) loadTouchDirFromBackend(ev.target.value);
    });
    $("mlDirSelect")?.addEventListener("change", (ev) => {
      if (ev.target.value) loadMlDirFromBackend(ev.target.value);
    });
    $("pullbackDirSelect")?.addEventListener("change", (ev) => {
      if (ev.target.value) loadPullbackDirFromBackend(ev.target.value);
    });
    $("opTargetBundle")?.addEventListener("change", (ev) => {
      state.targetBundle = ev.target.value || "";
    });
    $("runMlQuickBtn")?.addEventListener("click", () => {
      activateTab("ops");
      launchJob("run_ml_alpha");
    });
    $("runPbQuickBtn")?.addEventListener("click", () => {
      activateTab("ops");
      launchJob("run_pullback_study");
    });
    ["touchMatrixMode", "touchMatrixMetric"].forEach((id) => $(id)?.addEventListener("change", renderTouchStudy));

    // Recursive folder drag-and-drop
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", async (e) => {
      e.preventDefault();
      const files = await readDroppedEntries(e.dataTransfer);
      if (files.length) loadFileList(files);
    });

    // Tab filters
    ["horizonSelect", "scopeSelect", "barrierRuleFilter"].forEach((id) => $(id)?.addEventListener("change", renderAblation));
    ["wfMetric", "yearMetric"].forEach((id) => $(id)?.addEventListener("change", renderOos));
    $("regimeRuleFilter")?.addEventListener("change", renderTiers);
    ["gridAlgo", "gridMetric"].forEach((id) => $(id)?.addEventListener("change", renderGrids));

    // Watchlist controls (with 150ms debounce on text search)
    $("candidateSource")?.addEventListener("change", (ev) => {
      state.watchSource = ev.target.value;
      renderWatchlist();
    });
    $("watchChips")?.querySelectorAll(".chip").forEach((ch) => {
      ch.addEventListener("click", () => {
        clearMcPreset(ch.dataset.preset);
        renderWatchlist();
      });
    });
    const debouncedWatch = debounce(renderWatchlist, 150);
    $("searchCode")?.addEventListener("input", debouncedWatch);
    ["boardFilter", "minAmount", "minVr", "minPersist", "maxRv20", "minDivYield", "maxPe", "maxPb", "minMcap", "maxMcap", "maxLot", "hideWarnings", "onlyProfitable"].forEach((id) => {
      $(id)?.addEventListener("input", renderWatchlist);
      $(id)?.addEventListener("change", renderWatchlist);
    });
    $("resetFilters")?.addEventListener("click", () => {
      ["searchCode", "boardFilter", "minAmount", "minVr", "minPersist", "maxRv20", "minDivYield", "maxPe", "maxPb", "minMcap", "maxMcap", "maxLot"].forEach((id) => { if ($(id)) $(id).value = ""; });
      if ($("hideWarnings")) $("hideWarnings").checked = false;
      if ($("onlyProfitable")) $("onlyProfitable").checked = false;
      clearMcPreset("all");
      state.watchSort = { key: "default", dir: "desc" };
      renderWatchlist();
    });
    const refreshTrackedQuotes = () => {
      const openCodes = (state.dailyData["paper_track_ledger.csv"] || [])
        .filter((r) => r.tb_status === "open" || r.tb_status === "pending_entry")
        .map((r) => r.stock_code);
      const codes = [
        ...getCandidateRows().map((r) => r.stock_code),
        ...openCodes,
        ...(state.dailyData["paper_track_ledger.csv"] || []).map((r) => r.stock_code),
      ];
      ensureFundamentals(codes, true);
    };
    $("refreshFundamentalsBtn")?.addEventListener("click", refreshTrackedQuotes);
    $("autoQuoteInterval")?.addEventListener("change", (ev) => {
      if (state.autoQuoteTimer) {
        clearInterval(state.autoQuoteTimer);
        state.autoQuoteTimer = null;
      }
      const sec = Number(ev.target.value || 0);
      if (sec >= 30 && state.backendOnline) {
        refreshTrackedQuotes();
        state.autoQuoteTimer = setInterval(() => {
          if (state.backendOnline && state.activeTab === "watchlist") {
            refreshTrackedQuotes();
          }
        }, sec * 1000);
        toast(`已开启盘中自动刷新（每 ${sec} 秒，仅在 07 页生效）`);
      } else {
        toast("已关闭盘中自动刷新");
      }
    });
    $("exportSelected")?.addEventListener("click", () => {
      const rows = getCandidateRows().filter((r) => state.selectedCodes.has(r.stock_code)).map(enrichRowWithFundamentals);
      if (!rows.length) { toast("请先勾选候选股"); return; }
      const cols = ["stock_code", "name_zh", "trade_date", "board", "raw_close", "amount", "pe_ttm", "pb", "dividend_yield_pct", "market_cap_hkd_yi", "vr5_mean", "vr20_mean", "ar20_med", "persist_amt_5d", "rv_20_prev", "ca_prev_5s", "TOUCH_10D_P15_VR5_P3", "TOUCH_15D_P15_VR4_P4", "TOUCH_15D_P30_VR5_P4", "G_DUAL_RV6_H30_P50_S20", "MC_2M_BRK10_P4_H30_P50_S20", "G_HYBRID_FRESH_IGNITION", "I_IGNITION_RANK_TOP5", "F_PVB_40D_CLEAN", "xueqiu_url"];
      downloadCsv("selected_candidates.csv", cols, rows);
    });
    $("addSelectedPaper")?.addEventListener("click", async () => {
      const rows = getCandidateRows().filter((r) => state.selectedCodes.has(r.stock_code));
      if (!rows.length) { toast("请先勾选候选股"); return; }
      for (const r of rows) {
        const key = `${r.trade_date || "na"}_${r.stock_code}`;
        if (!state.manualObs[key]) {
          await saveManualObs(key, { status: "观察中", note: state.notes[r.stock_code] || "" });
        }
      }
      renderManualPaper();
      toast(`已加入 ${rows.length} 条手工观察`);
    });
    $("exportAutoPaper")?.addEventListener("click", () => {
      const srcRows = state.ledFilteredRows || [];
      if (!srcRows.length) { toast("当前筛选暂无可导出记录"); return; }
      const exportRows = srcRows.map((r) => {
        const copy = { ...r, hit_reason: r._reason_display || r.hit_reason || "" };
        delete copy._reason_display;
        return copy;
      });
      const prefCols = [
        "signal_date", "stock_code", "name_zh", "record_mode", "in_cooldown_10s",
        "rules_triggered", "horizon", "profit_take", "stop_loss", "hit_reason",
        "entry_date", "entry_raw_open", "entry_gap_pct", "elapsed_sessions",
        "ret_3d_fwd", "ret_5d_fwd", "ret_10d_fwd", "ret_20d_fwd", "ret_30d_fwd",
        "mfe_so_far", "mae_so_far", "upper_hit_any_so_far",
        "tb_status", "tb_exit_date", "tb_exit_ret",
      ];
      const extraCols = Object.keys(exportRows[0]).filter((c) => !prefCols.includes(c));
      downloadCsv("paper_track_ledger_filtered.csv", [...prefCols, ...extraCols], exportRows);
    });
    ["ledRuleFilter", "ledModeFilter", "ledFreshFilter", "ledStatusFilter", "ledStartDate", "ledEndDate", "ledPageSize"].forEach((id) => {
      $(id)?.addEventListener("change", () => {
        state.ledPage = 1;
        renderAutoPaper();
      });
    });
    const debouncedLedSearch = debounce(() => {
      state.ledPage = 1;
      renderAutoPaper();
    }, 150);
    $("ledSearch")?.addEventListener("input", debouncedLedSearch);
    $("ledPrevBtn")?.addEventListener("click", () => {
      state.ledPage = Math.max(1, state.ledPage - 1);
      renderAutoPaper();
    });
    $("ledNextBtn")?.addEventListener("click", () => {
      state.ledPage += 1;
      renderAutoPaper();
    });
    $("ledResetBtn")?.addEventListener("click", () => {
      ["ledRuleFilter", "ledModeFilter", "ledFreshFilter", "ledStatusFilter", "ledStartDate", "ledEndDate", "ledSearch"].forEach((id) => {
        if ($(id)) $(id).value = "";
      });
      if ($("ledPageSize")) $("ledPageSize").value = "100";
      state.ledPage = 1;
      renderAutoPaper();
    });
    $("mlPosLoadBtn")?.addEventListener("click", () => loadMlPositionPnl(true));
    $("mlPosStratSelect")?.addEventListener("change", () => loadMlPositionPnl(true));
    $("mlPosSearch")?.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") loadMlPositionPnl(true);
    });
    $("mlPosPrevBtn")?.addEventListener("click", () => {
      state.mlPosOffset = Math.max(0, (Number(state.mlPosOffset) || 0) - 200);
      loadMlPositionPnl(false);
    });
    $("mlPosNextBtn")?.addEventListener("click", () => {
      state.mlPosOffset = Math.max(0, (Number(state.mlPosOffset) || 0) + 200);
      loadMlPositionPnl(false);
    });
    $("customEvalBtn")?.addEventListener("click", async () => {
      if (!state.backendOnline) { toast("请先启动本地后端服务 hkrocket serve"); return; }
      const ptRaw = $("customPtPct")?.value?.trim() || "";
      const hRaw = $("customHorizon")?.value?.trim() || "";
      const slRaw = $("customSlPct")?.value?.trim() || "";
      const stEl = $("customEvalStatus");
      if (!ptRaw || !hRaw) { toast("请填写目标涨幅(%)和观察天数"); return; }
      $("customEvalBtn").disabled = true;
      if (stEl) stEl.textContent = "正在基于本地日线重算全量历史走势…";
      try {
        const resp = await apiPost("/api/custom-eval", {
          profit_take_pct: Number(ptRaw),
          horizon: Number(hRaw),
          stop_loss_pct: slRaw === "" ? null : Number(slRaw),
          dataset_version: currentTargetBundle(),
        });
        state.customEval = resp;
        state.ledPage = 1;
        $("customEvalResetBtn")?.classList.remove("hidden");
        const slTxt = resp.stop_loss === null ? "不设止损" : `止损 ${(resp.stop_loss * 100).toFixed(1)}%`;
        if (stEl) stEl.textContent = `已重算 ${resp.evaluated_count} 条（${resp.horizon}天 / 目标+${(resp.profit_take * 100).toFixed(1)}% / ${slTxt} · 数据截至 ${resp.data_as_of || "—"} · 不改原台账）`;
        renderAutoPaper();
        toast(`已按 ${resp.horizon}天 / +${(resp.profit_take * 100).toFixed(1)}% 重算历史走势`);
      } catch (err) {
        if (stEl) stEl.textContent = `重算失败：${err.message}`;
        toast(`自定义重算失败: ${err.message}`);
      } finally {
        $("customEvalBtn").disabled = !state.backendOnline;
      }
    });
    $("customEvalResetBtn")?.addEventListener("click", () => {
      resetCustomEvalState();
      state.ledPage = 1;
      renderAutoPaper();
    });
    $("exportPaper")?.addEventListener("click", () => {
      const rows = Object.entries(state.manualObs).map(([key, v]) => ({ key, ...v }));
      if (!rows.length) { toast("暂无手工台账数据"); return; }
      downloadCsv("manual_observations.csv", ["key", "observed_price", "spread_pct", "status", "note"], rows);
    });
    $("clearPaper")?.addEventListener("click", async () => {
      if (state.backendOnline) {
        try {
          await apiPost("/api/manual-paper/clear", {});
        } catch (err) {
          toast(`清空服务端台账失败: ${err.message}`);
          return;
        }
      }
      state.manualObs = {};
      saveJsonStorage(STORAGE_MANUAL_KEY, {});
      renderManualPaper();
      toast("已清空手工盘口观察台账");
    });

    // Ops & quick-action buttons
    $("quickScanBtn")?.addEventListener("click", () => {
      activateTab("ops");
      launchJob("daily_scan_only");
    });
    $("backfill40Btn")?.addEventListener("click", () => {
      const days = Number($("backfillDaysSelect")?.value || 120);
      activateTab("ops");
      launchJob("paper_track_backfill", { backfill_sessions: days, dataset_version: currentTargetBundle() });
    });
    $("refreshWorkspaceBtn")?.addEventListener("click", () => bootstrapBackend());
    document.querySelectorAll("[data-job]").forEach((btn) => {
      btn.addEventListener("click", () => launchJob(btn.dataset.job));
    });
    $("cancelJobBtn")?.addEventListener("click", async () => {
      if (!state.activeJobId) return;
      try {
        const rec = await apiPost(`/api/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, {});
        renderJobConsole(rec);
        toast("已发送取消请求");
      } catch (err) {
        toast(`取消失败: ${err.message}`);
      }
    });

    // Responsive chart redraw
    let rt;
    window.addEventListener("resize", () => {
      clearTimeout(rt);
      rt = setTimeout(() => {
        renderActiveTab();
        if ($("klineDrawer")?.classList.contains("open")) drawKlineChart();
      }, 120);
    });
  }

  // Boot
  const savedTheme = loadJsonStorage(STORAGE_THEME_KEY, "dark");
  if (savedTheme === "light") document.documentElement.classList.add("light");
  bindEvents();
  bootstrapBackend();
})();
