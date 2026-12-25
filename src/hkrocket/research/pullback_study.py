from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .monte_carlo import _current_git_commit, _make_chronological_splits
from .surge_study import (
    OUTCOME_AMBIGUOUS,
    OUTCOME_LOWER_HIT,
    OUTCOME_TIMEOUT,
    OUTCOME_UPPER_HIT,
    build_unified_surge_features,
    compute_causal_market_regime,
    deduplicate_causal_mask,
    validate_bundle_dir,
)

LOG = logging.getLogger(__name__)

PULLBACK_SCHEMA_VERSION = "pullback_study_v1"


@dataclass(frozen=True)
class EntryModeSpec:
    name: str
    label_zh: str
    kind: str  # "chase_open" | "limit_pullback" | "close_vol_pullback"
    max_wait: int
    dip_pct: float = 0.0
    vol_ratio_max: float | None = None


DEFAULT_ENTRY_MODES: tuple[EntryModeSpec, ...] = (
    EntryModeSpec("chase_t1_open", "次日开盘追入(基准)", "chase_open", max_wait=1, dip_pct=0.0),
    EntryModeSpec("pullback_k3_d0", "3日内限价回踩信号收盘价", "limit_pullback", max_wait=3, dip_pct=0.00),
    EntryModeSpec("pullback_k5_d0", "5日内限价回踩信号收盘价", "limit_pullback", max_wait=5, dip_pct=0.00),
    EntryModeSpec("pullback_k3_d3", "3日内限价回调-3%", "limit_pullback", max_wait=3, dip_pct=0.03),
    EntryModeSpec("pullback_k5_d3", "5日内限价回调-3%", "limit_pullback", max_wait=5, dip_pct=0.03),
    EntryModeSpec("pullback_k5_d5", "5日内限价回调-5%", "limit_pullback", max_wait=5, dip_pct=0.05),
    EntryModeSpec(
        "pullback_close_k5_d3_vol70",
        "5日内缩量(≤0.7x)收跌-3%尾盘买",
        "close_vol_pullback",
        max_wait=5,
        dip_pct=0.03,
        vol_ratio_max=0.70,
    ),
)

PULLBACK_RULE_SPECS: tuple[dict[str, Any], ...] = (
    {"rule": "TOUCH_10D_P15_VR5_P3", "label_zh": "10天冲+15%", "horizon": 10, "profit_take": 0.15, "stop_loss": -0.15},
    {"rule": "TOUCH_15D_P15_VR4_P4", "label_zh": "15天冲+15%", "horizon": 15, "profit_take": 0.15, "stop_loss": -0.15},
    {"rule": "TOUCH_15D_P30_VR5_P4", "label_zh": "15天冲+30%", "horizon": 15, "profit_take": 0.30, "stop_loss": -0.15},
    {"rule": "G_HYBRID_FRESH_IGNITION", "label_zh": "20天混合启动(G)", "horizon": 20, "profit_take": 0.30, "stop_loss": -0.15},
    {"rule": "G_DUAL_RV6_H30_P50_S20", "label_zh": "30天冷静启动(G+环境+低波)", "horizon": 30, "profit_take": 0.50, "stop_loss": -0.20},
    {"rule": "MC_2M_BRK10_P4_H30_P50_S20", "label_zh": "30天200万活跃10日突破", "horizon": 30, "profit_take": 0.50, "stop_loss": -0.20},
)


def _bar_valid(o: float, h: float, low: float, c: float) -> bool:
    return (
        np.isfinite(o) and np.isfinite(h) and np.isfinite(low) and np.isfinite(c)
        and o > 0.0 and h > 0.0 and low > 0.0 and c > 0.0
        and h >= low and h >= max(o, c) and low <= min(o, c)
    )


def _eval_rule_masks(panel: pd.DataFrame, regime_daily: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build exact rule masks matching ``daily_monitor.py``."""
    n = len(panel)
    if not regime_daily.empty:
        rmap = regime_daily.set_index("trade_date")
        breadth = pd.to_numeric(panel["trade_date"].map(rmap["mkt_breadth_above_ma20"]), errors="coerce").to_numpy(dtype="float64")
        reg_dual = panel["trade_date"].map(rmap["regime_on_dual"]).fillna(False).to_numpy(dtype=bool)
    else:
        breadth = np.full(n, np.nan, dtype="float64")
        reg_dual = np.zeros(n, dtype=bool)

    amt = pd.to_numeric(panel["amount"], errors="coerce").to_numpy(dtype="float64")
    act20 = pd.to_numeric(panel["active_days_20"], errors="coerce").to_numpy(dtype="float64")
    raw_c = pd.to_numeric(panel["raw_close"], errors="coerce").to_numpy(dtype="float64")
    cpos = pd.to_numeric(panel["close_pos"], errors="coerce").to_numpy(dtype="float64")
    rng20 = pd.to_numeric(panel["range_20_prev"], errors="coerce").to_numpy(dtype="float64")
    rv20 = pd.to_numeric(panel["rv_20_prev"], errors="coerce").to_numpy(dtype="float64")
    ret5 = pd.to_numeric(panel["ret_5d"], errors="coerce").to_numpy(dtype="float64")
    ret20 = pd.to_numeric(panel["ret_20d"], errors="coerce").to_numpy(dtype="float64") if "ret_20d" in panel.columns else np.full(n, np.nan)
    pers5 = pd.to_numeric(panel["persist_amt_5d"], errors="coerce").to_numpy(dtype="float64")
    brk10 = panel["breakout_10"].fillna(False).to_numpy(dtype=bool)
    brk40 = panel["breakout_40"].fillna(False).to_numpy(dtype=bool)
    vr5_m = pd.to_numeric(panel["vr5_mean"], errors="coerce").to_numpy(dtype="float64") if "vr5_mean" in panel.columns else np.full(n, np.nan)
    ar5_m = pd.to_numeric(panel["ar5_med"], errors="coerce").to_numpy(dtype="float64") if "ar5_med" in panel.columns else np.full(n, np.nan)
    vr10_med = pd.to_numeric(panel["vr10_med"], errors="coerce").to_numpy(dtype="float64") if "vr10_med" in panel.columns else np.full(n, np.nan)
    ar10_med = pd.to_numeric(panel["ar10_med"], errors="coerce").to_numpy(dtype="float64") if "ar10_med" in panel.columns else np.full(n, np.nan)
    vr20_m = pd.to_numeric(panel["vr20_mean"], errors="coerce").to_numpy(dtype="float64")
    ca_prev = panel["ca_prev_5s"].fillna(False).to_numpy(dtype=bool) if "ca_prev_5s" in panel.columns else np.zeros(n, dtype=bool)
    post_res = panel["is_post_resume"].fillna(False).to_numpy(dtype=bool) if "is_post_resume" in panel.columns else np.zeros(n, dtype=bool)
    is_clean = (~ca_prev) & (~post_res)

    raw_ge_010 = np.isfinite(raw_c) & (raw_c >= 0.10)
    liq_10 = np.isfinite(act20) & (act20 >= 10)
    liq_z = liq_10 & np.isfinite(amt) & (amt >= 1_000_000.0)
    f_pvb40 = liq_z & raw_ge_010 & np.isfinite(vr20_m) & (vr20_m >= 2.0) & brk40 & np.isfinite(cpos) & (cpos >= 0.70)
    g_hybrid = f_pvb40 & np.isfinite(pers5) & (pers5 >= 3) & np.isfinite(rng20) & (rng20 <= 0.40) & np.isfinite(ret5) & (ret5 <= 0.35)

    return {
        "TOUCH_10D_P15_VR5_P3": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 15) & np.isfinite(amt) & (amt >= 2_000_000.0)
            & np.isfinite(vr5_m) & (vr5_m >= 5.0) & np.isfinite(ar5_m) & (ar5_m >= 3.0)
            & brk40 & np.isfinite(cpos) & (cpos >= 0.80) & np.isfinite(pers5) & (pers5 >= 3)
            & np.isfinite(breadth) & (breadth >= 0.40) & is_clean
        ),
        "TOUCH_15D_P15_VR4_P4": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 12) & np.isfinite(amt) & (amt >= 1_000_000.0)
            & np.isfinite(vr5_m) & (vr5_m >= 4.0) & np.isfinite(cpos) & (cpos >= 0.70)
            & np.isfinite(pers5) & (pers5 >= 4) & np.isfinite(ret20) & (ret20 >= 0.05)
        ),
        "TOUCH_15D_P30_VR5_P4": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 15) & np.isfinite(amt) & (amt >= 3_000_000.0)
            & np.isfinite(vr20_m) & (vr20_m >= 5.0) & brk40 & np.isfinite(pers5) & (pers5 >= 4) & is_clean
        ),
        "G_HYBRID_FRESH_IGNITION": g_hybrid,
        "G_DUAL_RV6_H30_P50_S20": g_hybrid & np.isfinite(rv20) & (rv20 < 0.06) & reg_dual,
        "MC_2M_BRK10_P4_H30_P50_S20": (
            raw_ge_010 & np.isfinite(act20) & (act20 >= 12) & np.isfinite(amt) & (amt >= 2_000_000.0)
            & np.isfinite(vr10_med) & (vr10_med >= 2.5) & np.isfinite(ar10_med) & (ar10_med >= 1.5)
            & brk10 & np.isfinite(pers5) & (pers5 >= 4) & np.isfinite(ret5) & (ret5 <= 0.25) & reg_dual
        ),
    }


def _simulate_single_entry(
    code_id: np.ndarray,
    sidx: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    vols: np.ndarray,
    sig_pos: int,
    spec: EntryModeSpec,
    *,
    horizon: int,
    profit_take: float,
    stop_loss: float,
    split_cutoff: date | None,
    sidx_to_date: dict[int, date],
) -> tuple[str, dict[str, float] | None]:
    """Simulate a strictly causal entry + forward triple barrier for one signal.

    Returns ``(status, outcome_dict)`` where ``status`` is one of:
    - ``"filled"``: entry executed and full contiguous barrier window matured cleanly.
    - ``"unfilled"``: wait window matured cleanly with no pullback fill (counts as 0% in opp-adj!).
    - ``"ineligible"``: insufficient data, suspended gap, invalid OHLC, or reaches split cutoff.
    """
    n_tot = len(code_id)
    sig_c = int(code_id[sig_pos])
    sig_s = int(sidx[sig_pos])
    anchor = float(closes[sig_pos])
    sig_v = float(vols[sig_pos])
    if not (np.isfinite(anchor) and anchor > 0.0):
        return "ineligible", None

    # Ensure no lookahead beyond split boundary or dataset end.
    max_wait = max(1, int(spec.max_wait))
    if split_cutoff is not None:
        end_bound_date = sidx_to_date.get(sig_s + max_wait + horizon)
        if end_bound_date is None or end_bound_date >= split_cutoff:
            return "ineligible", None

    fill_pos = -1
    fill_px = np.nan
    wait_s = 0
    limit_px = anchor * (1.0 - float(spec.dip_pct))

    if spec.kind == "chase_open":
        p = sig_pos + 1
        if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + 1:
            return "ineligible", None
        if not (_bar_valid(opens[p], highs[p], lows[p], closes[p]) and np.isfinite(vols[p]) and vols[p] > 0.0):
            return "ineligible", None
        fill_pos = p
        fill_px = float(opens[p])
        wait_s = 1
    else:
        for w in range(1, max_wait + 1):
            p = sig_pos + w
            if p >= n_tot or int(code_id[p]) != sig_c or int(sidx[p]) != sig_s + w:
                return "ineligible", None
            if not _bar_valid(opens[p], highs[p], lows[p], closes[p]):
                return "ineligible", None
            if vols[p] <= 0.0 or not np.isfinite(vols[p]):
                continue
            if spec.kind == "limit_pullback":
                if lows[p] <= limit_px:
                    # Causal limit fill: gap-down open executes at open, otherwise at limit price.
                    fill_px = float(min(opens[p], limit_px))
                    fill_pos = p
                    wait_s = w
                    break
            elif spec.kind == "close_vol_pullback":
                vr_cap = float(spec.vol_ratio_max if spec.vol_ratio_max is not None else 0.70)
                if np.isfinite(sig_v) and sig_v > 0.0 and closes[p] <= limit_px and vols[p] <= sig_v * vr_cap:
                    # EOD decision: fill at bar close, barrier evaluation starts strictly on bar p+1.
                    fill_px = float(closes[p])
                    fill_pos = p
                    wait_s = w
                    break
        if fill_pos < 0:
            return "unfilled", None

    if not (np.isfinite(fill_px) and fill_px > 0.0):
        return "ineligible", None

    upper = fill_px * (1.0 + profit_take)
    lower = fill_px * (1.0 + stop_loss)

    # Forward barrier window (strictly contiguous XHKG sessions, zero lookahead!).
    # - chase_open: [fill_pos, fill_pos + horizon - 1]
    # - limit_pullback: conservative stop check on fill day (ignore same-day high!), then [fill_pos+1, fill_pos+horizon]
    # - close_vol_pullback: [fill_pos+1, fill_pos+horizon] (entered at close of fill_pos)
    start_offset = 0 if spec.kind == "chase_open" else 1
    end_offset = start_offset + horizon - 1
    last_needed_pos = fill_pos + end_offset
    if last_needed_pos >= n_tot or int(code_id[last_needed_pos]) != sig_c or int(sidx[last_needed_pos]) != int(sidx[fill_pos]) + end_offset:
        return "ineligible", None

    mfe = -np.inf
    mae = np.inf
    outcome = 0
    gret = np.nan

    # Conservative stop-out risk check on intraday limit fill bar (never credit same-bar upside high!).
    if spec.kind == "limit_pullback":
        mae = min(mae, float(lows[fill_pos] / fill_px - 1.0))
        if lows[fill_pos] <= lower:
            outcome = OUTCOME_LOWER_HIT
            gret = float(stop_loss)

    for k in range(start_offset, end_offset + 1):
        pk = fill_pos + k
        if not _bar_valid(opens[pk], highs[pk], lows[pk], closes[pk]):
            if outcome == 0:
                return "ineligible", None
            continue
        hi_r = float(highs[pk] / fill_px - 1.0)
        lo_r = float(lows[pk] / fill_px - 1.0)
        if hi_r > mfe:
            mfe = hi_r
        if lo_r < mae:
            mae = lo_r
        if outcome != 0:
            continue
        hit_up = highs[pk] >= upper
        hit_dn = lows[pk] <= lower
        # Open gap crosses (skip on entry open itself for chase_open since fill_px == opens[fill_pos]).
        check_gap = (k > 0)
        if check_gap and opens[pk] >= upper:
            outcome = OUTCOME_UPPER_HIT
            gret = float(opens[pk] / fill_px - 1.0)
        elif check_gap and opens[pk] <= lower:
            outcome = OUTCOME_LOWER_HIT
            gret = float(opens[pk] / fill_px - 1.0)
        elif hit_up and hit_dn:
            outcome = OUTCOME_AMBIGUOUS
            gret = float(stop_loss)
        elif hit_up:
            outcome = OUTCOME_UPPER_HIT
            gret = float(profit_take)
        elif hit_dn:
            outcome = OUTCOME_LOWER_HIT
            gret = float(stop_loss)

    if outcome == 0:
        outcome = OUTCOME_TIMEOUT
        gret = float(closes[last_needed_pos] / fill_px - 1.0)

    return "filled", {
        "gross_return": gret,
        "outcome": float(outcome),
        "mfe": float(mfe) if np.isfinite(mfe) else np.nan,
        "mae": float(mae) if np.isfinite(mae) else np.nan,
        "wait_sessions": float(wait_s),
    }


def run_pullback_study(
    bundle_dir: str | Path,
    *,
    output_dir: str | Path = "reports/pullback_study_latest",
    cooldown_sessions: int = 10,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    ca_proximity_sessions: int = 5,
    entry_modes: tuple[EntryModeSpec, ...] = DEFAULT_ENTRY_MODES,
    _panel_override: pd.DataFrame | None = None,
    _sidx_to_date_override: dict[int, date] | None = None,
) -> dict[str, Any]:
    """Compare chase T+1 open vs causal pullback entries without adverse-selection hiding."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if _panel_override is not None and _sidx_to_date_override is not None:
        panel = _panel_override
        sidx_to_date = _sidx_to_date_override
        bname = "override"
        policy_ver = "unknown"
    else:
        bdir, manifest = validate_bundle_dir(bundle_dir)
        bname = bdir.name
        policy_ver = str(manifest.get("policy_version") or "unknown")
        cal_df = pd.read_parquet(bdir / "trading_calendar.parquet")
        cal_df = cal_df[cal_df["exchange"] == "XHKG"].sort_values("session_index")
        cal_df["trade_date"] = pd.to_datetime(cal_df["trade_date"]).dt.date
        sidx_to_date = dict(zip(cal_df["session_index"].astype(int), cal_df["trade_date"]))
        panel = build_unified_surge_features(bdir, ca_proximity_sessions=ca_proximity_sessions)

    if panel.empty:
        raise ValueError("Feature panel is empty")

    panel = panel.sort_values(["stock_code", "session_index"]).reset_index(drop=True)
    regime_daily = compute_causal_market_regime(panel)
    rule_masks = _eval_rule_masks(panel, regime_daily)

    code_id = pd.factorize(panel["stock_code"].astype(str), sort=False)[0].astype("int32")
    sidx = panel["session_index"].to_numpy(dtype="int64")
    trade_dates = panel["trade_date"].to_numpy(dtype=object)
    opens = pd.to_numeric(panel["tr_open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(panel["tr_high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(panel["tr_low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(panel["tr_close"], errors="coerce").to_numpy(dtype="float64")
    vols = pd.to_numeric(panel["volume"], errors="coerce").to_numpy(dtype="float64")

    train_end, val_start, val_end, test_start, raw_tr, raw_va, raw_te = _make_chronological_splits(
        trade_dates, train_frac=train_frac, val_frac=val_frac,
    )
    split_defs = (
        ("train", raw_tr, val_start),
        ("val", raw_va, test_start),
        ("test", raw_te, None),
    )

    rows: list[dict[str, Any]] = []
    for rspec in PULLBACK_RULE_SPECS:
        rname = str(rspec["rule"])
        raw_m = rule_masks[rname]
        dedup_m = deduplicate_causal_mask(code_id, sidx, raw_m, cooldown_sessions=cooldown_sessions)
        sig_idx_all = np.flatnonzero(dedup_m)

        for spec in entry_modes:
            for split_name, split_mask, cutoff in split_defs:
                s_idx = sig_idx_all[split_mask[sig_idx_all]]
                filled_rets: list[float] = []
                filled_outcomes: list[int] = []
                filled_mfe: list[float] = []
                filled_mae: list[float] = []
                filled_wait: list[float] = []
                unfilled_n = 0
                ineligible_n = 0

                for sp in s_idx.tolist():
                    st, res = _simulate_single_entry(
                        code_id, sidx, opens, highs, lows, closes, vols,
                        sp, spec,
                        horizon=int(rspec["horizon"]),
                        profit_take=float(rspec["profit_take"]),
                        stop_loss=float(rspec["stop_loss"]),
                        split_cutoff=cutoff,
                        sidx_to_date=sidx_to_date,
                    )
                    if st == "filled" and res is not None:
                        filled_rets.append(res["gross_return"])
                        filled_outcomes.append(int(res["outcome"]))
                        filled_mfe.append(res["mfe"])
                        filled_mae.append(res["mae"])
                        filled_wait.append(res["wait_sessions"])
                    elif st == "unfilled":
                        unfilled_n += 1
                    else:
                        ineligible_n += 1

                filled_n = len(filled_rets)
                denom_n = filled_n + unfilled_n
                fill_rate = (filled_n / denom_n) if denom_n > 0 else np.nan
                if filled_n > 0:
                    r_arr = np.asarray(filled_rets, dtype="float64")
                    o_arr = np.asarray(filled_outcomes, dtype="int32")
                    mae_arr = np.asarray(filled_mae, dtype="float64")
                    mfe_arr = np.asarray(filled_mfe, dtype="float64")
                    filled_mean = float(r_arr.mean())
                    opp_mean = float(r_arr.sum() / denom_n) if denom_n > 0 else np.nan
                    u_rate = float((o_arr == OUTCOME_UPPER_HIT).mean())
                    l_rate = float((o_arr == OUTCOME_LOWER_HIT).mean())
                    a_rate = float((o_arr == OUTCOME_AMBIGUOUS).mean())
                    t_rate = float((o_arr == OUTCOME_TIMEOUT).mean())
                    mfe_med = float(np.nanmedian(mfe_arr))
                    mae_med = float(np.nanmedian(mae_arr))
                    mae_p10 = float(np.nanpercentile(mae_arr, 10))
                    avg_wait = float(np.mean(filled_wait))
                else:
                    filled_mean = u_rate = l_rate = a_rate = t_rate = np.nan
                    mfe_med = mae_med = mae_p10 = avg_wait = np.nan
                    opp_mean = 0.0 if denom_n > 0 else np.nan

                rows.append({
                    "rule": rname,
                    "rule_label_zh": rspec["label_zh"],
                    "horizon": int(rspec["horizon"]),
                    "profit_take": float(rspec["profit_take"]),
                    "stop_loss": float(rspec["stop_loss"]),
                    "entry_mode": spec.name,
                    "entry_label_zh": spec.label_zh,
                    "split": split_name,
                    "signal_n": int(denom_n),
                    "filled_n": int(filled_n),
                    "unfilled_n": int(unfilled_n),
                    "ineligible_n": int(ineligible_n),
                    "fill_rate": fill_rate,
                    "filled_gross_mean": filled_mean,
                    "opportunity_adjusted_mean": opp_mean,
                    "upper_hit_rate": u_rate,
                    "lower_hit_rate": l_rate,
                    "ambiguous_rate": a_rate,
                    "timeout_rate": t_rate,
                    "mfe_med": mfe_med,
                    "mae_med": mae_med,
                    "mae_p10": mae_p10,
                    "avg_wait_sessions": avg_wait,
                })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "pullback_comparison.csv"
    df.to_csv(csv_path, index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "schema_version": PULLBACK_SCHEMA_VERSION,
        "dataset_version": bname,
        "policy_version": policy_ver,
        "code_commit": _current_git_commit(),
        "cooldown_sessions": int(cooldown_sessions),
        "train_end_date": str(train_end),
        "val_start_date": str(val_start),
        "val_end_date": str(val_end),
        "test_start_date": str(test_start),
        "rules_evaluated": [r["rule"] for r in PULLBACK_RULE_SPECS],
        "entry_modes": [m.name for m in entry_modes],
        "elapsed_seconds": elapsed,
    }
    (out_dir / "pullback_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    def _fp(v: Any, signed: bool = False) -> str:
        if v is None or pd.isna(v):
            return "—"
        return f"{float(v) * 100:+.2f}%" if signed else f"{float(v) * 100:.1f}%"

    md = [
        "# 回调挂单 vs 次日开盘追高 对照研究报告（无未来函数版）",
        "",
        f"- 数据包：`{bname}` (`{policy_ver}` / `{summary['code_commit']}`) | 耗时：**{elapsed}s** | 去重冷却：`{cooldown_sessions}` 交易日",
        f"- 时间切分（严格 Purge，不做 Test 选优）：训练截止 `{train_end}` | 验证 `{val_start} ~ {val_end}` | 测试 `{test_start}+`",
        "- **关键防偏差指标**：`成交毛均` 只算成交单，容易产生**逆向选择偏差**（真龙头一字板/连涨不回头导致踏空，跌回来的反而是弱票！）；**`机会调整均益` 将未成交记为 `0%`，才是与次日开盘追高的公平对比！**",
        "- 限价回调成交按因果规则：`min(当日开盘, 限价)` 成交；成交当日仅保守检查是否跌破止损（不计入同日高点止盈）；缩量收跌模式按尾盘收盘成交，障碍从下一交易日起算。所有结果均**不含佣金/印花税/滑点，存在退市幸存者偏差**。",
        "",
    ]
    for rspec in PULLBACK_RULE_SPECS:
        rname = str(rspec["rule"])
        md.extend([
            f"## {rspec['label_zh']}（`{rname}` | {rspec['horizon']}日 +{int(round(rspec['profit_take']*100))}%/{int(round(rspec['stop_loss']*100))}%）",
            "",
            "| 切分 | 买点方式 | 有效信号 | 成交数 | 成交率 | 成交毛均(慎看) | **机会调整均益** | 止盈率 | 止损率 | MAE中位 | MAE P10 | 平均等待 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        sub = df[df["rule"] == rname]
        for _, r in sub.iterrows():
            wt = f"{float(r['avg_wait_sessions']):.1f}d" if pd.notna(r["avg_wait_sessions"]) else "—"
            md.append(
                f"| `{r['split']}` | {r['entry_label_zh']} | {int(r['signal_n'])} | {int(r['filled_n'])} "
                f"| {_fp(r['fill_rate'])} | {_fp(r['filled_gross_mean'], True)} | **{_fp(r['opportunity_adjusted_mean'], True)}** "
                f"| {_fp(r['upper_hit_rate'])} | {_fp(r['lower_hit_rate'])} | {_fp(r['mae_med'], True)} | {_fp(r['mae_p10'], True)} | {wt} |"
            )
        md.append("")

    report_md = out_dir / "pullback_report.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {
        "output_dir": str(out_dir),
        "summary": summary,
        "comparison_csv": str(csv_path),
        "report_md": str(report_md),
    }
