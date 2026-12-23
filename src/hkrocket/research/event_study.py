from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


def _deduplicate_events(frame: pd.DataFrame, cooldown_sessions: int, session_index: dict) -> pd.DataFrame:
    if cooldown_sessions < 1:
        raise ValueError("cooldown_sessions must be >= 1")
    missing_dates = set(frame["trade_date"]) - set(session_index)
    if missing_dates:
        preview = sorted(missing_dates)[:5]
        raise ValueError(f"Event dates missing from session index: {preview}")
    kept: list[int] = []
    for _, group in frame.sort_values(["stock_code", "trade_date"]).groupby("stock_code", sort=False):
        last_session = -10**9
        for idx, row in group.iterrows():
            current_session = session_index[row["trade_date"]]
            if current_session - last_session >= cooldown_sessions:
                kept.append(idx)
                last_session = current_session
    return frame.loc[kept].sort_values(["trade_date", "stock_code"]).reset_index(drop=True)


def run_event_study(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    cooldown_sessions: int = 10,
    baseline: dict | None = None,
    session_dates: list | None = None,
    horizon: int = 20,
    complete_status: str = "complete_raw_unadjusted",
    min_window_coverage: float = 1.0,
) -> pd.DataFrame:
    if not (0.0 < float(min_window_coverage) <= 1.0):
        raise ValueError("min_window_coverage must be in (0.0, 1.0]")
    if features.empty or labels.empty:
        return pd.DataFrame()
    features = features.copy()
    labels = labels.copy()
    features["trade_date"] = pd.to_datetime(features["trade_date"]).dt.date
    labels["signal_date"] = pd.to_datetime(labels["signal_date"]).dt.date
    eligible_mask = (labels["horizon"] == horizon) & (labels["label_status"] == complete_status)
    if "window_coverage_ratio" not in labels.columns:
        raise ValueError(
            "labels DataFrame is missing required 'window_coverage_ratio' column for coverage gating"
        )
    cov = pd.to_numeric(labels["window_coverage_ratio"], errors="coerce").fillna(0.0)
    eligible_mask = eligible_mask & (cov >= float(min_window_coverage))
    eligible_labels = labels[eligible_mask]
    data = features.merge(
        eligible_labels,
        left_on=["stock_code", "trade_date"],
        right_on=["stock_code", "signal_date"],
        how="inner",
        validate="one_to_one",
    ).dropna(subset=["amount_ratio_1d", "return_1d", "mfe", "mae"])
    if data.empty:
        return pd.DataFrame()

    if baseline is None:
        baseline = {
            "baseline_n": len(data),
            "baseline_hit20": float((data["mfe"] >= 0.20).mean()),
            "baseline_hit30": float((data["mfe"] >= 0.30).mean()),
            "baseline_hit50": float((data["mfe"] >= 0.50).mean()),
        }
    raw_sessions = features["trade_date"].unique().tolist() if session_dates is None else session_dates
    all_sessions = sorted({pd.Timestamp(value).date() for value in raw_sessions})
    session_index = {session: index for index, session in enumerate(all_sessions)}
    rows: list[dict] = []
    for amount_threshold, return_threshold in product((2.0, 3.0, 5.0), (0.03, 0.05, 0.10)):
        selected = data[
            (data["amount_ratio_1d"] >= amount_threshold)
            & (data["return_1d"] >= return_threshold)
        ]
        events = _deduplicate_events(selected, cooldown_sessions, session_index)
        if events.empty:
            continue
        hit30 = float((events["mfe"] >= 0.30).mean())
        rows.append({
            "horizon": horizon,
            "amount_ratio_1d_threshold": amount_threshold,
            "return_1d_threshold": return_threshold,
            "trigger_rows": int(len(selected)),
            "event_count": int(len(events)),
            "hit20_rate": float((events["mfe"] >= 0.20).mean()),
            "hit30_rate": hit30,
            "hit50_rate": float((events["mfe"] >= 0.50).mean()),
            "lift_hit30": hit30 / baseline["baseline_hit30"] if baseline["baseline_hit30"] > 0 else np.nan,
            "mfe_median": float(events["mfe"].median()),
            "mfe_p75": float(events["mfe"].quantile(0.75)),
            "mfe_p90": float(events["mfe"].quantile(0.90)),
            "mae_median": float(events["mae"].median()),
            "mae_p75": float(events["mae"].quantile(0.75)),
            **baseline,
        })
    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["hit30_rate", "event_count"], ascending=[False, False]).reset_index(drop=True)
    return result


def write_event_study_report(
    result: pd.DataFrame,
    reports_dir: str | Path,
    *,
    policy_version: str | None = None,
    min_window_coverage: float | None = None,
    calendar_source: str | None = None,
) -> tuple[Path, Path]:
    out = Path(reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out / "event_study_latest.csv", out / "event_study_latest.md"
    result.to_csv(csv_path, index=False)
    lines = [
        "# HK Microcap Rocket Hunter — Event Study",
        "",
        "Event-conditioned MFE uses the selected horizon, next-session open, and raw unadjusted OHLC.",
        "Results may be distorted by corporate actions, missing delisted securities, suspensions, and execution costs.",
        "",
    ]
    if policy_version is not None:
        lines.append(f"- Policy version: `{policy_version or '(non-canonical)'}`")
    if min_window_coverage is not None:
        lines.append(f"- Min window coverage: `{min_window_coverage:.2%}`")
    if calendar_source is not None:
        lines.append(f"- Cooldown calendar: `{calendar_source}`")
    if result.empty:
        lines.append("No complete labeled events found. Ingest more data and build labels first.")
    else:
        first = result.iloc[0]
        baseline_hit30 = first.get("baseline_hit30", np.nan)
        baseline_text = "n/a" if pd.isna(baseline_hit30) else f"{baseline_hit30:.2%}"
        lines.extend([
            f"- Horizon: {int(first['horizon'])} sessions",
            f"- Configurations evaluated: {len(result)}",
            f"- Baseline 30% MFE frequency: {baseline_text}",
            "",
            "## Highest observed 30% hit rates",
            "",
            "| Horizon | Amount ratio | 1d return | Events | Hit 30% | Lift | Median MFE | Median MAE |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in result.head(20).itertuples(index=False):
            lift_text = "n/a" if pd.isna(row.lift_hit30) else f"{row.lift_hit30:.2f}x"
            lines.append(
                f"| {row.horizon} | {row.amount_ratio_1d_threshold:.1f}x | {row.return_1d_threshold:.1%} "
                f"| {row.event_count} | {row.hit30_rate:.1%} | {lift_text} "
                f"| {row.mfe_median:.1%} | {row.mae_median:.1%} |"
            )
    lines.extend([
        "",
        "## Interpretation rules",
        "",
        "- Do not interpret in-sample hit rates as predictive performance.",
        "- Current-survivor backfill is not survivorship-bias-free.",
        "- Raw unadjusted labels require a corporate-action layer before production research.",
        "- Daily bars cannot determine intraday ordering when target and drawdown thresholds both trade in one session.",
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path
