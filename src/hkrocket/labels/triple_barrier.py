from __future__ import annotations

import numpy as np
import pandas as pd

from ..calendar import HKEXCalendar
from .mfe_mae import _numeric_array, price_basis_label

TRIPLE_BARRIER_COLUMNS = [
    "stock_code",
    "signal_date",
    "horizon",
    "profit_take",
    "stop_loss",
    "entry_date",
    "entry_timing",
    "entry_price",
    "exit_date",
    "exit_price",
    "first_touch_date",
    "holding_sessions",
    "barrier_outcome",
    "barrier_label",
    "upper_hit_any",
    "is_ambiguous",
    "gross_return",
    "mfe",
    "mae",
    "label_status",
    "price_basis",
    "window_end_date",
    "window_obs_count",
    "window_span_sessions",
    "window_mode",
    "window_coverage_ratio",
    "window_coverage_status",
]


def compute_triple_barrier_for_security(
    bars: pd.DataFrame,
    horizons: tuple[int, ...] = (10, 20, 30),
    *,
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    adjustment_type: str = "tr_verified",
    calendar: HKEXCalendar | None = None,
    max_entry_session_gap: int | None = 5,
    min_window_coverage: float = 1.0,
) -> pd.DataFrame:
    """Compute gross (pre-cost) upside-surge Triple-Barrier labels on fixed XHKG sessions.

    This labeler intentionally models **gross price moves without trading cost deductions**,
    matching the research objective of identifying stocks that experience sharp upside surges.

    Execution & barrier rules (zero look-ahead):
    - Signal observed at close of ``signal_date`` (row ``i``).
    - Entry at open of next observed bar ``entry_date`` (row ``i + 1``), requiring
      ``entry_price > 0``, ``volume > 0``, and XHKG session gap ``<= max_entry_session_gap``.
    - Forward window spans strictly ``[entry_session, entry_session + horizon - 1]``.
    - Windows failing coverage (``< min_window_coverage``), session gap, or price validity
      are excluded from ``complete_*`` (``barrier_label=None``, ``gross_return=NaN``).
    - Outcomes (checked chronologically: **opening gap first**, then intraday range):
      - Opening gap above upper (``open >= entry * (1 + profit_take)``): definite
        ``upper_hit`` (``barrier_label=1``, ``is_ambiguous=False``) at actual ``open``
        (``gross_return = open / entry - 1``), even if the bar later drops below ``stop_loss``.
      - Opening gap below lower (``open <= entry * (1 + stop_loss)``): definite
        ``lower_hit`` (``barrier_label=0``, ``is_ambiguous=False``) at actual ``open``
        (``gross_return = open / entry - 1`` — reflects real gap-through price path rather
        than clamping to ``stop_loss``; still excludes commissions/taxes/slippage), even if
        the bar later rallies above ``profit_take``.
      - Otherwise (``open`` strictly inside ``(lower, upper)``):
        - ``ambiguous_same_day`` (``barrier_label=0``, ``is_ambiguous=True``): both barriers
          touched intraday on the same daily bar (conservatively labeled ``0`` with
          ``gross_return = stop_loss``).
        - ``upper_hit`` (``barrier_label=1``): ``high >= upper`` only (``gross_return = profit_take``).
        - ``lower_hit`` (``barrier_label=0``): ``low <= lower`` only (``gross_return = stop_loss``).
      - ``timeout`` (``barrier_label=0``): neither barrier touched within horizon; exits at
        last bar ``close`` in window (``gross_return = close / entry - 1``).
    - ``upper_hit_any`` records whether the upside surge barrier was touched anywhere in the
      window regardless of whether ``stop_loss`` occurred earlier or on the same day.
    - All features paired with these labels MUST only use data ``<= signal_date``
      (i.e. ``<= entry_session - 1``) to prevent T0 look-ahead.
    - Note: ``gross_return`` reflects idealized barrier touch prices (or actual ``open`` on
      gap-through bars), NOT executable net backtest returns.
    """
    pt = float(profit_take)
    sl = float(stop_loss)
    if pt <= 0.0:
        raise ValueError("profit_take must be > 0 (e.g. 0.30 for +30%)")
    if not (-1.0 < sl < 0.0):
        raise ValueError("stop_loss must be in (-1.0, 0.0) (e.g. -0.15 for -15%)")
    if not (0.0 < float(min_window_coverage) <= 1.0):
        raise ValueError("min_window_coverage must be in (0.0, 1.0]")
    if bars is None or bars.empty:
        return pd.DataFrame(columns=TRIPLE_BARRIER_COLUMNS)

    cal = calendar if calendar is not None else HKEXCalendar()
    price_basis, complete_status = price_basis_label(adjustment_type)

    df = bars.sort_values("trade_date").reset_index(drop=True)
    n_rows = len(df)
    codes = df["stock_code"].astype(str).to_numpy()
    date_values = pd.to_datetime(df["trade_date"], errors="coerce").dt.date.to_numpy()
    valid_dates = [d for d in date_values if d is not None and not pd.isna(d)]
    if not valid_dates:
        return pd.DataFrame(columns=TRIPLE_BARRIER_COLUMNS)

    if len(set(valid_dates)) != len(valid_dates):
        seen: set[object] = set()
        dups = sorted({d for d in valid_dates if d in seen or seen.add(d)})[:5]
        raise ValueError(f"Duplicate trade dates passed to triple-barrier builder: {dups}")

    min_d, max_d = min(valid_dates), max(valid_dates)
    cal_frame = cal.build_calendar_frame(min_d, max_d)
    date_to_sidx = dict(zip(cal_frame["trade_date"], cal_frame["session_index"]))
    sidx_to_date = dict(zip(cal_frame["session_index"], cal_frame["trade_date"]))

    non_session_dates = [d for d in valid_dates if d not in date_to_sidx]
    if non_session_dates:
        preview = sorted(set(non_session_dates))[:5]
        raise ValueError(f"Non-XHKG session dates passed to triple-barrier builder: {preview}")

    opens = _numeric_array(df["open"])
    highs = _numeric_array(df["high"])
    lows = _numeric_array(df["low"])
    closes = _numeric_array(df["close"])
    volumes = _numeric_array(df["volume"])

    sidx_arr = np.full(n_rows, -10**9, dtype="int64")
    date_valid_mask = np.zeros(n_rows, dtype=bool)
    for i, d in enumerate(date_values):
        if d is None or pd.isna(d):
            continue
        date_valid_mask[i] = True
        sidx_arr[i] = int(date_to_sidx[d])

    max_sidx = int(sidx_arr[date_valid_mask].max()) if date_valid_mask.any() else -10**9
    outputs: list[pd.DataFrame] = []

    for horizon in sorted({int(v) for v in horizons}):
        if horizon <= 0:
            raise ValueError("horizons must be positive integers")

        entry_dates: list[object] = [None] * n_rows
        entry_timings = ["not_evaluated"] * n_rows
        entry_prices = np.full(n_rows, np.nan, dtype="float64")
        exit_dates: list[object] = [None] * n_rows
        exit_prices = np.full(n_rows, np.nan, dtype="float64")
        first_touch_dates: list[object] = [None] * n_rows
        holding_sessions = np.full(n_rows, np.nan, dtype="float64")
        outcomes = ["not_evaluated"] * n_rows
        barrier_labels = np.full(n_rows, np.nan, dtype="float64")
        upper_hit_any_arr: list[object] = [None] * n_rows
        is_ambig_arr: list[object] = [None] * n_rows
        gross_returns = np.full(n_rows, np.nan, dtype="float64")
        mfe_arr = np.full(n_rows, np.nan, dtype="float64")
        mae_arr = np.full(n_rows, np.nan, dtype="float64")
        statuses = ["insufficient_future_window"] * n_rows
        win_end_dates: list[object] = [None] * n_rows
        win_obs_counts = np.full(n_rows, np.nan, dtype="float64")
        win_span_sessions = np.full(n_rows, np.nan, dtype="float64")
        win_coverage_ratio = np.full(n_rows, np.nan, dtype="float64")
        win_coverage_status = ["not_elapsed"] * n_rows

        for i in range(n_rows - 1):
            if not date_valid_mask[i] or not date_valid_mask[i + 1]:
                continue
            entry_pos = i + 1
            e_date = date_values[entry_pos]
            e_price = opens[entry_pos]
            e_vol = volumes[entry_pos]
            e_sidx = int(sidx_arr[entry_pos])
            s_sidx = int(sidx_arr[i])
            target_end_sidx = e_sidx + horizon - 1

            if max_sidx < target_end_sidx:
                continue

            entry_dates[i] = e_date
            entry_prices[i] = e_price
            win_end_dates[i] = sidx_to_date.get(target_end_sidx)
            win_span_sessions[i] = float(horizon)
            win_coverage_status[i] = "not_evaluated"

            entry_gap = e_sidx - s_sidx
            if max_entry_session_gap is not None and entry_gap > max_entry_session_gap:
                entry_timings[i] = "gap_entry"
                statuses[i] = "suspended_or_gap_entry"
                continue

            if not (np.isfinite(e_price) and e_price > 0 and np.isfinite(e_vol) and e_vol > 0):
                entry_timings[i] = "gap_entry"
                statuses[i] = "entry_not_tradable_or_invalid"
                continue

            entry_timings[i] = "next_session_entry" if entry_gap == 1 else "delayed_resume_entry"

            start_p = int(np.searchsorted(sidx_arr, e_sidx, side="left"))
            end_p = int(np.searchsorted(sidx_arr, target_end_sidx, side="right"))
            start_p = max(start_p, entry_pos)
            obs_count = max(0, end_p - start_p)
            coverage_ratio = obs_count / float(horizon)
            win_obs_counts[i] = float(obs_count)
            win_coverage_ratio[i] = coverage_ratio

            if obs_count == 0:
                win_coverage_status[i] = "empty"
                statuses[i] = "suspended_or_gap_window"
                continue
            if obs_count == horizon:
                win_coverage_status[i] = "full"
            elif coverage_ratio >= min_window_coverage:
                win_coverage_status[i] = "partial"
            else:
                win_coverage_status[i] = "sparse"

            win_sidx = sidx_arr[start_p:end_p]
            win_dates = date_values[start_p:end_p]
            win_opens = opens[start_p:end_p]
            win_highs = highs[start_p:end_p]
            win_lows = lows[start_p:end_p]
            win_closes = closes[start_p:end_p]

            if max_entry_session_gap is not None:
                internal_gap = (
                    (len(win_sidx) > 1 and bool((np.diff(win_sidx) > max_entry_session_gap).any()))
                    or ((int(win_sidx[0]) - e_sidx) > max_entry_session_gap)
                    or ((target_end_sidx - int(win_sidx[-1])) > max_entry_session_gap)
                )
                if internal_gap:
                    statuses[i] = "suspended_or_gap_window"
                    continue

            win_vols = volumes[start_p:end_p]
            prices_valid = (
                np.isfinite(win_opens).all()
                and np.isfinite(win_highs).all()
                and np.isfinite(win_lows).all()
                and np.isfinite(win_closes).all()
                and np.isfinite(win_vols).all()
                and (win_opens > 0).all()
                and (win_highs > 0).all()
                and (win_lows > 0).all()
                and (win_closes > 0).all()
                and (win_vols > 0).all()
                and (win_highs >= win_lows).all()
                and (win_highs >= np.maximum(win_opens, win_closes)).all()
                and (win_lows <= np.minimum(win_opens, win_closes)).all()
            )
            if not prices_valid:
                statuses[i] = "invalid_future_prices"
                continue

            if coverage_ratio < min_window_coverage:
                statuses[i] = "incomplete_window_coverage"
                continue

            upper_level = e_price * (1.0 + pt)
            lower_level = e_price * (1.0 + sl)
            mfe_arr[i] = float(win_highs.max() / e_price - 1.0)
            mae_arr[i] = float(win_lows.min() / e_price - 1.0)

            up_hits = np.flatnonzero(win_highs >= upper_level)
            dn_hits = np.flatnonzero(win_lows <= lower_level)
            up_idx = int(up_hits[0]) if up_hits.size > 0 else None
            dn_idx = int(dn_hits[0]) if dn_hits.size > 0 else None
            upper_hit_any_arr[i] = bool(up_idx is not None)
            is_ambig_arr[i] = False

            if up_idx is not None and (dn_idx is None or up_idx < dn_idx):
                touch_open = float(win_opens[up_idx])
                ex_px = max(upper_level, touch_open) if (up_idx > 0 and touch_open >= upper_level) else upper_level
                outcomes[i] = "upper_hit"
                barrier_labels[i] = 1.0
                first_touch_dates[i] = win_dates[up_idx]
                exit_dates[i] = win_dates[up_idx]
                exit_prices[i] = ex_px
                holding_sessions[i] = float(int(win_sidx[up_idx]) - e_sidx + 1)
                gross_returns[i] = float(ex_px / e_price - 1.0) if ex_px != upper_level else pt
            elif dn_idx is not None and (up_idx is None or dn_idx < up_idx):
                touch_open = float(win_opens[dn_idx])
                ex_px = min(lower_level, touch_open) if (dn_idx > 0 and touch_open <= lower_level) else lower_level
                outcomes[i] = "lower_hit"
                barrier_labels[i] = 0.0
                first_touch_dates[i] = win_dates[dn_idx]
                exit_dates[i] = win_dates[dn_idx]
                exit_prices[i] = ex_px
                holding_sessions[i] = float(int(win_sidx[dn_idx]) - e_sidx + 1)
                gross_returns[i] = float(ex_px / e_price - 1.0) if ex_px != lower_level else sl
            elif up_idx is not None and dn_idx is not None and up_idx == dn_idx:
                touch_open = float(win_opens[up_idx])
                first_touch_dates[i] = win_dates[up_idx]
                exit_dates[i] = win_dates[up_idx]
                holding_sessions[i] = float(int(win_sidx[up_idx]) - e_sidx + 1)
                # Opening gap outside either barrier chronologically precedes intraday range.
                if up_idx > 0 and touch_open >= upper_level:
                    outcomes[i] = "upper_hit"
                    barrier_labels[i] = 1.0
                    exit_prices[i] = touch_open
                    gross_returns[i] = float(touch_open / e_price - 1.0)
                elif up_idx > 0 and touch_open <= lower_level:
                    outcomes[i] = "lower_hit"
                    barrier_labels[i] = 0.0
                    exit_prices[i] = touch_open
                    gross_returns[i] = float(touch_open / e_price - 1.0)
                else:
                    outcomes[i] = "ambiguous_same_day"
                    barrier_labels[i] = 0.0
                    is_ambig_arr[i] = True
                    exit_prices[i] = lower_level
                    gross_returns[i] = sl
            else:
                outcomes[i] = "timeout"
                barrier_labels[i] = 0.0
                exit_dates[i] = win_dates[-1]
                exit_prices[i] = float(win_closes[-1])
                holding_sessions[i] = float(int(win_sidx[-1]) - e_sidx + 1)
                gross_returns[i] = float(win_closes[-1] / e_price - 1.0)

            statuses[i] = complete_status

        records = pd.DataFrame({
            "stock_code": codes,
            "signal_date": date_values,
            "horizon": horizon,
            "profit_take": pt,
            "stop_loss": sl,
            "entry_date": entry_dates,
            "entry_timing": entry_timings,
            "entry_price": entry_prices,
            "exit_date": exit_dates,
            "exit_price": exit_prices,
            "first_touch_date": first_touch_dates,
            "holding_sessions": pd.array(holding_sessions, dtype="Int64"),
            "barrier_outcome": outcomes,
            "barrier_label": pd.array(barrier_labels, dtype="Int64"),
            "upper_hit_any": pd.array(upper_hit_any_arr, dtype="boolean"),
            "is_ambiguous": pd.array(is_ambig_arr, dtype="boolean"),
            "gross_return": gross_returns,
            "mfe": mfe_arr,
            "mae": mae_arr,
            "label_status": statuses,
            "price_basis": price_basis,
            "window_end_date": win_end_dates,
            "window_obs_count": pd.array(win_obs_counts, dtype="Int64"),
            "window_span_sessions": pd.array(win_span_sessions, dtype="Int64"),
            "window_mode": "xhkg_sessions",
            "window_coverage_ratio": win_coverage_ratio,
            "window_coverage_status": win_coverage_status,
        })
        outputs.append(records[TRIPLE_BARRIER_COLUMNS])

    return (
        pd.concat(outputs, ignore_index=True)
        if outputs
        else pd.DataFrame(columns=TRIPLE_BARRIER_COLUMNS)
    )


def build_triple_barrier_labels(
    bars: pd.DataFrame,
    horizons: tuple[int, ...] = (10, 20, 30),
    *,
    profit_take: float = 0.30,
    stop_loss: float = -0.15,
    adjustment_type: str = "tr_verified",
    calendar: HKEXCalendar | None = None,
    max_entry_session_gap: int | None = 5,
    min_window_coverage: float = 1.0,
) -> pd.DataFrame:
    """Build gross upside-surge Triple-Barrier labels across all securities in ``bars``."""
    if bars is None or bars.empty:
        return pd.DataFrame(columns=TRIPLE_BARRIER_COLUMNS)
    cal = calendar if calendar is not None else HKEXCalendar()
    frames = [
        compute_triple_barrier_for_security(
            group,
            horizons=horizons,
            profit_take=profit_take,
            stop_loss=stop_loss,
            adjustment_type=adjustment_type,
            calendar=cal,
            max_entry_session_gap=max_entry_session_gap,
            min_window_coverage=min_window_coverage,
        )
        for _, group in bars.groupby("stock_code", sort=False)
    ]
    return pd.concat(frames, ignore_index=True)
