from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests

from ..normalization import normalize_stock_code
from .base import RateLimitError

LOG = logging.getLogger(__name__)

_RAW_HK_KLINE_URL = (
    "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
)
_MAX_BARS_PER_REQUEST = 2000
_CONSOLIDATION_RE = re.compile(r"每\s*(\d+(?:\.\d+)?)\s*股合并为\s*(\d+(?:\.\d+)?)\s*股")
_SPLIT_RE = re.compile(r"每\s*(\d+(?:\.\d+)?)\s*股(?:拆细|分拆|拆)为?\s*(\d+(?:\.\d+)?)\s*股")
_BONUS_RE = re.compile(r"每\s*(\d+(?:\.\d+)?)\s*股(?:送|转增)\s*(\d+(?:\.\d+)?)\s*股")


def _extract_corporate_action(code: str, row_date: str, meta: object) -> dict | None:
    if not isinstance(meta, dict) or not meta:
        return None
    parts = [
        str(meta.get(key) or "").strip()
        for key in ("hgcgContent", "FHcontent", "HGcontent", "ggContent")
    ]
    desc = "; ".join(part for part in parts if part)
    if not desc and not meta.get("cqr"):
        return None
    ex_date_raw = str(meta.get("cqr") or row_date).strip()
    ex_date_ts = pd.to_datetime(ex_date_raw, errors="coerce")
    if pd.isna(ex_date_ts):
        return None
    action_type = "notice"
    split_ratio = None
    hgcg = str(meta.get("hgcgContent") or "")
    fh_text = str(meta.get("FHcontent") or "")
    hg_text = str(meta.get("HGcontent") or "")
    m_cons = _CONSOLIDATION_RE.search(hgcg)
    m_split = _SPLIT_RE.search(hgcg)
    m_bonus = _BONUS_RE.search(hgcg) or _BONUS_RE.search(fh_text)
    if m_cons:
        old_shares, new_shares = float(m_cons.group(1)), float(m_cons.group(2))
        if old_shares > 0:
            action_type = "consolidation"
            split_ratio = new_shares / old_shares
    elif m_split:
        old_shares, new_shares = float(m_split.group(1)), float(m_split.group(2))
        if old_shares > 0:
            action_type = "split"
            split_ratio = new_shares / old_shares
    elif m_bonus:
        old_shares, bonus_shares = float(m_bonus.group(1)), float(m_bonus.group(2))
        if old_shares > 0:
            action_type = "bonus_or_rights"
            split_ratio = (old_shares + bonus_shares) / old_shares
    elif fh_text:
        action_type = "dividend"
    elif hg_text:
        action_type = "buyback" if "回购" in hg_text else "bonus_or_rights"
    return {
        "provider_name": "tencent_finance",
        "stock_code": code,
        "ex_date": ex_date_ts.date(),
        "action_type": action_type,
        "split_ratio": split_ratio,
        "cash_dividend": None,
        "raw_factor": None,
        "description": desc or str(meta)[:300],
    }


class TencentHKProvider:
    """Tencent Finance daily K-line adapter for HKEX stocks.

    Tencent's HK daily route accepts ``hkNNNNN`` symbols. The endpoint is
    end-anchored and caps one response at 2,000 bars, so older periods are
    fetched in sequential, overlapping-safe segments using ``_MAX_BARS_PER_REQUEST``
    to avoid premature truncation from business-day count heuristics.
    """

    name = "tencent_finance"

    def __init__(
        self,
        timeout: int = 25,
        request_interval_seconds: float = 0.8,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout = timeout
        self.request_interval_seconds = max(0.0, request_interval_seconds)
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
                "Accept": "application/json,text/plain,*/*",
                "Referer": "https://gu.qq.com/",
            }
        )
        self._last_request_at = 0.0

    def close(self) -> None:
        self.session.close()

    def get_universe(self) -> pd.DataFrame:
        raise RuntimeError(
            "Tencent Finance is a bar provider only; use the HKEX securities-list provider "
            "for universe discovery."
        )

    def _request_rows(
        self, code: str, start_date: date, end_date: date, adjust_suffix: str = "", req_count: int = _MAX_BARS_PER_REQUEST
    ) -> tuple[list[list], dict]:
        symbol = f"hk{code}"
        eff_count = max(1, min(_MAX_BARS_PER_REQUEST, int(req_count)))
        params = {
            "param": (
                f"{symbol},day,{start_date.isoformat()},{end_date.isoformat()},"
                f"{eff_count},{adjust_suffix}"
            )
        }

        wait = self.request_interval_seconds - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)

        response = self.session.get(_RAW_HK_KLINE_URL, params=params, timeout=self.timeout)
        self._last_request_at = time.monotonic()

        if response.status_code in (403, 429):
            raise RateLimitError(
                f"Tencent HK daily endpoint returned HTTP {response.status_code}"
            )
        response.raise_for_status()

        body = response.text.strip()
        lowered = body.lower()
        if any(token in lowered for token in ("too many requests", "rate limit", "访问频率", "请求过多")):
            raise RateLimitError("Tencent HK daily endpoint returned a throttling message")

        start = body.find("{")
        if start < 0:
            raise ValueError(f"Tencent HK daily endpoint returned no JSON: {body[:200]}")
        try:
            payload, _ = json.JSONDecoder().raw_decode(body[start:])
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not parse Tencent HK daily response: {exc}") from exc

        api_code = payload.get("code")
        if api_code not in (None, 0, "0"):
            message = str(payload.get("msg", payload.get("message", "unknown API error")))[:300]
            if any(token in message.lower() for token in ("rate", "频率", "请求过多", "too many")):
                raise RateLimitError(f"Tencent HK API throttled: {message}")
            raise ValueError(f"Tencent HK API error code={api_code}: {message}")

        data = payload.get("data") or {}
        stock = data.get(symbol) or {}
        series_key = f"{adjust_suffix}day" if adjust_suffix else "day"
        rows = stock.get(series_key)
        if rows is None:
            if not stock:
                return [], payload
            if not adjust_suffix:
                raise ValueError(
                    f"Tencent response for {symbol} has no raw 'day' series; "
                    f"available keys={sorted(stock.keys())[:20]}"
                )
            raise ValueError(
                f"Tencent response for {symbol} has no {series_key!r} series; "
                f"available keys={sorted(stock.keys())[:20]}"
            )
        return rows, payload

    def get_daily_bars(
        self,
        stock_code: str,
        start_date: date,
        end_date: date,
        adjustment: str = "",
    ) -> pd.DataFrame:
        norm_adj = (adjustment or "").strip().lower()
        if norm_adj in ("", "raw"):
            adjust_suffix = ""
        elif norm_adj in ("qfq", "hfq"):
            adjust_suffix = norm_adj
        else:
            raise ValueError(f"Unsupported Tencent HK adjustment mode: {adjustment!r}")
        if end_date < start_date:
            raise ValueError("end_date must be on or after start_date")

        code = normalize_stock_code(stock_code)

        frames: list[pd.DataFrame] = []
        raw_payloads: list[dict] = []
        corporate_actions: list[dict] = []
        segment_end = end_date
        for _ in range(200):
            req_count = _MAX_BARS_PER_REQUEST
            rows, payload = self._request_rows(code, start_date, segment_end, adjust_suffix, req_count=req_count)
            raw_payloads.append(payload)
            if not rows:
                break
            raw_row_count = len(rows)

            parsed: list[dict] = []
            for row in rows:
                if not isinstance(row, (list, tuple)) or len(row) < 6:
                    continue
                # Tencent HK daily row fields: date, open, close, high, low,
                # volume, corporate-action metadata dict, turnover rate (%), amount (HKD 10k).
                # Cross-checked against Sina for 6,451 observations across 9 HK stocks.
                if len(row) > 6:
                    action = _extract_corporate_action(code, str(row[0]), row[6])
                    if action is not None:
                        corporate_actions.append(action)
                try:
                    amount = float(row[8]) * 10_000 if len(row) > 8 and row[8] not in (None, "") else None
                except (TypeError, ValueError):
                    amount = None
                try:
                    turnover_rate = float(row[7]) if len(row) > 7 and row[7] not in (None, "") else None
                except (TypeError, ValueError):
                    turnover_rate = None
                parsed.append(
                    {
                        "date": pd.to_datetime(row[0], errors="coerce"),
                        "open": row[1],
                        "close": row[2],
                        "high": row[3],
                        "low": row[4],
                        "volume": row[5],
                        "amount": amount,
                        "turnover_rate": turnover_rate,
                    }
                )
            raw = pd.DataFrame(parsed)
            if raw.empty:
                break
            raw["date"] = pd.to_datetime(raw["date"], errors="coerce").dt.date
            for column in ("open", "high", "low", "close", "volume", "amount", "turnover_rate"):
                raw[column] = pd.to_numeric(raw[column], errors="coerce")
            raw = raw.dropna(subset=["date", "open", "high", "low", "close", "volume"])
            raw = raw.drop_duplicates("date", keep="last").sort_values("date")
            if raw.empty:
                break

            requested = raw[
                raw["date"].between(start_date, segment_end, inclusive="both")
            ].copy()
            if not requested.empty:
                frames.append(requested)

            oldest_date = raw["date"].min()
            # Stop early when we reached/passed start_date or when the server returned
            # fewer raw rows than requested (before row cleaning/deduplication).
            if oldest_date <= start_date or raw_row_count < req_count:
                break

            next_end = oldest_date - timedelta(days=1)
            if next_end >= segment_end:
                raise RuntimeError("Tencent HK history segmenter failed to move backwards")
            segment_end = next_end
        else:
            raise RuntimeError(
                f"Tencent HK history exceeded the 200-segment safety limit for {code}"
            )

        if not frames:
            empty = pd.DataFrame(
                columns=["date", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]
            )
            empty.attrs["provider_name"] = self.name
            empty.attrs["raw_payloads"] = raw_payloads
            empty.attrs["corporate_actions"] = corporate_actions
            return empty
        result = pd.concat(frames, ignore_index=True)
        result = (
            result.drop_duplicates("date", keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
        result.attrs["provider_name"] = self.name
        result.attrs["raw_payloads"] = raw_payloads
        result.attrs["corporate_actions"] = corporate_actions
        return result
