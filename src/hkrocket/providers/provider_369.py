from __future__ import annotations

import os
from datetime import date
from typing import Any

import pandas as pd
import requests


from .base import normalize_provider_adjustment


class Provider369:
    """Optional 369 API adapter. Response parsing is deliberately defensive."""

    name = "provider_369"
    base_url = "https://api.369.top/api/hk/stock"

    def __init__(self, api_key: str | None = None, timeout: int = 30) -> None:
        self.api_key = api_key or os.getenv("HK369_API_KEY")
        if not self.api_key:
            raise RuntimeError("HK369_API_KEY is not set; configure it in .env or the environment")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"X-API-Key": self.api_key, "Accept": "application/json"})

    def close(self) -> None:
        self.session.close()

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> Any:
        response = self.session.get(f"{self.base_url}/{endpoint}", params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("code") not in (None, 0, 200, "0", "200", "success"):
            code = payload.get("code")
            message = str(payload.get("message", payload.get("msg", "provider error")))[:300]
            raise RuntimeError(f"369 API error code={code}: {message}")
        return payload

    @staticmethod
    def _rows(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return payload
        if not isinstance(payload, dict):
            raise ValueError("Unexpected 369 response shape")
        for key in ("data", "rows", "list", "items", "result"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):
                for nested in ("rows", "list", "items", "data"):
                    if isinstance(value.get(nested), list):
                        return value[nested]
        raise ValueError(f"Could not locate rows in 369 response keys: {list(payload)[:10]}")

    def get_universe(self) -> pd.DataFrame:
        payload = self._get("list")
        rows = self._rows(payload)
        frame = pd.DataFrame(rows)
        if isinstance(payload, dict):
            total = payload.get("total")
            if total is None and isinstance(payload.get("data"), dict):
                total = payload["data"].get("total")
            if total is not None and int(total) > len(rows):
                raise RuntimeError(
                    f"369 stock list appears truncated: total={total}, received={len(rows)}"
                )
        return frame

    def get_daily_bars(
        self, stock_code: str, start_date: date, end_date: date, adjustment: str = ""
    ) -> pd.DataFrame:
        _, wire_adj = normalize_provider_adjustment(adjustment)
        if wire_adj:
            raise ValueError("369 adapter supports raw prices only")
        payload = self._get("day_kline", {
            "code": stock_code,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
        })
        return pd.DataFrame(self._rows(payload))
