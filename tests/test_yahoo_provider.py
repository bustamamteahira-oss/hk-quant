import json
from datetime import date, datetime, timezone

import pytest

from hkrocket.providers.base import RateLimitError
from hkrocket.providers.yahoo_hk import YahooFinanceProvider, to_yahoo_hk_symbol


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _FakeSession:
    def __init__(self, responses):
        self.headers = {}
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self.responses.pop(0)

    def close(self):
        pass


def test_to_yahoo_hk_symbol_uses_4_digits_under_10000_and_5_digits_above():
    assert to_yahoo_hk_symbol("5") == "0005.HK"
    assert to_yahoo_hk_symbol("00700") == "0700.HK"
    assert to_yahoo_hk_symbol("08218") == "8218.HK"
    assert to_yahoo_hk_symbol("hk08218") == "8218.HK"
    assert to_yahoo_hk_symbol("80700") == "80700.HK"


def test_yahoo_provider_unadjusts_pre_split_prices_and_extracts_corporate_actions():
    ts_pre = int(datetime(2020, 7, 31, 1, 30, tzinfo=timezone.utc).timestamp())
    ts_split = int(datetime(2020, 8, 3, 1, 30, tzinfo=timezone.utc).timestamp())
    ts_post = int(datetime(2020, 8, 5, 1, 30, tzinfo=timezone.utc).timestamp())
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {"currency": "HKD", "symbol": "8218.HK"},
                    "timestamp": [ts_pre, ts_split, ts_post],
                    "indicators": {
                        "quote": [
                            {
                                "open": [0.54, 0.54, 0.40],
                                "high": [0.56, 0.54, 0.42],
                                "low": [0.52, 0.54, 0.38],
                                "close": [0.54, 0.54, 0.40],
                                "volume": [4000, 200, 13800],
                            }
                        ],
                        "adjclose": [{"adjclose": [0.54, 0.54, 0.40]}],
                    },
                    "events": {
                        "splits": {
                            str(ts_split): {
                                "date": ts_split,
                                "numerator": 1.0,
                                "denominator": 20.0,
                                "splitRatio": "1:20",
                            }
                        },
                        "dividends": {
                            str(ts_post): {"date": ts_post, "amount": 0.01}
                        },
                    },
                }
            ],
            "error": None,
        }
    }
    session = _FakeSession([_FakeResponse(payload)])
    provider = YahooFinanceProvider(session=session, request_interval_seconds=0)
    frame = provider.get_daily_bars("08218", date(2020, 7, 30), date(2020, 8, 6))

    assert "8218.HK" in session.calls[0]["url"]
    assert frame["amount"].isna().all()
    assert frame.attrs["provider_name"] == "yahoo_finance"
    assert frame.attrs["currency"] == "HKD"
    assert frame.attrs["raw_payload"] == payload
    # 2020-07-31 pre-consolidation close 0.54 * (1/20) = 0.027; volume 4000 / (1/20) = 80000
    assert abs(frame.iloc[0]["close"] - 0.027) < 1e-9
    assert abs(frame.iloc[0]["volume"] - 80000.0) < 1e-6
    # 2020-08-05 post-consolidation unchanged
    assert abs(frame.iloc[2]["close"] - 0.40) < 1e-9

    actions = {a["action_type"]: a for a in frame.attrs["corporate_actions"]}
    assert "consolidation" in actions
    assert abs(actions["consolidation"]["split_ratio"] - 0.05) < 1e-9
    assert actions["dividend"]["cash_dividend"] == 0.01


def test_yahoo_provider_returns_empty_on_404_and_raises_on_429():
    s404 = _FakeSession([_FakeResponse({}, status_code=404)])
    p404 = YahooFinanceProvider(session=s404, request_interval_seconds=0)
    assert p404.get_daily_bars("08218", date(2024, 1, 1), date(2024, 1, 31)).empty

    s429 = _FakeSession([_FakeResponse({}, status_code=429)])
    p429 = YahooFinanceProvider(session=s429, request_interval_seconds=0)
    with pytest.raises(RateLimitError, match="429"):
        p429.get_daily_bars("08218", date(2024, 1, 1), date(2024, 1, 31))
