import pandas as pd

from hkrocket.normalization import (
    classify_instrument,
    invalid_ohlc_mask,
    normalize_bars,
    normalize_stock_code,
    normalize_universe,
)


def test_normalize_stock_code_preserves_leading_zeros():
    assert normalize_stock_code("700") == "00700"
    assert normalize_stock_code("00700.HK") == "00700"
    assert normalize_stock_code(593) == "00593"
    assert normalize_stock_code("700.0") == "00700"


def test_normalize_universe_chinese_columns():
    frame = pd.DataFrame({"代码": ["700", "00005"], "名称": ["騰訊控股", "匯豐控股"]})
    result = normalize_universe(frame)
    assert result.stock_code.tolist() == ["00700", "00005"]
    assert result.instrument_type.tolist() == ["ordinary_candidate", "ordinary_candidate"]


def test_normalize_bars_keeps_missing_amount_null():
    frame = pd.DataFrame({
        "日期": ["2024-01-02"], "开盘": [1.0], "最高": [1.2],
        "最低": [0.9], "收盘": [1.1], "成交量": [1000],
    })
    result = normalize_bars(frame, "593")
    assert result.loc[0, "stock_code"] == "00593"
    assert pd.isna(result.loc[0, "amount"])


def test_instrument_classifier_handles_simplified_and_traditional_names():
    assert classify_instrument("腾讯控股", "00700") == "ordinary_candidate"
    assert classify_instrument("某公司认股证", "01234") == "warrant_or_cbbc"
    assert classify_instrument("某公司認股證", "01234") == "warrant_or_cbbc"
    assert classify_instrument("腾讯瑞银七五购A", "01234") == "warrant_or_cbbc"
    assert classify_instrument("腾讯瑞银七五購A", "01234") == "warrant_or_cbbc"
    assert classify_instrument("恒生ETF", "02800") == "etf"
    assert classify_instrument("某房托", "00405") == "reit"
    assert classify_instrument("公司债券", "04001") == "other"
    assert classify_instrument("某界内证", "01234") == "warrant_or_cbbc"


def test_ambiguous_structured_product_code_is_flagged_for_review_not_dropped():
    assert classify_instrument("某上市公司", "10001") == "review_required"


def test_normalize_universe_applies_name_and_code_hints():
    frame = pd.DataFrame({
        "代码": ["00010", "10001", "10002"],
        "名称": ["普通股份有限公司", "名称不明确证券", "指数界内证"],
    })
    result = normalize_universe(frame)
    assert result.instrument_type.tolist() == [
        "ordinary_candidate", "review_required", "warrant_or_cbbc"
    ]


def test_official_hkex_category_and_listing_metadata_take_precedence():
    frame = pd.DataFrame(
        {
            "Stock Code": ["700", "12345", "2800"],
            "Name of Securities": ["Tencent Holdings", "Example Warrant", "Tracker Fund"],
            "Category": ["Equity", "Warrant", "ETF"],
            "Board": ["Main Board", "GEM", "Main Board"],
            "Board Lot": ["100", "10000", "500"],
            "ISIN": ["KYG875721634", "HK0000000001", "HK2800000000"],
            "Currency": ["HKD", "HKD", "HKD"],
        }
    )
    result = normalize_universe(frame)
    assert result.stock_code.tolist() == ["00700", "12345", "02800"]
    assert result.instrument_type.tolist() == [
        "ordinary_candidate", "warrant_or_cbbc", "etf"
    ]
    assert result.board.tolist() == ["Main Board", "GEM", "Main Board"]
    assert result.security_category.tolist() == ["Equity", "Warrant", "ETF"]
    assert result.board_lot.tolist() == [100, 10000, 500]
    assert result["isin"].iloc[0] == "KYG875721634"
    assert result.currency.tolist() == ["HKD", "HKD", "HKD"]



def test_structured_hkex_categories_are_classified_after_whitespace_normalization():
    assert classify_instrument("Fund", "02800", "Exchange Traded Products") == "etf"
    assert classify_instrument("Property trust", "00823", "Real Estate Investment Trust") == "reit"



def test_invalid_ohlc_mask_tolerates_tiny_float_error_but_rejects_real_violation():
    frame = pd.DataFrame(
        {
            "open": [161.50, 26.58],
            "high": [162.60, 26.48],
            "low": [160.20, 25.98],
            "close": [162.60001, 26.20],
        }
    )
    assert invalid_ohlc_mask(frame).tolist() == [False, True]


def test_normalize_stock_code_rejects_overlong_and_zero_codes():
    import pytest

    with pytest.raises(ValueError, match="invalid stock code"):
        normalize_stock_code("600519")
    with pytest.raises(ValueError, match="invalid stock code"):
        normalize_stock_code("00000")
    assert normalize_stock_code("hk08218") == "08218"
    assert normalize_stock_code("00700.hk") == "00700"


def test_invalid_ohlc_mask_flags_non_positive_prices_and_nominal_close_outside_hl():
    from hkrocket.normalization import is_hkd_currency, nominal_close_outside_hl_mask

    frame = pd.DataFrame({
        "open": [0.0, 0.132, 1.0],
        "high": [1.0, 0.132, 1.2],
        "low": [0.0, 0.130, 0.9],
        "close": [0.5, 0.125, 1.1],
    })
    assert invalid_ohlc_mask(frame).tolist() == [True, True, False]
    assert nominal_close_outside_hl_mask(frame).tolist() == [False, True, False]
    assert is_hkd_currency("HKD")
    assert not is_hkd_currency(None)
    assert not is_hkd_currency("")
    assert not is_hkd_currency("UNKNOWN")
    assert not is_hkd_currency("RMB")
    assert not is_hkd_currency("USD")


def test_classify_instrument_excludes_non_ordinary_counters_from_ordinary_candidate():
    assert (
        classify_instrument(
            "MICROSOFT-T", "04338", "Equity", board="Trading Only Securities", currency="HKD"
        )
        == "trading_only"
    )
    assert (
        classify_instrument("CIL GROUP-4K", "02977", "Equity", board="Main Board", currency="HKD")
        == "temporary_counter"
    )
    assert (
        classify_instrument("MACAU LEGEND", "02994", "Equity", board="Main Board", currency="HKD")
        == "temporary_counter"
    )
    assert (
        classify_instrument("HUA XIA-OLD", "08586", "Equity", board="GEM", currency="HKD")
        == "temporary_counter"
    )
    assert (
        classify_instrument("JIADING INT RTS", "08589", "Equity", board="GEM", currency="HKD")
        == "temporary_counter"
    )
    assert (
        classify_instrument("CH CASTSON-OLD", "02970", "Equity", board="Investment Companies", currency="HKD")
        == "temporary_counter"
    )
    assert (
        classify_instrument("CAI CORP", "00080", "Equity", board="Investment Companies", currency="HKD")
        == "investment_company"
    )
    assert (
        classify_instrument("TENCENT-R", "80700", "Equity", board="Main Board", currency="RMB")
        == "dual_counter_rmb"
    )
    assert (
        classify_instrument("BABA-WR", "89988", "Equity", board="Main Board", currency="RMB")
        == "dual_counter_rmb"
    )
    # Must preserve REIT, GEM ordinary, and Main Board ordinary stocks.
    assert (
        classify_instrument(
            "HUI XIAN REIT", "87001", "Real Estate Investment Trusts", board="Real Estate Investment Trusts", currency="RMB"
        )
        == "reit"
    )
    assert (
        classify_instrument("ECHO INT HOLD", "08218", "Equity", board="GEM", currency="HKD")
        == "ordinary_candidate"
    )
    assert (
        classify_instrument("TENCENT", "00700", "Equity", board="Main Board", currency="HKD")
        == "ordinary_candidate"
    )
    # normalize_universe passes board and currency through to classify_instrument.
    frame = pd.DataFrame(
        {
            "Stock Code": ["04338", "02977", "00080", "80700", "00700"],
            "Name of Securities": ["MICROSOFT-T", "CIL GROUP-4K", "CAI CORP", "TENCENT-R", "TENCENT"],
            "Category": ["Equity"] * 5,
            "Board": ["Trading Only Securities", "Main Board", "Investment Companies", "Main Board", "Main Board"],
            "Currency": ["HKD", "HKD", "HKD", "RMB", "HKD"],
        }
    )
    res = normalize_universe(frame)
    assert res["instrument_type"].tolist() == [
        "trading_only",
        "temporary_counter",
        "investment_company",
        "dual_counter_rmb",
        "ordinary_candidate",
    ]


def test_hkex_suffix_classification_drs_ss_pf_s_sw():
    from hkrocket.normalization import is_public_float_shortfall_name, is_secondary_listing_name

    # -DRS / -DR MUST be excluded from ordinary_candidate even when category claims Ordinary Share / Equity.
    assert classify_instrument("MERDEKAGOLD-DRS", "06228", "Ordinary Share", board="Main Board", currency="HKD") == "depositary_receipt"
    assert classify_instrument("FAST RETAIL-DRS", "06288", "Equity", board="Main Board", currency="HKD") == "depositary_receipt"
    assert classify_instrument("PT Merdeka Gold Resources Tbk - DRS", "06228", "Ordinary Share") == "depositary_receipt"
    assert classify_instrument("EXAMPLE-DR", "06200", "Equity") == "depositary_receipt"
    assert classify_instrument("EXAMPLE CORP", "06201", "Depositary Receipt") == "depositary_receipt"
    assert classify_instrument("EXAMPLE-DRS-PF", "06202", "Ordinary Share") == "depositary_receipt"
    assert is_public_float_shortfall_name("EXAMPLE-DRS-PF") is True
    assert is_secondary_listing_name("MERDEKAGOLD-DRS") is True

    # -SS (Stapled Securities) MUST be excluded as stapled_security even without 'PREFERENCE' in category.
    assert classify_instrument("HKT-SS", "06823", "Equity", board="Main Board", currency="HKD") == "stapled_security"
    assert classify_instrument("LANGHAM-SS", "01270", "Equity", board="Main Board", currency="HKD") == "stapled_security"
    assert classify_instrument("HKELECTRIC-SS", "02638", "Equity", board="Main Board", currency="HKD") == "stapled_security"
    assert classify_instrument("TRUST UNIT", "06899", "Share Stapled Units") == "stapled_security"
    assert is_secondary_listing_name("HKT-SS") is False

    # -PF is a time-varying public float shortfall status, NOT a non-ordinary product type.
    assert classify_instrument("CHINASHENGMU-PF", "01432", "Ordinary Shares", board="Main Board", currency="HKD") == "ordinary_candidate"
    assert classify_instrument("DIDA INC-PF", "02559", "Ordinary Shares", board="Main Board", currency="HKD") == "ordinary_candidate"
    assert is_public_float_shortfall_name("CHINASHENGMU-PF") is True
    assert is_public_float_shortfall_name("DIDA INC-PF") is True
    assert is_public_float_shortfall_name("TENCENT") is False

    # -S and -SW (secondary listing) stay ordinary_candidate and are flagged secondary_listing=True.
    assert classify_instrument("EXAMPLE-S", "09901", "Equity", board="Main Board", currency="HKD") == "ordinary_candidate"
    assert classify_instrument("BABA-SW", "09988", "Equity", board="Main Board", currency="HKD") == "ordinary_candidate"
    assert is_secondary_listing_name("EXAMPLE-S") is True
    assert is_secondary_listing_name("BABA-SW") is True
    assert is_secondary_listing_name("TENCENT") is False


