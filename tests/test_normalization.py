import pandas as pd

from hkrocket.normalization import normalize_bars, normalize_stock_code, normalize_universe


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
