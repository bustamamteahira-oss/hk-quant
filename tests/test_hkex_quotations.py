from datetime import date

import pandas as pd

from hkrocket.providers.hkex_daily_quotations import (
    HKEXDailyQuotationsProvider,
    parse_daily_quotation_html,
)

_SAMPLE_GEM_HTML = """
<html><body>
<pre><font size='1'>
                                  <a name = "quotations">QUOTATIONS</a>

 CODE  NAME OF STOCK    CUR PRV.CLO./    ASK/    HIGH/      SHARES TRADED/
                            CLOSING      BID     LOW        TURNOVER ($)

  8007 GLOBALSTRAT      HKD    0.68     0.605    0.62              380,281
                               0.585    0.52     0.525             225,718
  8052 LUK HING ENT     HKD TRADING SUSPENDED
  8218 ECHO INT HOLD    HKD    0.07      -        -                      -
                               0.07     0.066     -                      -
</font></pre>
<pre><font size='1'>
                            <a name = "sales_all">SALES RECORDS FOR ALL STOCKS</a>

CODE  NAME OF STOCK    SALES RECORD

 8007 GLOBALSTRAT      < 20,000-0.62 >[ 10,000-0.62 10,000-0.60
                       D281-0.60 340,000-0.585 ]
</font></pre>
<a name = "sales_over">SALES RECORDS OVER $500,000</a>
</body></html>
"""


def test_parse_hkex_daily_quotation_distinguishes_suspended_zero_trade_and_odd_lots():
    df = parse_daily_quotation_html(_SAMPLE_GEM_HTML, date(2026, 12, 18), "gem")
    by_code = {row["stock_code"]: row for row in df.to_dict("records")}
    assert set(by_code) == {"08007", "08052", "08218"}

    # Active board-lot stock with auction print open=0.62 and odd-lot D281
    active = by_code["08007"]
    assert not active["suspended"]
    assert active["open"] == 0.62
    assert active["high"] == 0.62
    assert active["low"] == 0.525
    assert active["close"] == 0.585
    assert active["volume"] == 380281
    assert active["odd_lot_volume"] == 281
    assert active["amount"] == 225718.0
    assert active["board"] == "GEM"

    # Officially suspended stock
    susp = by_code["08052"]
    assert susp["suspended"]
    assert pd.isna(susp["open"])
    assert pd.isna(susp["close"])
    assert susp["volume"] == 0

    # Active zero-trade stock with resting bid=0.066 and no fabricated open/high/low
    zero = by_code["08218"]
    assert not zero["suspended"]
    assert zero["close"] == 0.07
    assert zero["bid"] == 0.066
    assert pd.isna(zero["open"])
    assert pd.isna(zero["high"])
    assert pd.isna(zero["low"])
    assert zero["volume"] == 0
    assert zero["amount"] == 0.0


def test_hkex_quotations_provider_archives_html_and_metadata(tmp_path):
    class _FakeResp:
        status_code = 200
        content = _SAMPLE_GEM_HTML.encode("iso-8859-1")

        def raise_for_status(self):
            pass

    class _FakeSession:
        headers = {}

        def get(self, url, timeout=None):
            return _FakeResp()

        def close(self):
            pass

    provider = HKEXDailyQuotationsProvider(session=_FakeSession(), request_interval_seconds=0)
    df = provider.fetch_and_parse(date(2026, 12, 18), "gem", tmp_path)
    assert df is not None and len(df) == 3
    htm_path = tmp_path / "hkex_daily_quotations" / "2026" / "e_G261218.htm"
    meta_path = tmp_path / "hkex_daily_quotations" / "2026" / "e_G261218.htm.meta.json"
    assert htm_path.exists()
    assert meta_path.exists()
    assert "sha256" in meta_path.read_text(encoding="utf-8")


def test_hkex_quotations_preserves_raw_bytes_sha256_and_versions_force_revision(tmp_path):
    import hashlib
    import json

    from hkrocket.providers.hkex_daily_quotations import infer_quotation_date_and_board

    # Include non-ASCII ISO-8859-1 bytes (NBSP \xa0 and accented \xe9) so UTF-8 re-encoding would alter SHA-256.
    non_ascii_v1 = _SAMPLE_GEM_HTML.replace("GLOBALSTRAT", "CAF\xe9\xa0GROUP").encode("iso-8859-1")
    non_ascii_v2 = _SAMPLE_GEM_HTML.replace("GLOBALSTRAT", "CAF\xe9\xa0REV2").encode("iso-8859-1")
    payloads = [non_ascii_v1, non_ascii_v1, non_ascii_v2]

    class _FakeResp:
        status_code = 200

        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            pass

    class _FakeSession:
        headers = {}

        def get(self, url, timeout=None):
            return _FakeResp(payloads.pop(0))

        def close(self):
            pass

    provider = HKEXDailyQuotationsProvider(session=_FakeSession(), request_interval_seconds=0)
    provider.fetch_and_parse(date(2026, 12, 18), "gem", tmp_path)

    htm_v1 = tmp_path / "hkex_daily_quotations" / "2026" / "e_G261218.htm"
    meta_v1 = json.loads((tmp_path / "hkex_daily_quotations" / "2026" / "e_G261218.htm.meta.json").read_text())
    disk_bytes_v1 = htm_v1.read_bytes()
    assert disk_bytes_v1 == non_ascii_v1
    assert hashlib.sha256(disk_bytes_v1).hexdigest() == meta_v1["sha256"]
    assert len(disk_bytes_v1) == meta_v1["bytes"]

    # Identical bytes with force=True must NOT overwrite or create duplicate version files.
    provider.fetch_and_parse(date(2026, 12, 18), "gem", tmp_path, force=True)
    assert len(list((tmp_path / "hkex_daily_quotations" / "2026").glob("*.htm"))) == 1

    # Revised bytes with force=True keep original file untouched and write a timestamped versioned sibling.
    df_v2 = provider.fetch_and_parse(date(2026, 12, 18), "gem", tmp_path, force=True)
    assert df_v2 is not None
    files = sorted((tmp_path / "hkex_daily_quotations" / "2026").glob("*.htm"))
    assert len(files) == 2
    assert htm_v1.read_bytes() == non_ascii_v1

    sha_v2 = hashlib.sha256(non_ascii_v2).hexdigest()
    v2_matches = [p for p in files if p.name.endswith(f"__{sha_v2[:12]}.htm")]
    assert len(v2_matches) == 1
    htm_v2 = v2_matches[0]
    assert hashlib.sha256(htm_v2.read_bytes()).hexdigest() == sha_v2
    meta_v2 = json.loads((htm_v2.parent / f"{htm_v2.name}.meta.json").read_text())
    assert meta_v2["supersedes"] == "e_G261218.htm"
    assert meta_v2["sha256"] == sha_v2
    assert infer_quotation_date_and_board(htm_v2) == (date(2026, 12, 18), "gem")

    # force=False cache read must serve the LATEST revision (v2), not original v1.
    cached_df = provider.fetch_and_parse(date(2026, 12, 18), "gem", tmp_path, force=False)
    assert cached_df is not None
    cached_name = cached_df.loc[cached_df["stock_code"] == "08007", "stock_name"].iloc[0]
    assert "REV2" in cached_name

    # Write a 3rd revision whose name is forced to an earlier ASCII suffix if timestamps were ignored,
    # verifying sync_hkex_quotations --from-dir sorts by sidecar retrieved_at (not ASCII hash).
    from hkrocket.ingestion.reconcile import sync_hkex_quotations
    from hkrocket.storage.duckdb_store import DuckDBStore

    non_ascii_v3 = _SAMPLE_GEM_HTML.replace("GLOBALSTRAT", "CAF\xe9\xa0REV3").encode("iso-8859-1")
    v3_path = htm_v2.parent / "e_G261218__000000000001.htm"
    v3_path.write_bytes(non_ascii_v3)
    (v3_path.parent / f"{v3_path.name}.meta.json").write_text(
        json.dumps({"retrieved_at": "2099-01-01T00:00:00+00:00", "sha256": hashlib.sha256(non_ascii_v3).hexdigest()}),
        encoding="utf-8",
    )
    settings = type("S", (), {"db_path": tmp_path / "r.duckdb", "raw_dir": tmp_path, "reports_dir": tmp_path / "rep"})()
    sync_hkex_quotations(settings, local_dir=tmp_path / "hkex_daily_quotations", boards=("gem",))
    with DuckDBStore(settings.db_path, settings.raw_dir) as store:
        latest_q = store.query_df(
            "SELECT stock_name FROM hkex_official_quotes WHERE stock_code = '08007'"
        )
        assert "REV3" in latest_q.iloc[0]["stock_name"]


def test_parse_hkex_sales_records_strips_name_and_excludes_direct_prefixes():
    html = """
<html><body>
<pre><font size='1'>
                                  <a name = "quotations">QUOTATIONS</a>
  3435 HSCMS 7-10Y UST  HKD   72.70    72.60    72.70                4,780
                              72.60    72.54    72.62              347,498
 54595 UB#HSI  RP2910G  HKD    0.184    0.165    0.17              610,000
                               0.165    0.163    0.17              103,700
  1001 DIRECT ONLY      HKD    1.00     1.01     1.02                5,000
                               1.00     0.99     1.00                5,000
</font></pre>
<pre><font size='1'>
                            <a name = "sales_all">SALES RECORDS FOR ALL STOCKS</a>
CODE  NAME OF STOCK    SALES RECORD
 3435 HSCMS 7-10Y UST  < P100-71.00 U500-71.50 >[ Y200-71.80 4,680-72.70
                       D50-72.00 C100-72.90 ]
54595 UB#HSI  RP2910G  < P1,000-0.180 >[ ]/-//[ 610,000-0.17 ]< >
 1001 DIRECT ONLY      < P100-1.50 U100-1.40 >[ Y100-1.30 X100-1.20 C100-1.10 ]
</font></pre>
<a name = "sales_over">SALES RECORDS OVER $500,000</a>
</body></html>
"""
    df = parse_daily_quotation_html(html, date(2026, 12, 22), "main")
    by_code = {row["stock_code"]: row for row in df.to_dict("records")}

    # Must ignore "7-10" in name and P/U/Y/D/C prefixed prints, picking 72.70.
    etf = by_code["03435"]
    assert etf["open"] == 72.70
    assert etf["odd_lot_volume"] == 50

    # Must ignore P1,000-0.180 pre-opening print and pick 0.17.
    cbbc = by_code["54595"]
    assert cbbc["open"] == 0.17

    # When only prefixed direct/auction prints exist, leave open NULL rather than fabricating it.
    direct_only = by_code["01001"]
    assert pd.isna(direct_only["open"])

