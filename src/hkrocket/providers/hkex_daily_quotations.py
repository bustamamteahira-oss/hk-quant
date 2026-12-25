from __future__ import annotations

import hashlib
import html as html_lib
import json
import logging
import os
import re
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from ..normalization import normalize_stock_code
from .base import RateLimitError

LOG = logging.getLogger(__name__)

_MAIN_BOARD_URL = "https://www.hkex.com.hk/eng/stat/smstat/dayquot/d{yymmdd}e.htm"
_GEM_URL = "https://www.hkex.com.hk/eng/stat/smstat/dayquot/GEM/e_G{yymmdd}.htm"

# Only strip genuine HTML tags so sales-record auction markers `< ... >` remain intact.
_HTML_TAG_RE = re.compile(
    r"</?(?:font|pre|a|b|i|u|br|hr|div|span|p|table|tr|td|th|thead|tbody|head|body|"
    r"html|meta|link|title|script|style|center|strong|em)\b[^>]*>",
    re.IGNORECASE,
)

_CURRENCIES = r"(HKD|RMB|CNY|USD|EUR|GBP|JPY|CAD|AUD|SGD|NZD|CHF)"
_VAL = r"(?:[0-9][0-9,]*\.?[0-9]*|-|N/A)"

_SUSPENDED_RE = re.compile(
    rf"^\s*[*#]?\s*(\d{{1,5}})\s+(.+?)\s+{_CURRENCIES}\s+"
    r"(TRADING SUSPENDED|TRADING HALTED|SUSPENDED)\b",
    re.IGNORECASE,
)
_QUOTE_LINE1_RE = re.compile(
    rf"^\s*[*#]?\s*(\d{{1,5}})\s+(.+?)\s+{_CURRENCIES}\s+"
    rf"({_VAL})\s+({_VAL})\s+({_VAL})\s+({_VAL})\s*$"
)
_QUOTE_LINE2_RE = re.compile(
    rf"^\s{{15,}}({_VAL})\s+({_VAL})\s+({_VAL})\s+({_VAL})\s*$"
)
_SALES_START_RE = re.compile(r"^\s*(\d{1,5})\s+(.*)$")
_TRADE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]?)([0-9][0-9,]*)-([0-9]+(?:\.[0-9]+)?)")
_SALES_DELIM_RE = re.compile(r"[<\[]")
_FILENAME_DATE_RE = re.compile(
    r"(?:d|e_G)(\d{2})(\d{2})(\d{2})(?:e)?(?:__\d{8}T\d{6}(?:\d{6})?Z)?(?:__[0-9a-f]+)?\.htm$",
    re.IGNORECASE,
)


def archive_version_sort_key(path: Path) -> tuple[str, str]:
    """Return a chronological sort key using sidecar ``retrieved_at`` when available."""
    meta_path = path.parent / f"{path.name}.meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            retrieved = meta.get("retrieved_at")
            if retrieved:
                return (str(retrieved), path.name)
        except (OSError, json.JSONDecodeError):
            pass
    # Original un-suffixed file predates timestamped revisions.
    has_suffix = "__" in path.stem
    return ("0000-00-00T00:00:00" if not has_suffix else "9999-99-99T99:99:99", path.name)


def list_archived_versions(archive_dir: Path, base_filename: str) -> list[Path]:
    """List original and revised archive files for one date/board in chronological order."""
    base_path = Path(base_filename)
    stem, suffix = base_path.stem, base_path.suffix
    if not archive_dir.is_dir():
        return []
    matches = [
        p
        for p in archive_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() == suffix.lower()
        and (p.name == base_filename or p.stem.startswith(f"{stem}__"))
    ]
    return sorted(matches, key=archive_version_sort_key)


def _clean_html_text(raw_html: str) -> str:
    text = _HTML_TAG_RE.sub("", raw_html)
    return html_lib.unescape(text).replace("\r\n", "\n").replace("\r", "\n")


def _parse_float(token: str) -> float | None:
    cleaned = token.strip().replace(",", "")
    if not cleaned or cleaned in ("-", "N/A"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_int(token: str) -> int | None:
    cleaned = token.strip().replace(",", "")
    if not cleaned or cleaned in ("-", "N/A"):
        return None
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return None


def _extract_section(raw_html: str, anchor_name: str) -> str:
    pattern = re.compile(
        rf"""<a\s+name\s*=\s*["']?{re.escape(anchor_name)}["']?\s*>""",
        re.IGNORECASE,
    )
    match = pattern.search(raw_html)
    if not match:
        return ""
    start = match.end()
    next_anchor = re.compile(r"""<a\s+name\s*=\s*["']?[a-z0-9_]+["']?\s*>""", re.IGNORECASE)
    next_match = next_anchor.search(raw_html, start)
    end = next_match.start() if next_match else len(raw_html)
    return _clean_html_text(raw_html[start:end])


def _parse_sales_records(sales_text: str) -> dict[str, tuple[float | None, int]]:
    """Return ``{stock_code: (open_price, odd_lot_volume)}`` from SALES RECORDS.

    Strips the code and security name columns before the first ``<`` or ``[``
    session delimiter (preventing names like ``7-10Y UST`` from matching as
    trades), and derives ``open_price`` strictly from unprefixed automatch
    non-direct board-lot prints (excluding ``C/D/M/P/U/X/Y``).
    """
    if not sales_text:
        return {}
    lines_by_code: dict[str, list[str]] = {}
    current_code: str | None = None
    in_body = False
    for line in sales_text.splitlines():
        upper = line.upper()
        if "CODE" in upper and "SALES RECORD" in upper:
            in_body = True
            continue
        if not in_body:
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("---") or stripped.startswith("==="):
            continue
        if stripped.startswith("*") and "SHORT" in upper:
            continue
        if upper.startswith(("END OF", "NOTE:", "NOTES:", "LEGEND:", "TOTAL ")):
            current_code = None
            continue
        match = _SALES_START_RE.match(line)
        leading_spaces = len(line) - len(line.lstrip(" "))
        if match and leading_spaces < 10:
            raw_code = match.group(1)
            try:
                current_code = normalize_stock_code(raw_code)
            except ValueError:
                current_code = None
                continue
            rest = match.group(2)
            delim = _SALES_DELIM_RE.search(rest)
            if delim is not None:
                lines_by_code.setdefault(current_code, []).append(rest[delim.start() :])
            else:
                lines_by_code.setdefault(current_code, [])
        elif current_code is not None and line.startswith(" " * 10):
            # Ignore indented footer stamps such as ISO dates (e.g. 2026-12-24).
            if re.search(r"\b\d{4}-\d{2}-\d{2}\b", stripped):
                current_code = None
                continue
            lines_by_code[current_code].append(stripped)

    results: dict[str, tuple[float | None, int]] = {}
    for code, chunks in lines_by_code.items():
        blob = " ".join(chunks)
        odd_lot_vol = 0
        open_price: float | None = None
        for prefix, qty_str, price_str in _TRADE_TOKEN_RE.findall(blob):
            qty = _parse_int(qty_str) or 0
            price = _parse_float(price_str)
            if prefix == "D":
                odd_lot_vol += qty
                continue
            # Only unprefixed automatch non-direct prints govern HKEX official H/L and open.
            if open_price is None and prefix == "" and price is not None and price > 0:
                open_price = price
        results[code] = (open_price, odd_lot_vol)
    return results


def parse_daily_quotation_html(
    raw_html: str,
    trade_date: date,
    board: str,
    raw_file_path: str | None = None,
) -> pd.DataFrame:
    """Parse an official HKEX Daily Quotations HTML page (Main Board or GEM).

    Preserves exchange suspension status (``TRADING SUSPENDED`` / ``TRADING HALTED``)
    separately from active zero-trade sessions (``-`` in HIGH/LOW/SHARES/TURNOVER).
    Extracts true board-lot ``open`` and ``odd_lot_volume`` from the
    ``SALES RECORDS FOR ALL STOCKS`` section without fabricating ``open`` when no
    board-lot trade occurred.
    """
    quotes_text = _extract_section(raw_html, "quotations")
    sales_text = _extract_section(raw_html, "sales_all")
    sales_map = _parse_sales_records(sales_text)

    columns = [
        "trade_date", "board", "stock_code", "stock_name", "currency", "suspended",
        "prev_close", "open", "high", "low", "close", "bid", "ask",
        "volume", "odd_lot_volume", "amount", "raw_file_path",
    ]
    if not quotes_text:
        return pd.DataFrame(columns=columns)

    lines = quotes_text.splitlines()
    rows: list[dict] = []
    i = 0
    total = len(lines)
    board_label = "GEM" if board.lower() == "gem" else "Main Board"

    while i < total:
        line = lines[i]
        m_susp = _SUSPENDED_RE.match(line)
        if m_susp:
            try:
                code = normalize_stock_code(m_susp.group(1))
            except ValueError:
                i += 1
                continue
            rows.append(
                {
                    "trade_date": trade_date,
                    "board": board_label,
                    "stock_code": code,
                    "stock_name": m_susp.group(2).strip(),
                    "currency": m_susp.group(3).upper(),
                    "suspended": True,
                    "prev_close": None,
                    "open": None,
                    "high": None,
                    "low": None,
                    "close": None,
                    "bid": None,
                    "ask": None,
                    "volume": 0,
                    "odd_lot_volume": 0,
                    "amount": 0.0,
                    "raw_file_path": raw_file_path,
                }
            )
            i += 1
            continue

        m1 = _QUOTE_LINE1_RE.match(line)
        if m1 and i + 1 < total:
            m2 = _QUOTE_LINE2_RE.match(lines[i + 1])
            if m2:
                try:
                    code = normalize_stock_code(m1.group(1))
                except ValueError:
                    i += 2
                    continue
                prev_close = _parse_float(m1.group(4))
                ask = _parse_float(m1.group(5))
                high = _parse_float(m1.group(6))
                shares = _parse_int(m1.group(7))
                closing = _parse_float(m2.group(1))
                bid = _parse_float(m2.group(2))
                low = _parse_float(m2.group(3))
                turnover = _parse_float(m2.group(4))
                sales_open, odd_lot_vol = sales_map.get(code, (None, 0))
                # Never fabricate open when no board-lot trade took place.
                open_price = sales_open if high is not None else None
                rows.append(
                    {
                        "trade_date": trade_date,
                        "board": board_label,
                        "stock_code": code,
                        "stock_name": m1.group(2).strip(),
                        "currency": m1.group(3).upper(),
                        "suspended": False,
                        "prev_close": prev_close,
                        "open": open_price,
                        "high": high,
                        "low": low,
                        "close": closing,
                        "bid": bid,
                        "ask": ask,
                        "volume": 0 if shares is None else shares,
                        "odd_lot_volume": odd_lot_vol,
                        "amount": 0.0 if turnover is None else turnover,
                        "raw_file_path": raw_file_path,
                    }
                )
                i += 2
                continue
        i += 1

    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows)
        .drop_duplicates(["trade_date", "stock_code"], keep="last")
        .sort_values("stock_code")
        .reset_index(drop=True)[columns]
    )


def infer_quotation_date_and_board(path: Path) -> tuple[date, str]:
    name = path.name
    match = _FILENAME_DATE_RE.search(name)
    if not match:
        raise ValueError(f"Cannot infer trade_date from HKEX quotation filename: {name}")
    yy, mm, dd = (int(part) for part in match.groups())
    trade_date = date(2000 + yy, mm, dd)
    board = "gem" if name.lower().startswith("e_g") else "main"
    return trade_date, board


class HKEXDailyQuotationsProvider:
    """Official public HKEX Daily Quotations downloader and HTML archive parser.

    HKEX retains roughly the current and previous calendar month on its website.
    Archiving every downloaded ``.htm`` file under ``raw_dir`` with its SHA-256
    checksum permanently preserves authoritative exchange EOD records including
    ``TRADING SUSPENDED`` status and ``SALES RECORDS`` trade prints.
    """

    name = "hkex_daily_quotations"

    def __init__(
        self,
        timeout: int = 30,
        request_interval_seconds: float = 0.8,
        session: requests.Session | None = None,
    ) -> None:
        self.timeout = timeout
        self.request_interval_seconds = max(0.0, request_interval_seconds)
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,*/*",
            }
        )
        self._last_request_at = 0.0

    def close(self) -> None:
        self.session.close()

    @staticmethod
    def quotation_url(trade_date: date, board: str) -> tuple[str, str]:
        yymmdd = trade_date.strftime("%y%m%d")
        if board.lower() == "gem":
            return _GEM_URL.format(yymmdd=yymmdd), f"e_G{yymmdd}.htm"
        return _MAIN_BOARD_URL.format(yymmdd=yymmdd), f"d{yymmdd}e.htm"

    def fetch_and_parse(
        self,
        trade_date: date,
        board: str,
        raw_dir: Path,
        *,
        force: bool = False,
    ) -> pd.DataFrame | None:
        url, filename = self.quotation_url(trade_date, board)
        archive_dir = Path(raw_dir) / self.name / str(trade_date.year)
        archive_path = archive_dir / filename
        meta_path = archive_dir / f"{filename}.meta.json"

        versions = list_archived_versions(archive_dir, filename)
        latest_path = versions[-1] if versions else None
        if latest_path is not None and not force:
            raw_html = latest_path.read_bytes().decode("iso-8859-1", errors="replace")
            return parse_daily_quotation_html(
                raw_html, trade_date, board, raw_file_path=str(latest_path)
            )

        wait = self.request_interval_seconds - (
            time.monotonic() - self._last_request_at
        )
        if wait > 0:
            time.sleep(wait)

        response = self.session.get(url, timeout=self.timeout)
        self._last_request_at = time.monotonic()

        if response.status_code in (403, 429):
            raise RateLimitError(
                f"HKEX Daily Quotations returned HTTP {response.status_code} for {url}"
            )
        if response.status_code == 404:
            LOG.info("HKEX quotation unavailable (404): %s", url)
            return None
        response.raise_for_status()

        raw_bytes = response.content
        raw_html = raw_bytes.decode("iso-8859-1", errors="replace")
        if "QUOTATIONS" not in raw_html.upper():
            LOG.warning("HKEX quotation response missing QUOTATIONS section: %s", url)
            return None

        new_sha = hashlib.sha256(raw_bytes).hexdigest()
        archive_dir.mkdir(parents=True, exist_ok=True)
        supersedes: str | None = None
        target_path = archive_path
        target_meta_path = meta_path
        retrieved_dt = datetime.now(timezone.utc)
        if latest_path is not None:
            existing_sha = hashlib.sha256(latest_path.read_bytes()).hexdigest()
            if existing_sha == new_sha:
                # Identical bytes to latest version: leave archive untouched.
                return parse_daily_quotation_html(
                    raw_html, trade_date, board, raw_file_path=str(latest_path)
                )
            # Revised upstream response: keep all prior versions immutable and append
            # a UTC-timestamped sibling so lexicographic order matches chronology.
            stamp = retrieved_dt.strftime("%Y%m%dT%H%M%S%fZ")
            versioned_name = f"{archive_path.stem}__{stamp}__{new_sha[:12]}{archive_path.suffix}"
            target_path = archive_dir / versioned_name
            target_meta_path = archive_dir / f"{versioned_name}.meta.json"
            supersedes = latest_path.name

        def _atomic_write_bytes(dest: Path, data: bytes) -> None:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, dest)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

        _atomic_write_bytes(target_path, raw_bytes)
        meta: dict[str, object] = {
            "source_url": url,
            "board": "GEM" if board.lower() == "gem" else "Main Board",
            "trade_date": trade_date.isoformat(),
            "filename": target_path.name,
            "sha256": new_sha,
            "encoding_assumed": "iso-8859-1",
            "retrieved_at": retrieved_dt.isoformat(),
            "bytes": len(raw_bytes),
        }
        if supersedes is not None:
            meta["supersedes"] = supersedes
        _atomic_write_bytes(target_meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        return parse_daily_quotation_html(
            raw_html, trade_date, board, raw_file_path=str(target_path)
        )
