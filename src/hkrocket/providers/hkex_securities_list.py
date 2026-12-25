from __future__ import annotations

from io import BytesIO
import re

import pandas as pd
import requests

from .base import RateLimitError


class HKEXSecuritiesListProvider:
    """Download the official HKEX current List of Securities workbook."""

    name = "hkex_securities_list"
    url = (
        "https://www.hkex.com.hk/eng/services/trading/securities/"
        "securitieslists/ListOfSecurities.xlsx"
    )

    def __init__(self, timeout: int = 45) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": "Mozilla/5.0 hk-quant/0.2",
                "Accept": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            }
        )

    def close(self) -> None:
        self.session.close()

    @staticmethod
    def _norm(value: object) -> str:
        return "".join(character.lower() for character in str(value) if character.isalnum())

    def get_universe(self) -> pd.DataFrame:
        response = self.session.get(self.url, timeout=self.timeout)
        if response.status_code in (403, 429):
            raise RateLimitError(
                f"HKEX securities workbook returned HTTP {response.status_code}"
            )
        response.raise_for_status()
        workbook = pd.ExcelFile(BytesIO(response.content))
        for sheet_name in workbook.sheet_names:
            preview = pd.read_excel(
                workbook, sheet_name=sheet_name, header=None, nrows=20, dtype=str
            )
            header_row = None
            code_index = None
            name_index = None
            for index, row in preview.iterrows():
                normalized = [self._norm(value) for value in row.tolist()]
                code_candidates = [
                    i for i, value in enumerate(normalized)
                    if value in {"stockcode", "securitycode", "code"}
                ]
                name_candidates = [
                    i for i, value in enumerate(normalized)
                    if value in {"nameofsecurities", "nameofsecurity", "securityname"}
                ]
                if code_candidates and name_candidates:
                    header_row = int(index)
                    code_index = code_candidates[0]
                    name_index = name_candidates[0]
                    break
            if header_row is None or code_index is None or name_index is None:
                continue

            frame = pd.read_excel(
                workbook, sheet_name=sheet_name, header=header_row, dtype=str
            )
            normalized_columns = {
                self._norm(column): column for column in frame.columns
            }

            def find_column(*aliases: str):
                for alias in aliases:
                    normalized_alias = self._norm(alias)
                    if normalized_alias in normalized_columns:
                        return normalized_columns[normalized_alias]
                return None

            optional_columns = {
                "category": find_column("category", "securitycategory", "type"),
                "board": find_column("board", "listingboard", "market", "sub-category", "subcategory"),
                "board_lot": find_column("boardlot", "boardlotsize", "boardlotshares"),
                "isin": find_column("isin", "isin code"),
                "currency": find_column("currency", "tradingcurrency", "issuecurrency"),
            }

            def clean(value):
                if pd.isna(value):
                    return ""
                return str(value).strip()

            def clean_opt(value):
                text = clean(value)
                return text if text else None

            rows = []
            for row_index, (raw_code, raw_name) in enumerate(
                zip(frame.iloc[:, code_index], frame.iloc[:, name_index])
            ):
                code_value = re.sub(r"\.0+$", "", clean(raw_code))
                if not re.fullmatch(r"\d{1,5}", code_value):
                    continue
                record = {"代码": code_value, "名称": clean(raw_name)}
                for target, column in optional_columns.items():
                    value = clean_opt(frame.iloc[row_index][column]) if column is not None else None
                    if target == "board" and value:
                        board_label = value.upper()
                        if "MAIN BOARD" in board_label:
                            value = "Main Board"
                        elif "GEM" in board_label:
                            value = "GEM"
                    record[target] = value
                rows.append(record)
            if rows:
                return pd.DataFrame(rows).drop_duplicates("代码", keep="last")

        raise ValueError(
            "HKEX List of Securities workbook did not contain recognizable "
            "'Stock Code' and 'Name of Securities' columns"
        )
