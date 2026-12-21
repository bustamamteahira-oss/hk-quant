from __future__ import annotations

from io import BytesIO
import re

import pandas as pd
import requests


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
            rows = []
            for raw_code, raw_name in zip(frame.iloc[:, code_index], frame.iloc[:, name_index]):
                match = re.search(r"\d{1,5}", str(raw_code))
                if not match:
                    continue
                name = "" if pd.isna(raw_name) else str(raw_name).strip()
                rows.append({"代码": match.group(0), "名称": name})
            if rows:
                return pd.DataFrame(rows).drop_duplicates("代码", keep="last")

        raise ValueError(
            "HKEX List of Securities workbook did not contain recognizable "
            "'Stock Code' and 'Name of Securities' columns"
        )
