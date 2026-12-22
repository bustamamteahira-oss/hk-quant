from __future__ import annotations

from bisect import bisect_right
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

EXCHANGE_CODE = "XHKG"


@lru_cache(maxsize=1)
def _load_xhkg_calendar():
    import exchange_calendars as xcals

    return xcals.get_calendar(EXCHANGE_CODE)


class HKEXCalendar:
    """Authoritative HKEX (XHKG) trading calendar with safe horizon extension.

    Uses ``exchange_calendars`` for dates covered by ``XHKG``. Dates outside
    the library's built-in horizon (such as pre-coverage archives or synthetic
    future test dates) fall back to Mon-Fri business days so callers never crash.
    """

    def __init__(self, calendar=None) -> None:
        self._cal = calendar if calendar is not None else _load_xhkg_calendar()
        self._first_session: date = self._cal.first_session.date()
        self._last_session: date = self._cal.last_session.date()
        self._all_sessions: list[date] = [ts.date() for ts in self._cal.sessions]
        self._session_set: set[date] = set(self._all_sessions)

    @property
    def exchange(self) -> str:
        return EXCHANGE_CODE

    @property
    def first_session(self) -> date:
        return self._first_session

    @property
    def last_session(self) -> date:
        return self._last_session

    def sessions_in_range(self, start_date: date, end_date: date) -> list[date]:
        if end_date < start_date:
            return []
        sessions: list[date] = []

        if start_date < self._first_session:
            pre_end = min(end_date, self._first_session - timedelta(days=1))
            sessions.extend(d.date() for d in pd.bdate_range(start_date, pre_end))

        mid_start = max(start_date, self._first_session)
        mid_end = min(end_date, self._last_session)
        if mid_start <= mid_end:
            idx = self._cal.sessions_in_range(
                pd.Timestamp(mid_start), pd.Timestamp(mid_end)
            )
            sessions.extend(ts.date() for ts in idx)

        if end_date > self._last_session:
            post_start = max(start_date, self._last_session + timedelta(days=1))
            sessions.extend(d.date() for d in pd.bdate_range(post_start, end_date))

        return sessions

    def is_session(self, day: date) -> bool:
        if self._first_session <= day <= self._last_session:
            return day in self._session_set
        return day.weekday() < 5

    def session_distance(self, d1: date, d2: date) -> int:
        """Count HKEX sessions ``s`` such that ``d1 < s <= d2``.

        Returns 0 when ``d1 == d2`` and negative values when ``d2 < d1``.
        Adjacent trading sessions (for example Friday to Monday or across
        Lunar New Year holidays) have distance 1.
        """
        if d1 == d2:
            return 0
        if d2 < d1:
            return -self.session_distance(d2, d1)

        if self._first_session <= d1 and d2 <= self._last_session:
            return bisect_right(self._all_sessions, d2) - bisect_right(
                self._all_sessions, d1
            )

        sessions = self.sessions_in_range(d1 + timedelta(days=1), d2)
        return len(sessions)

    def build_calendar_frame(self, start_date: date, end_date: date) -> pd.DataFrame:
        sessions = self.sessions_in_range(start_date, end_date)
        if not sessions:
            return pd.DataFrame(
                columns=[
                    "exchange",
                    "trade_date",
                    "session_index",
                    "prev_trade_date",
                    "next_trade_date",
                ]
            )
        n = len(sessions)
        return pd.DataFrame(
            {
                "exchange": [EXCHANGE_CODE] * n,
                "trade_date": sessions,
                "session_index": list(range(n)),
                "prev_trade_date": [None, *sessions[:-1]],
                "next_trade_date": [*sessions[1:], None],
            }
        )
