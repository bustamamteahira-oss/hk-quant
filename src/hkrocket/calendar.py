from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from functools import lru_cache

import pandas as pd

LOG = logging.getLogger(__name__)
EXCHANGE_CODE = "XHKG"
AUTH_SOURCE = "exchange_calendars:XHKG"
APPROX_SOURCE = "approx_mon_fri"


@lru_cache(maxsize=1)
def _load_xhkg_calendar():
    import exchange_calendars as xcals

    return xcals.get_calendar(EXCHANGE_CODE)


@lru_cache(maxsize=1)
def get_hkex_calendar() -> "HKEXCalendar":
    """Return a cached singleton HKEXCalendar instance."""
    return HKEXCalendar()


class HKEXCalendar:
    """HKEX (XHKG) trading calendar with explicit horizon provenance.

    Uses ``exchange_calendars`` for dates covered by ``XHKG`` (authoritative
    exchange holidays). Dates outside the library's built-in horizon can either
    raise ``ValueError`` (when ``allow_approx=False``) or fall back to a clearly
    flagged Mon-Fri approximation (``calendar_source='approx_mon_fri'``,
    ``is_approximate=True``) with a warning logged. Approximated dates must NOT
    be treated as authoritative HKEX holiday calendars.
    """

    def __init__(self, calendar=None) -> None:
        self._cal = calendar if calendar is not None else _load_xhkg_calendar()
        self._first_session: date = self._cal.first_session.date()
        self._last_session: date = self._cal.last_session.date()
        self._all_sessions: list[date] = [ts.date() for ts in self._cal.sessions]
        self._session_set: set[date] = set(self._all_sessions)
        self._session_to_index: dict[date, int] = {
            d: i for i, d in enumerate(self._all_sessions)
        }
        self._warned_approx_ranges: set[tuple[date, date]] = set()

    @property
    def exchange(self) -> str:
        return EXCHANGE_CODE

    @property
    def first_session(self) -> date:
        return self._first_session

    @property
    def last_session(self) -> date:
        return self._last_session

    def is_authoritative_date(self, day: date) -> bool:
        return self._first_session <= day <= self._last_session

    def is_authoritative_range(self, start_date: date, end_date: date) -> bool:
        if end_date < start_date:
            return True
        return self._first_session <= start_date and end_date <= self._last_session

    def calendar_source_for_date(self, day: date) -> str:
        return AUTH_SOURCE if self.is_authoritative_date(day) else APPROX_SOURCE

    def _check_horizon(self, start_date: date, end_date: date, *, allow_approx: bool) -> None:
        if self.is_authoritative_range(start_date, end_date):
            return
        msg = (
            f"Date range {start_date}..{end_date} extends outside authoritative "
            f"exchange_calendars XHKG horizon ({self._first_session}..{self._last_session})"
        )
        if not allow_approx:
            raise ValueError(msg)
        key = (start_date, end_date)
        if key not in self._warned_approx_ranges:
            self._warned_approx_ranges.add(key)
            LOG.warning("%s; using approximate Mon-Fri fallback (is_approximate=True).", msg)

    def _global_session_index(self, day: date) -> int:
        if day in self._session_to_index:
            return self._session_to_index[day]
        if self.is_authoritative_date(day):
            raise ValueError(f"{day} is not an XHKG trading session")
        if day.weekday() >= 5:
            raise ValueError(f"{day} is a weekend and not a trading session")
        if day < self._first_session:
            return -len(pd.bdate_range(day, self._first_session - timedelta(days=1)))
        return len(self._all_sessions) - 1 + len(
            pd.bdate_range(self._last_session + timedelta(days=1), day)
        )

    def global_session_index(self, day: date, *, allow_approx: bool = True) -> int:
        """Return a stable, monotonic session index independent of query range."""
        if not self.is_authoritative_date(day):
            self._check_horizon(day, day, allow_approx=allow_approx)
        return self._global_session_index(day)

    def _neighbor_prev(self, first_day: date, *, allow_approx: bool) -> date | None:
        if first_day in self._session_to_index:
            idx = self._session_to_index[first_day]
            if idx > 0:
                return self._all_sessions[idx - 1]
            # At exact authoritative horizon edge, return None rather than guessing a holiday.
            return None
        if not allow_approx:
            return None
        prev_day = first_day - timedelta(days=1)
        while prev_day.weekday() >= 5:
            prev_day -= timedelta(days=1)
        if prev_day in self._session_to_index:
            return prev_day
        return prev_day if not self.is_authoritative_date(prev_day) else None

    def _neighbor_next(self, last_day: date, *, allow_approx: bool) -> date | None:
        if last_day in self._session_to_index:
            idx = self._session_to_index[last_day]
            if idx + 1 < len(self._all_sessions):
                return self._all_sessions[idx + 1]
            # At exact authoritative horizon edge, return None rather than guessing a holiday.
            return None
        if not allow_approx:
            return None
        next_day = last_day + timedelta(days=1)
        while next_day.weekday() >= 5:
            next_day += timedelta(days=1)
        if next_day in self._session_to_index:
            return next_day
        return next_day if not self.is_authoritative_date(next_day) else None

    def sessions_in_range(
        self, start_date: date, end_date: date, *, allow_approx: bool = True
    ) -> list[date]:
        if end_date < start_date:
            return []
        self._check_horizon(start_date, end_date, allow_approx=allow_approx)
        sessions: list[date] = []

        if start_date < self._first_session:
            pre_end = min(end_date, self._first_session - timedelta(days=1))
            sessions.extend(d.date() for d in pd.bdate_range(start_date, pre_end))

        mid_start = max(start_date, self._first_session)
        mid_end = min(end_date, self._last_session)
        if mid_start <= mid_end:
            lo = bisect_left(self._all_sessions, mid_start)
            hi = bisect_right(self._all_sessions, mid_end)
            sessions.extend(self._all_sessions[lo:hi])

        if end_date > self._last_session:
            post_start = max(start_date, self._last_session + timedelta(days=1))
            sessions.extend(d.date() for d in pd.bdate_range(post_start, end_date))

        return sessions

    def is_session(self, day: date, *, allow_approx: bool = True) -> bool:
        if self.is_authoritative_date(day):
            return day in self._session_set
        self._check_horizon(day, day, allow_approx=allow_approx)
        return day.weekday() < 5

    def session_distance(
        self, d1: date, d2: date, *, allow_approx: bool = True
    ) -> int:
        """Count HKEX sessions ``s`` such that ``d1 < s <= d2``.

        Returns 0 when ``d1 == d2`` and negative values when ``d2 < d1``.
        Adjacent trading sessions (for example Friday to Monday or across
        Lunar New Year holidays) have distance 1.
        """
        if d1 == d2:
            return 0
        if d2 < d1:
            return -self.session_distance(d2, d1, allow_approx=allow_approx)

        if self._first_session <= d1 and d2 <= self._last_session:
            return bisect_right(self._all_sessions, d2) - bisect_right(
                self._all_sessions, d1
            )

        sessions = self.sessions_in_range(
            d1 + timedelta(days=1), d2, allow_approx=allow_approx
        )
        return len(sessions)

    def build_calendar_frame(
        self, start_date: date, end_date: date, *, allow_approx: bool = True
    ) -> pd.DataFrame:
        sessions = self.sessions_in_range(start_date, end_date, allow_approx=allow_approx)
        if not sessions:
            return pd.DataFrame(
                columns=[
                    "exchange",
                    "trade_date",
                    "session_index",
                    "prev_trade_date",
                    "next_trade_date",
                    "calendar_source",
                    "is_approximate",
                ]
            )
        n = len(sessions)
        indices = [self._global_session_index(d) for d in sessions]
        prev_first = self._neighbor_prev(sessions[0], allow_approx=allow_approx)
        next_last = self._neighbor_next(sessions[-1], allow_approx=allow_approx)
        sources = [self.calendar_source_for_date(d) for d in sessions]
        approx_flags = [not self.is_authoritative_date(d) for d in sessions]
        return pd.DataFrame(
            {
                "exchange": [EXCHANGE_CODE] * n,
                "trade_date": sessions,
                "session_index": indices,
                "prev_trade_date": [prev_first, *sessions[:-1]],
                "next_trade_date": [*sessions[1:], next_last],
                "calendar_source": sources,
                "is_approximate": approx_flags,
            }
        )
