from datetime import timedelta, date

from dateutil.relativedelta import relativedelta
import pandas as pd

from tscv.aliases import TimeInterval, DateInterval

__all__ = [
    "time_interval_factory",
    "date_interval_factory"
]


def time_interval_factory(
        start: pd.Timestamp,
        end: pd.Timestamp,
        size: pd.Timedelta
) -> list[TimeInterval]:

    if start > end:
        raise ValueError(f"Inconsistent {start=} and {end=}") # noqa

    intervals: list = []

    t: pd.Timestamp = start
    while t < end:
        intervals.append((
            t,
            t + size - pd.Timedelta("1ns")
        ))
        t += size

    return intervals


def date_interval_factory(
        start: date,
        end: date,
        offset: relativedelta
) -> list[DateInterval]:

    d_intervals: list[DateInterval] = []

    while start < end:
        d_intervals.append((
            start,
            min(start + offset - timedelta(days=1), end)
        ))
        start += offset

    return d_intervals
