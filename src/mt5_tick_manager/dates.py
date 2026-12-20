import re
from collections.abc import Iterator
from datetime import date, timedelta

import pandas as pd

from .exceptions import ValidationError

type Timestamp = str | date
type Interval = tuple[pd.Timestamp, pd.Timestamp]


def utc(value: Timestamp) -> pd.Timestamp:
    if isinstance(value, str):
        match = re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})(.*)", value.strip())
        if match:
            day, month, year, time_part = match.groups()
            value = date(int(year), int(month), int(day)).isoformat() + time_part
    stamp = pd.to_datetime(value, utc=True)
    if not isinstance(stamp, pd.Timestamp) or pd.isna(stamp):
        raise ValidationError("Expected a valid timestamp")
    return stamp


def duration(value: str | timedelta) -> pd.Timedelta:
    if isinstance(value, str):
        value = re.sub(r"(?<=\d)d\b", "D", value)
    span = pd.Timedelta(value)
    if pd.isna(span) or span < pd.Timedelta(milliseconds=1) or span != span.floor("ms"):
        raise ValidationError("Expected a positive whole number of milliseconds")
    return span


def sync_bounds(
    start: Timestamp | None,
    end: Timestamp | None,
    period: str | None,
    now: pd.Timestamp,
) -> Interval:
    if period is not None:
        if start is not None or end is not None:
            raise ValidationError("period cannot be combined with start or end")
        years = re.fullmatch(r"([1-9]\d*)[yY]", period)
        left = now - (pd.DateOffset(years=int(years[1])) if years else duration(period))
        return left, now
    if start is None:
        raise ValidationError("Specify start or period")
    left = utc(start)
    right = utc(end) if end is not None else now
    if left > now:
        raise ValidationError("start must not be in the future")
    if left > right:
        raise ValidationError("start must not be after end")
    return left.ceil("ms"), min(right.ceil("ms"), now)


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    result = []
    for start, end in sorted(intervals):
        if result and result[-1][1] >= start:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def missing_intervals(
    start: pd.Timestamp, end: pd.Timestamp, covered: list[Interval]
) -> Iterator[Interval]:
    for left, right in covered:
        if start >= end:
            return
        if start < left:
            yield start, min(left, end)
        start = max(start, right)
    if start < end:
        yield start, end


def chunks(intervals: list[Interval], size: pd.Timedelta | None) -> Iterator[Interval]:
    for start, end in intervals:
        while start < end:
            stop = end if size is None else min(end, start + size)
            yield start, stop
            start = stop
