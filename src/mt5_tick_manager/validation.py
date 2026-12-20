import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import Literal

import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype

from .dates import Interval, Timestamp, merge_intervals, missing_intervals, utc
from .storage import TICK_TYPES, ParquetTickStorage, _open_parquet, coverage

logger = logging.getLogger(__name__)

_PRICES = ["bid", "ask", "last"]
_PRICE_EPS = 1e-15  # Allow for roundoff when subtracting two float64 prices.
type Calendar = Literal["forex"] | Callable[[pd.Timestamp], bool]


@dataclass(frozen=True)
class ValidationIssue:
    file: Path
    code: str
    count: int
    detail: str


class ValidationReport(list[ValidationIssue]):
    def __init__(self, symbol: str) -> None:
        super().__init__()
        self.symbol = symbol
        self.start: pd.Timestamp | None = None
        self.end: pd.Timestamp | None = None
        self.tick_count = 0
        self.first_tick: pd.Timestamp | None = None
        self.last_tick: pd.Timestamp | None = None
        self.covered_intervals: tuple[Interval, ...] = ()
        self.missing_intervals: tuple[Interval, ...] = ()
        self.gaps: list[Interval] = []
        self.edge_gaps: list[Interval] = []

    @property
    def status(self) -> str:
        codes = {issue.code for issue in self}
        if codes & {"read_error", "schema", "coverage"}:
            return "CORRUPTED"
        if codes - {"gap", "edge_gap"}:
            return "INVALID_DATA"
        if codes:
            return "POSSIBLE_GAP"
        if self.start is not None and self.start == self.end:
            return "EMPTY"
        if not self.covered_intervals or self.missing_intervals:
            return "NOT_SYNCED"
        return "OK" if self.tick_count else "EMPTY"

    @property
    def summary(self) -> str:
        return (
            f"{self.symbol}: {self.status}, {self.tick_count} ticks, "
            f"[{self.start}, {self.end}), "
            f"{len(self.missing_intervals)} uncovered intervals, "
            f"{len(self.gaps)} gaps, {len(self.edge_gaps)} edge gaps, "
            f"{len(self)} findings"
        )

    def __str__(self) -> str:
        details = [
            f"{issue.file.name}: {issue.code} ({issue.count}) — {issue.detail}"
            for issue in self
        ]
        return "\n".join([self.summary, *details])

    def _add(self, path: Path, code: str, detail: str, count: int = 1) -> None:
        if count:
            self.append(ValidationIssue(path, code, int(count), detail))
            logger.warning("%s %s (%d): %s", path, code, count, detail)


def _duration(name: str, value: str | timedelta) -> pd.Timedelta:
    duration = pd.Timedelta(value) if isinstance(value, (str, timedelta)) else pd.NaT
    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError(f"{name} must be positive")
    return duration


def _forex_time(stamp: pd.Timestamp) -> timedelta:
    # Each trading week starts on Sunday at 22:00 UTC and lasts five days.
    weeks, offset = divmod(
        stamp - pd.Timestamp("1970-01-04 22:00", tz="UTC"), timedelta(weeks=1)
    )
    return weeks * timedelta(days=5) + min(offset, timedelta(days=5))


def _is_gap(
    left: pd.Timestamp, right: pd.Timestamp, limit: timedelta, calendar: Calendar | None
) -> bool:
    if right - left <= limit:
        return False
    if calendar is None:
        return True
    if calendar == "forex":
        return _forex_time(right) - _forex_time(left) > limit
    # Sample custom sessions at UTC minute boundaries, including partial minutes.
    while left < right:
        stop = min(left.floor("min") + timedelta(minutes=1), right)
        if calendar(left):
            limit -= stop - left
            if limit < timedelta(0):
                return True
        left = stop
    return False


def _check_ticks(
    frame: pd.DataFrame,
    path: Path,
    report: ValidationReport,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    max_spread: float | None,
    duplicate_threshold: int | None,
    digits: int | None,
) -> pd.DataFrame | None:
    add = partial(report._add, path)
    invalid = []
    for column, dtype in TICK_TYPES.items():
        check = is_float_dtype if dtype.startswith("float") else is_integer_dtype
        if column not in frame or not check(frame[column].dtype):
            invalid.append(column)
    if invalid:
        add("schema", "Missing or incorrectly typed: " + ", ".join(invalid))
    if "time_msc" in invalid:
        if start is end is None:
            report.tick_count += len(frame)
        return None

    times = pd.to_datetime(frame["time_msc"], unit="ms", utc=True, errors="coerce")
    frame = frame.set_index(times.rename(None))
    if start is not None:
        frame = frame[frame.index >= start]
    if end is not None:
        frame = frame[frame.index < end]
    report.tick_count += len(frame)
    if frame.empty:
        return frame
    if not invalid:
        values = frame[list(TICK_TYPES)]
        bad = values.isna() | (values < 0) | (values == math.inf)
        add("values", "Null, negative or infinite value", bad.any(axis=1).sum())
        bid, ask = frame["bid"], frame["ask"]
        add("spread", "Bid exceeds ask", ((ask > 0) & (bid > ask)).sum())
        prices = frame[_PRICES]
        add("price", "No positive price", (prices == 0).all(axis=1).sum())
        if max_spread is not None:
            wide = (bid > 0) & (ask - bid > max_spread + ask * _PRICE_EPS)
            add("wide_spread", f"Spread exceeds {max_spread}", wide.sum())
        if duplicate_threshold is not None:
            repeated = values[values["time_msc"].duplicated(keep=False)]
            copies = repeated.groupby(list(TICK_TYPES), dropna=False, sort=False).size()
            extra = (copies - duplicate_threshold).clip(lower=0).sum()
            add("duplicate", f"More than {duplicate_threshold} identical ticks", extra)
        if digits is not None:
            excess = (prices - prices.round(digits)).abs() > prices.abs() * _PRICE_EPS
            add(
                "precision",
                f"More than {digits} decimal places",
                excess.any(axis=1).sum(),
            )
    if "time" not in invalid:
        mismatch = frame["time"] != frame["time_msc"] // 1000
        add("timestamp", "time disagrees with time_msc", mismatch.sum())
    month = pd.Timestamp(path.stem, tz="UTC")
    inside = (frame.index >= month) & (frame.index < month + pd.offsets.MonthBegin())
    add("month", "Invalid or outside file month", int((~inside).sum()))
    frame = frame[inside]
    if not frame.index.is_monotonic_increasing:
        unordered = frame.index[1:] < frame.index[:-1]
        add("order", "Timestamps out of order", int(unordered.sum()))
        frame = frame.sort_index(kind="stable")
    if not frame.empty:
        if report.first_tick is None:
            report.first_tick = frame.index[0]
        report.last_tick = frame.index[-1]
    return frame


@dataclass
class _Run:
    """Only carry state across adjoining pieces of the same requested interval."""

    start: pd.Timestamp
    end: pd.Timestamp
    covered: bool
    path: Path
    last: pd.Timestamp | None = None
    prices: pd.Series | None = None
    since: pd.Timestamp | None = None

    def check_changes(
        self,
        frame: pd.DataFrame,
        report: ValidationReport,
        max_jump: float | None,
        stale: timedelta | None,
    ) -> None:
        add = partial(report._add, self.path)
        prices = frame[_PRICES]
        previous = prices.shift()
        if self.prices is not None:
            previous.iloc[0] = self.prices
        if max_jump is not None:
            limit = max_jump + (prices + previous) * _PRICE_EPS
            jumps = (prices > 0) & (previous > 0) & ((prices - previous).abs() > limit)
            add("jump", f"Price change exceeds {max_jump}", jumps.any(axis=1).sum())
        if stale is not None:
            times = frame.index.to_series()
            starts = (
                times.where(prices.ne(previous).any(axis=1))
                .ffill()
                .fillna(self.since or times.iloc[0])
            )
            self.since = starts.iloc[-1]
            count = (times - starts >= stale).sum()
            add("stale", f"Prices unchanged for at least {stale}", count)
        self.prices = prices.iloc[-1].copy()


def validate_history(
    storage: ParquetTickStorage,
    symbol: str,
    gap_threshold: str | timedelta = "1h",
    *,
    calendar: Calendar | None = None,
    max_spread: float | None = None,
    max_jump: float | None = None,
    stale_after: str | timedelta | None = None,
    duplicate_threshold: int | None = None,
    digits: int | None = None,
    start: Timestamp | None = None,
    end: Timestamp | None = None,
) -> ValidationReport:
    """Inspect local ticks and requested coverage in [start, end), without writing."""
    threshold = _duration("gap_threshold", gap_threshold)
    stale = _duration("stale_after", stale_after) if stale_after is not None else None
    if calendar not in (None, "forex") and not callable(calendar):
        raise ValueError("calendar must be 'forex' or a trading-time predicate")
    for name, value in (("max_spread", max_spread), ("max_jump", max_jump)):
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        ):
            raise ValueError(f"{name} must be finite and positive")
    for name, count, minimum in (
        ("duplicate_threshold", duplicate_threshold, 1),
        ("digits", digits, 0),
    ):
        if count is not None and (type(count) is not int or count < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    begin = utc(start).ceil("ms") if start is not None else None
    stop = utc(end).ceil("ms") if end is not None else None
    report = ValidationReport(symbol)
    if begin is not None and stop is not None:
        if begin > stop:
            raise ValueError("start must not be after end")
        if begin == stop:
            report.start = report.end = begin
            return report
    covered = []
    run = None

    def gaps(path: Path, candidates: Iterable[Interval], *, edge: bool = False) -> None:
        found = [(a, b) for a, b in candidates if _is_gap(a, b, threshold, calendar)]
        if found:
            (report.edge_gaps if edge else report.gaps).extend(found)
            detail = f"Possible gap: {found[0][0]} to {found[0][1]}"
            report._add(path, "edge_gap" if edge else "gap", detail, len(found))

    def finish() -> None:
        if run and run.covered and run.last is not None:
            gaps(run.path, [(run.last, run.end)], edge=True)

    for path in storage.files(symbol):
        month = pd.Timestamp(path.stem, tz="UTC")
        following = month + pd.offsets.MonthBegin()
        if (begin is not None and following <= begin) or (
            stop is not None and month >= stop
        ):
            continue
        try:
            with _open_parquet(path) as file:
                footer = file.metadata
                frame = file.read().to_pandas()
        except (OSError, ValueError, TypeError) as exc:
            report._add(path, "read_error", str(exc))
            continue
        frame = _check_ticks(
            frame, path, report, begin, stop, max_spread, duplicate_threshold, digits
        )
        try:
            intervals = coverage(path, footer)
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            report._add(path, "coverage", str(exc))
            continue

        # Legacy months have no metadata. Check their tick stream, not its edges.
        outside = 0 if frame is None else len(frame)
        for left, right in intervals or [(month, following)]:
            left, right = max(left, begin or left), min(right, stop or right)
            if left >= right:
                continue
            if intervals:
                covered.append((left, right))
            if frame is None:
                continue
            if not run or run.end != left or run.covered != bool(intervals):
                finish()
                run = _Run(left, right, bool(intervals), path)
            run.end = right
            first, after = frame.index.searchsorted([left, right])
            part = frame.iloc[first:after]
            outside -= len(part)
            if part.empty:
                continue
            run.path = path
            times = part.index.to_series()
            if run.covered and run.last is None:
                gaps(path, [(run.start, times.iloc[0])], edge=True)
            before = times.shift(fill_value=run.last)
            long = times - before > threshold
            if long.any():
                gaps(path, zip(before[long], times[long]))
            if (max_jump is not None or stale is not None) and all(
                c in part and is_float_dtype(part[c]) for c in _PRICES
            ):
                run.check_changes(part, report, max_jump, stale)
            run.last = times.iloc[-1]
        if intervals:
            report._add(
                path, "outside_coverage", "Tick outside requested intervals", outside
            )
    finish()
    merged = merge_intervals(covered)
    report.covered_intervals = tuple(merged)
    # Legacy ticks extend the inspected range without proving any coverage.
    bounds = merged.copy()
    if report.first_tick is not None and report.last_tick is not None:
        bounds.append((report.first_tick, report.last_tick + timedelta(milliseconds=1)))
    report.start = begin or min((a for a, _ in bounds), default=None)
    report.end = stop or max((b for _, b in bounds), default=None)
    if report.start is not None and report.end is not None:
        report.missing_intervals = tuple(
            missing_intervals(report.start, report.end, merged)
        )
    logger.info("Validated %s", report.summary)
    return report
