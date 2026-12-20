"""Analytics for MT5 tick DataFrames. All timestamps are derived from time_msc in UTC."""

from array import array
from collections.abc import Iterator
from datetime import timedelta
from decimal import Decimal
from math import isfinite
from typing import Literal

import pandas as pd

type Price = Literal["bid", "ask", "mid", "last"]

# MT5 TICK_FLAG_LAST, VOLUME, BUY and SELL. BID/ASK updates can carry stale trades.
_TRADE_FLAGS = 8 | 16 | 32 | 64


def _duration(value: str | timedelta) -> pd.Timedelta:
    if not isinstance(value, (str, timedelta)):
        raise TypeError("Expected a fixed pandas duration")
    duration = pd.Timedelta(value)
    if pd.isna(duration) or duration < pd.Timedelta(milliseconds=1):
        raise ValueError("timeframe must be at least one millisecond")
    return duration


def _positive(value: float, name: str) -> Decimal:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return Decimal(str(value))


def _step(points: float, point_size: float) -> Decimal:
    # Preserve exact decimal boundaries, e.g. 1.003 - 1.000 for three 0.001 points.
    step = _positive(points, "points") * _positive(point_size, "point_size")
    if not 0 < float(step) < float("inf"):
        raise ValueError("points * point_size must be finite and positive")
    return step


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame of ticks")
    if name not in frame:
        if len(frame):
            raise ValueError(f"Missing tick column: {name}")
        return pd.Series(index=frame.index, dtype="float64")
    return pd.to_numeric(frame[name], errors="coerce")


def _times(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(
        _column(frame, "time_msc"), unit="ms", utc=True, errors="coerce"
    ).rename("time")


def _valid(frame: pd.DataFrame, column: str) -> pd.Series:
    values = _column(frame, column)
    return values.where((values > 0) & (values < float("inf")))


def _prices(frame: pd.DataFrame, price: Price) -> pd.Series:
    if price == "mid":
        return (_valid(frame, "bid") + _valid(frame, "ask")) / 2
    if price not in ("bid", "ask", "last"):
        raise ValueError("price must be bid, ask, mid or last")
    return _valid(frame, price)


def _ohlcv(rows: pd.DataFrame, groups: str | pd.Index) -> pd.DataFrame:
    return (
        rows.groupby(groups)
        .agg(
            time=("time", "first"),
            open=("price", "first"),
            high=("price", "max"),
            low=("price", "min"),
            close=("price", "last"),
            volume=("volume", "sum") if "volume" in rows else ("price", "size"),
        )
        .set_index("time")
    )


def candles(ticks: pd.DataFrame, timeframe: str, price: Price = "bid") -> pd.DataFrame:
    """OHLC and valid tick count per nonempty UTC bucket, indexed by bucket start."""
    duration = _duration(timeframe)
    rows = _ordered(ticks, price)
    rows["time"] = rows["time"].dt.floor(duration)
    return _ohlcv(rows, "time")


def spread_stats(
    ticks: pd.DataFrame, group_by: str | timedelta | None = None
) -> pd.DataFrame:
    """Summarize ask - bid for finite quotes with 0 < bid <= ask, in price units.

    None gives one overall row. A fixed duration (e.g. '1D', '1h') groups by UTC
    bucket start. 'session' pools days into fixed, non-overlapping UTC sessions:
    asia [00:00, 08:00), europe [08:00, 16:00), america [16:00, 24:00), no DST.
    Only observed groups are returned. Percentiles use linear interpolation.
    """
    bid, ask = _valid(ticks, "bid"), _valid(ticks, "ask")
    valid = ask >= bid
    spread = ask[valid] - bid[valid]
    if group_by is None:
        groups = pd.Series(0, index=spread.index, dtype="int64")
    else:
        times = _times(ticks)[valid]
        if group_by == "session":
            groups = pd.cut(
                times.dt.hour,
                bins=[0, 8, 16, 24],
                labels=["asia", "europe", "america"],
                right=False,
            ).rename("session")
        else:
            groups = times.dt.floor(_duration(group_by))
    grouped = spread.groupby(groups, observed=True)
    stats = grouped.agg(["count", "min", "max", "mean", "median"])
    stats["p95"] = grouped.quantile(0.95)
    stats["p99"] = grouped.quantile(0.99)
    return stats


def tick_activity(ticks: pd.DataFrame, timeframe: str = "1h") -> pd.Series:
    """Count all timestamped ticks, regardless of price, in nonempty UTC buckets."""
    buckets = _times(ticks).dt.floor(_duration(timeframe))
    return buckets.groupby(buckets).size().rename("count")


def _trade_volume(frame: pd.DataFrame) -> pd.Series:
    amount = pd.Series(index=frame.index, dtype="float64")
    if "flags" not in frame:
        return amount
    flags = _column(frame, "flags")
    valid = flags.between(0, 2**32 - 1) & (flags % 1 == 0)
    trades = (flags.where(valid, 0).astype("uint32") & _TRADE_FLAGS) != 0
    if "volume" in frame:
        units = _valid(frame, "volume")
        amount = units.where((units % 1 == 0) & (units <= 2**64 - 1))
    if "volume_real" in frame:
        amount = _valid(frame, "volume_real").fillna(amount)
    return amount.where(trades)


def _chronological(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.dropna()
    if not rows["time"].is_monotonic_increasing:
        rows = rows.sort_values("time", kind="stable")
    return rows


def _ordered(
    frame: pd.DataFrame, price: Price, *, trades: bool = False
) -> pd.DataFrame:
    rows = pd.DataFrame({"time": _times(frame), "price": _prices(frame, price)})
    if trades:
        rows["volume"] = _trade_volume(frame)
    return _chronological(rows)


def _point_rows(
    frame: pd.DataFrame, price: Price
) -> tuple[pd.DataFrame, Iterator[Decimal]]:
    """Stream decimal prices for threshold comparisons without a Decimal column."""
    if price != "mid":
        rows = _ordered(frame, price)
        return rows, (Decimal(str(value)) for value in rows["price"])

    # Averaging floats first can push a move exactly at the threshold below it.
    rows = _chronological(
        pd.DataFrame(
            {
                "time": _times(frame),
                "bid": _valid(frame, "bid"),
                "ask": _valid(frame, "ask"),
            }
        )
    )
    quotes = zip(rows.pop("bid"), rows.pop("ask"), strict=True)
    return rows, ((Decimal(str(b)) + Decimal(str(a))) / 2 for b, a in quotes)


def tick_bars(frame: pd.DataFrame, ticks: int, price: Price = "bid") -> pd.DataFrame:
    """Group consecutive valid ticks, including a partial final bar, by first time."""
    if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks <= 0:
        raise ValueError("ticks must be a positive integer")
    rows = _ordered(frame, price)
    return _ohlcv(rows, pd.RangeIndex(len(rows)) // ticks)


def range_bars(
    frame: pd.DataFrame, points: float, point_size: float, price: Price = "bid"
) -> pd.DataFrame:
    """Close when high - low reaches the requested range, including the crossing tick.

    Index by first tick, count valid ticks as volume and keep the partial final bar.
    """
    step = _step(points, point_size)
    rows, prices = _point_rows(frame, price)
    groups = []
    mids = array("d")
    group = 0
    low, high = Decimal("Infinity"), Decimal(0)
    for current in prices:
        groups.append(group)
        if price == "mid":
            mids.append(float(current))
        low, high = min(low, current), max(high, current)
        if high - low >= step:
            group += 1
            low, high = Decimal("Infinity"), Decimal(0)
    if price == "mid":
        rows["price"] = mids
    return _ohlcv(rows, pd.Index(groups, dtype="int64"))


def volume_bars(
    frame: pd.DataFrame, volume: float, price: Price = "last"
) -> pd.DataFrame:
    """Accumulate whole trades until volume is reached; keep overshoot and final tail.

    Require a valid selected price and at least one MT5 LAST/VOLUME/BUY/SELL flag.
    Per trade prefer finite positive volume_real, else positive integer volume.
    Without trade flags or usable size there is no trade, never a unit substitute.
    The index is the first trade time and volume is the actual sum, not tick count.
    """
    target = _positive(volume, "volume")
    rows = _ordered(frame, price, trades=True)
    groups = []
    group = 0
    total = Decimal(0)
    for amount in rows["volume"]:
        groups.append(group)
        total += Decimal(str(amount))
        if total >= target:
            group += 1
            total = Decimal(0)
    return _ohlcv(rows, pd.Index(groups, dtype="int64"))


def renko(
    frame: pd.DataFrame, points: float, point_size: float, price: Price = "bid"
) -> pd.DataFrame:
    """Emit full, wickless bricks from the first valid price, reversing by one brick.

    Index by triggering tick. For a jump, only the first brick gets the accumulated
    tick count (including the anchor); further bricks at that tick get zero.
    """
    step = _step(points, point_size)
    rows, prices = _point_rows(frame, price)
    bricks = []
    anchor = None
    count = 0
    for time, current in zip(rows["time"], prices, strict=True):
        if anchor is None:
            anchor = current
        count += 1
        delta = current - anchor
        if abs(delta) < step:
            continue
        move = step if delta > 0 else -step
        for _ in range(int(abs(delta) // step)):
            opening = float(anchor)
            anchor += move
            close = float(anchor)
            bricks.append(
                (time, opening, max(opening, close), min(opening, close), close, count)
            )
            count = 0
    if not bricks:
        return _ohlcv(rows.iloc[:0].assign(price=0.0), "time")
    return pd.DataFrame(
        bricks, columns=["time", "open", "high", "low", "close", "volume"]
    ).set_index("time")
