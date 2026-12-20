import pandas as pd
import pytest

from mt5_tick_manager.analytics import (
    candles,
    range_bars,
    renko,
    spread_stats,
    tick_activity,
    tick_bars,
    volume_bars,
)

START = pd.Timestamp("2025-02-01", tz="UTC")
HOUR = 3_600_000
OHLCV = ["open", "high", "low", "close", "volume"]
STATS = ["count", "min", "max", "mean", "median", "p95", "p99"]


def ticks(offsets, **columns):
    start_ms = int(START.timestamp() * 1000)
    return pd.DataFrame({"time_msc": [start_ms + ms for ms in offsets], **columns})


def times(*offsets):
    return [START + pd.Timedelta(milliseconds=ms) for ms in offsets]


@pytest.mark.parametrize(
    "price,expected",
    [
        ("bid", [2, 3, 1, 1, 3]),
        ("ask", [4, 5, 3, 3, 3]),
        ("mid", [3, 4, 2, 2, 3]),
        ("last", [10, 11, 10, 11, 2]),
    ],
)
def test_candles_only_count_valid_prices_in_nonempty_buckets(price, expected):
    frame = ticks(
        [0, 0, 1, 60_000, 120_000],
        bid=[2, 3, 1, 0, 1],
        ask=[4, 5, 3, float("inf"), 2],
        last=[10, 0, 11, float("nan"), 12],
    )
    bars = candles(frame, "1min", price)
    assert bars.columns.tolist() == OHLCV
    assert bars.index.name == "time"
    assert bars.index.tolist() == times(0, 120_000)
    assert bars.iloc[0].tolist() == expected
    assert bars.iloc[1].volume == 1
    if price == "bid":
        pd.testing.assert_frame_equal(candles(frame, "1min"), bars)


def test_candles_sort_before_bucketing_preserving_same_millisecond_order():
    frame = ticks([2000, 1000, 1000, 2000], bid=[1.2, 1.1, 1.05, 1.3])
    frame.index = [1, 1, 0, 0]
    original = frame.copy()
    bars = candles(frame, "1min")
    assert bars.index.tolist() == times(0)
    assert bars.iloc[0].tolist() == [1.1, 1.3, 1.05, 1.3, 4]
    pd.testing.assert_frame_equal(frame, original)


def test_spread_stats_filter_invalid_and_crossed_quotes_but_keep_zero_spread():
    frame = ticks(
        range(9),
        bid=[10, 10, 10, 10, 0, -1, 12, None, 10],
        ask=[10, 11, 12, 15, 1, 4, 11, 10, float("inf")],
    )
    summary = spread_stats(frame)
    assert summary.columns.tolist() == STATS
    assert len(summary) == 1
    assert summary.iloc[0].tolist() == pytest.approx([4, 0, 5, 2, 1.5, 4.55, 4.91])


@pytest.mark.parametrize(
    "duration,starts,counts",
    [
        ("1D", [0, 24 * HOUR], [3, 1]),
        ("1h", [0, HOUR, 24 * HOUR], [2, 1, 1]),
    ],
)
def test_spread_stats_group_by_utc_duration(duration, starts, counts):
    frame = ticks([5, HOUR - 1, HOUR, 2 * HOUR, 24 * HOUR], bid=1, ask=[2, 3, 4, 0, 5])
    stats = spread_stats(frame, duration)
    assert stats.index.name == "time"
    assert stats.index.tolist() == times(*starts)
    assert stats["count"].tolist() == counts
    assert stats["max"].tolist()[-1] == 4


def test_sessions_pool_dates_with_half_open_utc_boundaries():
    frame = ticks(
        [8 * HOUR - 1, 8 * HOUR, 16 * HOUR - 1, 16 * HOUR, 24 * HOUR - 1, 24 * HOUR],
        bid=10,
        ask=[11, 12, 13, 14, 15, 16],
    )
    stats = spread_stats(frame, "session")
    assert stats.index.name == "session"
    assert stats.index.tolist() == ["asia", "europe", "america"]
    assert stats["count"].tolist() == [2, 2, 2]
    assert stats["mean"].tolist() == [3.5, 2.5, 4.5]
    assert spread_stats(frame.iloc[:1], "session").index.tolist() == ["asia"]


def test_activity_counts_all_ticks_even_without_prices_and_skips_empty_buckets():
    frame = ticks([2 * HOUR, 0, 0, HOUR - 1, 5 * HOUR])
    frame.loc[4, "time_msc"] = None
    activity = tick_activity(frame)
    assert activity.name == "count"
    assert activity.index.name == "time"
    assert activity.index.tolist() == times(0, 2 * HOUR)
    assert activity.tolist() == [3, 1]
    assert tick_activity(frame, "1ms").tolist() == [2, 1, 1]


def test_tick_bars_keep_same_millisecond_order_and_partial_bar_without_mutation():
    frame = ticks([3, 0, 1, 0, 2], bid=[6, 2, 0, 3, 1], ask=[8, 4, 5, 5, 3])
    frame.index = [0, 0, 1, 1, 2]
    original = frame.copy()
    bars = tick_bars(frame, 3, price="mid")
    assert bars.index.tolist() == times(0, 3)
    assert bars.values.tolist() == [[3, 4, 2, 2, 3], [7, 7, 7, 7, 1]]
    pd.testing.assert_frame_equal(frame, original)


def test_range_bars_use_full_range_and_do_not_reuse_the_crossing_tick():
    frame = ticks(range(7), bid=[1.002, 1, 0, 1.003, 1.01, 0.99, 1.1])
    bars = range_bars(frame, 3, 0.001)
    assert bars.index.tolist() == times(0, 4, 6)
    assert bars.values.tolist() == [
        [1.002, 1.003, 1, 1.003, 3],
        [1.01, 1.01, 0.99, 0.99, 2],
        [1.1, 1.1, 1.1, 1.1, 1],
    ]


def test_mid_range_closes_at_exact_threshold_and_keeps_tail():
    frame = ticks(
        [0, 1, 2],
        bid=[1.10000, 1.10010, 1.10011],
        ask=[1.10002, 1.10012, 1.10013],
    )
    bars = range_bars(frame, 10, 0.00001, price="mid")
    assert bars.index.tolist() == times(0, 2)
    assert bars.volume.tolist() == [2, 1]
    assert bars.open.tolist() == [1.10001, 1.10012]
    assert bars.close.tolist() == [1.10011, 1.10012]


def test_mid_renko_exact_threshold_reversal_and_half_point_below():
    # In time order the moves from the anchor are 9.5, 10 and 0 points.
    frame = ticks(
        [2, 0, 1, 3, 1],
        bid=[1.10010, 1.10000, 1.10009, 1.10000, 0],
        ask=[1.10012, 1.10002, 1.10012, 1.10002, 1.60000],
    )
    frame.index = [1, 1, 2, 2, 3]
    assert renko(frame.iloc[1:3], 10, 0.00001, price="mid").empty
    bars = renko(frame, 10, 0.00001, price="mid")
    assert bars.index.tolist() == times(2, 3)
    assert bars.open.tolist() == [1.10001, 1.10011]
    assert bars.close.tolist() == [1.10011, 1.10001]
    assert bars.volume.tolist() == [3, 1]


def test_volume_bars_require_trade_flags_prefer_real_and_keep_whole_trades():
    frame = ticks(
        range(10),
        last=[99, 10, 11, 98, 12, 13, 0, 14, 15, 97],
        flags=[2, 8, 16, 4, 32, 64, 8, 6 | 8, 16, 0],
        volume=[30, 10, 2, 30, 1, 2, 30, 0, 4, 30],
        volume_real=[30, 1.5, 0, 30, float("nan"), float("inf"), 30, 0, 0.25, 30],
    )
    bars = volume_bars(frame, 3)
    assert bars.index.tolist() == times(1, 4, 8)
    assert bars.values.tolist() == [
        [10, 11, 10, 11, 3.5],
        [12, 13, 12, 13, 3],
        [15, 15, 15, 15, 0.25],
    ]


def test_volume_bars_support_fractional_threshold_and_alternative_price():
    frame = ticks(range(3), ask=[10, 11, 12], flags=8 | 2, volume_real=[0.7, 0.1, 1.0])
    bars = volume_bars(frame, 0.8, price="ask")
    assert bars.index.tolist() == times(0, 2)
    assert bars["volume"].tolist() == pytest.approx([0.8, 1.0])
    frame = ticks(range(2), last=[1, 2], flags=16, volume=[2, 3])
    assert volume_bars(frame, 5).iloc[0].tolist() == [1, 2, 1, 2, 5]


@pytest.mark.parametrize(
    "fields",
    [
        {"volume": 1},
        {"flags": 8},
        {"flags": 6, "volume_real": 3},
        {"flags": 16, "volume": -1, "volume_real": float("inf")},
        {"flags": 32, "volume": 0.5, "volume_real": -1},
        {"flags": -1, "volume": 1},
        {"flags": 8.5, "volume": 1},
    ],
)
def test_volume_bars_never_invent_trade_volume(fields):
    assert volume_bars(ticks([0], last=10, **fields), 1).empty


def test_renko_emits_full_bricks_with_one_brick_reversal_and_no_double_counting():
    frame = ticks(range(6), bid=[1, 1.002, 0, 1.007, 1.003, 1.001])
    bricks = renko(frame, 3, 0.001)
    assert bricks.index.tolist() == times(3, 3, 4)
    assert bricks.values.tolist() == [
        [1, 1.003, 1, 1.003, 3],
        [1.003, 1.006, 1.003, 1.006, 0],
        [1.006, 1.006, 1.003, 1.003, 1],
    ]
    assert renko(frame.iloc[:2], 3, 0.001).empty


@pytest.mark.parametrize("empty", [True, False])
def test_no_observations_preserve_output_schema(empty):
    frame = (
        pd.DataFrame() if empty else ticks([0], bid=0, ask=0, last=0, flags=8, volume=1)
    )
    for bars in (
        candles(frame, "1h"),
        tick_bars(frame, 1),
        range_bars(frame, 2, 1),
        range_bars(frame, 2, 1, price="mid"),
        volume_bars(frame, 1),
        renko(frame, 2, 1),
        renko(frame, 2, 1, price="mid"),
    ):
        assert bars.empty and bars.columns.tolist() == OHLCV
        assert bars.index.name == "time"
        assert isinstance(bars.index, pd.DatetimeIndex)
        assert str(bars.index.tz) == "UTC"
    for group_by in (None, "1h", "session"):
        stats = spread_stats(frame, group_by)
        assert stats.empty and stats.columns.tolist() == STATS
    if empty:
        activity = tick_activity(frame)
        assert isinstance(activity.index, pd.DatetimeIndex)
        assert activity.empty and str(activity.index.tz) == "UTC"


@pytest.mark.parametrize("duration", ["bad", "NaT", "-1h", "0s", "999us"])
def test_invalid_duration(duration):
    for function in (candles, tick_activity, spread_stats):
        with pytest.raises(ValueError):
            function(pd.DataFrame(), duration)


@pytest.mark.parametrize("invalid", [True, False])
def test_invalid_duration_type(invalid):
    for function in (candles, tick_activity, spread_stats):
        with pytest.raises(TypeError, match="duration"):
            function(pd.DataFrame(), invalid)


@pytest.mark.parametrize("value", [0, -1, True, float("inf"), float("nan"), "1"])
def test_invalid_thresholds_even_without_data(value):
    frame = pd.DataFrame()
    for function in (tick_bars, volume_bars):
        with pytest.raises(ValueError):
            function(frame, value)
    for function in (range_bars, renko):
        with pytest.raises(ValueError):
            function(frame, value, 1)
        with pytest.raises(ValueError):
            function(frame, 1, value)


@pytest.mark.parametrize(
    "func, args, error",
    [(tick_bars, (1.5,), "ticks"), (candles, ("1h", "close"), "price")],
)
def test_reject_invalid_bar_parameters(func, args, error):
    with pytest.raises(ValueError, match=error):
        func(pd.DataFrame(), *args)


def test_reject_missing_required_column():
    with pytest.raises(ValueError, match="ask"):
        tick_bars(ticks([0], bid=1), 1, "mid")
    with pytest.raises(ValueError, match="time_msc"):
        tick_activity(pd.DataFrame({"bid": [1]}))
