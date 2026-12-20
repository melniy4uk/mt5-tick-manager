import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from mt5_tick_manager import DataFetchError, TickConfig, TickManager, ValidationError

START = datetime(2025, 2, 3, 10, tzinfo=UTC)
FIELDS = ["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]


def bar(minutes):
    return {
        "time": int(START.timestamp()) + minutes * 60,
        "open": 1.2,
        "high": 1.4,
        "low": 1.1,
        "close": 1.3,
        "tick_volume": 10,
        "spread": 2,
        "real_volume": 3,
    }


@pytest.fixture
def mt5(monkeypatch):
    terminal = Mock(TIMEFRAME_M5=5, TIMEFRAME_H1=16385, TIMEFRAME_MN1=49153)
    terminal.account_info.return_value = SimpleNamespace(company="Demo", server="Test")
    terminal.symbol_info.return_value = SimpleNamespace(point=0.00001, digits=5)
    monkeypatch.setitem(sys.modules, "MetaTrader5", terminal)
    return terminal


def test_native_range_filters_sorts_and_preserves_volumes(mt5, tmp_path):
    mt5.copy_rates_range.return_value = pd.DataFrame(
        [bar(10), bar(5), bar(0), bar(-5)]
    ).to_records(index=False)
    m = TickManager(tmp_path)
    bars = m.get_candles("EURUSD", "5min", "3.2.2025 13:00+03:00", "3.2.2025 10:10")
    mt5.copy_rates_range.assert_called_once_with(
        "EURUSD", 5, START, START.replace(minute=10)
    )
    assert list(bars.columns) == FIELDS
    assert bars.index.name == "time"
    assert list(bars.index) == [START, START.replace(minute=5)]
    assert bars.iloc[0].tolist() == [1.2, 1.4, 1.1, 1.3, 10, 2, 3]
    mt5.shutdown.assert_called_once()
    mt5.copy_ticks_range.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "period,code,options,pos,n",
    [
        ("1h", 16385, {}, 1, 100),
        ("MN1", 49153, {"count": 3}, 1, 3),
        ("M5", 5, {"include_current": True, "count": 1}, 0, 1),
    ],
)
def test_positional_candles(mt5, tmp_path, period, code, options, pos, n):
    mt5.copy_rates_from_pos.return_value = [bar(0)]
    assert len(TickManager(tmp_path).get_candles("A", period, **options)) == 1
    mt5.copy_rates_from_pos.assert_called_once_with("A", code, pos, n)


def test_native_candles_do_not_consult_local_symbol_directories(mt5, tmp_path):
    (tmp_path / "EURUSD").mkdir()
    mt5.copy_rates_from_pos.return_value = [bar(0)]
    assert len(TickManager(tmp_path).get_candles("eurusd", "M5", count=1)) == 1
    mt5.copy_rates_from_pos.assert_called_once_with("eurusd", 5, 1, 1)


def test_native_empty_retry_and_failure(mt5, tmp_path):
    manager = TickManager(tmp_path, config=TickConfig(retries=1, retry_delay=0))
    mt5.copy_rates_from_pos.side_effect = [None, [], None]
    mt5.last_error.side_effect = [(-10005, "timeout"), (1, "success"), (-1, "offline")]
    result = manager.get_candles("A", "5m")
    assert result.empty and list(result.columns) == FIELDS
    assert isinstance(result.index, pd.DatetimeIndex) and str(result.index.tz) == "UTC"
    with pytest.raises(DataFetchError, match="offline"):
        manager.get_candles("A", "M5")
    assert mt5.shutdown.call_count == 2


@pytest.mark.parametrize(
    "options",
    [
        {"count": 0},
        {"count": True},
        {"end": "3.2.2025"},
        {"start": "3.2.2025", "count": 5},
        {"start": "3.2.2025", "include_current": True},
    ],
)
def test_invalid_request_does_not_open_terminal(mt5, tmp_path, options):
    m = TickManager(tmp_path)
    with pytest.raises(ValidationError):
        m.get_candles("A", "H1", **options)
    with pytest.raises(ValidationError):
        m.get_candles("A", "7min")
    mt5.initialize.assert_not_called()
