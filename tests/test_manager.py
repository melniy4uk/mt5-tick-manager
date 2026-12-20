import logging
import sys
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

import pandas as pd
import pytest

from mt5_tick_manager import TickManager, configure_logging

BOUNDARY = datetime(2025, 2, 1, tzinfo=UTC)
MS = timedelta(milliseconds=1)


def ticks(offsets: list[int]) -> pd.DataFrame:
    times = [int(BOUNDARY.timestamp() * 1000) + offset for offset in offsets]
    return pd.DataFrame(
        {
            "time": [millis // 1000 for millis in times],
            "time_msc": times,
            "bid": 1.0,
            "ask": 2.0,
            "last": 0.0,
            "volume": 0,
            "flags": 2,
            "volume_real": 0.0,
        }
    )


def test_legacy_ticks_survive_empty_response_and_merge_by_millisecond(tmp_path):
    directory = tmp_path / "A"
    directory.mkdir()
    ticks([0, 1]).to_parquet(directory / "2025-02.parquet")
    source = Mock()
    source.fetch.side_effect = [pd.DataFrame(), ticks([1, 1, 2])]
    manager = TickManager(tmp_path, source=source)
    assert manager.history("A").covered_intervals == ()
    manager.sync("A", BOUNDARY, BOUNDARY + MS)
    assert manager.history("A").tick_count == 2
    manager.sync("A", BOUNDARY, BOUNDARY + 3 * MS)
    assert (
        manager.read_ticks("A")["time_msc"].tolist()
        == ticks([0, 1, 1, 2])["time_msc"].tolist()
    )
    assert manager.validate("A") == []


def test_sync_merges_coverage_and_preserves_tick_order(tmp_path):
    source = Mock()
    source.fetch.return_value = ticks([1, 0, -1, 0, 0, 2])
    source.fetch.return_value["bid"] = [1.0, 1.8, 1.5, 1.1, 1.1, 1.7]
    manager = TickManager(tmp_path, source=source)
    assert manager.sync("EURUSD", BOUNDARY, BOUNDARY + MS) == 3
    assert manager.sync("EURUSD", BOUNDARY - MS, BOUNDARY + 2 * MS) == 2
    assert [call.args for call in source.fetch.call_args_list] == [
        ("EURUSD", BOUNDARY, BOUNDARY + MS),
        ("EURUSD", BOUNDARY - MS, BOUNDARY),
        ("EURUSD", BOUNDARY + MS, BOUNDARY + 2 * MS),
    ]
    # Reopening the directory must not require a terminal for a covered request.
    local = TickManager(tmp_path)
    assert local.sync("EURUSD", BOUNDARY - MS, BOUNDARY + 2 * MS) == 0
    assert local.read_ticks("EURUSD")["bid"].tolist() == [1.5, 1.8, 1.1, 1.1, 1.0]
    assert local.validate("EURUSD") == []
    assert local.list_symbols() == ["EURUSD"]
    info = local.history("EURUSD")
    assert info.tick_count == 5
    assert info.first_tick == BOUNDARY - MS
    assert info.last_tick == BOUNDARY + MS
    assert info.size_bytes == sum(
        p.stat().st_size for p in (tmp_path / "EURUSD").glob("*.parquet")
    )
    assert info.covered_intervals == ((BOUNDARY - MS, BOUNDARY + 2 * MS),)


def test_empty_intervals_and_holes_survive_restart(tmp_path):
    source = Mock()
    source.fetch.return_value = pd.DataFrame()
    manager = TickManager(tmp_path, source=source)
    manager.sync("A", BOUNDARY + MS, BOUNDARY + 2 * MS)
    info = manager.history("A")
    assert info.first_tick is info.last_tick is None
    assert info.tick_count == 0
    assert manager.validate("A") == []
    source.fetch.reset_mock()
    manager = TickManager(tmp_path, source=source)
    manager.sync("A", "2025-02-01T03:00:00+03:00", BOUNDARY + 3 * MS)
    assert [call.args[1:] for call in source.fetch.call_args_list] == [
        (BOUNDARY, BOUNDARY + MS),
        (BOUNDARY + 2 * MS, BOUNDARY + 3 * MS),
    ]
    assert manager.history("A").covered_intervals == ((BOUNDARY, BOUNDARY + 3 * MS),)
    assert manager.read_ticks("A").empty


def test_sync_failure_preserves_previous_month_and_retries(tmp_path, monkeypatch):
    source = Mock()
    source.fetch.side_effect = [
        ticks([-1]),
        RuntimeError("offline"),
        ticks([0]),
        ticks([1]),
    ]
    manager = TickManager(tmp_path, source=source)
    with pytest.raises(RuntimeError, match="offline"):
        manager.sync("A", BOUNDARY - MS, BOUNDARY + MS)
    assert manager.sync("A", BOUNDARY - MS, BOUNDARY + MS) == 1
    assert source.fetch.call_args.args[1:] == (BOUNDARY, BOUNDARY + MS)
    previous = manager.history("A")
    monkeypatch.setattr(
        "mt5_tick_manager.storage.pq.ParquetWriter.write_table",
        Mock(side_effect=OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        manager.sync("A", BOUNDARY, BOUNDARY + 2 * MS)
    assert not list(tmp_path.rglob("*.tmp"))
    assert manager.history("A") == previous


def test_mt5_adapter_filters_milliseconds_and_closes_on_error(tmp_path, monkeypatch):
    mt5 = Mock()
    mt5.account_info.return_value = Mock(company="Demo", server="Test")
    mt5.symbol_info.return_value = Mock(point=0.00001, digits=5)
    monkeypatch.setitem(sys.modules, "MetaTrader5", mt5)
    mt5.copy_ticks_range.side_effect = [None, ticks([0, 1, 2]).to_records(index=False)]
    mt5.last_error.return_value = (-1, "offline")
    manager = TickManager(tmp_path)
    with pytest.raises(RuntimeError, match="offline"):
        manager.sync("A", BOUNDARY + MS, BOUNDARY + 2 * MS)
    assert manager.list_symbols() == []
    assert manager.sync("A", BOUNDARY + MS, BOUNDARY + 2 * MS) == 1
    assert mt5.shutdown.call_count == 2
    assert mt5.copy_ticks_range.call_args.args == (
        "A",
        BOUNDARY,
        BOUNDARY + 1000 * MS,
        mt5.COPY_TICKS_ALL,
    )
    assert manager.history("A").first_tick == BOUNDARY + MS


@pytest.mark.parametrize(
    "price,expected",
    [
        ("bid", [2, 3, 1, 1, 3]),
        ("ask", [4, 5, 3, 3, 3]),
        ("mid", [3, 4, 2, 2, 3]),
        ("last", [10, 11, 10, 11, 2]),
    ],
)
def test_ohlcv_uses_valid_prices_only_and_skips_empty_buckets(
    tmp_path, price, expected
):
    source = Mock()
    frame = ticks([0, 0, 1, 60_000, 120_000])
    frame["bid"] = [2, 3, 1, 0, 1]
    frame["ask"] = [4, 5, 3, float("inf"), 2]
    frame["last"] = [10, 0, 11, float("nan"), 12]
    source.fetch.return_value = frame
    manager = TickManager(tmp_path, source=source)
    manager.sync("A", BOUNDARY, BOUNDARY + 120_001 * MS)
    bars = manager.ohlcv("A", "1min", price=price)
    assert bars.index.tolist() == [BOUNDARY, BOUNDARY + 120_000 * MS]
    assert bars.iloc[0].tolist() == expected
    assert bars.iloc[1]["volume"] == 1
    assert manager.ohlcv("unknown", "1min", price=price).empty


def test_validation_reports_issues_without_changing_files(tmp_path):
    directory = tmp_path / "A"
    directory.mkdir()
    ticks([-10000]).to_parquet(directory / "2025-01.parquet")
    bad = ticks([1, 0, -1])
    bad.loc[0, ["time", "bid", "volume"]] = [10, 5, -1]
    bad.to_parquet(directory / "2025-02.parquet")
    pd.DataFrame({"wrong": [0]}).to_parquet(directory / "2025-03.parquet")
    (directory / "2025-04.parquet").write_bytes(b"broken")
    before = {path: path.read_bytes() for path in directory.iterdir()}
    issues = TickManager(tmp_path).validate("A", gap_threshold="1s")
    assert {issue.code for issue in issues} == {
        "gap",
        "timestamp",
        "order",
        "month",
        "schema",
        "values",
        "spread",
        "read_error",
    }
    assert before == {path: path.read_bytes() for path in directory.iterdir()}


def test_logging_to_console_and_file_once(tmp_path, capsys):
    logger = logging.getLogger("mt5_tick_manager")
    previous = logger.level, logger.propagate
    path = tmp_path / "logs" / "test.log"
    try:
        configure_logging(path)
        configure_logging(path)
        source = Mock()
        source.fetch.side_effect = RuntimeError("нет связи")
        with pytest.raises(RuntimeError):
            TickManager(tmp_path, source=source).sync("A", BOUNDARY, BOUNDARY + MS)
        for output in (capsys.readouterr().err, path.read_text(encoding="utf-8")):
            assert output.count("INFO mt5_tick_manager.manager: Sync A") == 1
            assert "ERROR" in output and "нет связи" in output
    finally:
        for handler in logger.handlers[:]:
            if handler.name in {"mt5_console", "mt5_file"}:
                logger.removeHandler(handler)
                handler.close()
        logger.setLevel(previous[0])
        logger.propagate = previous[1]


def test_bad_inputs_do_not_fetch_or_create_files(tmp_path):
    source = Mock()
    manager = TickManager(tmp_path, source=source)
    for symbol in ("", "..", "../A", "A\\B", "C:A"):
        with pytest.raises(ValueError):
            manager.sync(symbol, BOUNDARY, BOUNDARY + MS)
    with pytest.raises(ValueError):
        manager.sync("A", BOUNDARY, BOUNDARY - MS)
    assert manager.sync("A", BOUNDARY, BOUNDARY) == 0
    source.fetch.assert_not_called()
    assert manager.list_symbols() == []
