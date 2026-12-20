import json
import sys
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pyarrow.dataset as ds
import pytest
from filelock import FileLock

from mt5_tick_manager import (
    DataFetchError,
    MT5ConnectionError,
    StorageError,
    SymbolNotFoundError,
    TickConfig,
    TickManager,
    ValidationError,
    cli,
)

NOW = pd.Timestamp("2025-03-05 12:00", tz="UTC")


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    monkeypatch.setattr("mt5_tick_manager.manager._now", lambda: NOW)


def sample(start, bid=1.1):
    ms = pd.Timestamp(start).value // 1_000_000
    return pd.DataFrame(
        {
            "time": [ms // 1000],
            "time_msc": [ms],
            "bid": [bid],
            "ask": [bid + 0.0002],
            "last": [bid],
            "volume": [2],
            "volume_real": [2.0],
            "flags": [8],
        }
    )


@pytest.fixture
def source():
    fake = Mock(broker="Broker", server="Demo")
    fake.fetch.side_effect = lambda symbol, start, end: sample(start)
    return fake


@pytest.fixture
def terminal(monkeypatch):
    mt5 = Mock()
    mt5.account_info.return_value = SimpleNamespace(company="Broker", server="Demo")
    mt5.symbol_info.return_value = SimpleNamespace(point=0.00001, digits=5)
    mt5.copy_ticks_range.side_effect = lambda symbol, start, end, flags: sample(
        start
    ).to_records(index=False)
    monkeypatch.setitem(sys.modules, "MetaTrader5", mt5)
    return mt5


def test_cutoff_open_end_and_future_rejected(tmp_path, source):
    manager = TickManager(tmp_path, source=source)
    with pytest.raises(ValidationError, match="future"):
        manager.sync("A", "01.01.2099", "02.01.2099")
    source.fetch.assert_not_called()
    assert not list(tmp_path.iterdir())
    assert manager.sync("A", "5.3.2025", "1.4.2025", chunk_size="6h") == 2
    assert manager.history("A").covered_intervals == ((NOW.normalize(), NOW),)
    assert source.fetch.call_args.args[-1] == NOW
    assert manager.sync("A", "5.3.2025") == 0
    assert manager.last_sync.skipped_months == 1
    assert manager.last_sync.files_updated == 0


def test_period_calendar_and_manual_chunk_size(tmp_path, source):
    manager = TickManager(tmp_path, source=source, config=TickConfig(chunk_size="1M"))
    assert manager.sync("A", period="7d") == 2
    assert manager.history("A").covered_intervals == (
        (NOW - pd.Timedelta(days=7), NOW),
    )
    assert manager.sync("B", period="1y") == 13
    assert manager.history("B").covered_intervals[0][0] == NOW - pd.DateOffset(years=1)
    assert manager.sync_month("C", 2024, 12) == 1
    assert manager.sync_year("C", 2024) == 11
    assert manager.history("C").covered_intervals == (
        (pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC")),
    )
    with pytest.raises(ValidationError):
        manager.sync("A", "01.03.2025", period="1d")
    with pytest.raises(ValueError):
        manager.sync("A", period="0d")
    with pytest.raises(ValueError):
        manager.sync("A", period="1d", chunk_size="100us")


def test_force_empty_reply_replacement_and_rollback(tmp_path, source):
    manager = TickManager(tmp_path, source=source)
    assert manager.sync("A", "1.3.2025", "3.3.2025") == 2
    path = tmp_path / "A" / "2025-03.parquet"
    before = path.read_bytes()
    first = sample("2025-03-01", 1.4)
    source.fetch.side_effect = [first, RuntimeError("disconnected")]
    with pytest.raises(RuntimeError, match="disconnected"):
        manager.resync("A", "1.3.2025", "3.3.2025")
    assert manager.last_sync.downloaded == 0
    assert before == path.read_bytes()
    assert not list(tmp_path.rglob("*.tmp"))
    source.fetch.side_effect = [pd.concat([first, first]), pd.DataFrame()]
    manager.sync("A", "1.3.2025", "3.3.2025", force=True)
    assert manager.read_ticks("A")["bid"].tolist() == [1.4, 1.4, 1.1]
    assert manager.last_sync.downloaded == 2
    assert manager.last_sync.size_bytes == path.stat().st_size
    assert manager.last_sync.ticks_per_second > 0


def test_update_holes_and_refresh_tail(tmp_path, source):
    manager = TickManager(tmp_path, source=source)
    manager.sync(["A", "B"], "5.3.2025 06:00", "5.3.2025 07:00")
    manager.sync("A", "5.3.2025 08:00", "5.3.2025 09:00")
    source.fetch.reset_mock()
    assert manager.update_all() == {"A": 2, "B": 1}
    assert [
        (call.args[0], call.args[1].hour, call.args[2].hour)
        for call in source.fetch.call_args_list
    ] == [("A", 7, 8), ("A", 9, 12), ("B", 7, 12)]
    assert manager.update("A") == 0
    assert manager.update("A", recheck_last="2h") == 1
    assert source.fetch.call_args.args[1:] == (NOW - pd.Timedelta("2h"), NOW)
    with pytest.raises(ValidationError, match="No local history"):
        manager.update("unknown")


def test_retries_only_transient_errors_and_continues_batch(tmp_path, source):
    manager = TickManager(
        tmp_path, source=source, config=TickConfig(retries=1, retry_delay=0)
    )
    source.fetch.side_effect = [
        TimeoutError("slow"),
        ConnectionError("lost"),
        RuntimeError("permanent"),
        pd.DataFrame(),
    ]
    results = manager.sync(["X", "Y", "Z"], period="1h", continue_on_error=True)
    assert isinstance(results, dict)
    assert isinstance(results["X"], DataFetchError)
    assert isinstance(results["Y"], RuntimeError)
    assert results["Z"] == 0
    assert manager.last_sync.errors == 2
    assert manager.list_symbols() == ["Z"]
    assert source.fetch.call_count == 4


def test_lock_and_directory_binding(tmp_path, source):
    manager = TickManager(tmp_path, source=source, config=TickConfig(lock_timeout=0))
    directory = tmp_path / "A"
    directory.mkdir()
    with (
        FileLock(directory / ".sync.lock"),
        pytest.raises(StorageError, match="locking"),
    ):
        manager.sync("A", period="1h")
    source.fetch.assert_not_called()
    manager.sync("A", period="1h")
    binding = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert binding == {
        "server": "Demo",
        "broker": "Broker",
        "timezone": "UTC",
        "schema_version": 1,
    }
    source.server = "Other"
    with pytest.raises(StorageError, match="mismatch"):
        manager.sync("B", period="1h")
    assert manager.list_symbols() == ["A"]
    source.fetch.assert_called_once()


def test_symbol_case_cannot_alias_existing_history(tmp_path, source):
    m = TickManager(tmp_path, source=source)
    start, middle, end = "1.3.2025", "2.3.2025", "3.3.2025"
    m.sync("EURUSD", start, middle)
    source.fetch.reset_mock()
    source.fetch.side_effect = lambda symbol, start, end: sample(start, 1.2)
    if (tmp_path / "eurusd").exists():
        with pytest.raises(StorageError, match="EURUSD"):
            m.read_ticks("eurusd")
        with pytest.raises(StorageError, match="EURUSD"):
            m.sync("eurusd", start, middle)  # Already covered, no fetch required.
        with pytest.raises(StorageError, match="EURUSD"):
            m.sync("eurusd", middle, end)
        source.fetch.assert_not_called()
        assert m.list_symbols() == ["EURUSD"]
    else:
        # A case-sensitive filesystem can keep both instruments independently.
        assert m.sync("eurusd", middle, end) == 1
        assert m.read_ticks("eurusd").bid.tolist() == [1.2]
    assert m.read_ticks("EURUSD").bid.tolist() == [1.1]


@pytest.mark.parametrize("unit", ["s", "us", "fractional", "null"])
def test_invalid_time_rejected_before_clipping_and_can_retry(tmp_path, source, unit):
    m = TickManager(tmp_path, source=source)
    start = NOW - pd.Timedelta("1h")
    frame = sample(start)
    if unit == "s":
        frame["time_msc"] = frame["time"]
    elif unit == "us":
        frame["time_msc"] *= 1000
    elif unit == "fractional":
        frame["time"] += 0.5
    else:
        frame["time"] = pd.Series([pd.NA], dtype="Int64")
    source.fetch.side_effect = [frame, sample(start)]
    with pytest.raises(ValidationError, match="time"):
        m.sync("A", start, NOW)
    assert not m.history("A").covered_intervals
    assert m.sync("A", start, NOW) == 1
    assert m.history("A").covered_intervals == ((start, NOW),)
    assert source.fetch.call_count == 2


def test_mismatched_timestamp_rolls_back_entire_month(tmp_path, source):
    m = TickManager(tmp_path, source=source)
    m.sync("A", "1.3.2025", "2.3.2025")
    path = tmp_path / "A" / "2025-03.parquet"
    before = path.read_bytes()
    bad = sample("2025-03-03")
    bad["time"] += 1
    source.fetch.side_effect = [sample("2025-03-02"), bad]
    with pytest.raises(ValidationError, match="time_msc"):
        m.sync("A", "2.3.2025", "4.3.2025")
    assert path.read_bytes() == before
    assert not list(tmp_path.rglob("*.tmp"))


def test_sync_while_reader_keeps_original_month(tmp_path, source):
    m = TickManager(tmp_path, source=source, config=TickConfig(row_group_size=1))
    symbol = "ÉURUSD"
    m.sync(symbol, "1.3.2025", "3.3.2025")
    local = TickManager(tmp_path)
    with closing(local.iter_ticks(symbol, batch_size=1)) as reader:
        assert next(reader).bid.tolist() == [1.1]
        source.fetch.side_effect = lambda symbol, start, end: sample(start, 1.2)
        assert m.resync(symbol, "2.3.2025", "4.3.2025") == 2
        assert local.read_ticks(symbol).bid.tolist() == [1.1, 1.2, 1.2]
        assert next(reader).bid.tolist() == [1.1]
        assert list(reader) == []
    assert local.history(symbol).tick_count == 3
    assert not list(tmp_path.rglob("*.tmp"))


def test_mt5_retries_and_shares_connection(tmp_path, terminal):
    terminal.last_error.return_value = (-10005, "timeout")
    terminal.initialize.side_effect = [False, True]
    sample_tick = sample("2025-03-05T11:00Z").to_records(index=False)
    terminal.copy_ticks_range.side_effect = [None, sample_tick, sample_tick]
    manager = TickManager(tmp_path, config=TickConfig(retry_delay=0, retries=1))
    assert manager.sync(["A", "B"], period="1h") == {"A": 1, "B": 1}
    assert terminal.initialize.call_count == 2
    terminal.shutdown.assert_called_once()
    assert terminal.copy_ticks_range.call_count == 3
    assert len(manager.range_bars("A", points=10)) == 1
    assert manager.renko("A", points=10).empty
    assert manager.validate("A").status == "OK"
    assert ds.dataset(tmp_path / "A", format="parquet").count_rows() == 1


def test_mt5_empty_error_does_not_create_coverage(tmp_path, terminal):
    terminal.copy_ticks_range.side_effect = [[], []]
    terminal.last_error.side_effect = [(-1, "offline"), (1, "success")]
    manager = TickManager(tmp_path)
    with pytest.raises(DataFetchError, match="offline"):
        manager.sync("A", period="1h")
    assert not manager.history("A").covered_intervals
    assert manager.sync("A", period="1h") == 0
    assert manager.validate("A").status == "EMPTY"
    assert terminal.copy_ticks_range.call_count == 2


def test_mt5_rejects_unknown_symbol_and_server_switch(tmp_path, terminal):
    terminal.symbol_select.return_value = False
    terminal.last_error.return_value = (-4, "unknown")
    manager = TickManager(tmp_path)
    with pytest.raises(SymbolNotFoundError):
        manager.sync("A", period="1h")
    terminal.copy_ticks_range.assert_not_called()
    terminal.symbol_select.return_value = True
    terminal.account_info.side_effect = [
        terminal.account_info.return_value,
        terminal.account_info.return_value,
        SimpleNamespace(company="Broker", server="Other"),
    ]
    with pytest.raises(MT5ConnectionError, match="changed"):
        manager.sync("A", period="1h")
    assert manager.list_symbols() == []
    assert terminal.shutdown.call_count == 2


def test_public_read_and_analytics(tmp_path, source):
    manager = TickManager(tmp_path, source=source)
    frame = manager.read_ticks(
        "A", "1.3.2025", "4.3.2025", auto_sync=True, columns=["bid"]
    )
    assert frame.shape == (3, 1)
    assert manager.last_tick("B") is None
    assert manager.last_tick("A") == manager.last_ticks("A", 1).to_dict("records")[0]
    assert [len(batch) for batch in manager.iter_ticks("A", batch_size=2)] == [2, 1]
    assert manager.tick_activity("A").sum() == 3
    assert manager.spread_stats("A", group_by="session")["count"].sum() == 3
    assert manager.tick_bars("A", ticks=2)["volume"].tolist() == [2, 1]
    assert manager.volume_bars("A", volume=3)["volume"].tolist() == [4, 2]
    assert len(manager.range_bars("A", points=20, point_size=0.00001)) == 1
    assert manager.renko("A", points=20, point_size=0.00001).empty
    assert manager.validate("A", max_spread=0.0001).status == "INVALID_DATA"
    with pytest.raises(ValidationError, match="point_size"):
        manager.renko("A", points=10)
    with pytest.raises(ValidationError, match="start"):
        manager.read_ticks("A", auto_sync=True)


def test_cli_end_to_end(tmp_path, terminal, monkeypatch, capsys):
    monkeypatch.setattr(cli, "configure_logging", Mock())
    args = ["--data-dir", str(tmp_path)]
    assert cli.main([*args, "sync", "A", "--period", "1h"]) == 0
    assert cli.main([*args, "info", "A"]) == 0
    assert "Ticks: 1" in capsys.readouterr().out
    assert cli.main([*args, "validate", "A"]) == 0
    assert "OK" in capsys.readouterr().out
    out = tmp_path / "export.csv"
    assert (
        cli.main([*args, "export", "A", "--format", "csv", "--output", str(out)]) == 0
    )
    assert pd.read_csv(out)["bid"].tolist() == [1.1]
    terminal.initialize.assert_called_once()
