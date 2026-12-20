from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from mt5_tick_manager import HistoryInfo, cli


@pytest.fixture(autouse=True)
def factory(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(cli, "TickManager", factory)
    monkeypatch.setattr(cli, "configure_logging", factory.logging)
    return factory


@pytest.fixture
def manager(factory):
    return factory.return_value


def test_help_returns_without_initializing(capsys, factory):
    assert cli.main(["--help"]) == 0
    assert "mt5-ticks" in capsys.readouterr().out
    factory.logging.assert_not_called()
    factory.assert_not_called()


@pytest.mark.parametrize(
    "command",
    [
        "",
        "sync EURUSD",
        "sync EURUSD --to 2025-02-01",
        "sync EURUSD --from 2025-01-01 --period 7d",
        "sync EURUSD --period 7d --to 2025-02-01",
        "update",
        "update EURUSD --all",
        "validate EURUSD --calendar unknown",
        "export EURUSD --format json",
        "export EURUSD --format csv --overwrite",
        "--log-level unknown list",
    ],
)
def test_usage_error_has_no_side_effects(command, capsys, factory):
    assert cli.main(command.split()) == 2
    assert "usage:" in capsys.readouterr().err
    factory.logging.assert_not_called()
    factory.assert_not_called()


def test_sync_range_and_global_options(manager, capsys, factory):
    manager.sync.return_value = 42
    argv = [
        "--data-dir",
        "broker",
        "--log-file",
        "test.log",
        "--log-level",
        "debug",
        "--progress",
        "sync",
        "EURUSD",
        "--from",
        "1.2.2025 14:30",
        "--to",
        "2025-02-03",
    ]
    assert cli.main(argv) == 0
    factory.logging.assert_called_once_with(log_file="test.log", level="DEBUG")
    factory.assert_called_once_with("broker", progress=True)
    manager.sync.assert_called_once_with(
        "EURUSD",
        start="1.2.2025 14:30",
        end="2025-02-03",
        period=None,
        force=False,
        chunk_size=None,
        continue_on_error=False,
    )
    assert "EURUSD: 42 ticks" in capsys.readouterr().out


def test_sync_open_end(manager, factory):
    manager.sync.return_value = 0
    assert cli.main(["sync", "A", "--from", "2025-01-01"]) == 0
    assert manager.sync.call_args.kwargs["end"] is None
    factory.assert_called_once_with("data", progress=False)


def test_sync_batch_reports_success_and_error(manager, capsys):
    manager.sync.return_value = {"A": RuntimeError("offline"), "B": 10}
    argv = "sync A B --period 7d --force --chunk-size 12h --continue-on-error"
    assert cli.main(argv.split()) == 1
    manager.sync.assert_called_once_with(
        ["A", "B"],
        start=None,
        end=None,
        period="7d",
        force=True,
        chunk_size="12h",
        continue_on_error=True,
    )
    captured = capsys.readouterr()
    assert captured.out == "B: 10 ticks\n"
    assert "A" in captured.err and "offline" in captured.err


def test_update_one(manager, capsys):
    manager.update.return_value = 0
    assert cli.main(["update", "EURUSD"]) == 0
    manager.update.assert_called_once_with("EURUSD")
    manager.update_all.assert_not_called()
    assert capsys.readouterr().out == "EURUSD: 0 ticks\n"


def test_update_all_partial_failure(manager, capsys):
    manager.update_all.return_value = {"A": 7, "B": ValueError("bad symbol")}
    assert cli.main(["update", "--all"]) == 1
    manager.update_all.assert_called_once_with(continue_on_error=True)
    captured = capsys.readouterr()
    assert captured.out == "A: 7 ticks\n"
    assert "B" in captured.err and "bad symbol" in captured.err


def test_list(manager, capsys):
    manager.list_symbols.return_value = ["EURUSD", "USDJPY"]
    assert cli.main(["list"]) == 0
    assert capsys.readouterr().out == "EURUSD\nUSDJPY\n"


def test_info(manager, capsys):
    start = pd.Timestamp("2025-01-01", tz="UTC")
    end = pd.Timestamp("2025-02-01", tz="UTC")
    last = end - pd.Timedelta("1ms")
    manager.history.return_value = HistoryInfo(
        "A", 42, 1234, start, last, ((start, end),)
    )
    assert cli.main(["info", "A"]) == 0
    manager.history.assert_called_once_with("A")
    text = capsys.readouterr().out
    assert "Ticks: 42" in text and "1234 bytes" in text
    assert f"First tick: {start}" in text and f"Last tick: {last}" in text
    assert f"[{start}, {end})" in text


@pytest.mark.parametrize(
    "status, code",
    [("OK", 0), ("POSSIBLE_GAP", 0), ("INVALID_DATA", 1), ("CORRUPTED", 1)],
)
def test_validate_prints_full_report(manager, capsys, status, code):
    class Report(SimpleNamespace):
        def __str__(self):
            return f"{self.status}\nDetailed report"

    manager.validate.return_value = Report(status=status)
    argv = "validate A --calendar forex --gap-threshold 30min"
    assert cli.main(argv.split()) == code
    manager.validate.assert_called_once_with(
        "A", gap_threshold="30min", calendar="forex"
    )
    assert capsys.readouterr().out == f"{status}\nDetailed report\n"


def test_export_streams_to_stdout_before_requesting_next_frame(manager, capsys):
    def frames():
        yield pd.DataFrame()
        yield pd.DataFrame({"time_msc": [1], "bid": [1.5]}, index=[99])
        assert capsys.readouterr().out == "time_msc,bid\n1,1.5\n"
        yield pd.DataFrame({"time_msc": [1, 2], "bid": [1.6, 1.7]})

    manager.iter_ticks.return_value = frames()
    assert cli.main(["export", "A", "--format", "csv"]) == 0
    manager.iter_ticks.assert_called_once_with("A", None, None)
    manager.read_ticks.assert_not_called()
    assert capsys.readouterr().out == "1,1.6\n2,1.7\n"


def test_export_file_range_and_csv_content(manager, tmp_path, capsys):
    path = tmp_path / "my ticks.csv"
    manager.iter_ticks.return_value = iter(
        [
            pd.DataFrame({"time_msc": [1], "bid": [1.2]}),
            pd.DataFrame({"time_msc": [2], "bid": [1.3]}),
        ]
    )
    args = ["export", "A", "--format", "csv", "--output", str(path)]
    assert cli.main(args + ["--from", "2025-01-01", "--to", "2025-02-01"]) == 0
    manager.iter_ticks.assert_called_once_with("A", "2025-01-01", "2025-02-01")
    assert path.read_bytes() == b"time_msc,bid\n1,1.2\n2,1.3\n"
    assert not capsys.readouterr().out


def test_export_requires_explicit_overwrite_and_writes_empty_header(
    manager, tmp_path, capsys
):
    path = tmp_path / "ticks.csv"
    path.write_text("keep me", encoding="utf-8")
    argv = ["export", "A", "--format", "csv", "--output", str(path)]
    assert cli.main(argv) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert path.read_bytes() == b"keep me"
    manager.iter_ticks.assert_not_called()

    manager.iter_ticks.return_value = iter(())
    assert cli.main(argv + ["--overwrite"]) == 0
    assert path.read_bytes() == b"time,time_msc,bid,ask,last,volume,flags,volume_real\n"


@pytest.mark.parametrize("overwrite", [False, True])
def test_export_failure_leaves_no_partial_file(manager, tmp_path, capsys, overwrite):
    def frames():
        yield pd.DataFrame({"time_msc": [1]})
        raise OSError("corrupt parquet")

    manager.iter_ticks.return_value = frames()
    path = tmp_path / "ticks.csv"
    argv = ["export", "A", "--format", "csv", "--output", str(path)]
    if overwrite:
        path.write_bytes(b"original")
        argv.append("--overwrite")
    assert cli.main(argv) == 1
    assert "corrupt parquet" in capsys.readouterr().err
    if overwrite:
        assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == ([path] if overwrite else [])


def test_runtime_error_and_interrupt(manager, capsys):
    manager.update.side_effect = RuntimeError("terminal unavailable")
    assert cli.main(["update", "A"]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "terminal unavailable" in captured.err and "Traceback" not in captured.err

    manager.update.side_effect = KeyboardInterrupt
    assert cli.main(["update", "A"]) == 130
    assert "interrupted" in capsys.readouterr().err
