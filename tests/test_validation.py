import json
from datetime import timedelta

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mt5_tick_manager.storage import ParquetTickStorage, empty_ticks
from mt5_tick_manager.validation import (
    ValidationIssue,
    ValidationReport,
    validate_history,
)

T = pd.Timestamp("2025-02-01", tz="UTC")
MS = timedelta(milliseconds=1)
H = timedelta(hours=1)


@pytest.fixture
def storage(tmp_path):
    return ParquetTickStorage(tmp_path)


def ticks(*times):
    if not times:
        return empty_ticks()
    millis = [t.value // 1_000_000 for t in times]
    return pd.DataFrame(
        {
            "time": [ms // 1000 for ms in millis],
            "time_msc": millis,
            "bid": 1.0,
            "ask": 1.25,
            "last": 0.0,
            "volume": 0,
            "flags": 2,
            "volume_real": 0.0,
        }
    )


def save(storage, intervals, frame):
    path = storage.symbol_dir("A") / f"{intervals[0][0]:%Y-%m}.parquet"
    path.parent.mkdir(exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    bounds = [(left.isoformat(), right.isoformat()) for left, right in intervals]
    metadata = {b"mt5_tick_manager.coverage": json.dumps(bounds).encode()}
    pq.write_table(table.replace_schema_metadata(metadata), path)
    return path


def test_unrequested_and_empty_history_are_distinct(storage):
    report = validate_history(storage, "A", start=T, end=T + H)
    assert isinstance(report, ValidationReport)
    assert report == []
    assert report.status == "NOT_SYNCED"
    assert report.missing_intervals == ((T, T + H),)
    assert not storage.symbol_dir("A").exists()
    save(storage, [(T, T + 5 * H)], ticks())
    report = validate_history(storage, "A")
    assert report == []
    assert report.status == "EMPTY"
    assert report.tick_count == 0
    assert report.first_tick is report.last_tick is None
    assert report.covered_intervals == ((T, T + 5 * H),)
    assert report.missing_intervals == ()
    assert not report.gaps and not report.edge_gaps
    assert "EMPTY" in report.summary
    assert str(report) == report.summary


def test_empty_range_does_not_inspect_month(storage):
    storage.symbol_dir("A").mkdir()
    (storage.symbol_dir("A") / "2025-02.parquet").write_bytes(b"broken")
    report = validate_history(storage, "A", start=T + H, end=T + H)
    assert report == [] and report.status == "EMPTY"


def test_legacy_month_does_not_extend_known_coverage(storage):
    save(storage, [(T, T + H)], ticks(T))
    ticks(T - 2 * H).to_parquet(storage.symbol_dir("A") / "2025-01.parquet")
    report = validate_history(storage, "A", end=T + 2 * H)
    assert report == [] and report.status == "NOT_SYNCED"
    assert report.missing_intervals == ((T - 2 * H, T), (T + H, T + 2 * H))


def test_legacy_checks_and_unreadable_files(storage):
    directory = storage.symbol_dir("A")
    directory.mkdir()
    ticks(T - 10_000 * MS).to_parquet(directory / "2025-01.parquet")
    bad = ticks(T + MS, T, T - MS)
    bad.loc[0, ["time", "bid", "volume"]] = [10, 5, -1]
    bad.to_parquet(directory / "2025-02.parquet")
    pd.DataFrame({"wrong": [0]}).to_parquet(directory / "2025-03.parquet")
    (directory / "2025-04.parquet").write_bytes(b"broken")
    before = {path: path.read_bytes() for path in directory.iterdir()}
    report = validate_history(storage, "A", "1s")
    assert report.status == "CORRUPTED"
    assert all(isinstance(issue, ValidationIssue) for issue in report)
    assert {issue.code for issue in report} == {
        "gap",
        "timestamp",
        "order",
        "month",
        "schema",
        "values",
        "spread",
        "read_error",
    }
    assert report.gaps == [(T - 10_000 * MS, T)]
    assert before == {path: path.read_bytes() for path in directory.iterdir()}


def test_bad_metadata_and_invalid_prices(storage):
    frame = ticks(T, T + MS, T + 2 * MS)
    frame.loc[0, ["bid", "ask"]] = 0.0
    frame.loc[1, "bid"] = float("inf")
    frame.loc[2, "last"] = float("nan")
    save(storage, [(T, T + 40 * 24 * H)], frame)
    report = validate_history(storage, "A")
    assert report.status == "CORRUPTED"
    assert {i.code: i.count for i in report} == {
        "price": 1,
        "values": 2,
        "spread": 1,
        "coverage": 1,
    }


def test_continuous_months_and_empty_middle_month(storage):
    march = pd.Timestamp("2025-03-01", tz="UTC")
    save(storage, [(T - H, T)], ticks(T - H))
    save(storage, [(T, march)], ticks())
    path = save(storage, [(march, march + H)], ticks(march))
    report = validate_history(storage, "A", H)
    assert report.status == "POSSIBLE_GAP"
    assert report.covered_intervals == ((T - H, march + H),)
    assert report.gaps == [(T - H, march)]
    assert not report.edge_gaps
    assert [(i.file, i.code, i.count) for i in report] == [(path, "gap", 1)]


def test_unrequested_holes_and_outer_bounds_are_not_gaps(storage):
    save(storage, [(T - 3 * H, T - 2 * H)], ticks(T - 3 * H))
    save(storage, [(T, T + H), (T + 5 * H, T + 6 * H)], ticks(T, T + 5 * H))
    report = validate_history(
        storage, "A", start=T - 4 * H, end=T + 7 * H, stale_after=H
    )
    assert report == []
    assert report.status == "NOT_SYNCED"
    assert report.missing_intervals == (
        (T - 4 * H, T - 3 * H),
        (T - 2 * H, T),
        (T + H, T + 5 * H),
        (T + 6 * H, T + 7 * H),
    )
    assert (
        validate_history(storage, "A").missing_intervals
        == report.missing_intervals[1:-1]
    )


def test_clip_range_and_ignore_other_months(storage):
    save(storage, [(T, T + 10 * H)], ticks(T, T + H, T + H + MS, T + 2 * H))
    (storage.symbol_dir("A") / "2025-01.parquet").write_bytes(b"broken")
    report = validate_history(
        storage, "A", start="01.02.2025 04:00+03:00", end=T + 2 * H
    )
    assert report == []
    assert report.status == "OK"
    assert report.tick_count == 2
    assert report.first_tick == T + H
    assert report.last_tick == T + H + MS
    assert report.covered_intervals == ((T + H, T + 2 * H),)
    assert report.symbol == "A" and "2 ticks" in report.summary


def test_ticks_outside_half_open_coverage(storage):
    save(storage, [(T + H, T + 2 * H)], ticks(T, T + H, T + 2 * H))
    report = validate_history(storage, "A")
    assert report.status == "INVALID_DATA"
    assert [(i.code, i.count) for i in report] == [("outside_coverage", 2)]
    assert report.tick_count == 3


def test_edges_of_nonempty_coverage_only(storage):
    save(
        storage, [(T, T + 6 * H), (T + 7 * H, T + 10 * H)], ticks(T + 2 * H, T + 4 * H)
    )
    report = validate_history(storage, "A")
    assert report.status == "POSSIBLE_GAP"
    assert report.gaps == [(T + 2 * H, T + 4 * H)]
    assert report.edge_gaps == [(T, T + 2 * H), (T + 4 * H, T + 6 * H)]
    assert {i.code for i in report} == {"gap", "edge_gap"}


def test_forex_counts_open_time_on_both_sides_of_weekend(storage):
    friday, sunday = T - 2 * H, T + 46 * H
    save(storage, [(friday - H, T)], ticks(friday - H / 2))
    save(storage, [(T, sunday + H)], ticks(sunday + H / 2))
    assert validate_history(storage, "A").status == "POSSIBLE_GAP"
    assert validate_history(storage, "A", calendar="forex").status == "OK"
    assert (
        validate_history(storage, "A", "59min", calendar="forex").status
        == "POSSIBLE_GAP"
    )


def test_custom_calendar_applies_to_gaps_and_edges(storage):
    save(storage, [(T, T + 6 * H)], ticks(T + 2 * H, T + 4 * H))
    report = validate_history(storage, "A", calendar=lambda t: t.hour == 3)
    assert report == []
    assert report.status == "OK"


def test_optional_checks_do_not_reject_same_millisecond_by_default(storage):
    frame = ticks(T, T, T, T, T + MS)
    frame.loc[3, "flags"] = 4
    frame.loc[4, ["bid", "ask"]] = [2.001, 3.125]
    path = save(storage, [(T, T + H)], frame)
    before = path.read_bytes()
    assert validate_history(storage, "A") == []
    report = validate_history(
        storage, "A", max_spread=0.25, max_jump=0.5, duplicate_threshold=2, digits=2
    )
    assert report.status == "INVALID_DATA"
    assert {i.code: i.count for i in report} == {
        "wide_spread": 1,
        "jump": 1,
        "duplicate": 1,
        "precision": 1,
    }
    assert path.read_bytes() == before


def test_price_thresholds_allow_exact_decimal_limit_across_months(storage):
    save(storage, [(T - H, T)], ticks(T - MS).assign(ask=1.1))
    save(storage, [(T, T + H)], ticks(T).assign(bid=1.1, ask=1.2))
    assert validate_history(storage, "A", max_spread=0.1, max_jump=0.1) == []
    assert [i.code for i in validate_history(storage, "A", max_jump=0.09)] == ["jump"]


def test_price_runs_cross_month_boundary_but_not_unrequested_time(storage):
    save(storage, [(T - H, T)], ticks(T - H, T - MS))
    frame = ticks(T, T + MS, T + 4 * H)
    frame.loc[1, ["bid", "ask"]] = [2.0, 2.25]
    save(storage, [(T, T + H), (T + 4 * H, T + 5 * H)], frame)
    report = validate_history(storage, "A", stale_after="1h", max_jump=0.5)
    assert {i.code: i.count for i in report} == {"stale": 1, "jump": 1}


@pytest.mark.parametrize(
    "options",
    [
        {"gap_threshold": "0s"},
        {"gap_threshold": "NaT"},
        {"stale_after": -H},
        {"calendar": "unknown"},
        {"max_spread": float("inf")},
        {"max_jump": float("nan")},
        {"max_jump": -1},
        {"duplicate_threshold": 0},
        {"duplicate_threshold": 1.5},
        {"digits": -1},
        {"digits": True},
        {"start": T, "end": T - H},
    ],
)
def test_invalid_options_are_rejected_even_without_files(storage, options):
    with pytest.raises(ValueError):
        validate_history(storage, "A", **options)
