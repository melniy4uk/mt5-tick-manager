import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from mt5_tick_manager.storage import (
    TICK_TYPES,
    ParquetTickStorage,
    coverage,
    empty_ticks,
    update_month,
)

START = pd.Timestamp("2025-02-01", tz="UTC")
MS = pd.Timedelta(milliseconds=1)


def ticks(offsets, bids=None):
    times = [START.value // 1_000_000 + offset for offset in offsets]
    return pd.DataFrame(
        {
            "time": [time // 1000 for time in times],
            "time_msc": times,
            "bid": offsets if bids is None else bids,
            "ask": 20.0,
            "last": 0.0,
            "volume": 2**64 - 1,
            "flags": 2**32 - 1,
            "volume_real": 0.5,
        }
    ).astype(TICK_TYPES)


def batch(begin, finish, frame):
    return START + begin * MS, START + finish * MS, frame


@pytest.fixture
def path(tmp_path):
    directory = tmp_path / "A"
    directory.mkdir()
    return directory / "2025-02.parquet"


def test_iter_legacy_stable_across_batches_and_months(tmp_path, path):
    ticks([-1, -2]).to_parquet(path.with_name("2025-01.parquet"))
    ticks([2, 0, 1, 0, 0, 3], [2, 9, 1, 8, 8, 3]).to_parquet(
        path, row_group_size=2, write_statistics=False
    )
    path.with_name("2025-03.parquet").write_bytes(b"must not open")
    storage = ParquetTickStorage(tmp_path)
    start, end = START - 1.5 * MS, START + 1.1 * MS
    columns = ["volume", "bid"]
    parts = list(storage.iter_ticks("A", start, end, columns=columns, batch_size=2))
    assert all(0 < len(part) <= 2 and list(part) == columns for part in parts)
    actual = pd.concat(parts, ignore_index=True)
    assert actual["bid"].tolist() == [-1, 9, 8, 8, 1]
    assert actual["volume"].tolist() == [2**64 - 1] * 5
    pd.testing.assert_frame_equal(
        actual, storage.read_ticks("A", start, end, columns=columns)
    )


def test_projection_filters_and_tail_only_read_required_groups(
    tmp_path, path, monkeypatch
):
    update_month(path, [batch(0, 8, ticks(range(8)))], [], row_group_size=2)
    path.with_name("2025-01.parquet").write_bytes(b"must not open")
    storage = ParquetTickStorage(tmp_path)
    calls = []
    original = pq.ParquetFile.iter_batches

    def track(file, *, batch_size, row_groups, columns):
        calls.append((batch_size, row_groups, columns))
        return original(file, batch_size, row_groups=row_groups, columns=columns)

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", track)
    parts = list(
        storage.iter_ticks(
            "A", START + 2.1 * MS, START + 6 * MS, columns=["bid"], batch_size=2
        )
    )
    assert pd.concat(parts)["bid"].tolist() == [3, 4, 5]
    assert calls == [(2, [1, 2], ["bid", "time_msc"])]
    tail = storage.last_ticks("A", 3, columns=["ask", "bid"])
    assert list(tail) == ["ask", "bid"]
    assert tail["bid"].tolist() == [5, 6, 7]
    assert calls[1:] == [(100_000, [2, 3], ["ask", "bid"])]


def test_last_ticks_legacy_overlapping_groups_empty_and_older_month(tmp_path, path):
    ticks([-3, -2, -1]).to_parquet(path.with_name("2025-01.parquet"))
    ticks([4, 1, 0, 0, 4, 2], [9, 1, 0, 0, 8, 2]).to_parquet(path, row_group_size=2)
    update_month(path.with_name("2025-03.parquet"), [], [])
    storage = ParquetTickStorage(tmp_path)
    assert storage.last_ticks("A", 1, columns=["bid"])["bid"].tolist() == [8]
    assert storage.last_ticks("A", 2)["bid"].tolist() == [9, 8]
    assert storage.last_ticks("A", 7)["bid"].tolist() == [-1, 0, 0, 1, 2, 9, 8]
    pd.testing.assert_frame_equal(storage.last_ticks("A"), storage.read_ticks("A"))


def test_empty_projection_and_validation(tmp_path, path):
    storage = ParquetTickStorage(tmp_path)
    columns = ("flags", "ask")
    expected = empty_ticks()[list(columns)]
    pd.testing.assert_frame_equal(storage.read_ticks("A", columns=columns), expected)
    pd.testing.assert_frame_equal(storage.last_ticks("A", columns=columns), expected)
    path.write_bytes(b"must not open")
    assert list(storage.iter_ticks("A", START, START)) == []
    pd.testing.assert_frame_equal(storage.last_ticks("A", 0, columns=columns), expected)
    with pytest.raises(ValueError, match="batch_size"):
        list(storage.iter_ticks("A", batch_size=0))
    with pytest.raises(ValueError, match="count"):
        storage.last_ticks("A", -1)
    with pytest.raises(ValueError, match="start"):
        storage.read_ticks("A", START, START - MS)
    for invalid in ([], "bid", ["bid", "bid"], ["typo"]):
        with pytest.raises(ValueError, match="columns"):
            storage.read_ticks("A", columns=invalid)
    with pytest.raises(ValueError, match="symbol"):
        storage.read_ticks("../A", START, START)


def test_sparse_replies_replace_entire_milliseconds_across_groups(tmp_path, path):
    legacy = ticks([1, 0, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7])
    legacy["flags"] = legacy["flags"].astype("int64")
    legacy.to_parquet(path, row_group_size=3, write_statistics=False)
    storage = ParquetTickStorage(tmp_path)
    assert storage.history("A").last_tick == START + 7 * MS
    intervals = [(START + 4 * MS, START + 7 * MS), (START, START + 4 * MS)]
    replies = (
        batch(0, 4, ticks([3, 1, 1, 1], [13, 11, 10, 10])),
        batch(4, 5, pd.DataFrame()),
        batch(6, 7, ticks([6], [16])),
    )
    update_month(path, iter(replies), intervals, compression="snappy", row_group_size=2)
    expected = ticks(
        [0, 1, 1, 1, 2, 3, 4, 5, 6, 7], [0, 11, 10, 10, 2, 13, 4, 5, 16, 7]
    )
    pd.testing.assert_frame_equal(storage.read_ticks("A"), expected)
    assert coverage(path) == [(START, START + 7 * MS)]
    meta = pq.read_metadata(path)
    assert meta.num_row_groups == 5
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        assert group.num_rows == 2
        assert group.column(1).compression == "SNAPPY"
        assert "DELTA_BINARY_PACKED" in group.column(1).encodings


def test_write_is_incremental_and_reads_managed_month_once(tmp_path, path, monkeypatch):
    update_month(path, [batch(0, 9, ticks([1, 3, 5, 7]))], [], row_group_size=2)
    writes = []
    reads = []
    write = pq.ParquetWriter.write_table
    read = pq.ParquetFile.iter_batches

    def record_write(writer, table, **kwargs):
        writes.append(len(table))
        return write(writer, table, **kwargs)

    def record_read(file, *args, **kwargs):
        reads.append(file)
        return read(file, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetWriter, "write_table", record_write)
    monkeypatch.setattr(pq.ParquetFile, "iter_batches", record_read)

    def replies():
        yield batch(0, 3, ticks([2, 0]))
        assert writes == [2]
        yield batch(4, 5, ticks([4]))
        yield batch(6, 9, ticks([8, 6]))

    update_month(path, replies(), [], row_group_size=2)
    assert len(reads) == 1 and reads[0].closed
    assert sum(writes) == 9
    assert pq.read_metadata(path).row_group(0).column(1).compression == "ZSTD"
    pd.testing.assert_frame_equal(
        ParquetTickStorage(tmp_path).read_ticks("A"), ticks(range(9))
    )


def test_empty_month_and_final_coverage(tmp_path, path):
    update_month(path, [batch(0, 1, pd.DataFrame())], [(START, START + MS)])
    assert coverage(path) == [(START, START + MS)]
    pd.testing.assert_frame_equal(
        ParquetTickStorage(tmp_path).read_ticks("A"), empty_ticks()
    )
    update_month(path, [batch(1, 2, ticks([1]))], [(START + MS, START + 2 * MS)])
    assert coverage(path) == [(START + MS, START + 2 * MS)]
    update_month(path, [batch(1, 2, empty_ticks())], [])
    pd.testing.assert_frame_equal(
        ParquetTickStorage(tmp_path).read_ticks("A"), ticks([1])
    )


@pytest.mark.parametrize("failure", ["source", "writer", "replace"])
def test_failed_update_preserves_original_and_removes_temp(path, monkeypatch, failure):
    update_month(path, [batch(0, 1, ticks([0]))], [(START, START + MS)])
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError(failure)

    def replies():
        yield batch(1, 2, ticks([1]))
        if failure == "source":
            fail()

    if failure == "writer":
        monkeypatch.setattr(pq.ParquetWriter, "write_table", fail)
    if failure == "replace":
        monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match=failure):
        update_month(path, replies(), [], row_group_size=1)
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing modes")
def test_external_reader_denying_replace_preserves_month(path):
    update_month(path, [batch(0, 1, ticks([0]))], [(START, START + MS)])
    before = path.read_bytes()
    with path.open("rb"), pytest.raises(PermissionError):
        update_month(path, [batch(1, 2, ticks([1]))], [(START, START + 2 * MS)])
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]
    assert update_month(path, [batch(1, 2, ticks([1]))], [(START, START + 2 * MS)]) == 1


def test_reject_invalid_batches_and_group_size(path):
    with pytest.raises(ValueError, match="row_group_size"):
        update_month(path, [], [], row_group_size=0)
    with pytest.raises(ValueError, match="disjoint"):
        update_month(path, [batch(0, 3, ticks([0])), batch(2, 4, ticks([2]))], [])
    with pytest.raises(ValueError, match="outside"):
        update_month(path, [batch(0, 1, ticks([1]))], [])
    assert not list(path.parent.iterdir())
