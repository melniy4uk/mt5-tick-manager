import json
import logging
import ntpath
import re
import sqlite3
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing, contextmanager, nullcontext
from itertools import chain
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile
from typing import IO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .dates import Interval, Timestamp, merge_intervals, utc
from .exceptions import StorageError
from .models import HistoryInfo

if sys.platform == "win32":
    from ._windows import open_shared, replace_open_file

logger = logging.getLogger(__name__)
type TickBatch = tuple[pd.Timestamp, pd.Timestamp, pd.DataFrame]

TICK_TYPES = {
    "time": "int64",
    "time_msc": "int64",
    "bid": "float64",
    "ask": "float64",
    "last": "float64",
    "volume": "uint64",
    "flags": "uint32",
    "volume_real": "float64",
}
_COVERAGE = b"mt5_tick_manager.coverage"
_BATCH_SIZE = 100_000


def empty_ticks() -> pd.DataFrame:
    return pd.DataFrame(
        {name: pd.Series(dtype=dtype) for name, dtype in TICK_TYPES.items()}
    )


@contextmanager
def _open_parquet(path: Path) -> Iterator[pq.ParquetFile]:
    # Keep one snapshot per month, even while the caller pauses between batches.
    if sys.platform == "win32":
        with (
            open(path, "rb", opener=open_shared) as stream,
            pq.ParquetFile(stream) as file,
        ):
            yield file
    else:
        with pq.ParquetFile(path) as file:
            yield file


def coverage(path: Path, footer: pq.FileMetaData | None = None) -> list[Interval]:
    if footer is None:
        if not path.exists():
            return []
        with _open_parquet(path) as file:
            footer = file.metadata
    metadata = footer.metadata or {}
    intervals = json.loads(metadata.get(_COVERAGE, b"[]"))
    month = pd.Timestamp(path.stem, tz="UTC")
    result = [(utc(start), utc(end)) for start, end in intervals]
    if any(
        not month <= start < end <= month + pd.offsets.MonthBegin()
        for start, end in result
    ):
        raise ValueError(f"Invalid coverage in {path}")
    return merge_intervals(result)


def normalize_ticks(frame: pd.DataFrame) -> pd.DataFrame:
    for column in ("volume", "flags"):
        if (
            not pd.api.types.is_integer_dtype(frame[column])
            or (frame[column] < 0).any()
        ):
            raise ValueError(f"{column} must contain non-negative integers")
    if (frame["flags"] > 2**32 - 1).any():
        raise ValueError("flags must fit uint32")
    return frame.astype(TICK_TYPES)


def _millis(stamp: pd.Timestamp) -> int:
    return stamp.ceil("ms").value // 1_000_000


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    if frame["time_msc"].is_monotonic_increasing:
        return frame
    return frame.sort_values("time_msc", kind="stable", ignore_index=True)


def _in_order(file: pq.ParquetFile, groups: list[int], size: int) -> bool:
    previous = None
    for batch in file.iter_batches(
        batch_size=size, row_groups=groups, columns=["time_msc"]
    ):
        times = batch.column(0).to_pandas()
        if not times.is_monotonic_increasing or (
            previous is not None and previous > times.iat[0]
        ):
            return False
        previous = times.iat[-1]
    return True


def _sort_legacy(frames: Iterator[pd.DataFrame], size: int) -> Iterator[pd.DataFrame]:
    # A disordered legacy file can have overlapping runs across arbitrary batch
    # boundaries. Use a temporary on-disk sort, with rowid breaking ties stably.
    # Pack numeric MT5 fields rather than narrowing unsigned volumes to SQL ints.
    first = next(frames)
    types = {"i": "q", "u": "Q", "f": "d"}
    row = Struct("=" + "".join(types[t.kind] for t in first.dtypes))
    key = list(first.columns).index("time_msc")
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE ticks (ms INTEGER, data BLOB)")
        for frame in chain((first,), frames):
            db.executemany(
                "INSERT INTO ticks VALUES (?, ?)",
                (
                    (int(r[key]), row.pack(*r))
                    for r in frame.itertuples(index=False, name=None)
                ),
            )
        result = db.execute("SELECT data FROM ticks ORDER BY ms, rowid")
        while rows := result.fetchmany(size):
            yield pd.DataFrame.from_records(
                (row.unpack(data) for (data,) in rows), columns=first.columns
            ).astype(first.dtypes)


def _drop_prefix[T: (pa.RecordBatch, pd.DataFrame)](
    batches: Iterator[T], skip: int
) -> Iterator[T]:
    for batch in batches:
        if skip < len(batch):
            yield batch[skip:] if skip else batch
        skip = max(0, skip - len(batch))


def _read_batches(
    file: pq.ParquetFile,
    groups: list[int],
    columns: list[str] | None,
    size: int,
    lower: int | None = None,
    upper: int | None = None,
    *,
    skip: int = 0,
) -> Iterator[pd.DataFrame]:
    if not groups:
        return
    # Both generations of the managed writer store sorted months. Files without
    # coverage predate that guarantee; check only their time column if necessary.
    legacy = _COVERAGE not in (file.metadata.metadata or {})
    fields = columns
    if columns is not None:
        if (
            legacy or lower is not None or upper is not None
        ) and "time_msc" not in columns:
            fields = [*columns, "time_msc"]
        missing = set(fields or columns).difference(file.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing tick columns: {sorted(missing)}")
    single = legacy and sum(file.metadata.row_group(i).num_rows for i in groups) <= size
    spill = legacy and not single and not _in_order(file, groups, size)
    batches = file.iter_batches(batch_size=size, row_groups=groups, columns=fields)
    # Discard the unwanted prefix in Arrow unless legacy rows need sorting first.
    if skip and not (single or spill):
        batches = _drop_prefix(batches, skip)
        skip = 0
    frames = (batch.to_pandas() for batch in batches)
    if single:
        frames = map(_ordered, frames)
    elif spill:
        frames = _sort_legacy(frames, size)
    if skip:
        frames = _drop_prefix(frames, skip)
    for frame in frames:
        if lower is not None or upper is not None:
            times = frame["time_msc"]
            left = times.searchsorted(lower) if lower is not None else 0
            right = times.searchsorted(upper) if upper is not None else len(frame)
            frame = frame.iloc[left:right]
        if not frame.empty:
            if columns is not None:
                frame = frame[columns]
            yield frame.reset_index(drop=True)


def _merge_batches(
    existing: Iterator[pd.DataFrame], batches: Iterable[TickBatch]
) -> Iterator[pd.DataFrame]:
    old = next(existing, None)
    previous = None
    for begin, finish, frame in batches:
        if begin >= finish or (previous is not None and begin < previous):
            raise ValueError("Tick batches must be chronological and disjoint")
        previous = finish
        if not len(frame):
            continue
        new = _ordered(normalize_ticks(frame))
        last = new["time_msc"].iat[-1]
        if new["time_msc"].iat[0] < _millis(begin) or last >= _millis(finish):
            raise ValueError("Tick outside batch interval")
        while old is not None and old["time_msc"].iat[0] <= last:
            if old["time_msc"].iat[-1] < new["time_msc"].iat[0]:
                yield old
                old = next(existing, None)
                continue
            stop = old["time_msc"].searchsorted(last, side="right")
            # Leave the final millisecond pending: it may continue into the next
            # old batch. Include it in the replacement test but emit it only once.
            cut = new["time_msc"].searchsorted(old["time_msc"].iat[-1])
            part = old.iloc[:stop]
            keep = ~part["time_msc"].isin(new["time_msc"].iloc[: cut + 1])
            retained = part.loc[keep]
            if cut and not retained.empty:
                yield _ordered(pd.concat([retained, new.iloc[:cut]], ignore_index=True))
            elif cut:
                yield new.iloc[:cut]
            elif not retained.empty:
                yield retained
            new = new.iloc[cut:]
            old = old.iloc[stop:] if stop < len(old) else next(existing, None)
        if not new.empty:
            yield new
    if old is not None:
        yield old
    yield from existing


def _write_groups(
    writer: pq.ParquetWriter, frames: Iterable[pd.DataFrame], size: int
) -> int:
    # Coalesce small pieces into full row groups, retaining at most one partial
    # group between chunks. Arrow slices/concatenation share the column buffers.
    pending = []
    buffered = total = 0
    for frame in frames:
        table = pa.Table.from_pandas(frame, schema=writer.schema, preserve_index=False)
        total += len(table)
        pending.append(table)
        buffered += len(table)
        if buffered >= size:
            table = pa.concat_tables(pending)
            stop = buffered - buffered % size
            writer.write_table(table.slice(0, stop), row_group_size=size)
            buffered -= stop
            pending = [table.slice(stop)] if buffered else []
    if buffered:
        writer.write_table(pa.concat_tables(pending), row_group_size=size)
    return total


@contextmanager
def _atomic_output(path: Path) -> Iterator[IO[bytes]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        # Own the OS handle even if ParquetWriter fails during open or close.
        with NamedTemporaryFile(
            dir=path.parent, prefix=".", suffix=".tmp", delete=False
        ) as temp:
            temp_path = Path(temp.name)
            yield temp
        try:
            temp_path.replace(path)
        except PermissionError as exc:
            if sys.platform != "win32" or exc.winerror not in (5, 32):
                raise
            # MoveFileEx can reject an open target even with FILE_SHARE_DELETE.
            replace_open_file(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def update_month(
    path: Path,
    batches: Iterable[TickBatch],
    intervals: list[Interval],
    *,
    compression: str | None = "zstd",
    row_group_size: int = _BATCH_SIZE,
) -> int:
    """Atomically merge disjoint replies and return the number of incoming rows."""
    downloaded = 0

    def counted() -> Iterator[TickBatch]:
        nonlocal downloaded
        for begin, finish, frame in batches:
            downloaded += len(frame)
            yield begin, finish, frame

    if not isinstance(row_group_size, int) or row_group_size <= 0:
        raise ValueError("row_group_size must be positive")
    bounds = [
        (start.isoformat(), end.isoformat())
        for start, end in merge_intervals(intervals)
    ]
    schema = pa.Schema.from_pandas(empty_ticks(), preserve_index=False)
    schema = schema.with_metadata(
        {**(schema.metadata or {}), _COVERAGE: json.dumps(bounds).encode()}
    )
    with (
        _atomic_output(path) as temp,
        pq.ParquetWriter(
            temp,
            schema,
            compression=compression or "NONE",
            # PyArrow supports a per-column list, unlike its bool-only type hint.
            use_dictionary=[c for c in schema.names if c != "time_msc"],  # pyright: ignore[reportArgumentType]
            column_encoding={"time_msc": "DELTA_BINARY_PACKED"},
            sorting_columns=[pq.SortingColumn(schema.get_field_index("time_msc"))],
        ) as writer,
        _open_parquet(path) if path.exists() else nullcontext() as file,
    ):
        existing = iter(())
        if file is not None:
            groups = list(range(file.num_row_groups))
            existing = (
                normalize_ticks(frame)
                for frame in _read_batches(file, groups, None, row_group_size)
            )
        total = _write_groups(
            writer, _merge_batches(existing, counted()), row_group_size
        )
    logger.info("Saved %s (%d ticks)", path, total)
    return downloaded


def _columns(columns: Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str) or not len(columns):
        raise ValueError("columns must be a non-empty sequence of tick columns")
    if len(set(columns)) != len(columns) or any(c not in TICK_TYPES for c in columns):
        raise ValueError(f"Unknown or duplicate tick columns: {columns}")
    return list(columns)


def _collect(
    frames: Iterable[pd.DataFrame], columns: Sequence[str] | None
) -> pd.DataFrame:
    parts = list(frames)
    if parts:
        return pd.concat(parts, ignore_index=True)
    empty = empty_ticks()
    return empty if columns is None else empty[list(columns)]


def _range_groups(
    meta: pq.FileMetaData, lower: int | None, upper: int | None
) -> list[int]:
    if lower is None and upper is None:
        return list(range(meta.num_row_groups))
    index = meta.schema.names.index("time_msc")
    groups = []
    for i in range(meta.num_row_groups):
        stats = meta.row_group(i).column(index).statistics
        if stats is not None and stats.has_min_max:
            if lower is not None and stats.max < lower:
                continue
            if upper is not None and stats.min >= upper:
                continue
        groups.append(i)
    return groups


def _tail_groups(meta: pq.FileMetaData, count: int) -> tuple[list[int], int]:
    first = meta.num_row_groups
    rows = 0
    while first and rows < count:
        first -= 1
        rows += meta.row_group(first).num_rows
    groups = list(range(first, meta.num_row_groups))
    if first and _COVERAGE not in (meta.metadata or {}):
        # For legacy data an earlier group can contain newer ticks. Equality is
        # safe to skip: later physical rows win ties in a stable tail.
        index = meta.schema.names.index("time_msc")
        stats = [
            meta.row_group(i).column(index).statistics
            for i in range(meta.num_row_groups)
        ]
        if not all(s is not None and s.has_min_max for s in stats[first:]):
            return list(range(meta.num_row_groups)), meta.num_rows
        floor = min(s.min for s in stats[first:])
        extra = [
            i
            for i, s in enumerate(stats[:first])
            if s is None or not s.has_min_max or s.max > floor
        ]
        groups = extra + groups
        rows += sum(meta.row_group(i).num_rows for i in extra)
    return groups, rows


class ParquetTickStorage:
    def __init__(self, data_dir: Path | str) -> None:
        self._data_dir = Path(data_dir)

    @staticmethod
    def validate_symbol(symbol: str) -> None:
        if (
            not symbol
            or symbol in {".", ".."}
            or symbol.endswith((".", " "))
            or any(c in symbol for c in "/\\:\0")
            or ntpath.isreserved(symbol)
        ):
            raise ValueError("symbol must be a single directory name")

    def symbol_dir(self, symbol: str, *, create: bool = False) -> Path:
        self.validate_symbol(symbol)
        directory = self._data_dir / symbol
        if create:
            directory.mkdir(parents=True, exist_ok=True)
        # Check *after* mkdir in case another process created a differently
        # cased directory first. WindowsPath equality ignores case.
        if sys.platform == "win32" and directory.exists():
            actual = directory.resolve(strict=True).name
            if actual != symbol:
                raise StorageError(
                    f"Symbol {symbol!r} conflicts with existing directory {actual!r}"
                )
        return directory

    def files(self, symbol: str) -> Iterator[Path]:
        for path in sorted(self.symbol_dir(symbol).glob("*.parquet")):
            if re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", path.stem) and path.is_file():
                yield path

    def list_symbols(self) -> list[str]:
        if not self._data_dir.exists():
            return []
        return sorted(
            directory.name
            for directory in self._data_dir.iterdir()
            if directory.is_dir() and any(self.files(directory.name))
        )

    def history(self, symbol: str) -> HistoryInfo:
        count = size = 0
        intervals = []
        first = last = None
        for path in self.files(symbol):
            with _open_parquet(path) as file:
                metadata = file.metadata
                size += path.stat().st_size
                count += metadata.num_rows
                intervals.extend(coverage(path, metadata))
                if not metadata.num_rows:
                    continue
                index = metadata.schema.names.index("time_msc")
                stats = [
                    metadata.row_group(i).column(index).statistics
                    for i in range(metadata.num_row_groups)
                ]
                if all(s is not None and s.has_min_max for s in stats):
                    low, high = min(s.min for s in stats), max(s.max for s in stats)
                else:
                    low = high = None
                    for batch in file.iter_batches(_BATCH_SIZE, columns=["time_msc"]):
                        times = batch.column(0).to_pandas()
                        low = times.min() if low is None else min(low, times.min())
                        high = times.max() if high is None else max(high, times.max())
            if low is None or high is None:
                raise ValueError(f"Missing time_msc data in {path}")
            first = low if first is None else min(first, low)
            last = high if last is None else max(last, high)
        return HistoryInfo(
            symbol,
            count,
            size,
            pd.Timestamp(int(first), unit="ms", tz="UTC")
            if first is not None
            else None,
            pd.Timestamp(int(last), unit="ms", tz="UTC") if last is not None else None,
            tuple(merge_intervals(intervals)),
        )

    def iter_ticks(
        self,
        symbol: str,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        columns: Sequence[str] | None = None,
        batch_size: int = _BATCH_SIZE,
    ) -> Iterator[pd.DataFrame]:
        """Yield chronological, nonempty batches in the UTC interval [start, end)."""
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be positive")
        fields = _columns(columns)
        left = utc(start) if start is not None else None
        right = utc(end) if end is not None else None
        if left is not None and right is not None and left > right:
            raise ValueError("start must not be after end")
        lower = _millis(left) if left is not None else None
        upper = _millis(right) if right is not None else None
        if lower is not None and lower == upper:
            self.symbol_dir(symbol)
            return
        for path in self.files(symbol):
            month = pd.Timestamp(path.stem, tz="UTC")
            if left is not None and month + pd.offsets.MonthBegin() <= left:
                continue
            if right is not None and month >= right:
                break
            with _open_parquet(path) as file:
                groups = _range_groups(file.metadata, lower, upper)
                yield from _read_batches(file, groups, fields, batch_size, lower, upper)

    def read_ticks(
        self,
        symbol: str,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Materialize the requested columns in the UTC interval [start, end)."""
        frames = self.iter_ticks(symbol, start, end, columns=columns)
        return _collect(frames, columns)

    def last_ticks(
        self, symbol: str, count: int = 1000, *, columns: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Read the most recent ticks, returning them in chronological order."""
        if not isinstance(count, int) or count < 0:
            raise ValueError("count must be non-negative")
        fields = _columns(columns)
        parts = []
        for path in reversed(list(self.files(symbol))):
            if not count:
                break
            with _open_parquet(path) as file:
                groups, rows = _tail_groups(file.metadata, count)
                skip = max(0, rows - count)
                frames = _read_batches(file, groups, fields, _BATCH_SIZE, skip=skip)
                parts.append(list(frames))
                count = max(0, count - rows)
        return _collect(chain.from_iterable(reversed(parts)), fields)
