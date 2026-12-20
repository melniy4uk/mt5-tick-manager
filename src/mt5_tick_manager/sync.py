import json
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import pandas as pd
from filelock import FileLock, Timeout
from tqdm import tqdm

from .config import TickConfig
from .dates import Interval, chunks, duration, merge_intervals, missing_intervals
from .exceptions import (
    DataFetchError,
    MT5ConnectionError,
    StorageError,
    ValidationError,
)
from .models import SyncStats
from .source import MT5Source, TickSource
from .storage import (
    TICK_TYPES,
    ParquetTickStorage,
    TickBatch,
    _atomic_output,
    coverage,
    empty_ticks,
    update_month,
)

logger = logging.getLogger(__name__)


def _batch(frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise DataFetchError("Tick source must return a DataFrame")
    if not len(frame):
        return empty_ticks()
    missing = set(TICK_TYPES).difference(frame.columns)
    if missing or not frame.columns.is_unique:
        raise ValidationError(
            f"Invalid tick schema; missing columns: {sorted(missing)}"
        )
    times = frame["time_msc"]
    if times.isna().any() or not pd.api.types.is_integer_dtype(times):
        raise ValidationError("time_msc must contain integer milliseconds")
    seconds = frame["time"]
    if seconds.isna().any() or not pd.api.types.is_integer_dtype(seconds):
        raise ValidationError("time must contain integer seconds")
    # Check even the rows about to be clipped. A unit mismatch can otherwise
    # turn a nonempty reply into permanently cached empty coverage.
    if (seconds != times // 1000).any():
        raise ValidationError("time disagrees with time_msc")
    inside = times.between(
        start.value // 1_000_000, end.value // 1_000_000, inclusive="left"
    )
    return frame.loc[inside, list(TICK_TYPES)]


def _metadata(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise StorageError(f"Cannot read {path}") from exc
    if not isinstance(data, dict):
        raise StorageError(f"Invalid metadata in {path}")
    return data


def _save(path: Path, data: dict) -> None:
    with _atomic_output(path) as output:
        output.write(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode()
        )


# Arrow dataset discovery skips hidden files in the Parquet directory.
_INSTRUMENT = ".instrument.json"


def instrument_info(directory: Path) -> dict:
    path = directory / _INSTRUMENT
    return _metadata(path) if path.exists() else {}


def _bind_server(directory: Path, source: TickSource, timeout: float) -> None:
    broker, server = getattr(source, "broker", None), getattr(source, "server", None)
    identified = all(isinstance(s, str) and s.strip() for s in (broker, server))
    path = directory / "metadata.json"
    with FileLock(directory / ".metadata.lock", timeout=timeout):
        if path.exists():
            stored = _metadata(path)
            if not identified or (stored.get("broker"), stored.get("server")) != (
                broker,
                server,
            ):
                raise StorageError(
                    f"Broker/server mismatch for {directory}: expected {stored.get('broker')} / {stored.get('server')}"
                )
        elif identified:
            if any(directory.glob("*/*.parquet")):
                logger.warning(
                    "Binding legacy history in %s to %s / %s; verify its origin",
                    directory,
                    broker,
                    server,
                )
            _save(
                path,
                {
                    "broker": broker,
                    "server": server,
                    "timezone": "UTC",
                    "schema_version": 1,
                },
            )


class SyncSession:
    """A batch of symbols shares a UTC cutoff, stats and a lazily opened connection."""

    def __init__(
        self,
        storage: ParquetTickStorage,
        config: TickConfig,
        source: TickSource | None,
        stats: SyncStats,
    ):
        self.storage = storage
        self.config = config
        self.source = source
        self.stats = stats
        self.stack = ExitStack()

    def retry[T](self, action: Callable[[], T], *, connect: bool = False) -> T:
        for attempt in range(self.config.retries + 1):
            try:
                return action()
            except (ConnectionError, TimeoutError) as exc:
                if attempt == self.config.retries:
                    error = MT5ConnectionError if connect else DataFetchError
                    raise error(str(exc)) from exc
                delay = self.config.retry_delay * (attempt + 1)
                logger.warning(
                    "%s; retry %d/%d in %.1fs",
                    exc,
                    attempt + 1,
                    self.config.retries,
                    delay,
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _prepare(self, directory: Path, symbol: str) -> TickSource:
        if self.source is None:
            self.source = self.retry(
                lambda: self.stack.enter_context(MT5Source()), connect=True
            )
        source = self.source
        _bind_server(directory.parent, source, self.config.lock_timeout)
        if isinstance(source, MT5Source):
            details = self.retry(lambda: source.instrument(symbol))
            if details != instrument_info(directory):
                _save(directory / _INSTRUMENT, details)
        return source

    def _batches(
        self,
        source: TickSource,
        symbol: str,
        pending: list[Interval],
        size: pd.Timedelta | None,
    ) -> Iterator[TickBatch]:
        for begin, finish in chunks(pending, size):
            logger.debug("Fetch %s [%s, %s)", symbol, begin, finish)
            frame = self.retry(
                lambda a=begin, b=finish: source.fetch(
                    symbol, a.to_pydatetime(), b.to_pydatetime()
                )
            )
            yield begin, finish, _batch(frame, begin, finish)
            del frame

    def _sync_one(
        self,
        directory: Path,
        symbol: str,
        bounds: Interval | None,
        now: pd.Timestamp,
        size: pd.Timedelta | None,
        force: bool,
        recheck: pd.Timedelta | None,
    ) -> int:
        if bounds is None:
            info = self.storage.history(symbol)
            starts = [a for a, _ in info.covered_intervals]
            if info.first_tick is not None:
                starts.append(info.first_tick)
            if not starts:
                raise ValidationError(
                    f"No local history for {symbol}; call sync with a start date first"
                )
            bounds = min(starts), now
        left, right = bounds
        count = 0
        source = None
        with tqdm(
            total=(right - left).total_seconds(),
            unit="s",
            desc=symbol,
            disable=not self.config.progress,
        ) as progress:
            while left < right:
                month = left.normalize().replace(day=1)
                stop = min(month + pd.offsets.MonthBegin(), right)
                path = directory / f"{month:%Y-%m}.parquet"
                covered = coverage(path)
                pending = list(missing_intervals(left, stop, [] if force else covered))
                if recheck is not None and now - recheck < stop:
                    pending = merge_intervals(
                        [*pending, (max(left, now - recheck), stop)]
                    )
                if pending:
                    if source is None:
                        source = self._prepare(directory, symbol)
                    batches = self._batches(source, symbol, pending, size)
                    loaded = update_month(
                        path,
                        batches,
                        covered + pending,
                        compression=self.config.compression,
                        row_group_size=self.config.row_group_size,
                    )
                    count += loaded
                    self.stats.downloaded += loaded
                    self.stats.files_updated += 1
                    self.stats.size_bytes += path.stat().st_size
                    logger.info("%s | %s | %d ticks fetched", symbol, path.stem, loaded)
                else:
                    self.stats.skipped_months += 1
                    logger.info("%s | %s | already synchronized", symbol, path.stem)
                progress.update((stop - left).total_seconds())
                left = stop
        return count

    def run(
        self,
        symbols: Sequence[str],
        bounds: Interval | None,
        now: pd.Timestamp,
        *,
        force: bool = False,
        chunk_size: str | timedelta | None = None,
        recheck_last: str | timedelta | None = None,
        continue_on_error: bool = False,
    ) -> dict[str, int | Exception]:
        span = self.config.chunk_size if chunk_size is None else chunk_size
        size = None if span == "1M" else duration(span)
        recheck = duration(recheck_last) if recheck_last is not None else None
        results: dict[str, int | Exception] = {}
        started = time.perf_counter()
        try:
            with self.stack:
                for symbol in dict.fromkeys(symbols):
                    try:
                        empty = bounds is not None and bounds[0] == bounds[1]
                        directory = self.storage.symbol_dir(symbol, create=not empty)
                        if empty:
                            results[symbol] = 0
                            continue
                        # Coverage must be read *after* taking the lock, not just before replacement.
                        try:
                            with FileLock(
                                directory / ".sync.lock",
                                timeout=self.config.lock_timeout,
                            ):
                                results[symbol] = self._sync_one(
                                    directory, symbol, bounds, now, size, force, recheck
                                )
                        except Timeout as exc:
                            raise StorageError(
                                f"Timed out locking {exc.lock_file}"
                            ) from exc
                    except Exception as exc:
                        self.stats.errors += 1
                        logger.exception("Sync failed for %s", symbol)
                        if not continue_on_error:
                            raise
                        results[symbol] = exc
        finally:
            stats = self.stats
            stats.elapsed = time.perf_counter() - started
            logger.info(
                "Synchronization summary | %d ticks | %d skipped months | %d updated files (%d bytes) | %.2fs | %.0f ticks/s | %d errors",
                stats.downloaded,
                stats.skipped_months,
                stats.files_updated,
                stats.size_bytes,
                stats.elapsed,
                stats.ticks_per_second,
                stats.errors,
            )
        return results
