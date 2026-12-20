import logging
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import analytics
from .analytics import Price
from .config import TickConfig
from .dates import Timestamp, sync_bounds
from .exceptions import ValidationError
from .logging_config import configure_logging
from .models import HistoryInfo, SyncStats
from .source import MT5Source, TickSource, candle_period
from .storage import ParquetTickStorage
from .sync import SyncSession, instrument_info
from .validation import Calendar, ValidationReport, validate_history

logger = logging.getLogger(__name__)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("ms")


def _prices(price: Price) -> list[str]:
    return ["time_msc", "bid", "ask"] if price == "mid" else ["time_msc", price]


class TickManager:
    def __init__(
        self,
        data_dir: Path | str | None = None,
        *,
        source: TickSource | None = None,
        config: TickConfig | None = None,
        progress: bool | None = None,
    ) -> None:
        config = config or TickConfig()
        if data_dir is not None:
            config = replace(config, data_dir=data_dir)
        if progress is not None:
            config = replace(config, progress=progress)
        self.config = config
        if config.log_file is not None:
            configure_logging(config.log_file, config.log_level)
        self._storage = ParquetTickStorage(config.data_dir)
        self._source = source
        self.last_sync = SyncStats()

    def _session(self) -> SyncSession:
        self.last_sync = SyncStats()
        return SyncSession(self._storage, self.config, self._source, self.last_sync)

    def sync(
        self,
        symbol: str | Sequence[str],
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        period: str | None = None,
        force: bool = False,
        chunk_size: str | timedelta | None = None,
        continue_on_error: bool = False,
    ) -> int | dict[str, int | Exception]:
        """Fetch uncovered parts of [start, end), or recheck the whole range with force."""
        now = _now()
        bounds = sync_bounds(start, end, period, now)
        logger.info("Sync %s [%s, %s)", symbol, *bounds)
        results = self._session().run(
            [symbol] if isinstance(symbol, str) else symbol,
            bounds,
            now,
            force=force,
            chunk_size=chunk_size,
            continue_on_error=continue_on_error and not isinstance(symbol, str),
        )
        if not isinstance(symbol, str):
            return results
        result = results[symbol]
        if isinstance(result, Exception):
            raise result
        return result

    def resync(
        self, symbol: str, start: Timestamp, end: Timestamp | None = None
    ) -> int:
        result = self.sync(symbol, start, end, force=True)
        assert isinstance(result, int)
        return result

    def sync_month(self, symbol: str, year: int, month: int) -> int:
        start = date(year, month, 1)
        end = date(year + month // 12, month % 12 + 1, 1)
        result = self.sync(symbol, start, end)
        assert isinstance(result, int)
        return result

    def sync_year(self, symbol: str, year: int) -> int:
        result = self.sync(symbol, date(year, 1, 1), date(year + 1, 1, 1))
        assert isinstance(result, int)
        return result

    def update(
        self, symbol: str, *, recheck_last: str | timedelta | None = None
    ) -> int:
        """Fill holes and extend local history up to now, optionally refreshing the tail."""
        span = self.config.recheck_last if recheck_last is None else recheck_last
        result = self._session().run([symbol], None, _now(), recheck_last=span)[symbol]
        if isinstance(result, Exception):
            raise result
        return result

    def update_all(
        self,
        *,
        continue_on_error: bool = False,
        recheck_last: str | timedelta | None = None,
    ) -> dict[str, int | Exception]:
        span = self.config.recheck_last if recheck_last is None else recheck_last
        return self._session().run(
            self.list_symbols(),
            None,
            _now(),
            recheck_last=span,
            continue_on_error=continue_on_error,
        )

    def read_ticks(
        self,
        symbol: str,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        columns: Sequence[str] | None = None,
        auto_sync: bool = False,
    ) -> pd.DataFrame:
        if auto_sync:
            if start is None:
                raise ValidationError("auto_sync requires an explicit start")
            self.sync(symbol, start, end)
        ticks = self._storage.read_ticks(symbol, start, end, columns=columns)
        logger.info("Read %d ticks for %s", len(ticks), symbol)
        return ticks

    def iter_ticks(
        self,
        symbol: str,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        columns: Sequence[str] | None = None,
        batch_size: int = 100_000,
    ) -> Iterator[pd.DataFrame]:
        return self._storage.iter_ticks(
            symbol, start, end, columns=columns, batch_size=batch_size
        )

    def last_ticks(
        self, symbol: str, count: int = 1000, *, columns: Sequence[str] | None = None
    ) -> pd.DataFrame:
        return self._storage.last_ticks(symbol, count, columns=columns)

    def last_tick(self, symbol: str) -> dict | None:
        ticks = self.last_ticks(symbol, 1)
        return None if ticks.empty else ticks.to_dict("records")[0]

    def get_candles(
        self,
        symbol: str,
        timeframe: str,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        count: int | None = None,
        include_current: bool = False,
    ) -> pd.DataFrame:
        """Request native MT5 bars by UTC opening time or by terminal position."""
        self._storage.validate_symbol(symbol)
        period = candle_period(timeframe)
        if self._source is not None:
            raise ValidationError(
                "Native candles require the default MT5 source; use ohlcv for local ticks"
            )
        if start is not None:
            if count is not None or include_current:
                raise ValidationError(
                    "count and include_current are only for positional requests"
                )
            bounds = sync_bounds(start, end, None, _now())
        else:
            if end is not None:
                raise ValidationError("end requires start")
            count = 100 if count is None else count
            if type(count) is not int or count < 1:
                raise ValidationError("count must be a positive integer")
            bounds = None
        session = SyncSession(self._storage, self.config, None, SyncStats())
        with session.stack:
            source = session.retry(
                lambda: session.stack.enter_context(MT5Source()), connect=True
            )
            session.retry(lambda: source.instrument(symbol))
            bars = session.retry(
                lambda: source.rates(
                    symbol,
                    period,
                    bounds=bounds,
                    count=count,
                    include_current=include_current,
                )
            )
        logger.info("Received %d MT5 candles for %s (%s)", len(bars), symbol, period)
        return bars

    def ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        price: Price = "bid",
    ) -> pd.DataFrame:
        bars = analytics.candles(
            self.read_ticks(symbol, start, end, columns=_prices(price)),
            timeframe,
            price,
        )
        logger.info(
            "Aggregated %d %s candles for %s (%s)", len(bars), timeframe, symbol, price
        )
        return bars

    def spread_stats(
        self,
        symbol: str,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        group_by: str | None = None,
    ) -> pd.DataFrame:
        return analytics.spread_stats(
            self.read_ticks(symbol, start, end, columns=_prices("mid")), group_by
        )

    def tick_activity(
        self,
        symbol: str,
        timeframe: str = "1h",
        start: Timestamp | None = None,
        end: Timestamp | None = None,
    ) -> pd.Series:
        return analytics.tick_activity(
            self.read_ticks(symbol, start, end, columns=["time_msc"]), timeframe
        )

    def tick_bars(
        self,
        symbol: str,
        ticks: int,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        price: Price = "bid",
    ) -> pd.DataFrame:
        return analytics.tick_bars(
            self.read_ticks(symbol, start, end, columns=_prices(price)), ticks, price
        )

    def _point(self, symbol: str, point_size: float | None) -> float:
        if point_size is not None:
            return point_size
        point = instrument_info(self._storage.symbol_dir(symbol)).get("point")
        if not point:
            raise ValidationError(
                "Specify point_size for symbols without MT5 instrument metadata"
            )
        return float(point)

    def range_bars(
        self,
        symbol: str,
        points: float,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        point_size: float | None = None,
        price: Price = "bid",
    ) -> pd.DataFrame:
        step = self._point(symbol, point_size)
        return analytics.range_bars(
            self.read_ticks(symbol, start, end, columns=_prices(price)),
            points,
            step,
            price,
        )

    def renko(
        self,
        symbol: str,
        points: float,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        point_size: float | None = None,
        price: Price = "bid",
    ) -> pd.DataFrame:
        step = self._point(symbol, point_size)
        return analytics.renko(
            self.read_ticks(symbol, start, end, columns=_prices(price)),
            points,
            step,
            price,
        )

    def volume_bars(
        self,
        symbol: str,
        volume: float,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
        *,
        price: Price = "last",
    ) -> pd.DataFrame:
        fields = [*_prices(price), "volume", "volume_real", "flags"]
        return analytics.volume_bars(
            self.read_ticks(symbol, start, end, columns=fields), volume, price
        )

    def validate(
        self,
        symbol: str,
        *,
        gap_threshold: str | timedelta = "1h",
        calendar: Calendar | None = None,
        max_spread: float | None = None,
        max_jump: float | None = None,
        stale_after: str | timedelta | None = None,
        duplicate_threshold: int | None = None,
        digits: int | None = None,
        start: Timestamp | None = None,
        end: Timestamp | None = None,
    ) -> ValidationReport:
        if digits is None:
            digits = instrument_info(self._storage.symbol_dir(symbol)).get("digits")
        return validate_history(
            self._storage,
            symbol,
            gap_threshold,
            calendar=calendar,
            max_spread=max_spread,
            max_jump=max_jump,
            stale_after=stale_after,
            duplicate_threshold=duplicate_threshold,
            digits=digits,
            start=start,
            end=end,
        )

    def list_symbols(self) -> list[str]:
        return self._storage.list_symbols()

    def history(self, symbol: str) -> HistoryInfo:
        return self._storage.history(symbol)
