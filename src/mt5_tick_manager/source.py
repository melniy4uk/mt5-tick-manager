import logging
from datetime import datetime
from importlib import import_module
from typing import Protocol, Self

import pandas as pd

from .exceptions import (
    DataFetchError,
    MT5ConnectionError,
    SymbolNotFoundError,
    ValidationError,
)

logger = logging.getLogger(__name__)


_PERIODS = {
    **{f"{n}min": f"M{n}" for n in (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30)},
    **{f"{n}h": f"H{n}" for n in (1, 2, 3, 4, 6, 8, 12)},
    "1d": "D1",
    "1w": "W1",
    "1mo": "MN1",
}
_RATE_COLUMNS = ["open", "high", "low", "close", "tick_volume", "spread", "real_volume"]


def candle_period(timeframe: str) -> str:
    value = timeframe.strip().lower()
    if value.endswith("m") and value[:-1].isdigit():
        value += "in"
    period = _PERIODS.get(value, value.upper())
    if period not in _PERIODS.values():
        raise ValidationError(f"Unsupported MT5 timeframe: {timeframe}")
    return period


class TickSource(Protocol):
    def fetch(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Return ticks for [start, end) in UTC; raise on failure."""
        ...


class MT5Source:
    """Own one connection per sync and detect account switches during a fetch."""

    def _error(
        self,
        operation: str,
        error: type[RuntimeError],
        status: tuple[int, str] | None = None,
    ) -> RuntimeError:
        code, detail = status if status is not None else self._mt5.last_error()
        message = f"MT5 {operation} failed: {code}, {detail}"
        # IPC send/receive, connection and timeout errors can be transient.
        if code in {-10000, -10001, -10002, -10003, -10004, -10005}:
            raise ConnectionError(message)
        return error(message)

    def _identity(self) -> tuple[str, str]:
        account = self._mt5.account_info()
        if account is None:
            raise self._error("account_info", MT5ConnectionError)
        if not all(
            isinstance(s, str) and s.strip() for s in (account.company, account.server)
        ):
            raise MT5ConnectionError("Cannot identify the MT5 broker and server")
        return account.company, account.server

    def __enter__(self) -> Self:
        try:
            self._mt5 = import_module("MetaTrader5")
        except ImportError as exc:
            raise MT5ConnectionError(
                "Install mt5-tick-manager[mt5] on Windows to sync with MT5"
            ) from exc
        if not self._mt5.initialize():
            raise self._error("initialize", MT5ConnectionError)
        try:
            self.broker, self.server = self._identity()
        except BaseException:
            self._mt5.shutdown()
            raise
        logger.info("Connected to MT5: %s / %s", self.broker, self.server)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._mt5.shutdown()

    def instrument(self, symbol: str) -> dict[str, float | int]:
        if not self._mt5.symbol_select(symbol, True):
            raise self._error(f"symbol_select({symbol})", SymbolNotFoundError)
        info = self._mt5.symbol_info(symbol)
        if info is None:
            raise self._error(f"symbol_info({symbol})", SymbolNotFoundError)
        self._check_server()
        return {"point": float(info.point), "digits": int(info.digits)}

    def _check_server(self) -> None:
        if self._identity() != (self.broker, self.server):
            raise MT5ConnectionError(
                "MT5 broker or server changed during synchronization"
            )

    def rates(
        self,
        symbol: str,
        period: str,
        *,
        bounds: tuple[pd.Timestamp, pd.Timestamp] | None,
        count: int | None,
        include_current: bool,
    ) -> pd.DataFrame:
        timeframe = getattr(self._mt5, f"TIMEFRAME_{period}")
        if bounds is not None:
            start, end = bounds
            operation = "copy_rates_range"
            # MT5 includes both endpoints; bar opening times have second resolution.
            rows = self._mt5.copy_rates_range(
                symbol,
                timeframe,
                start.floor("s").to_pydatetime(),
                end.floor("s").to_pydatetime(),
            )
        else:
            operation = "copy_rates_from_pos"
            rows = self._mt5.copy_rates_from_pos(
                symbol, timeframe, 0 if include_current else 1, count
            )
        frame = self._response(rows, operation, symbol)
        if frame.empty:
            return pd.DataFrame(
                columns=_RATE_COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="time")
            )
        if not {"time", *_RATE_COLUMNS}.issubset(frame.columns):
            raise DataFetchError(f"Invalid MT5 candle schema for {symbol}")
        frame.index = pd.to_datetime(frame["time"], unit="s", utc=True)
        if bounds is not None:
            frame = frame.loc[(frame.index >= bounds[0]) & (frame.index < bounds[1])]
        return frame[_RATE_COLUMNS].sort_index(kind="stable")

    def fetch(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        # The MT5 API takes inclusive second bounds. The manager filters all
        # sources to the exact millisecond interval before committing the batch.
        ticks = self._mt5.copy_ticks_range(
            symbol,
            start.replace(microsecond=0),
            pd.Timestamp(end).ceil("s").to_pydatetime(),
            self._mt5.COPY_TICKS_ALL,
        )
        return self._response(ticks, "copy_ticks_range", symbol)

    def _response(self, rows, operation: str, symbol: str) -> pd.DataFrame:
        if rows is None or not len(rows):
            status = self._mt5.last_error()
            if rows is None or status[0] < 0:
                raise self._error(f"{operation}({symbol})", DataFetchError, status)
        self._check_server()
        return pd.DataFrame(rows)
