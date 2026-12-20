class TickManagerError(Exception):
    """Base exception for the public API."""


class MT5ConnectionError(TickManagerError, RuntimeError):
    """Terminal or trading account unavailable."""


class SymbolNotFoundError(TickManagerError, RuntimeError):
    """Instrument cannot be selected on this server."""


class DataFetchError(TickManagerError, RuntimeError):
    """The data source failed to supply ticks."""


class StorageError(TickManagerError, OSError):
    """The operation cannot safely modify the local history."""


class ValidationError(TickManagerError, ValueError):
    """Invalid parameters or data schema."""
