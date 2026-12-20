from dataclasses import dataclass

import pandas as pd

from .dates import Interval


@dataclass(frozen=True)
class HistoryInfo:
    symbol: str
    tick_count: int
    size_bytes: int
    first_tick: pd.Timestamp | None
    last_tick: pd.Timestamp | None
    covered_intervals: tuple[Interval, ...]


@dataclass
class SyncStats:
    downloaded: int = 0
    skipped_months: int = 0
    files_updated: int = 0
    size_bytes: int = 0
    errors: int = 0
    elapsed: float = 0

    @property
    def ticks_per_second(self) -> float:
        return self.downloaded / self.elapsed if self.elapsed else 0.0
