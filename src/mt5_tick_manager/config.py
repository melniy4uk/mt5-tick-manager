from dataclasses import dataclass
from datetime import timedelta
from math import isfinite
from pathlib import Path

from .dates import duration
from .exceptions import ValidationError


@dataclass(frozen=True)
class TickConfig:
    data_dir: Path | str = "data"
    chunk_size: str | timedelta = "1D"
    compression: str | None = "zstd"
    row_group_size: int = 100_000
    retries: int = 3
    retry_delay: float = 1.0
    lock_timeout: float = 30.0
    recheck_last: str | timedelta | None = None
    log_level: str | int = "INFO"
    log_file: Path | str | None = None
    progress: bool = False

    def __post_init__(self) -> None:
        if self.chunk_size != "1M":
            duration(self.chunk_size)
        if self.recheck_last is not None:
            duration(self.recheck_last)
        if not isinstance(self.row_group_size, int) or self.row_group_size < 1:
            raise ValidationError("row_group_size must be a positive integer")
        if not isinstance(self.retries, int) or self.retries < 0:
            raise ValidationError("retries must be a non-negative integer")
        if any(not isfinite(x) or x < 0 for x in (self.retry_delay, self.lock_timeout)):
            raise ValidationError(
                "retry_delay and lock_timeout must be finite and non-negative"
            )
        if self.compression not in (None, "snappy", "zstd", "gzip", "brotli", "lz4"):
            raise ValidationError("Unknown Parquet compression codec")
