import re
from datetime import datetime
from pathlib import Path

import pandas as pd

_TICK_COLUMNS = (
    "time",
    "time_msc",
    "bid",
    "ask",
    "last",
    "volume",
    "flags",
    "volume_real",
)


class ParquetTickStorage:
    def __init__(self, data_dir: Path | str) -> None:
        self._data_dir = Path(data_dir)

    def read_ticks(
        self,
        symbol: str,
        start: str | datetime | None = None,
        end: str | datetime | None = None,
    ) -> pd.DataFrame:
        """Read local ticks in the UTC interval [start, end)."""
        if not symbol or symbol in {".", ".."} or any(c in symbol for c in "/\\:"):
            raise ValueError("symbol must be a single directory name")

        start_utc = pd.to_datetime(start, utc=True) if start is not None else None
        end_utc = pd.to_datetime(end, utc=True) if end is not None else None
        if (start_utc is not None and pd.isna(start_utc)) or (
            end_utc is not None and pd.isna(end_utc)
        ):
            raise ValueError("start and end must be valid timestamps")
        if start_utc is not None and end_utc is not None:
            if start_utc > end_utc:
                raise ValueError("start must not be after end")
            if start_utc == end_utc:
                return pd.DataFrame(columns=_TICK_COLUMNS)

        frames = []
        for path in sorted((self._data_dir / symbol).glob("*.parquet")):
            if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", path.stem):
                continue
            month_start = pd.Timestamp(path.stem, tz="UTC")
            if (
                start_utc is not None
                and month_start + pd.offsets.MonthBegin() <= start_utc
            ):
                continue
            if end_utc is not None and month_start >= end_utc:
                continue

            frame = pd.read_parquet(path, engine="pyarrow")
            times = pd.to_datetime(frame["time_msc"], unit="ms", utc=True)
            if start_utc is not None:
                frame = frame.loc[times >= start_utc]
            if end_utc is not None:
                frame = frame.loc[times < end_utc]
            frames.append(frame)

        if not frames:
            return pd.DataFrame(columns=_TICK_COLUMNS)
        return pd.concat(frames).sort_values(
            "time_msc", kind="stable", ignore_index=True
        )
