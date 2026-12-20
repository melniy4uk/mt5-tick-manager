"""Compare fresh Parquet syncs and filtered, projected reads on synthetic ticks."""

import argparse
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
import pyarrow.dataset as ds

from mt5_tick_manager import TickConfig, TickManager

SYMBOL = "SYNTH"
START = pd.Timestamp("2025-01-06", tz="UTC")
COLUMNS = ["time_msc", "bid", "ask"]
BATCH_SIZE = 32_768


class SyntheticSource:
    def __init__(self, count: int, seed: int) -> None:
        rng = Random(seed)
        gaps = pd.Series(rng.choices(range(1, 151), k=count))
        times = START.value // 1_000_000 + gaps.cumsum()
        points = 110_000 + pd.Series(rng.choices(range(-2, 3), k=count)).cumsum()
        spread = pd.Series(rng.choices(range(1, 6), k=count))
        self.ticks = pd.DataFrame(
            {
                "time": times // 1000,
                "time_msc": times,
                "bid": points / 100_000,
                "ask": (points + spread) / 100_000,
                "last": 0.0,
                "volume": 0,
                "flags": 6,
                "volume_real": 0.0,
            }
        )

    def fetch(self, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
        if symbol != SYMBOL:
            raise ValueError(symbol)
        bounds = [pd.Timestamp(t).value // 1_000_000 for t in (start, end)]
        left, right = self.ticks["time_msc"].searchsorted(bounds)
        return self.ticks.iloc[left:right]


def read_ms(
    read: Callable[[], pd.DataFrame], expected: pd.DataFrame, repeats: int
) -> float:
    samples = []
    for _ in range(repeats + 1):
        before = perf_counter()
        result = read()
        samples.append((perf_counter() - before) * 1000)
        pd.testing.assert_frame_equal(result, expected, check_exact=True)
    return median(samples[1:])  # Exclude one warm-up for each reader.


def benchmark(
    source: SyntheticSource, compression: str, row_group_size: int, repeats: int
) -> None:
    ticks = source.ticks
    first, stop = len(ticks) * 2 // 5, len(ticks) * 3 // 5
    expected = ticks.iloc[first:stop][COLUMNS].reset_index(drop=True)
    lower, upper = (int(ticks["time_msc"].iat[i]) for i in (first, stop))
    start, end = pd.to_datetime([lower, upper], unit="ms", utc=True)
    field = ds.field("time_msc")
    predicate = (field >= lower) & (field < upper)
    sync_end = pd.Timestamp(int(ticks["time_msc"].iat[-1]) + 1, unit="ms", tz="UTC")

    with TemporaryDirectory(prefix="mt5-benchmark-") as tmp:

        def write(trial: int):
            # Never reuse coverage: sync would skip an already written interval.
            directory = Path(tmp) / str(trial)
            config = TickConfig(
                data_dir=directory,
                compression=compression,
                row_group_size=row_group_size,
            )
            manager = TickManager(config=config, source=source)
            before = perf_counter()
            loaded = manager.sync(SYMBOL, START, sync_end)
            elapsed = (perf_counter() - before) * 1000
            info = manager.history(SYMBOL)
            if loaded != len(ticks) or info.tick_count != len(ticks):
                raise AssertionError(
                    f"Expected {len(ticks)} ticks, got {loaded=}, {info=}"
                )

            return elapsed, manager, directory, info

        runs = [write(trial) for trial in range(repeats)]
        writes = [run[0] for run in runs]
        _, manager, directory, info = runs[-1]

        def read_manager() -> pd.DataFrame:
            batches = manager.iter_ticks(
                SYMBOL, start, end, columns=COLUMNS, batch_size=BATCH_SIZE
            )
            return pd.concat(batches, ignore_index=True)

        def read_dataset() -> pd.DataFrame:
            scanner = ds.dataset(directory / SYMBOL, format="parquet").scanner(
                columns=COLUMNS, filter=predicate, batch_size=BATCH_SIZE
            )
            return scanner.to_table().to_pandas()

        manager_ms = read_ms(read_manager, expected, repeats)
        dataset_ms = read_ms(read_dataset, expected, repeats)
        print(
            f"{compression:7} {row_group_size:10d} {info.size_bytes:10d} "
            f"{len(expected):8d} {median(writes):10.2f} {manager_ms:10.2f} {dataset_ms:10.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=300_000, help="1,000 to 500,000")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=3)
    parser.add_argument(
        "--row-group-sizes", type=int, nargs="+", default=[10_000, 50_000, 100_000]
    )
    args = parser.parse_args()
    if not 1_000 <= args.ticks <= 500_000:
        parser.error("--ticks must be between 1000 and 500000")
    sizes = args.row_group_sizes
    if (
        len(sizes) > 5
        or len(set(sizes)) != len(sizes)
        or not all(1_000 <= size <= 500_000 for size in sizes)
    ):
        parser.error("provide up to five distinct row group sizes from 1000 to 500000")

    source = SyntheticSource(args.ticks, args.seed)
    print(f"ticks={args.ticks} seed={args.seed} median of {args.repeats} runs")
    print(f"Warm reads: middle 20%, columns={COLUMNS}, batch_size={BATCH_SIZE}")
    print("codec    row_group      bytes     rows    sync_ms    iter_ms dataset_ms")
    for compression in ("zstd", "snappy"):
        for size in sizes:
            benchmark(source, compression, size, args.repeats)


if __name__ == "__main__":
    main()
