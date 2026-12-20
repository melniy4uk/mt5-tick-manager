import argparse
import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

from . import TickManager, configure_logging
from .storage import empty_ticks

logger = logging.getLogger(__name__)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="mt5-ticks", allow_abbrev=False)
    parser.add_argument(
        "--data-dir", default="data", help="Tick directory (default: data)"
    )
    parser.add_argument("--log-file", default="logs/mt5_tick_manager.log")
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
    )
    parser.add_argument("--progress", action="store_true", help="Show progress")
    commands = parser.add_subparsers(dest="command", required=True)

    sync = commands.add_parser(
        "sync", help="Fetch historical ticks", allow_abbrev=False
    )
    sync.add_argument("symbols", metavar="SYMBOL", nargs="+")
    interval = sync.add_mutually_exclusive_group(required=True)
    interval.add_argument(
        "--from", dest="start", metavar="DATE", help="Inclusive start"
    )
    interval.add_argument("--period", help="Look back from now, e.g. 7d")
    sync.add_argument(
        "--to", dest="end", metavar="DATE", help="Exclusive end (with --from)"
    )
    sync.add_argument(
        "--force", action="store_true", help="Fetch covered intervals too"
    )
    sync.add_argument("--chunk-size", help="Duration of each fetch, e.g. 1d")
    sync.add_argument("--continue-on-error", action="store_true")

    update = commands.add_parser(
        "update", help="Update local history", allow_abbrev=False
    )
    target = update.add_mutually_exclusive_group(required=True)
    target.add_argument("symbol", metavar="SYMBOL", nargs="?")
    target.add_argument("--all", action="store_true", help="Update all local symbols")

    commands.add_parser("list", help="List local symbols")
    info = commands.add_parser("info", help="Show local history and coverage")
    info.add_argument("symbol", metavar="SYMBOL")

    validate = commands.add_parser(
        "validate", help="Check local history", allow_abbrev=False
    )
    validate.add_argument("symbol", metavar="SYMBOL")
    validate.add_argument("--calendar", choices=("forex",))
    validate.add_argument(
        "--gap-threshold", default="1h", help="Gap duration (default: 1h)"
    )

    export = commands.add_parser(
        "export", help="Stream local ticks", allow_abbrev=False
    )
    export.add_argument("symbol", metavar="SYMBOL")
    export.add_argument("--format", choices=("csv",), required=True)
    export.add_argument(
        "--output", type=Path, metavar="PATH", help="Write to PATH instead of stdout"
    )
    export.add_argument(
        "--overwrite", action="store_true", help="Replace an existing output file"
    )
    export.add_argument("--from", dest="start", metavar="DATE", help="Inclusive start")
    export.add_argument("--to", dest="end", metavar="DATE", help="Exclusive end")

    args = parser.parse_args(argv)
    if args.command == "sync" and args.period is not None and args.end is not None:
        sync.error("--to cannot be combined with --period")
    if args.command == "export" and args.overwrite and args.output is None:
        export.error("--overwrite requires --output")
    return args


def _print_results(results: dict[str, int | Exception]) -> int:
    failed = False
    for symbol, result in results.items():
        if isinstance(result, Exception):
            print(f"{symbol}: error: {result}", file=sys.stderr)
            failed = True
        else:
            print(f"{symbol}: {result} ticks")
    return int(failed)


@contextmanager
def _csv_output(path: Path | None, overwrite: bool) -> Iterator[TextIO]:
    if path is None:
        yield sys.stdout
        return

    if overwrite:
        # Stay on the same volume and close the file before replacing it on Windows.
        with TemporaryDirectory(dir=path.parent) as directory:
            staged = Path(directory) / "ticks.csv"
            with staged.open("w", encoding="utf-8", newline="") as stream:
                yield stream
            staged.replace(path)
        return

    try:
        stream = path.open("x", encoding="utf-8", newline="")
    except FileExistsError:
        raise FileExistsError(
            f"{path} already exists; use --overwrite to replace it"
        ) from None
    try:
        with stream:
            yield stream
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _export(manager: TickManager, args: argparse.Namespace) -> None:
    with _csv_output(args.output, args.overwrite) as stream:
        header = True
        for frame in manager.iter_ticks(args.symbol, args.start, args.end):
            if frame.empty:
                continue
            frame.to_csv(stream, index=False, header=header, lineterminator="\n")
            header = False
        if header:
            empty_ticks().to_csv(stream, index=False, lineterminator="\n")


def _run(manager: TickManager, args: argparse.Namespace) -> int:
    if args.command == "sync":
        symbols = args.symbols[0] if len(args.symbols) == 1 else args.symbols
        result = manager.sync(
            symbols,
            start=args.start,
            end=args.end,
            period=args.period,
            force=args.force,
            chunk_size=args.chunk_size,
            continue_on_error=args.continue_on_error,
        )
        if isinstance(result, int):
            return _print_results({args.symbols[0]: result})
        return _print_results(result)
    if args.command == "update":
        if args.all:
            return _print_results(manager.update_all(continue_on_error=True))
        return _print_results({args.symbol: manager.update(args.symbol)})
    if args.command == "list":
        for symbol in manager.list_symbols():
            print(symbol)
    elif args.command == "info":
        info = manager.history(args.symbol)
        print(f"Symbol: {info.symbol}")
        print(f"Ticks: {info.tick_count}")
        print(f"Size: {info.size_bytes} bytes")
        print(f"First tick: {info.first_tick or '-'}")
        print(f"Last tick: {info.last_tick or '-'}")
        print(f"Covered intervals: {len(info.covered_intervals)}")
        for start, end in info.covered_intervals:
            print(f"  [{start}, {end})")
    elif args.command == "validate":
        report = manager.validate(
            args.symbol, gap_threshold=args.gap_threshold, calendar=args.calendar
        )
        print(report)
        return int(report.status in {"ERROR", "CORRUPTED", "INVALID_DATA"})
    elif args.command == "export":
        _export(manager, args)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run mt5-ticks and return an exit code, including for help and usage errors."""
    try:
        args = _parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    try:
        configure_logging(log_file=args.log_file, level=args.log_level)
        manager = TickManager(args.data_dir, progress=args.progress)
        return _run(manager, args)
    except KeyboardInterrupt:
        print("mt5-ticks: interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        logger.debug("Command failed: %s", args.command, exc_info=True)
        print(f"mt5-ticks {args.command}: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
