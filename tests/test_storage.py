import pandas as pd

from mt5_tick_manager.storage import ParquetTickStorage


def test_read_ticks_across_month_boundary(tmp_path):
    symbol_dir = tmp_path / "EURUSD"
    symbol_dir.mkdir()
    boundary = 1738368000000  # 2025-02-01 00:00:00 UTC, in milliseconds

    pd.DataFrame({"time_msc": [boundary - 2, boundary - 1], "bid": [1, 2]}).to_parquet(
        symbol_dir / "2025-01.parquet"
    )
    pd.DataFrame(
        {"time_msc": [boundary, boundary, boundary + 1], "bid": [4, 3, 5]}
    ).to_parquet(symbol_dir / "2025-02.parquet")
    (symbol_dir / "2025-03.parquet").write_text("must not be read")

    ticks = ParquetTickStorage(tmp_path).read_ticks(
        "EURUSD", "2025-01-31T23:59:59.999Z", "2025-02-01T00:00:00.001Z"
    )

    assert ticks["time_msc"].tolist() == [boundary - 1, boundary, boundary]
    assert ticks["bid"].tolist() == [2, 4, 3]


def test_read_ticks_for_unknown_symbol_returns_empty_frame(tmp_path):
    ticks = ParquetTickStorage(tmp_path).read_ticks("EURUSD")

    assert ticks.empty
    assert "time_msc" in ticks.columns
