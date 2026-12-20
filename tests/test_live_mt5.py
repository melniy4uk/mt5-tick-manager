"""Manual smoke test against the logged-in MT5 terminal, 15:00-15:05 UTC."""

import os
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from mt5_tick_manager import MT5Source, TickConfig, TickManager


@pytest.mark.skipif(
    os.getenv("MT5_ALLOW_LIVE") != "1",
    reason="Real terminal access requires explicit MT5_ALLOW_LIVE=1",
)
def test_live_mt5_sync(tmp_path: Path) -> None:
    symbol = os.getenv("MT5_LIVE_SYMBOL", "").strip()
    raw_date = os.getenv("MT5_LIVE_DATE", "").strip()
    if not symbol or not raw_date:
        pytest.skip("Set both MT5_LIVE_SYMBOL and MT5_LIVE_DATE (YYYY-MM-DD)")

    try:
        day = date.fromisoformat(raw_date)
    except ValueError:
        pytest.fail("MT5_LIVE_DATE must be YYYY-MM-DD")
    if day.isoformat() != raw_date or day >= datetime.now(UTC).date():
        pytest.fail("MT5_LIVE_DATE must be a past UTC date in YYYY-MM-DD format")
    start = datetime.combine(day, time(15), tzinfo=UTC)
    end = start + timedelta(minutes=5)

    config = TickConfig(data_dir=tmp_path, retries=0)
    manager = TickManager(config=config)
    loaded = manager.sync(symbol, start, end)
    assert isinstance(loaded, int) and loaded > 0, (
        "Choose a day with ticks at 15:00 UTC"
    )

    # Reopen the store and forbid a second connection, even for an empty reply.
    with patch.object(
        MT5Source, "__enter__", side_effect=AssertionError("MT5 reopened")
    ):
        local = TickManager(config=config)
        ticks = local.read_ticks(symbol, start, end, auto_sync=False)
        assert len(ticks) == loaded
        times = pd.to_datetime(ticks["time_msc"], unit="ms", utc=True)
        assert times.is_monotonic_increasing
        assert times.between(start, end, inclusive="left").all()

        assert local.sync(symbol, start, end) == 0
        assert local.last_sync.downloaded == local.last_sync.files_updated == 0
        assert local.last_sync.skipped_months == 1
        pd.testing.assert_frame_equal(
            local.read_ticks(symbol, start, end), ticks, check_exact=True
        )
