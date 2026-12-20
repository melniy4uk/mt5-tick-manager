import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def configure_logging(
    log_file: Path | str = "logs/mt5_tick_manager.log", level: int | str = logging.INFO
) -> None:
    """Enable console and UTF-8 file output for this package only."""
    logger = logging.getLogger("mt5_tick_manager")
    logger.setLevel(level)
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    for handler in logger.handlers[:]:
        if handler.name in {"mt5_console", "mt5_file"}:
            logger.removeHandler(handler)
            handler.close()
    for name, handler in (
        ("mt5_console", logging.StreamHandler()),
        ("mt5_file", file_handler),
    ):
        handler.set_name(name)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
