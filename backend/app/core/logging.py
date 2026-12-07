import logging
import sys


def setup_logging(level: str = "INFO") -> None:
    """Egységes, olvasható naplóformátum a teljes alkalmazáshoz."""
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
