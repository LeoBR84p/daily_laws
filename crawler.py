#!/usr/bin/env python3
"""
DOU Section 1 Crawler — CLI entry point.

Usage
-----
    python crawler.py --date 27-05-2026
    python crawler.py -d 27-05-2026 --config config.yaml

The script validates the date format, runs the Playwright scraper,
upserts results into the Parquet database and prints a summary.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from pathlib import Path
from typing import Any

import yaml

from src.models import ArticleRecord
from src.scraper import DouScraper
from src.storage import ParquetStorage

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("crawler")

_DATE_RE = re.compile(r"^\d{2}-\d{2}-\d{4}$")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.exists():
        logger.error("Config file not found: %s", path)
        sys.exit(1)
    with cfg_path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_date(value: str) -> str:
    if not _DATE_RE.match(value):
        raise argparse.ArgumentTypeError(
            f"Invalid date '{value}'. Expected DD-MM-AAAA (e.g. 27-05-2026)."
        )
    return value


# ---------------------------------------------------------------------------
# Core run function (also called from the notebook)
# ---------------------------------------------------------------------------

async def run(date_str: str, config_path: str = "config.yaml") -> tuple[int, dict[str, int]]:
    """
    Execute the full crawl pipeline for *date_str* (DD-MM-AAAA).

    Returns (record_count, upsert_stats).
    """
    config = load_config(config_path)

    scraper = DouScraper(config)
    storage = ParquetStorage(config["output"]["parquet_path"])

    logger.info("Starting DOU crawl ▶  date=%s", date_str)
    records = await scraper.scrape(date_str)

    if not records:
        logger.warning("No records scraped. Check the date or connectivity.")
        return 0, {}

    logger.info("Scraped %d articles — saving to Parquet …", len(records))
    date_iso = f"{date_str[6:]}-{date_str[3:5]}-{date_str[:2]}"
    stats = storage.upsert(records)
    day_stats = storage.stats_for_date(date_iso)

    _print_summary(date_str, records, stats, day_stats, config)
    return len(records), stats


def _print_summary(
    date_str: str,
    records: list[ArticleRecord],
    stats: dict[str, int],
    day_stats: dict[str, Any],
    config: dict[str, Any],
) -> None:
    width = 60
    print("\n" + "=" * width)
    print(" DOU CRAWL SUMMARY ".center(width))
    print("=" * width)
    print(f"  Date          : {date_str}")
    print(f"  Articles      : {len(records)}")
    print(f"  Inserted      : {stats.get('inserted', 0)}")
    print(f"  Updated       : {stats.get('updated', 0)}")
    print(f"  Total in DB   : {stats.get('total', 0)}")
    print(f"  Parquet       : {config['output']['parquet_path']}")
    if day_stats.get("top_entities"):
        print("\n  Top entities:")
        for ent, cnt in list(day_stats["top_entities"].items())[:5]:
            print(f"    {cnt:3d}  {ent}")
    print("=" * width + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crawl DOU Section 1 (Atos Normativos) for a given date.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Example:\n  python crawler.py --date 27-05-2026",
    )
    parser.add_argument(
        "--date", "-d",
        required=True,
        type=validate_date,
        metavar="DD-MM-AAAA",
        help="Publication date to crawl, e.g. 27-05-2026",
    )
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        metavar="FILE",
        help="Path to config.yaml (default: config.yaml)",
    )
    args = parser.parse_args()

    try:
        asyncio.run(run(args.date, args.config))
    except KeyboardInterrupt:
        logger.info("Interrupted.")
        sys.exit(0)
    except Exception as exc:
        logger.error("Fatal error: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
