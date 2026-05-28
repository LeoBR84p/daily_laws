"""
Parquet storage with UUID-based upsert.

Schema (Snappy-compressed Parquet):
  uuid          string
  date          string  (YYYY-MM-DD)
  section       string
  entity        string
  sub_entity    string  (nullable)
  title         string
  url           string
  markdown_raw  large_utf8
  markdown_rich large_utf8
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .models import ArticleRecord

logger = logging.getLogger(__name__)

_SCHEMA = pa.schema(
    [
        pa.field("uuid", pa.string()),
        pa.field("date", pa.string()),
        pa.field("section", pa.string()),
        pa.field("entity", pa.string()),
        pa.field("sub_entity", pa.string()),
        pa.field("title", pa.string()),
        pa.field("url", pa.string()),
        pa.field("markdown_raw", pa.large_utf8()),
        pa.field("markdown_rich", pa.large_utf8()),
    ]
)


class ParquetStorage:
    """Append / upsert DOU article records to a Snappy-compressed Parquet file."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upsert(self, records: list[ArticleRecord]) -> dict[str, int]:
        """
        Upsert *records* keyed on ``uuid``.

        Returns a dict with keys: inserted, updated, total.
        """
        if not records:
            return {"inserted": 0, "updated": 0, "total": 0}  # type: ignore[return-value]

        new_df = pd.DataFrame([r.to_dict() for r in records])  # type: ignore[arg-type]
        new_df["sub_entity"] = new_df["sub_entity"].astype("object")  # keep nullable

        if self.path.exists():
            existing_df = pd.read_parquet(self.path)
            new_uuids = set(new_df["uuid"]) - set(existing_df["uuid"])
            updated_uuids = set(new_df["uuid"]) & set(existing_df["uuid"])
            # Drop rows that will be replaced
            existing_df = existing_df[~existing_df["uuid"].isin(new_df["uuid"])]
            combined = pd.concat([existing_df, new_df], ignore_index=True)
            stats: dict[str, int] = {
                "inserted": len(new_uuids),
                "updated": len(updated_uuids),
                "total": len(combined),
            }
        else:
            combined = new_df
            stats = {"inserted": len(combined), "updated": 0, "total": len(combined)}

        table = pa.Table.from_pandas(combined, schema=_SCHEMA, preserve_index=False)
        pq.write_table(table, self.path, compression="snappy")  # type: ignore[no-untyped-call]
        logger.info("Parquet saved → %s  %s", self.path, stats)
        return stats

    def read(self) -> pd.DataFrame:
        """Return the entire Parquet file as a DataFrame (empty if not found)."""
        if self.path.exists():
            return pd.read_parquet(self.path)
        return pd.DataFrame(columns=[f.name for f in _SCHEMA])

    def stats_for_date(self, date_iso: str) -> dict[str, Any]:
        """Return summary statistics for a specific date (YYYY-MM-DD)."""
        df = self.read()
        if df.empty:
            return {"date": date_iso, "total_articles": 0}
        day = df[df["date"] == date_iso]
        return {
            "date": date_iso,
            "total_articles": len(day),
            "unique_entities": int(day["entity"].nunique()),
            "top_entities": day["entity"].value_counts().head(10).to_dict(),
            "avg_raw_length": int(day["markdown_raw"].str.len().mean()) if len(day) else 0,
        }
