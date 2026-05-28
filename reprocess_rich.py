"""
One-shot script: re-apply the current to_markdown_rich pipeline to every row
in the Parquet file, updating the markdown_rich column in-place.
"""
import yaml
import pandas as pd

from src.cleaner import MarkdownCleaner

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

parquet_path = cfg["output"]["parquet_path"]
df = pd.read_parquet(parquet_path)
total = len(df)
print(f"Loaded {total} rows — regenerating markdown_rich ...")

cleaner = MarkdownCleaner(cfg)

df["markdown_rich"] = df["markdown_raw"].apply(cleaner.to_markdown_rich)

df.to_parquet(parquet_path, compression="snappy", index=False)
print(f"Saved {total} rows to {parquet_path}")

print("\nSamples:")
for i in [0, 5, 10]:
    title = df["title"].iloc[i]
    rich = df["markdown_rich"].iloc[i]
    print(f"  [{i}] {title[:60]}")
    print(f"       {rich[:120]}")
