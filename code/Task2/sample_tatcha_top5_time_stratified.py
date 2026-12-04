"""Sample 2,000 time-stratified Tatcha reviews from the top 5 products.

Default input:
    D:/Users/DELL/Desktop/task1_cleaning_output/reviews_task1_clean.csv

Default outputs on Desktop:
    tatcha_top5_products_time_stratified_2000.csv
    tatcha_top5_products_sample_summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DESKTOP = Path(r"D:\Users\DELL\Desktop")
DEFAULT_INPUT = DESKTOP / "task1_cleaning_output" / "reviews_task1_clean.csv"
DEFAULT_OUTPUT = DESKTOP / "tatcha_top5_products_time_stratified_2000.csv"
DEFAULT_SUMMARY = DESKTOP / "tatcha_top5_products_sample_summary.csv"


def allocate_monthly_quotas(month_counts: pd.DataFrame, target_n: int) -> pd.DataFrame:
    """Allocate sample quota proportionally by month and adjust to target_n."""
    month_counts = month_counts.copy()
    month_counts["raw_quota"] = month_counts["n"] / month_counts["n"].sum() * target_n
    month_counts["quota"] = month_counts["raw_quota"].astype(int)
    month_counts.loc[(month_counts["quota"] == 0) & (month_counts["n"] > 0), "quota"] = 1

    while month_counts["quota"].sum() > target_n:
        candidates = month_counts[month_counts["quota"] > 1].sort_values("raw_quota")
        if candidates.empty:
            idx = month_counts.sort_values("quota", ascending=False).index[0]
        else:
            idx = candidates.index[0]
        month_counts.loc[idx, "quota"] -= 1

    while month_counts["quota"].sum() < target_n:
        room = month_counts[month_counts["quota"] < month_counts["n"]].copy()
        if room.empty:
            break
        room["remainder"] = room["raw_quota"] - room["quota"]
        idx = room.sort_values(["remainder", "n"], ascending=False).index[0]
        month_counts.loc[idx, "quota"] += 1

    return month_counts


def sample_tatcha_top5(
    input_path: Path,
    output_path: Path,
    summary_path: Path,
    sample_n: int = 2000,
    random_state: int = 42,
) -> None:
    df = pd.read_csv(input_path, low_memory=False)

    required = {"brand_name", "product_id", "product_name", "submission_time"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    brand = df["brand_name"].astype(str).str.strip().str.lower()
    tatcha = df.loc[brand.eq("tatcha")].copy()
    if tatcha.empty:
        possible = sorted(df.loc[brand.str.contains("tatcha", na=False), "brand_name"].dropna().unique())
        raise ValueError(f"No exact Tatcha brand found. Possible matches: {possible}")

    product_counts = (
        tatcha.groupby(["product_id", "product_name"], dropna=False)
        .size()
        .reset_index(name="review_count")
        .sort_values("review_count", ascending=False)
    )
    top5 = product_counts.head(5).copy()
    top5_ids = set(top5["product_id"])
    subset = tatcha[tatcha["product_id"].isin(top5_ids)].copy()

    if "submission_month" not in subset.columns or subset["submission_month"].isna().all():
        subset["submission_datetime"] = pd.to_datetime(subset["submission_time"], errors="coerce")
        subset["submission_month"] = subset["submission_datetime"].dt.to_period("M").astype(str)

    target_n = min(sample_n, len(subset))
    if target_n == len(subset):
        sample = subset.copy()
    else:
        month_counts = (
            subset.groupby("submission_month", dropna=False)
            .size()
            .reset_index(name="n")
        )
        month_counts = allocate_monthly_quotas(month_counts, target_n)

        pieces = []
        for _, row in month_counts.iterrows():
            quota = int(row["quota"])
            if quota <= 0:
                continue
            month_df = subset[subset["submission_month"].eq(row["submission_month"])]
            pieces.append(month_df.sample(n=min(quota, len(month_df)), random_state=random_state))

        sample = (
            pd.concat(pieces, ignore_index=True)
            .sample(frac=1, random_state=random_state)
            .reset_index(drop=True)
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(output_path, index=False, encoding="utf-8-sig")
    top5.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Input file: {input_path}")
    print(f"Tatcha reviews after cleaning: {len(tatcha):,}")
    print(f"Tatcha top-5 product reviews available: {len(subset):,}")
    print(f"Sampled rows: {len(sample):,}")
    print(f"Sample output: {output_path}")
    print(f"Top-5 summary output: {summary_path}")
    print("\nTop 5 products by review count:")
    print(top5.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--sample-n", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sample_tatcha_top5(
        input_path=args.input,
        output_path=args.output,
        summary_path=args.summary,
        sample_n=args.sample_n,
        random_state=args.random_state,
    )
