import os
from pathlib import Path

import pandas as pd


def main() -> None:
    input_csv = Path(r"e:\IFB214 数据挖掘\小组\reviews_cleaned.csv")
    desktop = Path(os.path.expandvars(r"%USERPROFILE%")) / "Desktop"
    if not desktop.exists():
        desktop = Path(os.path.expandvars(r"%USERPROFILE%")) / "OneDrive" / "Desktop"
    if not desktop.exists():
        desktop = Path(os.path.expandvars(r"%USERPROFILE%")) / "OneDrive - Source Club" / "Desktop"
    if not desktop.exists():
        desktop = Path.cwd()

    df = pd.read_csv(input_csv, low_memory=False)
    brand_df = df[df["brand_name"].astype(str).str.strip().str.lower() == "the ordinary"].copy()

    top5 = (
        brand_df.groupby(["product_id", "product_name"], as_index=False)
        .size()
        .rename(columns={"size": "review_count"})
        .sort_values("review_count", ascending=False)
        .head(5)
    )

    pool = brand_df.merge(top5[["product_id"]], on="product_id", how="inner").copy()
    pool["submission_month"] = pool["submission_month"].astype(str)

    target_n = min(2000, len(pool))
    month_counts = pool["submission_month"].value_counts()
    exact = month_counts / month_counts.sum() * target_n
    alloc = exact.astype(int)
    remainder = int(target_n - alloc.sum())
    if remainder > 0:
        add_months = (exact - alloc).sort_values(ascending=False).head(remainder).index
        alloc.loc[add_months] = alloc.loc[add_months] + 1

    sampled_parts = []
    for month, group in pool.groupby("submission_month"):
        n = int(alloc.get(month, 0))
        if n > 0:
            sampled_parts.append(group.sample(n=min(n, len(group)), random_state=42))

    sampled = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else pool.sample(n=target_n, random_state=42)
    if len(sampled) < target_n:
        need = target_n - len(sampled)
        remainder_pool = pool.loc[~pool.index.isin(sampled.index)]
        sampled = pd.concat([sampled, remainder_pool.sample(n=need, random_state=42)], ignore_index=True)

    sampled = sampled.sample(frac=1, random_state=42).reset_index(drop=True)

    output_csv = desktop / "The_Ordinary_top5_time_stratified_2000.csv"
    sampled.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"Desktop path used: {desktop}")
    print(f"Sample pool (Top 5 products): {len(pool)}")
    print(f"Sampled rows: {len(sampled)}")
    print(f"Saved file: {output_csv}")
    print("\nTop 5 products by review count:")
    print(top5.to_string(index=False))


if __name__ == "__main__":
    main()
