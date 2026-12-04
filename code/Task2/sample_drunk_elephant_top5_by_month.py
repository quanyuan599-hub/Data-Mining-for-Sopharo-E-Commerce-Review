import os
import numpy as np
import pandas as pd


RANDOM_SEED = 214
BRAND_NAME = "Drunk Elephant"
MAX_SAMPLE_SIZE = 2000


def main() -> None:
    user_home = os.environ["USERPROFILE"]
    input_path = os.path.join(user_home, "Desktop", "reviews_cleaned.csv")
    output_path = os.path.join(
        user_home,
        "Desktop",
        "Drunk_Elephant_top5_time_stratified_sample_2000.csv",
    )

    df = pd.read_csv(input_path, low_memory=False)

    brand_df = df[df["brand_name"] == BRAND_NAME].copy()

    top5_products = (
        brand_df.groupby(["product_id", "product_name"])
        .size()
        .reset_index(name="review_count")
        .sort_values(["review_count", "product_id"], ascending=[False, True])
        .head(5)
    )

    top5_ids = set(top5_products["product_id"])
    sample_pool = brand_df[brand_df["product_id"].isin(top5_ids)].copy()
    sample_pool["submission_month"] = sample_pool["submission_month"].astype("string").fillna("Unknown")

    if len(sample_pool) <= MAX_SAMPLE_SIZE:
        sampled = sample_pool.copy()
        sampled["sampling_method"] = "all_rows_kept"
        sampled["sampling_stratum"] = sampled["submission_month"]
    else:
        counts = sample_pool["submission_month"].value_counts().sort_index()
        proportions = counts / counts.sum()
        raw_allocations = proportions * MAX_SAMPLE_SIZE
        allocations = np.floor(raw_allocations).astype(int)

        remainder = int(MAX_SAMPLE_SIZE - allocations.sum())
        if remainder > 0:
            fractional_parts = (raw_allocations - allocations).sort_values(ascending=False)
            for month in fractional_parts.index[:remainder]:
                allocations.loc[month] += 1

        rng = np.random.default_rng(RANDOM_SEED)
        sampled_parts = []

        for month, take_n in allocations.items():
            if take_n <= 0:
                continue
            month_df = sample_pool[sample_pool["submission_month"] == month]
            if len(month_df) <= take_n:
                chosen = month_df.copy()
            else:
                chosen = month_df.sample(
                    n=take_n,
                    random_state=int(rng.integers(0, 1_000_000)),
                )
            sampled_parts.append(chosen)

        sampled = pd.concat(sampled_parts, ignore_index=True)
        sampled["sampling_method"] = "proportional_by_submission_month"
        sampled["sampling_stratum"] = sampled["submission_month"]

    sampled["scope_brand"] = BRAND_NAME
    sampled["selected_top5_product"] = sampled["product_id"].isin(top5_ids)
    sampled = sampled.merge(top5_products, on=["product_id", "product_name"], how="left")
    sampled = sampled.sort_values(["submission_time", "product_id"]).reset_index(drop=True)

    sampled.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("Saved to:", output_path)
    print("Sample rows:", len(sampled))
    print("\nTop 5 products:")
    print(top5_products.to_string(index=False))


if __name__ == "__main__":
    main()
