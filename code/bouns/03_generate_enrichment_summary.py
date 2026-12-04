"""
Generate brand-level summary metrics for the optional web enrichment output.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
INPUT_FILE = OUTPUT_DIR / "web_enrichment_products.csv"
SUMMARY_OUTPUT = OUTPUT_DIR / "web_enrichment_summary_by_brand.csv"

FIELD_AVAILABILITY_COLUMNS = [
    "page_title",
    "official_product_name",
    "listed_price_text",
    "meta_description",
    "product_category_guess",
    "key_claims_text",
    "target_concerns_text",
    "hero_ingredients_text",
]


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def non_empty(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip().ne("")


def mode_or_unknown(series: pd.Series) -> str:
    clean = series.fillna("").astype(str).str.strip()
    clean = clean[(clean != "") & (clean != "unknown")]
    if clean.empty:
        return "unknown"
    return clean.mode().iloc[0]


def generate_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary_columns = [
        "brand_name",
        "products_targeted",
        "products_successfully_scraped",
        "average_fields_available_count",
        "most_common_product_category_guess",
        "number_with_price_text",
        "number_with_key_claims",
        "number_with_target_concerns",
        "number_with_hero_ingredients",
    ]
    required = [
        "brand_name",
        "scrape_success",
        "product_category_guess",
        "listed_price_text",
        "key_claims_text",
        "target_concerns_text",
        "hero_ingredients_text",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Input enrichment data is missing columns: " + ", ".join(missing))
    if df.empty:
        return pd.DataFrame(columns=summary_columns)

    df = df.copy()
    df["scrape_success"] = (
        df["scrape_success"].astype(str).str.lower().isin(["true", "1", "yes"])
    )
    for column in FIELD_AVAILABILITY_COLUMNS:
        if column not in df.columns:
            df[column] = ""
    df["fields_available_count"] = sum(
        non_empty(df[column]) for column in FIELD_AVAILABILITY_COLUMNS
    )
    df.loc[df["product_category_guess"].fillna("").eq("unknown"), "fields_available_count"] -= 1

    rows = []
    for brand_name, group in df.groupby("brand_name", dropna=False):
        rows.append(
            {
                "brand_name": brand_name,
                "products_targeted": len(group),
                "products_successfully_scraped": int(group["scrape_success"].sum()),
                "average_fields_available_count": round(
                    group["fields_available_count"].mean(), 2
                ),
                "most_common_product_category_guess": mode_or_unknown(
                    group["product_category_guess"]
                ),
                "number_with_price_text": int(non_empty(group["listed_price_text"]).sum()),
                "number_with_key_claims": int(non_empty(group["key_claims_text"]).sum()),
                "number_with_target_concerns": int(
                    non_empty(group["target_concerns_text"]).sum()
                ),
                "number_with_hero_ingredients": int(
                    non_empty(group["hero_ingredients_text"]).sum()
                ),
            }
        )
    return pd.DataFrame(rows, columns=summary_columns).sort_values("brand_name")


def main() -> None:
    configure_logging()
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}. Run 02_scrape_official_product_pages.py first."
        )

    df = pd.read_csv(INPUT_FILE, dtype=str).fillna("")
    summary = generate_summary(df)
    summary.to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")
    logging.info("Wrote %s", SUMMARY_OUTPUT)

    for _, row in summary.iterrows():
        print(
            f"{row['brand_name']}: {row['products_targeted']} products targeted, "
            f"{row['products_successfully_scraped']} scraped, key claims extracted "
            f"for {row['number_with_key_claims']} products."
        )


if __name__ == "__main__":
    main()
