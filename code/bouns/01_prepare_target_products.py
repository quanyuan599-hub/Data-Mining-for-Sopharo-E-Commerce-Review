"""
Prepare Top 15 Sephora products for optional ethical web enrichment.

This script identifies the top five products by valid review count for each
target brand, then creates a manual URL matching template for official product
pages. It does not scrape any external website.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import pandas as pd


TARGET_BRANDS = ["Drunk Elephant", "Tatcha", "The Ordinary"]

OFFICIAL_BRAND_SITES = {
    "Drunk Elephant": "https://www.drunkelephant.com/",
    "Tatcha": "https://www.tatcha.com/",
    "The Ordinary": "https://theordinary.com/",
}

PREFERRED_ANALYSIS_FILES = [
    "cleaned_analysis_dataset.csv",
    "analysis_ready_dataset.csv",
    "final_model_dataset.csv",
    "Data/analysis_dataset.csv",
    "analysis_dataset.csv",
]

RAW_REVIEW_FILES = [
    "reviews_0-250.csv",
    "reviews_250-500.csv",
    "reviews_500-750.csv",
    "reviews_750-1250.csv",
    "reviews_1250-end.csv",
]

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
TOP15_OUTPUT = OUTPUT_DIR / "top15_products_for_enrichment.csv"
URL_TEMPLATE_OUTPUT = OUTPUT_DIR / "official_product_urls_template.csv"


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def find_existing_file(candidates: Iterable[str]) -> Path | None:
    for relative_path in candidates:
        path = BASE_DIR / relative_path
        if path.exists():
            return path
    return None


def find_raw_file(file_name: str) -> Path | None:
    direct_candidates = [
        BASE_DIR / file_name,
        BASE_DIR / "Data" / file_name,
        BASE_DIR / "data" / file_name,
        BASE_DIR / "数据集" / file_name,
    ]
    for path in direct_candidates:
        if path.exists():
            return path

    matches = list(BASE_DIR.rglob(file_name))
    return matches[0] if matches else None


def load_analysis_dataset() -> pd.DataFrame:
    analysis_path = find_existing_file(PREFERRED_ANALYSIS_FILES)
    if analysis_path:
        logging.info("Using analysis-ready dataset: %s", analysis_path)
        return pd.read_csv(analysis_path, low_memory=False)

    logging.info("No preferred analysis dataset found. Attempting raw reconstruction.")
    product_info_path = find_raw_file("product_info.csv")
    if product_info_path is None:
        raise FileNotFoundError(
            "Could not find an analysis-ready dataset or product_info.csv."
        )

    review_paths = [find_raw_file(name) for name in RAW_REVIEW_FILES]
    missing_review_files = [
        name for name, path in zip(RAW_REVIEW_FILES, review_paths) if path is None
    ]
    if missing_review_files:
        raise FileNotFoundError(
            "Missing raw review files: " + ", ".join(missing_review_files)
        )

    products = pd.read_csv(product_info_path, low_memory=False)
    reviews = pd.concat(
        [pd.read_csv(path, low_memory=False) for path in review_paths if path],
        ignore_index=True,
    )

    if "product_id" not in products.columns or "product_id" not in reviews.columns:
        raise ValueError("Both product_info and review files must contain product_id.")

    logging.info("Merging %s reviews with product_info.", len(reviews))
    return reviews.merge(products, on="product_id", how="left", suffixes=("", "_product"))


def choose_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for column in candidates:
        if column in df.columns:
            return column
    return None


def prepare_top_products(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ["brand_name", "product_id", "product_name", "rating"]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError("Input data is missing required columns: " + ", ".join(missing))

    review_text_col = choose_column(df, ["review_text", "review_text_x"])
    review_title_col = choose_column(df, ["review_title", "review_title_x"])
    if review_text_col is None and review_title_col is None:
        raise ValueError("Input data must contain review_text or review_title.")

    filtered = df[df["brand_name"].isin(TARGET_BRANDS)].copy()
    filtered = filtered[filtered["product_id"].notna()]
    filtered = filtered[filtered["rating"].notna()]

    has_text = pd.Series(False, index=filtered.index)
    if review_text_col:
        has_text = has_text | filtered[review_text_col].fillna("").astype(str).str.strip().ne("")
    if review_title_col:
        has_text = has_text | filtered[review_title_col].fillna("").astype(str).str.strip().ne("")
    filtered = filtered[has_text]

    group_columns = ["brand_name", "product_id", "product_name"]
    summary = (
        filtered.groupby(group_columns, dropna=False)
        .size()
        .reset_index(name="review_count")
    )

    if "price_usd" in filtered.columns:
        price_summary = (
            filtered.groupby(group_columns, dropna=False)["price_usd"]
            .first()
            .reset_index(name="sephora_price_usd")
        )
        summary = summary.merge(price_summary, on=group_columns, how="left")
    else:
        summary["sephora_price_usd"] = pd.NA

    summary = summary.sort_values(
        ["brand_name", "review_count", "product_name"],
        ascending=[True, False, True],
    )
    summary["rank_within_brand"] = summary.groupby("brand_name").cumcount() + 1
    top15 = summary[summary["rank_within_brand"] <= 5].copy()

    output_columns = [
        "brand_name",
        "product_id",
        "product_name",
        "review_count",
        "sephora_price_usd",
        "rank_within_brand",
    ]
    return top15[output_columns].sort_values(["brand_name", "rank_within_brand"])


def write_url_template(top15: pd.DataFrame) -> None:
    template = top15[
        ["brand_name", "product_id", "product_name", "review_count"]
    ].copy()
    template["official_brand_site"] = template["brand_name"].map(OFFICIAL_BRAND_SITES)
    template["source_url"] = ""
    template["manual_match_notes"] = ""
    template.to_csv(URL_TEMPLATE_OUTPUT, index=False, encoding="utf-8-sig")


def main() -> None:
    configure_logging()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_analysis_dataset()
    top15 = prepare_top_products(df)

    if len(top15) < 15:
        logging.warning("Only %s target products were found.", len(top15))

    top15.to_csv(TOP15_OUTPUT, index=False, encoding="utf-8-sig")
    write_url_template(top15)

    logging.info("Wrote %s", TOP15_OUTPUT)
    logging.info("Wrote %s", URL_TEMPLATE_OUTPUT)
    print(
        "已生成 Top 15 产品清单和官网 URL 填写模板。请先人工补齐 "
        "official_product_urls_template.csv 中的 source_url，再运行 "
        "02_scrape_official_product_pages.py。"
    )


if __name__ == "__main__":
    main()
