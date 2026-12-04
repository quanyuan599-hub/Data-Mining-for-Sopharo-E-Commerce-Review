"""
Create a self-contained final package for the CW1 Bonus Extension.

The package keeps the reproducible scripts, raw enrichment outputs, cleaned
report-ready tables, compliance evidence, and lightweight visuals in one folder.
"""

from __future__ import annotations

import logging
import re
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODULE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = MODULE_DIR / "outputs"
PACKAGE_DIR = PROJECT_DIR / "bonus_web_enrichment_final_package"

SCRIPTS_DIR = PACKAGE_DIR / "scripts"
DATA_DIR = PACKAGE_DIR / "data"
VISUALS_DIR = PACKAGE_DIR / "visuals"
DOCS_DIR = PACKAGE_DIR / "docs"

PRODUCTS_FILE = OUTPUT_DIR / "web_enrichment_products.csv"
BRAND_EVIDENCE_FILE = OUTPUT_DIR / "web_enrichment_brand_evidence_table.csv"
SUMMARY_FILE = OUTPUT_DIR / "web_enrichment_summary_by_brand.csv"
SOURCE_LOG_FILE = OUTPUT_DIR / "web_enrichment_source_log.csv"
FIELD_DICTIONARY_FILE = OUTPUT_DIR / "web_enrichment_field_dictionary.csv"
TOP15_FILE = OUTPUT_DIR / "top15_products_for_enrichment.csv"
URL_TEMPLATE_FILE = OUTPUT_DIR / "official_product_urls_template.csv"
KEYWORD_VISUAL_FILE = OUTPUT_DIR / "web_enrichment_brand_evidence_keyword_counts.png"

TEXT_FIELDS = ["meta_description", "key_claims_text", "target_concerns_text", "hero_ingredients_text"]

THEME_KEYWORDS = {
    "Hydration / moisture": ["hydrate", "hydration", "hydrating", "moisture", "dryness", "dehydration", "hyaluronic"],
    "Texture smoothing": ["texture", "smooth", "smoother", "resurface", "retexturize"],
    "Glow / radiance": ["glow", "radiance", "radiant", "brighten", "brightening", "luminous", "dullness"],
    "Pores / congestion": ["pore", "pores", "congestion", "blemish", "blemishes", "clogged"],
    "Fine lines / aging": ["fine lines", "firm", "firming", "elasticity", "aging", "plump"],
    "Exfoliation / acids": ["exfoliate", "exfoliating", "aha", "bha", "glycolic", "salicylic", "peeling"],
    "Oil control / shine": ["oil control", "excess oil", "oil-free", "visible shine"],
    "Eye concerns": ["dark circles", "puffiness", "tired eyes", "eye serum"],
    "Barrier support": ["barrier", "ceramide", "ceramides", "resilient"],
}

INGREDIENT_KEYWORDS = {
    "AHA/BHA acids": ["aha", "bha", "glycolic", "salicylic", "peeling"],
    "hyaluronic acid": ["hyaluronic"],
    "niacinamide": ["niacinamide"],
    "peptides": ["peptide", "peptides"],
    "ceramides": ["ceramide", "ceramides"],
    "caffeine/EGCG": ["caffeine", "egcg"],
    "vitamin B": ["vitamin b"],
    "zinc": ["zinc"],
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def clean_text(value: object, max_chars: int | None = None) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    if max_chars and len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def contains_keyword(text: str, keyword: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(keyword.lower())}(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def joined_evidence_text(row: pd.Series) -> str:
    fields = [
        "product_name_from_sephora",
        "official_product_name",
        "page_title",
        *TEXT_FIELDS,
    ]
    return " ".join(clean_text(row.get(field, "")) for field in fields).lower()


def matched_labels(text: str, keyword_map: dict[str, list[str]]) -> list[str]:
    labels = []
    for label, keywords in keyword_map.items():
        if any(contains_keyword(text, keyword) for keyword in keywords):
            labels.append(label)
    return labels


def ensure_dirs() -> None:
    for path in [SCRIPTS_DIR, DATA_DIR, VISUALS_DIR, DOCS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def copy_reproducible_assets() -> None:
    for script in MODULE_DIR.glob("0*_*.py"):
        shutil.copy2(script, SCRIPTS_DIR / script.name)

    docs = [MODULE_DIR / "README_bonus_enrichment.md"]
    for doc in docs:
        if doc.exists():
            shutil.copy2(doc, DOCS_DIR / doc.name)

    for source in [
        PRODUCTS_FILE,
        BRAND_EVIDENCE_FILE,
        SUMMARY_FILE,
        SOURCE_LOG_FILE,
        FIELD_DICTIONARY_FILE,
        TOP15_FILE,
    ]:
        shutil.copy2(source, DATA_DIR / source.name)

    if KEYWORD_VISUAL_FILE.exists():
        shutil.copy2(KEYWORD_VISUAL_FILE, VISUALS_DIR / KEYWORD_VISUAL_FILE.name)


def create_clean_url_template() -> None:
    template = pd.read_csv(URL_TEMPLATE_FILE, dtype=str).fillna("")
    keep_columns = [
        "brand_name",
        "product_id",
        "product_name",
        "review_count",
        "official_brand_site",
        "source_url",
        "manual_match_notes",
    ]
    cleaned = template[[column for column in keep_columns if column in template.columns]].copy()
    cleaned.to_csv(DATA_DIR / "official_product_urls_template_clean.csv", index=False, encoding="utf-8-sig")


def create_report_ready_product_table(products: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in products.iterrows():
        text = joined_evidence_text(row)
        theme_labels = matched_labels(text, THEME_KEYWORDS)
        ingredient_labels = matched_labels(text, INGREDIENT_KEYWORDS)
        rows.append(
            {
                "brand_name": row["brand_name"],
                "product_id": row["product_id"],
                "sephora_product_name": row["product_name_from_sephora"],
                "official_product_name": row["official_product_name"],
                "product_category_guess": row["product_category_guess"],
                "official_positioning_excerpt": clean_text(row["meta_description"], 260),
                "matched_task3_theme_signals": "; ".join(theme_labels),
                "matched_ingredient_signals": "; ".join(ingredient_labels),
                "source_url": row["source_url"],
                "collection_time_sgt": row["collection_time_sgt"],
                "robots_check_status": row["robots_check_status"],
                "scrape_success": row["scrape_success"],
            }
        )
    report_ready = pd.DataFrame(rows)
    report_ready.to_csv(DATA_DIR / "report_ready_product_evidence_table.csv", index=False, encoding="utf-8-sig")
    return report_ready


def create_task23_mapping(report_ready: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for brand_name, group in report_ready.groupby("brand_name"):
        for theme in THEME_KEYWORDS:
            matched = group[group["matched_task3_theme_signals"].str.contains(re.escape(theme), na=False)]
            if matched.empty:
                continue
            excerpts = matched["official_positioning_excerpt"].head(2).tolist()
            rows.append(
                {
                    "brand_name": brand_name,
                    "task2_3_theme_signal": theme,
                    "n_products_with_external_support": len(matched),
                    "example_official_evidence": " | ".join(excerpts),
                    "how_it_supports_task2_3": (
                        "Supports interpretation of Sephora KPI and review-theme results by showing "
                        "that the same benefit or concern is also present in official product positioning."
                    ),
                }
            )
    mapping = pd.DataFrame(rows).sort_values(["brand_name", "n_products_with_external_support"], ascending=[True, False])
    mapping.to_csv(DATA_DIR / "task2_task3_external_evidence_mapping.csv", index=False, encoding="utf-8-sig")
    return mapping


def create_compliance_summary(products: pd.DataFrame, source_log: pd.DataFrame) -> None:
    summary = pd.DataFrame(
        [
            {
                "metric": "products_targeted",
                "value": len(products),
                "notes": "Matched official product pages for the three selected CW1 brands.",
            },
            {
                "metric": "products_successfully_scraped",
                "value": int(products["scrape_success"].astype(str).str.lower().eq("true").sum()),
                "notes": "Pages fetched and parsed successfully.",
            },
            {
                "metric": "http_200_count",
                "value": int((source_log["http_status"].astype(str) == "200").sum()),
                "notes": "Public pages returned HTTP 200 at collection time.",
            },
            {
                "metric": "robots_allowed_count",
                "value": int((source_log["robots_check_status"].astype(str) == "allowed").sum()),
                "notes": "robots.txt check allowed access for these URLs.",
            },
            {
                "metric": "pii_collected",
                "value": "No",
                "notes": "Only product-page positioning text and metadata were collected.",
            },
            {
                "metric": "rate_limiting",
                "value": "2 seconds after each request",
                "notes": "Implemented in 02_scrape_official_product_pages.py.",
            },
        ]
    )
    summary.to_csv(DATA_DIR / "ethical_compliance_audit_summary.csv", index=False, encoding="utf-8-sig")


def create_theme_support_visual(mapping: pd.DataFrame) -> None:
    if mapping.empty:
        return
    pivot = mapping.pivot_table(
        index="brand_name",
        columns="task2_3_theme_signal",
        values="n_products_with_external_support",
        aggfunc="sum",
        fill_value=0,
    )
    ordered_columns = [column for column in THEME_KEYWORDS if column in pivot.columns]
    pivot = pivot[ordered_columns]

    fig, ax = plt.subplots(figsize=(12, 4.8))
    image = ax.imshow(pivot.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=5)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Official Website Evidence Support for Task 2/3 Theme Signals")

    for row_index in range(pivot.shape[0]):
        for col_index in range(pivot.shape[1]):
            value = int(pivot.iloc[row_index, col_index])
            ax.text(col_index, row_index, value, ha="center", va="center", color="black")

    fig.colorbar(image, ax=ax, label="Number of products with support")
    plt.tight_layout()
    plt.savefig(VISUALS_DIR / "task2_task3_external_evidence_heatmap.png", dpi=180)
    plt.close()


def write_package_readme() -> None:
    readme = """# IFB214TC CW1 Bonus Web Enrichment Final Package

This folder contains the complete optional ethical web data enrichment deliverable.

## Folder Structure

- `scripts/`: reproducible Python scripts used to prepare products, scrape official pages, summarise evidence, and build this package.
- `data/`: CSV outputs for report use and reproducibility.
- `visuals/`: lightweight visualisations for the report or appendix.
- `docs/`: method documentation and ethical compliance notes.

## Most Useful Report Files

- `data/web_enrichment_brand_evidence_table.csv`: brand-level evidence table for the report body.
- `data/report_ready_product_evidence_table.csv`: product-level official positioning evidence with matched Task 3 theme signals.
- `data/task2_task3_external_evidence_mapping.csv`: direct bridge between official website evidence and Task 2/3 interpretation.
- `data/ethical_compliance_audit_summary.csv`: concise compliance evidence.
- `visuals/task2_task3_external_evidence_heatmap.png`: visual support for the Task 2/3 evidence mapping.

## Interpretation

The external enrichment complements the Sephora analysis. It should be used as triangulation evidence only: official product pages show how brands position products, while the Sephora dataset remains the primary source for customer review themes and KPI analysis.
"""
    (DOCS_DIR / "PACKAGE_README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    configure_logging()
    ensure_dirs()

    products = pd.read_csv(PRODUCTS_FILE, dtype=str).fillna("")
    source_log = pd.read_csv(SOURCE_LOG_FILE, dtype=str).fillna("")

    copy_reproducible_assets()
    create_clean_url_template()
    report_ready = create_report_ready_product_table(products)
    mapping = create_task23_mapping(report_ready)
    create_compliance_summary(products, source_log)
    create_theme_support_visual(mapping)
    write_package_readme()

    logging.info("Created final package: %s", PACKAGE_DIR)
    print(f"Final package created: {PACKAGE_DIR}")
    print(f"Report-ready product rows: {len(report_ready)}")
    print(f"Task 2/3 mapping rows: {len(mapping)}")


if __name__ == "__main__":
    main()
