"""
Generate brand-level external evidence summaries for the CW1 report.

This script uses transparent keyword grouping rather than machine learning. It
summarises official product-page evidence into compact, business-readable
brand-level positioning statements and a small support-count visualisation.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
INPUT_FILE = OUTPUT_DIR / "web_enrichment_products.csv"
EVIDENCE_OUTPUT = OUTPUT_DIR / "web_enrichment_brand_evidence_table.csv"
VISUAL_OUTPUT = OUTPUT_DIR / "web_enrichment_brand_evidence_keyword_counts.png"

TEXT_FIELDS = [
    "meta_description",
    "key_claims_text",
    "target_concerns_text",
    "hero_ingredients_text",
]

CORE_EVIDENCE_FIELDS = [
    "product_name_from_sephora",
    "official_product_name",
    "page_title",
    "meta_description",
]

POSITIONING_KEYWORDS = {
    "hydration": ["hydrate", "hydrating", "hydration", "moisture", "moisturizing", "dehydration", "plump"],
    "texture smoothing": ["texture", "smooth", "smoother", "retexturize", "resurface"],
    "radiance / glow": ["radiance", "radiant", "glow", "brighten", "brightening", "luminous", "dullness"],
    "pore refinement": ["pore", "pores", "clogged pores"],
    "firming / fine lines": ["firm", "firming", "fine lines", "aging", "healthy aging", "elasticity"],
    "barrier support": ["barrier", "resilient", "strengthens"],
    "gentle daily use": ["gentle", "daily use", "without stripping", "sensitive"],
    "oil control": ["oil control", "excess oil", "visible shine", "oil-free"],
    "exfoliation": ["exfoliate", "exfoliating", "exfoliation", "aha", "bha", "glycolic", "salicylic", "peeling"],
    "eye refresh": ["dark circles", "puffiness", "tired eyes", "eye"],
}

CONCERN_KEYWORDS = {
    "dryness / dehydration": ["dryness", "dehydration", "dry skin", "moisture"],
    "uneven texture": ["texture", "textural irregularities", "smooth"],
    "pores / congestion": ["pore", "pores", "congestion", "blemishes", "clogged"],
    "dullness": ["dullness", "radiance", "brighten", "glow"],
    "fine lines / aging": ["fine lines", "aging", "elasticity", "plump"],
    "sensitivity / barrier": ["sensitive", "sensitivity", "barrier", "calming"],
    "excess oil / shine": ["excess oil", "visible shine", "oil control", "oil-free"],
    "dark circles / puffiness": ["dark circles", "puffiness", "tired eyes"],
}

INGREDIENT_KEYWORDS = {
    "hyaluronic acid": ["hyaluronic", "hyaluronic acid"],
    "AHA / BHA acids": ["aha", "bha", "glycolic", "salicylic", "direct acids"],
    "vitamin B": ["vitamin b"],
    "niacinamide": ["niacinamide"],
    "peptides": ["peptide", "peptides", "copper peptides"],
    "vitamin C": ["vitamin c"],
    "ceramides": ["ceramide", "ceramides"],
    "red algae / botanicals": ["red algae", "botanicals", "japanese botanicals"],
    "zinc": ["zinc"],
    "caffeine / EGCG": ["caffeine", "egcg"],
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def combined_text(row: pd.Series, fields: list[str]) -> str:
    return " ".join(clean_text(row.get(field, "")) for field in fields).lower()


def contains_keyword(text: str, keyword: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(keyword.lower())}(?![a-z0-9])"
    return re.search(pattern, text) is not None


def count_keyword_groups(group: pd.DataFrame, keyword_map: dict[str, list[str]]) -> Counter:
    counts: Counter = Counter()
    for _, row in group.iterrows():
        # Use the cleaner page-level evidence fields first. The raw claim,
        # concern, and ingredient snippets are still retained in the source CSV
        # but can include repeated site navigation text.
        text = combined_text(row, CORE_EVIDENCE_FIELDS)
        for label, keywords in keyword_map.items():
            if any(contains_keyword(text, keyword) for keyword in keywords):
                counts[label] += 1
    return counts


def format_top_counts(counter: Counter, max_items: int = 4, min_count: int = 2) -> str:
    items = [(label, count) for label, count in counter.most_common() if count >= min_count]
    if not items:
        items = counter.most_common(max_items)
    return "; ".join(f"{label} ({count})" for label, count in items[:max_items])


def common_categories(group: pd.DataFrame) -> str:
    categories = (
        group["product_category_guess"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
    )
    counts = Counter(categories)
    return "; ".join(f"{label} ({count})" for label, count in counts.most_common())


def positioning_sentence(
    brand_name: str,
    positioning_counts: Counter,
    concern_counts: Counter,
    ingredient_counts: Counter,
    category_text: str,
) -> str:
    top_positioning = [label for label, _ in positioning_counts.most_common(3)]
    top_concerns = [label for label, _ in concern_counts.most_common(2)]
    top_ingredients = [
        label for label, count in ingredient_counts.most_common(2) if count >= 2
    ]

    positioning_phrase = ", ".join(top_positioning) if top_positioning else "general skincare benefits"
    concern_phrase = " and ".join(top_concerns) if top_concerns else "common skincare needs"
    ingredient_phrase = " and ".join(top_ingredients) if top_ingredients else "formula-led proof points"
    return (
        f"{brand_name}'s official product pages position the sampled product set "
        f"around {positioning_phrase}. The external evidence most often links "
        f"these products to {concern_phrase}, supported by {ingredient_phrase}."
    )


def generate_evidence_table(df: pd.DataFrame) -> pd.DataFrame:
    required = ["brand_name", "scrape_success", "product_category_guess", *TEXT_FIELDS]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError("Input enrichment data is missing columns: " + ", ".join(missing))

    successful = df[
        df["scrape_success"].astype(str).str.lower().isin(["true", "1", "yes"])
    ].copy()
    rows = []
    for brand_name, group in successful.groupby("brand_name", dropna=False):
        positioning_counts = count_keyword_groups(group, POSITIONING_KEYWORDS)
        concern_counts = count_keyword_groups(group, CONCERN_KEYWORDS)
        ingredient_counts = count_keyword_groups(group, INGREDIENT_KEYWORDS)
        category_text = common_categories(group)
        rows.append(
            {
                "brand_name": brand_name,
                "n_products_scraped": len(group),
                "common_product_categories": category_text,
                "repeated_positioning_keywords": format_top_counts(positioning_counts),
                "repeated_target_concerns": format_top_counts(concern_counts),
                "repeated_hero_ingredients": format_top_counts(ingredient_counts),
                "concise_external_positioning_summary": positioning_sentence(
                    brand_name,
                    positioning_counts,
                    concern_counts,
                    ingredient_counts,
                    category_text,
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("brand_name")


def generate_visual(evidence: pd.DataFrame) -> None:
    if evidence.empty:
        logging.warning("No evidence rows available; visualisation was not generated.")
        return

    plot_rows = []
    for _, row in evidence.iterrows():
        for field, label in [
            ("repeated_positioning_keywords", "Positioning"),
            ("repeated_target_concerns", "Concerns"),
            ("repeated_hero_ingredients", "Ingredients"),
        ]:
            total = sum(int(match) for match in re.findall(r"\((\d+)\)", row[field]))
            plot_rows.append(
                {
                    "brand_name": row["brand_name"],
                    "evidence_type": label,
                    "support_count": total,
                }
            )

    plot_df = pd.DataFrame(plot_rows)
    pivot = plot_df.pivot(index="brand_name", columns="evidence_type", values="support_count")
    pivot = pivot[["Positioning", "Concerns", "Ingredients"]]

    ax = pivot.plot(kind="bar", figsize=(9, 5), width=0.75)
    ax.set_title("Repeated External Evidence Signals by Brand")
    ax.set_xlabel("")
    ax.set_ylabel("Keyword-group support count")
    ax.legend(title="")
    ax.grid(axis="y", alpha=0.25)
    plt.xticks(rotation=0, ha="center")
    plt.tight_layout()
    plt.savefig(VISUAL_OUTPUT, dpi=180)
    plt.close()


def main() -> None:
    configure_logging()
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}. Run 02_scrape_official_product_pages.py first."
        )

    df = pd.read_csv(INPUT_FILE, dtype=str).fillna("")
    evidence = generate_evidence_table(df)
    evidence.to_csv(EVIDENCE_OUTPUT, index=False, encoding="utf-8-sig")
    generate_visual(evidence)

    logging.info("Wrote %s", EVIDENCE_OUTPUT)
    if VISUAL_OUTPUT.exists():
        logging.info("Wrote %s", VISUAL_OUTPUT)

    for _, row in evidence.iterrows():
        print(f"{row['brand_name']}: {row['concise_external_positioning_summary']}")


if __name__ == "__main__":
    main()
