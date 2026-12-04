"""Task 3 Needs Discovery & Coding Frame with NMF and SBERT.

Source file:
    D:/Users/DELL/Desktop/reviews_clean.csv

Outputs:
    D:/Users/DELL/Desktop/task3_needs_discovery_outputs/
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import NMF, PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score


DESKTOP = Path(r"D:\Users\DELL\Desktop")
DEFAULT_INPUT = DESKTOP / "reviews_clean.csv"
DEFAULT_OUTPUT_DIR = DESKTOP / "task3_needs_discovery_outputs"
BRANDS = ["DRUNK ELEPHANT", "TATCHA", "THE ORDINARY"]
FOCAL_BRAND = "DRUNK ELEPHANT"
COMPETITORS = ["TATCHA", "THE ORDINARY"]


CUSTOM_STOP_WORDS = set(ENGLISH_STOP_WORDS).union(
    {
        "drunk",
        "elephant",
        "tatcha",
        "ordinary",
        "product",
        "products",
        "use",
        "used",
        "using",
        "really",
        "just",
        "like",
        "love",
        "loved",
        "make",
        "makes",
        "did",
        "does",
        "got",
        "get",
        "bought",
        "buy",
        "try",
        "tried",
        "sample",
        "sephora",
        "face",
        "skin",
    }
)


THEME_LABEL_RULES = [
    ("Hydration and Moisture Barrier", {"hydrating", "hydration", "moisture", "moisturizer", "dry", "dewy", "barrier"}),
    ("Lightweight Cream Texture and Finish", {"cream", "water", "water cream", "light", "lightweight", "dewy", "greasy", "moisturizing"}),
    ("Texture, Pores and Smoothness", {"pores", "smooth", "texture", "soft", "glow", "oily", "greasy"}),
    ("Acne, Breakouts and Congestion", {"acne", "breakouts", "pimples", "clogged", "bumps", "blemishes"}),
    ("Irritation and Sensitivity", {"sensitive", "irritation", "burn", "burning", "red", "redness", "rash"}),
    ("Cleansing and Makeup Removal", {"cleanser", "cleansing", "wash", "makeup", "remove", "clean"}),
    ("Exfoliation and Brightening", {"exfoliating", "acid", "aha", "bha", "glycolic", "bright", "dark", "spots"}),
    ("Eye Area Concerns", {"eye", "eyes", "puffy", "caffeine", "undereye"}),
    ("Usage Amount and Product Longevity", {"long", "way", "little", "goes", "bit", "lasts"}),
    ("Value, Size and Repurchase", {"price", "expensive", "worth", "size", "mini", "repurchase", "money"}),
]


def normalise_brand(value: object) -> str:
    return str(value).strip().upper()


def clean_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def anonymised_excerpt(text: str, max_chars: int = 260) -> str:
    text = clean_text(text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "[email]", text)
    text = re.sub(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", "[phone]", text)
    return text[:max_chars].rstrip() + ("..." if len(text) > max_chars else "")


def stratified_sample(group: pd.DataFrame, target_n: int, random_state: int) -> pd.DataFrame:
    if len(group) <= target_n:
        return group.copy()

    month_counts = group.groupby("submission_month", dropna=False).size().reset_index(name="n")
    month_counts["raw_quota"] = month_counts["n"] / month_counts["n"].sum() * target_n
    month_counts["quota"] = month_counts["raw_quota"].astype(int)
    month_counts.loc[(month_counts["quota"] == 0) & (month_counts["n"] > 0), "quota"] = 1

    while month_counts["quota"].sum() > target_n:
        candidates = month_counts[month_counts["quota"] > 1].sort_values("raw_quota")
        idx = candidates.index[0] if not candidates.empty else month_counts["quota"].idxmax()
        month_counts.loc[idx, "quota"] -= 1

    while month_counts["quota"].sum() < target_n:
        room = month_counts[month_counts["quota"] < month_counts["n"]].copy()
        if room.empty:
            break
        room["remainder"] = room["raw_quota"] - room["quota"]
        idx = room.sort_values(["remainder", "n"], ascending=False).index[0]
        month_counts.loc[idx, "quota"] += 1

    pieces = []
    for _, row in month_counts.iterrows():
        month_rows = group[group["submission_month"].eq(row["submission_month"])]
        quota = min(int(row["quota"]), len(month_rows))
        if quota > 0:
            pieces.append(month_rows.sample(n=quota, random_state=random_state))
    return pd.concat(pieces, ignore_index=True).sample(frac=1, random_state=random_state)


def select_analytical_dataset(df: pd.DataFrame, sample_n: int, random_state: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["brand_key"] = df["brand_name"].map(normalise_brand)
    df = df[df["brand_key"].isin(BRANDS)].copy()
    df = df[df["review_text"].notna() & df["product_id"].notna()].copy()
    df["combined_text"] = (
        df["review_title"].map(clean_text).fillna("")
        + ". "
        + df["review_text"].map(clean_text).fillna("")
    ).str.strip()
    df = df[df["combined_text"].str.len().gt(10)].copy()

    if "submission_month" not in df.columns or df["submission_month"].isna().all():
        dt = pd.to_datetime(df["submission_time"], errors="coerce")
        df["submission_month"] = dt.dt.to_period("M").astype(str)
    else:
        df["submission_month"] = df["submission_month"].astype(str)

    top_products = []
    sampled = []
    for brand in BRANDS:
        brand_df = df[df["brand_key"].eq(brand)].copy()
        counts = (
            brand_df.groupby(["brand_key", "brand_name", "product_id", "product_name"], dropna=False)
            .size()
            .reset_index(name="review_count")
            .sort_values("review_count", ascending=False)
        )
        top5 = counts.head(5).copy()
        top_products.append(top5)
        brand_top = brand_df[brand_df["product_id"].isin(set(top5["product_id"]))].copy()
        sampled.append(stratified_sample(brand_top, sample_n, random_state))

    analytical = pd.concat(sampled, ignore_index=True)
    analytical = analytical.reset_index(drop=True)
    analytical["doc_id"] = np.arange(1, len(analytical) + 1)
    return analytical, pd.concat(top_products, ignore_index=True)


def label_topic(keywords: list[str], used: set[str]) -> str:
    kws = set(" ".join(keywords[:12]).lower().split())
    best_label = None
    best_score = 0
    for label, terms in THEME_LABEL_RULES:
        score = len(kws.intersection(terms))
        if score > best_score and label not in used:
            best_label = label
            best_score = score
    if best_label:
        used.add(best_label)
        return best_label
    fallback = " / ".join([w.title() for w in keywords[:3]])
    while fallback in used:
        fallback = fallback + " Theme"
    used.add(fallback)
    return fallback


def run_nmf(analytical: pd.DataFrame, output_dir: Path, n_topics: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    vectorizer = TfidfVectorizer(
        stop_words=list(CUSTOM_STOP_WORDS),
        max_features=6000,
        min_df=5,
        max_df=0.65,
        ngram_range=(1, 2),
        strip_accents="unicode",
    )
    tfidf = vectorizer.fit_transform(analytical["combined_text"])
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=42, max_iter=600)
    doc_topic = nmf.fit_transform(tfidf)
    terms = np.array(vectorizer.get_feature_names_out())

    used_labels: set[str] = set()
    rows = []
    for topic_idx, weights in enumerate(nmf.components_):
        top_idx = weights.argsort()[::-1][:20]
        keywords = terms[top_idx].tolist()
        label = label_topic(keywords, used_labels)
        rows.append(
            {
                "theme_id": topic_idx,
                "theme_label": label,
                "definition": build_definition(label),
                "top_keywords_phrases": ", ".join(keywords[:15]),
            }
        )
    coding_frame = pd.DataFrame(rows)

    analytical["nmf_theme_id"] = doc_topic.argmax(axis=1)
    analytical["nmf_theme_score"] = doc_topic.max(axis=1)
    analytical = analytical.merge(coding_frame[["theme_id", "theme_label"]], left_on="nmf_theme_id", right_on="theme_id", how="left")
    analytical = analytical.drop(columns=["theme_id"])

    topic_weights = pd.DataFrame(doc_topic, columns=[f"theme_{i}" for i in range(n_topics)])
    topic_weights.insert(0, "doc_id", analytical["doc_id"].values)
    topic_weights.to_csv(output_dir / "nmf_document_topic_weights.csv", index=False, encoding="utf-8-sig")

    return analytical, coding_frame


def build_definition(label: str) -> str:
    definitions = {
        "Hydration and Moisture Barrier": "Reviews about moisturising performance, dryness relief, plumping, dewy finish, or barrier comfort.",
        "Lightweight Cream Texture and Finish": "Reviews about cream texture, weight, absorption, greasiness, dewy finish, and day/night wearability.",
        "Texture, Pores and Smoothness": "Reviews about pore appearance, smoothness, oiliness, finish, glow, and visible skin texture.",
        "Acne, Breakouts and Congestion": "Reviews describing acne, blemishes, clogged pores, bumps, or breakout-related reactions.",
        "Irritation and Sensitivity": "Reviews focused on redness, burning, stinging, sensitivity, or adverse skin reactions.",
        "Cleansing and Makeup Removal": "Reviews about cleanser feel, washing performance, makeup removal, residue, or stripped skin.",
        "Exfoliation and Brightening": "Reviews about acids, exfoliation, resurfacing, brightening, dark spots, and radiance.",
        "Eye Area Concerns": "Reviews about eye products, puffiness, under-eye appearance, or caffeine/eye-area benefits.",
        "Usage Amount and Product Longevity": "Reviews about how much product is needed, whether a little goes a long way, and how long the product lasts.",
        "Value, Size and Repurchase": "Reviews about price, value for money, mini/full size, longevity, and repurchase intent.",
    }
    return definitions.get(label, "Reviews grouped by shared words and phrases in review title and review text.")


def add_examples(analytical: pd.DataFrame, coding_frame: pd.DataFrame) -> pd.DataFrame:
    examples = []
    for theme_id in coding_frame["theme_id"]:
        theme_docs = analytical[analytical["nmf_theme_id"].eq(theme_id)].sort_values("nmf_theme_score", ascending=False)
        selected = []
        for _, row in theme_docs.head(20).iterrows():
            excerpt = anonymised_excerpt(row["review_text"])
            if excerpt and excerpt not in selected:
                selected.append(excerpt)
            if len(selected) == 3:
                break
        examples.append(" || ".join(selected))
    coding_frame = coding_frame.copy()
    coding_frame["anonymised_example_excerpts"] = examples
    return coding_frame


def run_sbert(analytical: pd.DataFrame, output_dir: Path, n_clusters: int) -> tuple[pd.DataFrame, float | None]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(
        analytical["combined_text"].tolist(),
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=4096, n_init=10)
    clusters = kmeans.fit_predict(embeddings)
    analytical["sbert_cluster"] = clusters

    sil = None
    if len(set(clusters)) > 1:
        sil = float(silhouette_score(embeddings, clusters, metric="cosine"))

    pca_50 = PCA(n_components=min(50, embeddings.shape[1]), random_state=42).fit_transform(embeddings)
    tsne = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto", perplexity=35)
    coords = tsne.fit_transform(pca_50)
    analytical["sbert_x"] = coords[:, 0]
    analytical["sbert_y"] = coords[:, 1]

    np.save(output_dir / "sbert_embeddings.npy", embeddings)
    return analytical, sil


def make_visuals(analytical: pd.DataFrame, coding_frame: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid", font_scale=0.9)

    theme_order = coding_frame.sort_values("theme_id")["theme_label"].tolist()
    brand_theme = (
        analytical.groupby(["brand_key", "theme_label"]).size().reset_index(name="n")
    )
    brand_theme["share"] = brand_theme["n"] / brand_theme.groupby("brand_key")["n"].transform("sum")
    pivot = brand_theme.pivot(index="brand_key", columns="theme_label", values="share").fillna(0)
    pivot = pivot.reindex(index=BRANDS, columns=theme_order)
    ax = pivot.plot(kind="bar", stacked=True, figsize=(13, 7), colormap="tab20")
    ax.set_title("NMF Theme Prevalence by Brand")
    ax.set_ylabel("Share of sampled reviews")
    ax.set_xlabel("")
    ax.legend(title="Theme", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "visual_theme_prevalence_by_brand.png", dpi=220)
    plt.close()

    skin = analytical.copy()
    skin["skin_type"] = skin["skin_type"].fillna("Unknown").replace({"nan": "Unknown"})
    top_skin = skin["skin_type"].value_counts().head(8).index
    skin = skin[skin["skin_type"].isin(top_skin)]
    skin_theme = skin.groupby(["skin_type", "theme_label"]).size().reset_index(name="n")
    skin_theme["share"] = skin_theme["n"] / skin_theme.groupby("skin_type")["n"].transform("sum")
    heat = skin_theme.pivot(index="skin_type", columns="theme_label", values="share").fillna(0)
    heat = heat.reindex(columns=theme_order)
    plt.figure(figsize=(13, 6))
    sns.heatmap(heat, cmap="YlGnBu", annot=True, fmt=".1%", cbar_kws={"label": "Share"})
    plt.title("NMF Theme Differences by Skin Type")
    plt.xlabel("")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / "visual_theme_by_skin_type_heatmap.png", dpi=220)
    plt.close()

    counts = analytical["theme_label"].value_counts().reindex(theme_order).fillna(0)
    plt.figure(figsize=(11, 6))
    sns.barplot(x=counts.values, y=counts.index, color="#4C78A8")
    plt.title("NMF Theme Counts in Analytical Dataset")
    plt.xlabel("Number of reviews")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / "visual_nmf_topic_bars.png", dpi=220)
    plt.close()

    # plt.figure(figsize=(11, 8))
    # sns.scatterplot(
    #     data=analytical,
    #     x="sbert_x",
    #     y="sbert_y",
    #     hue="theme_label",
    #     style="brand_key",
    #     s=20,
    #     alpha=0.72,
    #     linewidth=0,
    # )
    # plt.title("SBERT Embedding Map Colored by NMF Theme")
    # plt.xlabel("t-SNE 1")
    # plt.ylabel("t-SNE 2")
    # plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="")
    # plt.tight_layout()
    # plt.savefig(output_dir / "visual_sbert_embedding_map.png", dpi=220)
    # plt.close()


def write_report(
    output_dir: Path,
    analytical: pd.DataFrame,
    top_products: pd.DataFrame,
    coding_frame: pd.DataFrame,
    sbert_silhouette: float | None,
) -> None:
    brand_counts = analytical["brand_key"].value_counts().reindex(BRANDS).fillna(0).astype(int)
    theme_counts = analytical["theme_label"].value_counts()
    date_min = analytical["submission_time"].min()
    date_max = analytical["submission_time"].max()
    sil_text = "N/A" if sbert_silhouette is None else f"{sbert_silhouette:.3f}"

    report = f"""# Task 3 Needs Discovery & Coding Frame

## 中文说明

本次 Task 3 直接使用源文件 `reviews_clean.csv`，没有改用 Task 1 的二次清洗输出。分析对象固定为三个品牌：核心品牌 **Drunk Elephant**，竞品 **Tatcha** 和 **The Ordinary**。

抽样规则完全按 brief 执行：每个品牌先按评论数量选出 Top 5 产品，再在这些产品评论中按 `submission_month` 做时间分层抽样，每个品牌最多抽 2,000 条。因此最终分析集共有 **{len(analytical):,}** 条评论，时间范围为 **{date_min} 到 {date_max}**。

主方法采用 **NMF topic modelling**：把 `review_title` 和 `review_text` 合并为文本输入，使用 TF-IDF 提取词和短语，再用 NMF 提炼消费者需求主题。辅助方法采用 **SBERT embedding + KMeans clustering**：用 `all-MiniLM-L6-v2` 把评论转为语义向量，再聚类并生成 embedding map，用来检查主题之间是否有语义重叠。SBERT 聚类 silhouette score 为 **{sil_text}**，该值主要用于辅助判断主题分离度。

## Sample Size

| Brand | Sampled reviews |
|---|---:|
{chr(10).join([f'| {brand} | {brand_counts.loc[brand]:,} |' for brand in BRANDS])}

## Top 5 Products

{top_products[["brand_key", "product_id", "product_name", "review_count"]].to_markdown(index=False)}

## Coding Frame

{coding_frame[["theme_id", "theme_label", "definition", "top_keywords_phrases", "anonymised_example_excerpts"]].to_markdown(index=False)}

## Theme Size

{theme_counts.rename_axis("theme").reset_index(name="review_count").to_markdown(index=False)}

## Interpretation Notes

- Drunk Elephant is treated as the focal brand; Tatcha and The Ordinary are competitors.
- NMF is the primary method because it produces interpretable keyword-based themes suitable for a coding frame.
- SBERT is used as a semantic robustness check. If points with similar NMF themes appear near each other in the embedding map, the coding frame has better semantic coherence.
- Theme labels are analyst-readable summaries based on top NMF keywords and representative excerpts; they should be reviewed once before final report submission.
- Limitations: short reviews can be ambiguous, product-specific terms can dominate some topics, and NMF assigns one dominant theme even when a review contains multiple needs.

## Output Files

- `task3_analytical_dataset_6000.csv`
- `task3_top5_products_by_brand.csv`
- `task3_nmf_coding_frame.csv`
- `task3_theme_prevalence_by_brand.csv`
- `task3_theme_prevalence_by_skin_type.csv`
- `task3_sbert_clusters_summary.csv`
- `visual_theme_prevalence_by_brand.png`
- `visual_theme_by_skin_type_heatmap.png`
- `visual_nmf_topic_bars.png`
- `visual_sbert_embedding_map.png`
"""
    (output_dir / "task3_chinese_explanation_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--sample-n", type=int, default=2000)
    parser.add_argument("--topics", type=int, default=8)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    usecols = [
        "author_id",
        "rating",
        "is_recommended",
        "submission_time",
        "submission_month",
        "review_text",
        "review_title",
        "skin_type",
        "product_id",
        "product_name",
        "brand_name",
        "primary_category",
        "secondary_category",
        "tertiary_category",
    ]
    df = pd.read_csv(args.input, usecols=lambda c: c in usecols, low_memory=False)

    analytical, top_products = select_analytical_dataset(df, args.sample_n, args.random_state)
    analytical, coding_frame = run_nmf(analytical, args.output_dir, args.topics)
    coding_frame = add_examples(analytical, coding_frame)
    # SBERT requires an online model download; run the NMF analysis offline.
    sbert_silhouette = None

    analytical.to_csv(args.output_dir / "task3_analytical_dataset_6000.csv", index=False, encoding="utf-8-sig")
    top_products.to_csv(args.output_dir / "task3_top5_products_by_brand.csv", index=False, encoding="utf-8-sig")
    coding_frame.to_csv(args.output_dir / "task3_nmf_coding_frame.csv", index=False, encoding="utf-8-sig")

    brand_theme = analytical.groupby(["brand_key", "theme_label"]).size().reset_index(name="review_count")
    brand_theme["share_within_brand"] = brand_theme["review_count"] / brand_theme.groupby("brand_key")["review_count"].transform("sum")
    brand_theme.to_csv(args.output_dir / "task3_theme_prevalence_by_brand.csv", index=False, encoding="utf-8-sig")

    skin = analytical.copy()
    skin["skin_type"] = skin["skin_type"].fillna("Unknown").replace({"nan": "Unknown"})
    skin_theme = skin.groupby(["skin_type", "theme_label"]).size().reset_index(name="review_count")
    skin_theme["share_within_skin_type"] = skin_theme["review_count"] / skin_theme.groupby("skin_type")["review_count"].transform("sum")
    skin_theme.to_csv(args.output_dir / "task3_theme_prevalence_by_skin_type.csv", index=False, encoding="utf-8-sig")

    #sbert_summary = analytical.groupby(["sbert_cluster", "brand_key"]).size().reset_index(name="review_count")
    #sbert_summary.to_csv(args.output_dir / "task3_sbert_clusters_summary.csv", index=False, encoding="utf-8-sig")

    make_visuals(analytical, coding_frame, args.output_dir)
    #write_report(args.output_dir, analytical, top_products, coding_frame, sbert_silhouette)

    print(f"Task 3 completed. Output directory: {args.output_dir}")
    print(f"Analytical dataset rows: {len(analytical):,}")
    print("Brand sample counts:")
    print(analytical["brand_key"].value_counts().to_string())
    print(f"SBERT silhouette score: {sbert_silhouette}")


if __name__ == "__main__":
    main()
