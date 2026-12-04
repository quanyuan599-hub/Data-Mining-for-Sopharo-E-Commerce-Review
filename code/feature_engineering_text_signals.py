#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
feature_engineering_text_signals.py

Generate reproducible sentiment and aspect-based text features from
review_title + review_text for Sephora skincare review modelling.

Outputs:
1) positive_cue_count
2) negative_cue_count
3) sentiment_score = (positive_cue_count - negative_cue_count) / sqrt(review_word_count)
4) 8 aspect features:
   aspect_<aspect_name>_per_100w = aspect keyword/phrase count / review_word_count * 100
5) optional aspect-level sentiment window features
6) dictionary audit files and feature coverage summary

Example:
python feature_engineering_text_signals.py \
    --input data/task4_base.csv \
    --output data/task4_with_text_features.csv \
    --output_dir outputs/text_feature_audit
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# 1. Sentiment dictionaries
# ---------------------------------------------------------------------

NEGATION_WORDS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor",
    "hardly", "barely", "scarcely", "without", "cannot", "can't", "cant",
    "won't", "wont", "don't", "dont", "didn't", "didnt", "doesn't", "doesnt",
    "isn't", "isnt", "wasn't", "wasnt", "aren't", "arent", "weren't", "werent",
    "haven't", "havent", "hasn't", "hasnt", "hadn't", "hadnt"
}

POSITIVE_PHRASES = [
    "holy grail", "worth the price", "worth every penny", "worth it",
    "works well", "worked well", "works great", "worked great",
    "highly recommend", "would recommend", "will repurchase", "would repurchase",
    "buy again", "purchase again", "repurchase again",
    "made a difference", "visible results", "saw results", "see results",
    "cleared my skin", "helped my acne", "helped my skin",
    "does not irritate", "did not irritate", "no irritation",
    "not irritating", "no breakouts", "did not break me out",
    "absorbs quickly", "goes on smoothly", "layers well",
    "fragrance free", "sensitive skin friendly"
]

NEGATIVE_PHRASES = [
    "not worth it", "not worth the price", "waste of money", "too expensive",
    "broke me out", "breaks me out", "made me break out",
    "caused breakouts", "caused acne", "gave me acne", "gave me pimples",
    "did not work", "does not work", "didn't work", "doesn't work",
    "no results", "no difference", "did not see results", "didn't see results",
    "not hydrating", "not moisturizing", "dried out", "drying out",
    "burned my skin", "burning sensation", "stinging sensation",
    "made my skin red", "caused redness", "caused irritation",
    "allergic reaction", "irritated my skin", "not for sensitive skin",
    "too greasy", "too sticky", "too heavy", "pills under makeup",
    "strong fragrance", "too much fragrance", "smells bad",
    "pump broke", "bottle leaked", "packaging broke", "hard to dispense",
    "wanted to love", "sadly disappointed"
]

POSITIVE_WORDS = {
    "love", "loved", "lovely", "like", "liked", "great", "good", "amazing",
    "excellent", "wonderful", "fantastic", "perfect", "favorite", "favourite",
    "best", "effective", "works", "worked", "working", "improved", "improvement",
    "clear", "cleared", "smooth", "smoother", "soft", "softer", "glow", "glowing",
    "bright", "brighter", "brightening", "hydrated", "hydrating", "moisturized",
    "moisturizing", "plump", "plumped", "calm", "calmed", "soothing", "gentle",
    "lightweight", "absorbs", "absorbed", "nongreasy", "recommend", "recommended",
    "repurchase", "worth", "comfortable", "refreshing"
}

NEGATIVE_WORDS = {
    "bad", "awful", "terrible", "horrible", "disappointed", "disappointing",
    "disappointment", "worse", "worst", "hate", "hated", "irritated",
    "irritating", "irritation", "redness", "red", "burn", "burned", "burning",
    "sting", "stung", "stinging", "itch", "itching", "itchy", "reaction",
    "allergic", "sensitive", "dry", "dried", "drying", "flaky", "peeling",
    "breakout", "breakouts", "acne", "pimple", "pimples", "blemish", "blemishes",
    "congestion", "congested", "greasy", "oily", "sticky", "heavy", "pilling",
    "pill", "expensive", "pricey", "overpriced", "waste", "leak", "leaked",
    "leaking", "broken", "broke", "smell", "smells", "fragrance", "perfume",
    "strong", "harsh"
}


# ---------------------------------------------------------------------
# 2. Domain-informed aspect dictionary
# ---------------------------------------------------------------------
# These 8 aspects are product-experience dimensions for skincare reviews.
# Regex patterns are designed to remain interpretable and auditable.

ASPECT_DICTIONARY: Dict[str, List[str]] = {
    "efficacy_results": [
        r"\bwork(?:s|ed|ing)?\b",
        r"\beffective(?:ly)?\b",
        r"\bresult(?:s)?\b",
        r"\bvisible result(?:s)?\b",
        r"\bdifference\b",
        r"\bimprov(?:e|ed|es|ing|ement)\b",
        r"\bclear(?:ed|s|ing)?\b",
        r"\bbright(?:en|ened|ening|er)?\b",
        r"\beven(?:ed)?\s+(?:tone|skin)\b",
        r"\btexture\b",
        r"\bpore(?:s)?\b",
        r"\bfine line(?:s)?\b",
        r"\bwrinkle(?:s)?\b",
        r"\bdark spot(?:s)?\b",
        r"\bhyperpigmentation\b",
        r"\bglow(?:ing)?\b",
    ],
    "hydration_barrier": [
        r"\bhydrat(?:e|ed|es|ing|ion)\b",
        r"\bmoistur(?:e|ize|ized|izer|izing|ising|ise|ised|iser)\b",
        r"\bdry(?:ness)?\b",
        r"\bdehydrat(?:ed|ion)\b",
        r"\bflak(?:e|es|y|ing)\b",
        r"\bpatch(?:es)?\b",
        r"\bbarrier\b",
        r"\brepair(?:ed|ing)?\b",
        r"\bnourish(?:ed|ing)?\b",
        r"\bplump(?:ed|ing)?\b",
        r"\bsoft(?:er|ness)?\b",
        r"\bwinter skin\b",
        r"\bskin feels tight\b",
        r"\btightness\b",
    ],
    "irritation_sensitivity": [
        r"\bsensitive\b",
        r"\birritat(?:e|ed|es|ing|ion)\b",
        r"\bred(?:ness)?\b",
        r"\bburn(?:s|ed|ing)?\b",
        r"\bsting(?:s|ing|ed)?\b",
        r"\bitch(?:y|ing|ed)?\b",
        r"\ballergic\b",
        r"\breaction(?:s)?\b",
        r"\brash(?:es)?\b",
        r"\binflam(?:ed|mation)\b",
        r"\bharsh\b",
        r"\btingl(?:e|ing)\b",
        r"\bnot for sensitive skin\b",
    ],
    "breakouts_acne": [
        r"\bacne\b",
        r"\bbreak(?:\s|-)?out(?:s)?\b",
        r"\bbroke me out\b",
        r"\bbreaks me out\b",
        r"\bpimple(?:s)?\b",
        r"\bblemish(?:es)?\b",
        r"\bcongest(?:ed|ion)\b",
        r"\bclog(?:ged|s|ging)?\b",
        r"\bclogged pore(?:s)?\b",
        r"\bblackhead(?:s)?\b",
        r"\bwhitehead(?:s)?\b",
        r"\bscar(?:s|ring)?\b",
    ],
    "texture_application": [
        r"\btexture\b",
        r"\bconsistency\b",
        r"\bthick\b",
        r"\bthin\b",
        r"\blight(?:weight)?\b",
        r"\bheavy\b",
        r"\brich\b",
        r"\bgreasy\b",
        r"\boily\b",
        r"\bsticky\b",
        r"\btacky\b",
        r"\bsmooth\b",
        r"\bsilky\b",
        r"\babsorb(?:s|ed|ing)?\b",
        r"\bfast absorbing\b",
        r"\bfinish\b",
        r"\bmatte\b",
        r"\bdewy\b",
        r"\bpill(?:s|ed|ing)?\b",
        r"\blayer(?:s|ed|ing)?\b",
        r"\bunder makeup\b",
        r"\bgoes on\b",
    ],
    "value_price": [
        r"\bprice\b",
        r"\bpricey\b",
        r"\bexpensive\b",
        r"\boverpriced\b",
        r"\bcheap\b",
        r"\baffordable\b",
        r"\bworth\b",
        r"\bnot worth\b",
        r"\bvalue\b",
        r"\bmoney\b",
        r"\bwaste of money\b",
        r"\bfull size\b",
        r"\bsize\b",
        r"\bsmall bottle\b",
        r"\bamount\b",
        r"\brepurchase\b",
        r"\bbuy again\b",
        r"\bpurchase again\b",
    ],
    "packaging_function": [
        r"\bpackag(?:e|ed|ing)\b",
        r"\bbottle(?:s)?\b",
        r"\bjar(?:s)?\b",
        r"\btube(?:s)?\b",
        r"\bpump(?:s)?\b",
        r"\bcap(?:s)?\b",
        r"\blid(?:s)?\b",
        r"\bcontainer(?:s)?\b",
        r"\bdispens(?:e|er|ing)\b",
        r"\bleak(?:s|ed|ing)?\b",
        r"\bbroke(?:n)?\b",
        r"\bmalfunction(?:s|ed|ing)?\b",
        r"\bairless\b",
        r"\bdropper(?:s)?\b",
        r"\bspatula\b",
    ],
    "scent_sensorial": [
        r"\bscent(?:ed)?\b",
        r"\bsmell(?:s|ed|ing)?\b",
        r"\bfragrance\b",
        r"\bfragranced\b",
        r"\bperfume(?:d)?\b",
        r"\bunscented\b",
        r"\bfragrance free\b",
        r"\baroma\b",
        r"\bodou?r\b",
        r"\bchemical smell\b",
        r"\bclean smell\b",
        r"\bsoft feel\b",
        r"\bcreamy\b",
        r"\bluxurious\b",
        r"\brefreshing\b",
    ],
}


# ---------------------------------------------------------------------
# 3. Text utility functions
# ---------------------------------------------------------------------

def safe_str(x) -> str:
    if pd.isna(x):
        return ""
    return str(x)


def build_combined_text(row: pd.Series, title_col: str, text_col: str) -> str:
    title = safe_str(row.get(title_col, ""))
    body = safe_str(row.get(text_col, ""))
    return (title + " " + body).strip()


def normalize_text(text: str) -> str:
    text = safe_str(text).lower()
    replacements = {
        "didn’t": "didn't", "doesn’t": "doesn't", "don’t": "don't",
        "can’t": "can't", "won’t": "won't", "isn’t": "isn't",
        "wasn’t": "wasn't", "aren’t": "aren't", "weren’t": "weren't",
        "haven’t": "haven't", "hasn’t": "hasn't", "hadn’t": "hadn't",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    text = re.sub(r"[-_/]", " ", text)
    text = re.sub(r"[^a-z0-9\s'!?\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    text = normalize_text(text)
    return re.findall(r"[a-z0-9']+", text)


def count_regex_patterns(text: str, patterns: Iterable[str]) -> int:
    if not text:
        return 0
    count = 0
    for pat in patterns:
        count += len(re.findall(pat, text, flags=re.IGNORECASE))
    return count


def count_phrases(text: str, phrases: Iterable[str]) -> int:
    if not text:
        return 0
    count = 0
    for phrase in phrases:
        escaped = re.escape(phrase.lower()).replace(r"\ ", r"\s+")
        pat = r"\b" + escaped + r"\b"
        count += len(re.findall(pat, text, flags=re.IGNORECASE))
    return count


def is_negated(tokens: List[str], idx: int, window: int = 3) -> bool:
    start = max(0, idx - window)
    context = set(tokens[start:idx])
    return any(tok in NEGATION_WORDS for tok in context)


def sentiment_counts(text: str) -> Tuple[int, int]:
    norm = normalize_text(text)
    tokens = tokenize(norm)

    pos_count = count_phrases(norm, POSITIVE_PHRASES)
    neg_count = count_phrases(norm, NEGATIVE_PHRASES)

    for i, tok in enumerate(tokens):
        tok_plain = tok.replace("'", "")

        if tok in POSITIVE_WORDS or tok_plain in POSITIVE_WORDS:
            if is_negated(tokens, i):
                neg_count += 1
            else:
                pos_count += 1

        if tok in NEGATIVE_WORDS or tok_plain in NEGATIVE_WORDS:
            if is_negated(tokens, i):
                pos_count += 1
            else:
                neg_count += 1

    return int(pos_count), int(neg_count)


def word_count(text: str) -> int:
    return len(tokenize(text))


def punctuation_counts(text: str) -> Tuple[int, int]:
    raw = safe_str(text)
    return raw.count("!"), raw.count("?")


# ---------------------------------------------------------------------
# 4. Aspect functions
# ---------------------------------------------------------------------

def aspect_counts(text: str) -> Dict[str, int]:
    norm = normalize_text(text)
    return {
        aspect: count_regex_patterns(norm, patterns)
        for aspect, patterns in ASPECT_DICTIONARY.items()
    }


def aspect_window_sentiment(text: str, aspect_patterns: Dict[str, List[str]], window: int = 8) -> Dict[str, Dict[str, float]]:
    norm = normalize_text(text)
    tokens = tokenize(norm)
    token_text = " ".join(tokens)

    results = {}
    for aspect, patterns in aspect_patterns.items():
        mention_positions = []
        for pat in patterns:
            for m in re.finditer(pat, token_text, flags=re.IGNORECASE):
                prefix = token_text[:m.start()]
                pos = len(prefix.split()) if prefix else 0
                mention_positions.append(pos)

        pos_total = 0
        neg_total = 0
        for pos in mention_positions:
            start = max(0, pos - window)
            end = min(len(tokens), pos + window + 1)
            window_text = " ".join(tokens[start:end])
            p, n = sentiment_counts(window_text)
            pos_total += p
            neg_total += n

        n_mentions = max(1, len(mention_positions))
        results[aspect] = {
            f"aspect_{aspect}_window_pos_count": int(pos_total),
            f"aspect_{aspect}_window_neg_count": int(neg_total),
            f"aspect_{aspect}_window_net_per_mention": (pos_total - neg_total) / n_mentions,
        }

    return results


# ---------------------------------------------------------------------
# 5. Main feature generation
# ---------------------------------------------------------------------

def generate_features(
    df: pd.DataFrame,
    title_col: str = "review_title",
    text_col: str = "review_text",
    combined_col: str = "combined_text",
    add_aspect_window_sentiment: bool = False,
) -> pd.DataFrame:
    out = df.copy()

    if combined_col not in out.columns:
        out[combined_col] = out.apply(lambda r: build_combined_text(r, title_col, text_col), axis=1)
    else:
        mask_missing = out[combined_col].isna() | (out[combined_col].astype(str).str.strip() == "")
        if mask_missing.any():
            out.loc[mask_missing, combined_col] = out.loc[mask_missing].apply(
                lambda r: build_combined_text(r, title_col, text_col), axis=1
            )

    out["review_word_count"] = out[combined_col].apply(word_count).astype(int).clip(lower=1)

    punct = out[combined_col].apply(punctuation_counts)
    out["exclamation_count"] = punct.apply(lambda x: x[0]).astype(int)
    out["question_count"] = punct.apply(lambda x: x[1]).astype(int)

    sent = out[combined_col].apply(sentiment_counts)
    out["positive_cue_count"] = sent.apply(lambda x: x[0]).astype(int)
    out["negative_cue_count"] = sent.apply(lambda x: x[1]).astype(int)
    out["sentiment_score"] = (
        (out["positive_cue_count"] - out["negative_cue_count"])
        / np.sqrt(out["review_word_count"].clip(lower=1))
    )

    out["sentiment_mismatch_flag"] = 0
    if "rating" in out.columns:
        out.loc[(out["sentiment_score"] > 0.5) & (out["rating"] <= 2), "sentiment_mismatch_flag"] = 1
        out.loc[(out["sentiment_score"] < -0.5) & (out["rating"] >= 4), "sentiment_mismatch_flag"] = 1
    if "is_recommended" in out.columns:
        out.loc[(out["sentiment_score"] > 0.5) & (out["is_recommended"] == 0), "sentiment_mismatch_flag"] = 1
        out.loc[(out["sentiment_score"] < -0.5) & (out["is_recommended"] == 1), "sentiment_mismatch_flag"] = 1

    aspect_count_series = out[combined_col].apply(aspect_counts)
    aspect_count_df = pd.DataFrame(list(aspect_count_series), index=out.index)

    for aspect in ASPECT_DICTIONARY.keys():
        raw_col = f"aspect_{aspect}_count"
        rate_col = f"aspect_{aspect}_per_100w"
        out[raw_col] = aspect_count_df[aspect].astype(int)
        out[rate_col] = (out[raw_col] / out["review_word_count"]) * 100

    if add_aspect_window_sentiment:
        win_rows = []
        for text in out[combined_col].tolist():
            win = aspect_window_sentiment(text, ASPECT_DICTIONARY)
            flat = {}
            for _, vals in win.items():
                flat.update(vals)
            win_rows.append(flat)
        win_df = pd.DataFrame(win_rows, index=out.index)
        out = pd.concat([out, win_df], axis=1)

    return out


# ---------------------------------------------------------------------
# 6. Audit outputs
# ---------------------------------------------------------------------

def write_dictionary_audit(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    aspect_rows = []
    for aspect, patterns in ASPECT_DICTIONARY.items():
        for pat in patterns:
            aspect_rows.append({"aspect": aspect, "pattern": pat})
    pd.DataFrame(aspect_rows).to_csv(output_dir / "aspect_dictionary.csv", index=False)

    sentiment_rows = []
    for cue in POSITIVE_PHRASES:
        sentiment_rows.append({"polarity": "positive", "cue_type": "phrase", "cue": cue})
    for cue in NEGATIVE_PHRASES:
        sentiment_rows.append({"polarity": "negative", "cue_type": "phrase", "cue": cue})
    for cue in sorted(POSITIVE_WORDS):
        sentiment_rows.append({"polarity": "positive", "cue_type": "word", "cue": cue})
    for cue in sorted(NEGATIVE_WORDS):
        sentiment_rows.append({"polarity": "negative", "cue_type": "word", "cue": cue})
    pd.DataFrame(sentiment_rows).to_csv(output_dir / "sentiment_dictionary.csv", index=False)

    metadata = {
        "method": "domain-informed dictionary feature engineering",
        "sentiment_score_formula": "(positive_cue_count - negative_cue_count) / sqrt(review_word_count)",
        "aspect_formula": "aspect keyword/phrase count / review_word_count * 100",
        "n_aspects": len(ASPECT_DICTIONARY),
        "aspects": list(ASPECT_DICTIONARY.keys()),
        "negation_window_tokens": 3,
        "notes": [
            "Aspect features indicate mention intensity, not positive/negative direction.",
            "Sentiment is rule-based and should be validated manually.",
            "This approach is transparent and reproducible, but weaker for sarcasm and implicit opinions."
        ],
    }
    with open(output_dir / "text_feature_engineering_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def write_feature_summary(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    aspect_rate_cols = [c for c in df.columns if c.startswith("aspect_") and c.endswith("_per_100w")]

    rows = []
    n = len(df)
    if n == 0:
        return

    for rate_col in aspect_rate_cols:
        aspect = rate_col.replace("aspect_", "").replace("_per_100w", "")
        nonzero = int((df[rate_col] > 0).sum())
        rows.append({
            "feature": rate_col,
            "aspect": aspect,
            "nonzero_reviews": nonzero,
            "nonzero_rate": nonzero / n,
            "mean_per_100w": float(df[rate_col].mean()),
            "median_per_100w": float(df[rate_col].median()),
            "max_per_100w": float(df[rate_col].max()),
        })

    pd.DataFrame(rows).sort_values("nonzero_rate", ascending=False).to_csv(
        output_dir / "aspect_feature_coverage_summary.csv", index=False
    )

    coverage_any = float((df[aspect_rate_cols].sum(axis=1) > 0).mean()) if aspect_rate_cols else np.nan
    sentiment_summary = {
        "n_rows": int(n),
        "any_aspect_coverage_rate": coverage_any,
        "positive_cue_mean": float(df["positive_cue_count"].mean()) if "positive_cue_count" in df.columns else None,
        "negative_cue_mean": float(df["negative_cue_count"].mean()) if "negative_cue_count" in df.columns else None,
        "sentiment_score_mean": float(df["sentiment_score"].mean()) if "sentiment_score" in df.columns else None,
        "sentiment_score_median": float(df["sentiment_score"].median()) if "sentiment_score" in df.columns else None,
        "sentiment_mismatch_flag_rate": float(df["sentiment_mismatch_flag"].mean()) if "sentiment_mismatch_flag" in df.columns else None,
    }
    pd.DataFrame([sentiment_summary]).to_csv(output_dir / "sentiment_feature_summary.csv", index=False)

    if len(aspect_rate_cols) >= 2:
        df[aspect_rate_cols].corr().to_csv(output_dir / "aspect_feature_correlation_matrix.csv")


# ---------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reproducible sentiment and aspect text features for review modelling."
    )
    parser.add_argument("--input", required=True, help="Input CSV file.")
    parser.add_argument("--output", required=True, help="Output CSV file with generated features.")
    parser.add_argument("--output_dir", default=None, help="Directory for dictionary and audit outputs.")
    parser.add_argument("--title_col", default="review_title", help="Review title column name.")
    parser.add_argument("--text_col", default="review_text", help="Review body text column name.")
    parser.add_argument("--combined_col", default="combined_text", help="Combined text column name.")
    parser.add_argument(
        "--add_aspect_window_sentiment",
        action="store_true",
        help="Add optional aspect-level sentiment features using local windows around aspect mentions."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_dir = Path(args.output_dir) if args.output_dir else output_path.parent / "text_feature_audit"

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    missing_cols = [c for c in [args.title_col, args.text_col] if c not in df.columns]
    if missing_cols and args.combined_col not in df.columns:
        raise ValueError(
            f"Missing text columns {missing_cols}, and combined_col '{args.combined_col}' is also not present."
        )

    featured = generate_features(
        df,
        title_col=args.title_col,
        text_col=args.text_col,
        combined_col=args.combined_col,
        add_aspect_window_sentiment=args.add_aspect_window_sentiment,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(output_path, index=False)

    write_dictionary_audit(output_dir)
    write_feature_summary(featured, output_dir)

    print("Done.")
    print(f"Input rows: {len(df)}")
    print(f"Output rows: {len(featured)}")
    print(f"Output file: {output_path}")
    print(f"Audit directory: {output_dir}")


if __name__ == "__main__":
    main()
