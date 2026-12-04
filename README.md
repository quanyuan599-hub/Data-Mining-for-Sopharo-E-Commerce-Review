# Sephora Review Topic Mining

Python analysis of instructor-provided Sephora skincare reviews for a university data analytics project. The script compares review themes for **Drunk Elephant**, **Tatcha**, and **The Ordinary**.

## What the script does

1. Reads a cleaned review CSV and keeps the three focal brands.
2. Selects the five most-reviewed products per brand and samples 2,000 reviews per brand across submission months.
3. Cleans review text, creates TF-IDF word and phrase features, and extracts eight themes with non-negative matrix factorization (NMF).
4. Assigns each review a dominant theme and compares theme prevalence by brand and skin type.
5. Saves CSV tables and PNG charts.

The custom `stratified_sample()` function calculates monthly sample quotas, adjusts rounding to reach the requested sample size, and samples reproducibly with a fixed random seed.

## Run locally

Install Python 3.10 or newer and the required packages:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn
```

Run the script with an absolute or relative path to your cleaned CSV:

```bash
python task3_nmf_offline_outputs/task3_nmf_offline.py --input /path/to/reviews_cleaned.csv --output-dir ./results
```

On Windows PowerShell, put paths containing spaces in double quotes. The CSV must contain review text, product and brand identifiers, and submission dates; see the `usecols` list in `main()` for the fields used. The script's older default paths refer to the original development computer, so pass `--input` and `--output-dir` explicitly.

The repository includes generated summary tables and figures in `task3_nmf_offline_outputs/task3_nmf_offline_outputs/`, including `task3_nmf_coding_frame.csv`, `task3_theme_prevalence_by_brand.csv`, `task3_theme_prevalence_by_skin_type.csv`, `visual_theme_prevalence_by_brand.png`, `visual_theme_by_skin_type_heatmap.png`, and `visual_nmf_topic_bars.png`. A fresh run writes the same kinds of files to the directory passed to `--output-dir`.

## Scope and limitations

This is the **offline NMF version**. The original project also explored SBERT embeddings, but that validation is disabled here because the pretrained model was unavailable during the local run. Do not interpret this script's output as SBERT-validated. Topic labels are summaries of review language, not causal findings or direct measurements of consumer needs. One dominant theme is assigned per review, even when a review discusses several concerns.

The instructor-provided source dataset and review-level outputs are not published in this repository. The review-level analytical table contains review text and author identifiers; only aggregate results and figures are included here.
