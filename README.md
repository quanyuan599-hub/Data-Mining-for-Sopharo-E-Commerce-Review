# Sephora E-Commerce Review Data Mining

An end-to-end university data analytics project using instructor-provided Sephora skincare reviews. The project examines consumer feedback on **Drunk Elephant** and compares it with **Tatcha** and **The Ordinary**. The repository now presents the full project structure, from raw review files through cleaning, sampling, text mining, modeling, visualization, and recommendations.

## Project workflow

| Stage | Code | Purpose |
| --- | --- | --- |
| Raw data | `RawData/` | Sephora review CSVs and product metadata supplied for the course |
| Task 1 | `code/Task1/clean_data.py` | Merge review files, clean and audit records, prepare analysis data |
| Task 2 | `code/Task2/` | Select leading products and construct time-stratified brand samples |
| Task 3 | `code/Task3/` | Discover review themes using TF-IDF and NMF; compare prevalence by brand and skin type |
| Feature engineering | `code/feature_engineering_text_signals.py` | Create structured text signals for downstream analysis |
| Task 4 | `code/Task4/task4_modeling.py` | Model recommendation outcomes and examine explanatory features |
| Task 5 | `code/Task5/` | Combine analytical evidence into prioritized recommendations |
| Bonus | `code/bouns/` | Optional enrichment from official product pages |

The `code/Task3/task3_nmf_offline.py` variant runs the NMF analysis without the online SBERT model. Its saved tables and charts are in `code/Task3/task3_nmf_offline_outputs/`. The `task3_nmf_offline_outputs.zip` file is a copy of those outputs.

## Key methods

- **Data preparation:** review-file merging, data quality checks, product selection, and time-stratified sampling.
- **Text mining:** review text cleaning, TF-IDF features, NMF topic extraction, keyword-based theme interpretation, and brand and skin-type comparisons.
- **Modeling:** logistic regression and random forest analysis of recommendation outcomes, with validation and feature-importance methods in the Task 4 script.
- **Communication:** generated tables, figures, and recommendation analysis.

These are analytical associations and summaries of review language. They do not establish causal effects or represent every Sephora customer. A review can discuss multiple concerns even when the NMF output assigns one dominant theme.

## Repository layout

```text
RawData/                         Instructor-provided source CSVs
code/Task1/                      Cleaning
code/Task2/                      Product selection and sampling
code/Task3/                      Topic mining and saved NMF outputs
code/Task4/                      Modeling and figure/document generation
code/Task5/                      Recommendation analysis
code/feature_engineering_text_signals.py
code/bouns/                      Optional web enrichment (original folder name)
```

## Running the code

Use Python 3.10 or newer. Install the core packages with:

```bash
python -m pip install -r requirements.txt
```

For the offline NMF stage, pass explicit paths to a cleaned review CSV and an output directory:

```bash
python code/Task3/task3_nmf_offline.py --input /path/to/reviews_cleaned.csv --output-dir ./results/task3
```

Several course scripts retain absolute paths from their original development environments and may require path adjustments before running on another computer. Tasks are presented in project order, but the repository is not packaged as a one-command pipeline. Task 3's full SBERT variant requires downloading the `all-MiniLM-L6-v2` pretrained model; the offline NMF variant does not run SBERT validation. Some Task 4 scripts also require `shap`, and the optional web enrichment scripts have additional dependencies.

## Data and Git LFS

The raw CSV files are tracked with **Git LFS** because some exceed GitHub's ordinary file-size limit. Install Git LFS before cloning if you need the raw files, then run `git lfs pull` in the clone. The data was supplied for a university course; confirm the applicable reuse terms before redistributing it outside the scope of this project.
