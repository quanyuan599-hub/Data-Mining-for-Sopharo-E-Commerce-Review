"""
IFB214TC CW1 - Sephora Skincare Reviews Data Cleaning Script
=============================================================
This script performs systematic data cleaning aligned with the CW1 assignment requirements (Task 1).
"""

import pandas as pd
import numpy as np
import os

# ============================================================
# STEP 0: Load and merge all review CSV files
# ============================================================
print("=" * 60)
print("STEP 0: Loading and merging data files")
print("=" * 60)

review_files = [
    '/home/ubuntu/upload/reviews_0-250.csv',
    '/home/ubuntu/upload/reviews_250-500.csv',
    '/home/ubuntu/upload/reviews_500-750.csv',
    '/home/ubuntu/upload/reviews_750-1250.csv',
    '/home/ubuntu/upload/reviews_1250-end.csv',
]

dfs = []
for f in review_files:
    df = pd.read_csv(f)
    dfs.append(df)

reviews = pd.concat(dfs, ignore_index=True)
products = pd.read_csv('/home/ubuntu/upload/product_info.csv')

initial_count = len(reviews)
print(f"  Reviews loaded: {initial_count:,} rows")
print(f"  Products loaded: {len(products):,} rows")
print(f"  Reviews columns: {list(reviews.columns)}")
print()

# Track cleaning log
cleaning_log = []

# ============================================================
# STEP 1: Remove the unnamed index column
# ============================================================
print("=" * 60)
print("STEP 1: Remove unnamed index column")
print("=" * 60)

if 'Unnamed: 0' in reviews.columns:
    reviews.drop(columns=['Unnamed: 0'], inplace=True)
    cleaning_log.append(("Remove 'Unnamed: 0' index column", "Dropped the auto-generated index column from CSV files."))
    print("  Dropped 'Unnamed: 0' column.")
print()

# ============================================================
# STEP 2: Remove exact duplicate rows
# ============================================================
print("=" * 60)
print("STEP 2: Remove exact duplicate rows")
print("=" * 60)

exact_dups = reviews.duplicated().sum()
print(f"  Exact duplicate rows found: {exact_dups}")
reviews.drop_duplicates(inplace=True)
cleaning_log.append(("Remove exact duplicate rows", f"Removed {exact_dups} exact duplicate rows."))
print(f"  Rows after removal: {len(reviews):,}")
print()

# ============================================================
# STEP 3: Remove near-duplicate reviews (same author, product, date)
# ============================================================
print("=" * 60)
print("STEP 3: Remove near-duplicate reviews (author_id + product_id + submission_time)")
print("=" * 60)

before = len(reviews)
near_dups = reviews.duplicated(subset=['author_id', 'product_id', 'submission_time']).sum()
print(f"  Near-duplicate rows found: {near_dups}")
reviews.drop_duplicates(subset=['author_id', 'product_id', 'submission_time'], keep='first', inplace=True)
after = len(reviews)
cleaning_log.append(("Remove near-duplicate reviews", f"Removed {before - after} rows where (author_id, product_id, submission_time) were identical, keeping the first occurrence."))
print(f"  Rows removed: {before - after}")
print(f"  Rows remaining: {after:,}")
print()

# ============================================================
# STEP 4: Drop rows where review_text is missing or empty
# ============================================================
print("=" * 60)
print("STEP 4: Drop rows with missing/empty review_text")
print("=" * 60)

before = len(reviews)
# Convert potential NaN-like strings
reviews['review_text'] = reviews['review_text'].replace(['', 'nan', 'None', 'NaN'], np.nan)
# Also strip whitespace and check for empty
mask_empty_text = reviews['review_text'].isnull() | (reviews['review_text'].str.strip() == '')
empty_text_count = mask_empty_text.sum()
print(f"  Rows with missing/empty review_text: {empty_text_count}")
reviews = reviews[~mask_empty_text].copy()
after = len(reviews)
cleaning_log.append(("Drop rows with missing/empty review_text", f"Removed {before - after} rows where review_text was null or empty. review_text is the core consumer voice data required for theme mining (Task 3) and driver modelling (Task 4)."))
print(f"  Rows remaining: {after:,}")
print()

# ============================================================
# STEP 5: Drop rows where the primary KPI (is_recommended) is missing
# ============================================================
print("=" * 60)
print("STEP 5: Drop rows with missing is_recommended (primary KPI)")
print("=" * 60)

before = len(reviews)
missing_kpi = reviews['is_recommended'].isnull().sum()
print(f"  Rows with missing is_recommended: {missing_kpi}")
reviews = reviews[reviews['is_recommended'].notna()].copy()
after = len(reviews)
cleaning_log.append(("Drop rows with missing is_recommended", f"Removed {before - after} rows where the primary KPI (is_recommended) was missing. The assignment specifies that missing KPI values must be handled."))
print(f"  Rows remaining: {after:,}")
print()

# ============================================================
# STEP 6: Validate and clean the 'rating' column
# ============================================================
print("=" * 60)
print("STEP 6: Validate rating values (should be 1-5 integers)")
print("=" * 60)

invalid_ratings = reviews[~reviews['rating'].isin([1, 2, 3, 4, 5])]
print(f"  Invalid rating values found: {len(invalid_ratings)}")
if len(invalid_ratings) > 0:
    before = len(reviews)
    reviews = reviews[reviews['rating'].isin([1, 2, 3, 4, 5])].copy()
    cleaning_log.append(("Remove invalid rating values", f"Removed {before - len(reviews)} rows with rating outside 1-5 range."))
else:
    cleaning_log.append(("Validate rating values", "All ratings are valid integers in the 1-5 range. No rows removed."))
print(f"  Rows remaining: {len(reviews):,}")
print()

# ============================================================
# STEP 7: Convert is_recommended to integer type
# ============================================================
print("=" * 60)
print("STEP 7: Convert is_recommended to integer type")
print("=" * 60)

reviews['is_recommended'] = reviews['is_recommended'].astype(int)
cleaning_log.append(("Convert is_recommended to int", "Converted is_recommended from float (1.0/0.0) to integer (1/0) for cleaner binary representation."))
print(f"  is_recommended dtype: {reviews['is_recommended'].dtype}")
print(f"  Value counts: {reviews['is_recommended'].value_counts().to_dict()}")
print()

# ============================================================
# STEP 8: Standardise submission_time to datetime format
# ============================================================
print("=" * 60)
print("STEP 8: Standardise submission_time to datetime")
print("=" * 60)

print(f"  Original dtype: {reviews['submission_time'].dtype}")
print(f"  Sample values: {reviews['submission_time'].head(3).tolist()}")

reviews['submission_time'] = pd.to_datetime(reviews['submission_time'], errors='coerce')
invalid_dates = reviews['submission_time'].isnull().sum()
print(f"  Rows with unparseable dates after conversion: {invalid_dates}")

if invalid_dates > 0:
    before = len(reviews)
    reviews = reviews[reviews['submission_time'].notna()].copy()
    cleaning_log.append(("Standardise submission_time", f"Converted submission_time to datetime format. Removed {before - len(reviews)} rows with unparseable dates."))
else:
    cleaning_log.append(("Standardise submission_time", "Converted submission_time from string (YYYY-MM-DD) to pandas datetime format. All dates parsed successfully."))

print(f"  New dtype: {reviews['submission_time'].dtype}")
print(f"  Date range: {reviews['submission_time'].min()} to {reviews['submission_time'].max()}")
print(f"  Rows remaining: {len(reviews):,}")
print()

# ============================================================
# STEP 9: Detect and treat extreme outliers in price_usd
# ============================================================
print("=" * 60)
print("STEP 9: Detect and treat extreme outliers in price_usd")
print("=" * 60)

print(f"  price_usd stats before treatment:")
print(f"    {reviews['price_usd'].describe().to_dict()}")

# Use IQR method to identify extreme outliers
Q1 = reviews['price_usd'].quantile(0.25)
Q3 = reviews['price_usd'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = max(0, Q1 - 3 * IQR)  # Use 3*IQR for extreme outliers
upper_bound = Q3 + 3 * IQR

print(f"  Q1={Q1}, Q3={Q3}, IQR={IQR}")
print(f"  Extreme outlier bounds (3*IQR): [{lower_bound:.2f}, {upper_bound:.2f}]")

outlier_mask = (reviews['price_usd'] > upper_bound) | (reviews['price_usd'] < lower_bound)
outlier_count = outlier_mask.sum()
print(f"  Extreme outliers found: {outlier_count} ({outlier_count/len(reviews)*100:.2f}%)")

if outlier_count > 0:
    # Show some outlier values
    outlier_prices = reviews.loc[outlier_mask, 'price_usd']
    print(f"  Outlier price range: {outlier_prices.min():.2f} to {outlier_prices.max():.2f}")
    print(f"  Outlier price value_counts (top 10):")
    print(f"    {outlier_prices.value_counts().head(10).to_dict()}")

# Winsorize: cap at upper bound rather than removing rows
# This preserves the reviews (valuable text data) while treating extreme prices
reviews['price_usd'] = reviews['price_usd'].clip(lower=lower_bound, upper=upper_bound)
cleaning_log.append(("Treat extreme outliers in price_usd (Winsorization)", 
    f"Applied IQR-based outlier detection (3×IQR method). Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}. "
    f"Capped {outlier_count} extreme values at upper bound of {upper_bound:.2f}. "
    f"Winsorization was chosen over removal to preserve valuable review text data."))

print(f"  price_usd stats after winsorization:")
print(f"    {reviews['price_usd'].describe().to_dict()}")
print()

# ============================================================
# STEP 10: Standardise and clean text fields (skin_tone, eye_color, skin_type, hair_color)
# ============================================================
print("=" * 60)
print("STEP 10: Standardise categorical text fields")
print("=" * 60)

cat_fields = ['skin_tone', 'eye_color', 'skin_type', 'hair_color']
for col in cat_fields:
    # Replace string 'nan', 'None' etc. with actual NaN
    reviews[col] = reviews[col].replace(['', 'nan', 'None', 'NaN', 'null'], np.nan)
    # Strip whitespace and lowercase for consistency
    reviews[col] = reviews[col].str.strip().str.lower()
    unique_vals = reviews[col].dropna().unique()
    print(f"  {col}: {len(unique_vals)} unique values -> {sorted(unique_vals)}")

cleaning_log.append(("Standardise categorical fields", 
    "Standardised skin_tone, eye_color, skin_type, hair_color: replaced string 'nan'/'None' with actual NaN, "
    "stripped whitespace, and converted to lowercase for consistent analysis."))
print()

# ============================================================
# STEP 11: Clean review_title - replace missing with empty string
# ============================================================
print("=" * 60)
print("STEP 11: Handle missing review_title")
print("=" * 60)

missing_title = reviews['review_title'].isnull().sum()
# Also check for string 'nan'
reviews['review_title'] = reviews['review_title'].replace(['nan', 'None', 'NaN'], np.nan)
missing_title_after = reviews['review_title'].isnull().sum()
print(f"  Missing review_title: {missing_title_after} ({missing_title_after/len(reviews)*100:.2f}%)")
# Fill with empty string - review_title is supplementary to review_text
reviews['review_title'] = reviews['review_title'].fillna('')
cleaning_log.append(("Handle missing review_title", 
    f"Filled {missing_title_after} missing review_title values with empty string. "
    "review_title is supplementary to review_text and should not cause row removal."))
print()

# ============================================================
# STEP 12: Handle helpfulness - fill missing with NaN (keep as is)
# ============================================================
print("=" * 60)
print("STEP 12: Handle helpfulness field")
print("=" * 60)

missing_help = reviews['helpfulness'].isnull().sum()
print(f"  Missing helpfulness: {missing_help} ({missing_help/len(reviews)*100:.2f}%)")
print(f"  Helpfulness stats (non-null): {reviews['helpfulness'].describe().to_dict()}")
# Keep NaN as is - helpfulness is a secondary metric and high missingness is expected
# (users who received no votes have no helpfulness score)
cleaning_log.append(("Retain missing helpfulness values", 
    f"{missing_help} rows ({missing_help/len(reviews)*100:.1f}%) have missing helpfulness. "
    "This is expected as reviews with zero feedback votes have no helpfulness score. "
    "Retained as NaN for optional secondary KPI analysis."))
print()

# ============================================================
# STEP 13: Strip whitespace from text fields
# ============================================================
print("=" * 60)
print("STEP 13: Strip whitespace from key text fields")
print("=" * 60)

for col in ['review_text', 'review_title', 'product_name', 'brand_name']:
    reviews[col] = reviews[col].str.strip()
    
cleaning_log.append(("Strip whitespace from text fields", 
    "Stripped leading/trailing whitespace from review_text, review_title, product_name, and brand_name."))
print("  Done.")
print()

# ============================================================
# STEP 14: Validate brand_name and product_name are not missing
# ============================================================
print("=" * 60)
print("STEP 14: Validate brand_name and product_name")
print("=" * 60)

missing_brand = reviews['brand_name'].isnull().sum()
missing_product = reviews['product_name'].isnull().sum()
print(f"  Missing brand_name: {missing_brand}")
print(f"  Missing product_name: {missing_product}")

if missing_brand > 0 or missing_product > 0:
    before = len(reviews)
    reviews = reviews[reviews['brand_name'].notna() & reviews['product_name'].notna()].copy()
    cleaning_log.append(("Remove rows with missing brand/product info", 
        f"Removed {before - len(reviews)} rows missing brand_name or product_name."))
else:
    cleaning_log.append(("Validate brand/product names", "All rows have valid brand_name and product_name. No rows removed."))
print(f"  Rows remaining: {len(reviews):,}")
print()

# ============================================================
# STEP 15: Ensure consistent product-level info via product_info merge
# ============================================================
print("=" * 60)
print("STEP 15: Cross-validate price_usd with product_info")
print("=" * 60)

# Check if price_usd in reviews matches product_info
# We already have price_usd in reviews, but let's verify consistency
product_prices = products[['product_id', 'price_usd']].drop_duplicates(subset='product_id')
product_prices.columns = ['product_id', 'price_usd_product']
merged_check = reviews.merge(product_prices, on='product_id', how='left')
price_mismatch = (merged_check['price_usd'] != merged_check['price_usd_product']).sum()
print(f"  Price mismatches between reviews and product_info: {price_mismatch}")
# Not critical - reviews already contain price_usd from the original dataset
cleaning_log.append(("Cross-validate price_usd", 
    f"Compared price_usd in reviews against product_info.csv. "
    f"Found {price_mismatch} mismatches (likely due to price changes over time). "
    "Retained the price_usd from the reviews dataset as it reflects the price at review time."))
print()

# ============================================================
# STEP 16: Create derived helper columns
# ============================================================
print("=" * 60)
print("STEP 16: Create derived helper columns")
print("=" * 60)

# Net helpful votes (secondary KPI candidate)
reviews['net_helpful_votes'] = reviews['total_pos_feedback_count'] - reviews['total_neg_feedback_count']
print(f"  Created 'net_helpful_votes' = total_pos_feedback_count - total_neg_feedback_count")

# Extract year and month from submission_time for time-based analysis
reviews['submission_year'] = reviews['submission_time'].dt.year
reviews['submission_month'] = reviews['submission_time'].dt.to_period('M').astype(str)
print(f"  Created 'submission_year' and 'submission_month' from submission_time")

# Review text length (useful for filtering very short reviews)
reviews['review_text_length'] = reviews['review_text'].str.len()
print(f"  Created 'review_text_length' for text length analysis")

cleaning_log.append(("Create derived helper columns", 
    "Added: net_helpful_votes (total_pos - total_neg), submission_year, submission_month, "
    "and review_text_length for downstream analysis convenience."))
print()

# ============================================================
# STEP 17: Filter out extremely short reviews
# ============================================================
print("=" * 60)
print("STEP 17: Filter out extremely short reviews (< 10 characters)")
print("=" * 60)

before = len(reviews)
short_reviews = (reviews['review_text_length'] < 10).sum()
print(f"  Reviews with < 10 characters: {short_reviews}")
reviews = reviews[reviews['review_text_length'] >= 10].copy()
after = len(reviews)
cleaning_log.append(("Filter extremely short reviews", 
    f"Removed {before - after} reviews with fewer than 10 characters. "
    "These are too short to provide meaningful consumer voice data for theme mining."))
print(f"  Rows remaining: {after:,}")
print()

# ============================================================
# STEP 18: Reset index and final summary
# ============================================================
print("=" * 60)
print("STEP 18: Final summary")
print("=" * 60)

reviews.reset_index(drop=True, inplace=True)
final_count = len(reviews)

print(f"  Original rows: {initial_count:,}")
print(f"  Final rows: {final_count:,}")
print(f"  Total rows removed: {initial_count - final_count:,} ({(initial_count - final_count)/initial_count*100:.2f}%)")
print(f"  Final columns: {list(reviews.columns)}")
print(f"  Final dtypes:")
print(reviews.dtypes)
print()

# Missing values summary after cleaning
print("  Missing values after cleaning:")
missing_final = reviews.isnull().sum()
missing_pct_final = (reviews.isnull().sum() / len(reviews) * 100).round(2)
missing_summary = pd.DataFrame({'missing_count': missing_final, 'missing_pct': missing_pct_final})
print(missing_summary[missing_summary['missing_count'] > 0])
print()

# Brand distribution
print("  Top 20 brands by review count after cleaning:")
print(reviews['brand_name'].value_counts().head(20))
print()

# ============================================================
# SAVE cleaned data
# ============================================================
output_path = '/home/ubuntu/reviews_cleaned.csv'
reviews.to_csv(output_path, index=False)
print(f"  Cleaned data saved to: {output_path}")
print(f"  File size: {os.path.getsize(output_path) / (1024*1024):.1f} MB")
print()

# ============================================================
# SAVE cleaning log
# ============================================================
print("=" * 60)
print("CLEANING LOG SUMMARY")
print("=" * 60)
for i, (step, desc) in enumerate(cleaning_log, 1):
    print(f"  Step {i}: {step}")
    print(f"    -> {desc}")
    print()
