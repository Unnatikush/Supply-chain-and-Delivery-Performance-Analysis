"""
=============================================================================
SUPPLY CHAIN ANALYTICS - MODULE 1: DATA CLEANING & PREPROCESSING
=============================================================================
Project  : Supply Chain & Delivery Performance Analytics
Dataset  : DataCo Global Supply Chain Dataset (Kaggle)
Author   : [Your Name] | IIT Delhi, Mechanical Engineering
Purpose  : Clean raw data, handle missing values, fix dtypes, remove outliers
=============================================================================
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RAW_DATA_PATH   = "data/raw/DataCoSupplyChainDataset.csv"
CLEAN_DATA_PATH = "data/processed/supply_chain_clean.csv"

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV; try multiple encodings gracefully."""
    for enc in ["utf-8", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[✓] Loaded {df.shape[0]:,} rows × {df.shape[1]} cols  (encoding: {enc})")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode file with known encodings.")


# ─────────────────────────────────────────────
# 2. INITIAL AUDIT
# ─────────────────────────────────────────────
def audit(df: pd.DataFrame) -> None:
    """Print a structured summary of the raw dataframe."""
    print("\n" + "="*60)
    print("DATA AUDIT REPORT")
    print("="*60)
    print(f"Shape            : {df.shape}")
    print(f"Duplicate rows   : {df.duplicated().sum():,}")

    miss = df.isnull().sum()
    miss = miss[miss > 0].sort_values(ascending=False)
    if len(miss):
        print("\nMissing value summary:")
        for col, cnt in miss.items():
            print(f"  {col:<40} {cnt:>6,}  ({cnt/len(df)*100:.1f}%)")
    else:
        print("\nNo missing values detected.")

    print("\nColumn dtypes:")
    print(df.dtypes.value_counts().to_string())


# ─────────────────────────────────────────────
# 3. COLUMN STANDARDISATION
# ─────────────────────────────────────────────
def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case and strip whitespace."""
    df.columns = (
        df.columns
          .str.strip()
          .str.lower()
          .str.replace(r"[\s\-/]+", "_", regex=True)
          .str.replace(r"[^a-z0-9_]", "", regex=True)
    )
    print("[✓] Column names standardised to snake_case.")
    return df


# ─────────────────────────────────────────────
# 4. TYPE CASTING
# ─────────────────────────────────────────────
def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer & enforce correct dtypes:
      - Date columns  → datetime64
      - Numeric text  → float / int
      - Categories    → pd.Categorical (memory-efficient)
    """
    # --- Date columns ---
    date_cols = [c for c in df.columns if "date" in c or "day" in c]
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
        print(f"  [date] {col}")

    # --- Numeric columns stored as object ---
    obj_cols = df.select_dtypes(include="object").columns.tolist()
    for col in obj_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        # Only convert if >80 % values are valid numbers
        if converted.notna().mean() > 0.80:
            df[col] = converted
            print(f"  [num ] {col}")

    # --- Low-cardinality strings → category ---
    obj_cols_remaining = df.select_dtypes(include="object").columns
    for col in obj_cols_remaining:
        if df[col].nunique() / len(df) < 0.05:       # < 5 % unique = categorical
            df[col] = df[col].astype("category")
            print(f"  [cat ] {col}")

    print("[✓] Type casting complete.")
    return df


# ─────────────────────────────────────────────
# 5. HANDLE MISSING VALUES
# ─────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy:
      - Drop columns with >50 % missing (uninformative)
      - Numeric NaNs  → median imputation (robust to outliers)
      - Categorical   → mode imputation
      - Date NaNs     → forward-fill within order_id group
    """
    # Drop high-missing columns
    threshold = 0.50
    high_miss = df.columns[df.isnull().mean() > threshold].tolist()
    if high_miss:
        df.drop(columns=high_miss, inplace=True)
        print(f"[✓] Dropped {len(high_miss)} high-missing cols: {high_miss}")

    # Numeric imputation
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)

    # Categorical / object imputation
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)

    # Date forward-fill
    date_cols = df.select_dtypes(include=["datetime64[ns]"]).columns
    for col in date_cols:
        df[col].fillna(method="ffill", inplace=True)

    remaining_miss = df.isnull().sum().sum()
    print(f"[✓] Missing values handled. Remaining NaNs: {remaining_miss}")
    return df


# ─────────────────────────────────────────────
# 6. REMOVE DUPLICATES
# ─────────────────────────────────────────────
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"[✓] Removed {before - len(df):,} duplicate rows. Remaining: {len(df):,}")
    return df


# ─────────────────────────────────────────────
# 7. OUTLIER DETECTION & CAPPING (IQR method)
# ─────────────────────────────────────────────
def cap_outliers(df: pd.DataFrame, cols: list, factor: float = 3.0) -> pd.DataFrame:
    """
    Cap extreme outliers using the Tukey IQR fence method.
    Values beyond median ± factor*IQR are Winsorised to the fence.
    factor=3 (instead of 1.5) is conservative — suitable for sales/logistics data
    where large orders are legitimate but data-entry errors exist.
    """
    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        if n_outliers:
            print(f"  [cap] {col:<35} {n_outliers:>5} outliers capped  [{lower:.2f}, {upper:.2f}]")

    print("[✓] Outlier capping complete.")
    return df


# ─────────────────────────────────────────────
# 8. DERIVED COLUMNS (minimal; more in feature_engineering.py)
# ─────────────────────────────────────────────
def add_core_derivations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a handful of essential columns needed by all downstream modules.
    Richer feature engineering is in 03_feature_engineering.py.
    """
    # Delivery delay flag
    if "days_for_shipping_real" in df.columns and "days_for_shipment_scheduled" in df.columns:
        df["delivery_delay_days"] = df["days_for_shipping_real"] - df["days_for_shipment_scheduled"]
        df["is_late_delivery"]    = (df["delivery_delay_days"] > 0).astype(int)

    # Revenue per order
    if "sales" in df.columns and "order_item_quantity" in df.columns:
        df["revenue_per_unit"] = df["sales"] / df["order_item_quantity"].replace(0, np.nan)

    # Profit margin %
    if "benefit_per_order" in df.columns and "sales" in df.columns:
        df["profit_margin_pct"] = (df["benefit_per_order"] / df["sales"].replace(0, np.nan)) * 100

    print("[✓] Core derived columns added.")
    return df


# ─────────────────────────────────────────────
# 9. SAVE CLEAN DATA
# ─────────────────────────────────────────────
def save_clean(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n[✓] Clean data saved → {path}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")


# ─────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────
def run_cleaning_pipeline() -> pd.DataFrame:
    print("=" * 60)
    print("  STEP 1 — DATA CLEANING PIPELINE")
    print("=" * 60)

    df = load_data(RAW_DATA_PATH)
    audit(df)

    df = standardise_columns(df)
    df = remove_duplicates(df)
    df = cast_types(df)
    df = handle_missing(df)

    # Columns where outlier capping makes business sense
    numeric_targets = [
        "sales", "order_item_quantity", "benefit_per_order",
        "order_item_profit_ratio", "days_for_shipping_real",
        "product_price", "order_item_discount_rate"
    ]
    df = cap_outliers(df, cols=numeric_targets)
    df = add_core_derivations(df)
    save_clean(df, CLEAN_DATA_PATH)

    print("\n[✓] Cleaning pipeline complete.\n")
    return df


if __name__ == "__main__":
    run_cleaning_pipeline()
