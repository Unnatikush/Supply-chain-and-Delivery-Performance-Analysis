"""
=============================================================================
SUPPLY CHAIN ANALYTICS - MODULE 3: FEATURE ENGINEERING
=============================================================================
Project  : Supply Chain & Delivery Performance Analytics
Author   : Unnati Kushwah | IIT Delhi, Mechanical Engineering
Purpose  : Create business-meaningful features for statistical modelling
           and BI dashboards. All features are documented with business rationale.
=============================================================================
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

CLEAN_DATA    = "data/processed/supply_chain_clean.csv"
FEATURED_DATA = "data/processed/supply_chain_featured.csv"


# ─────────────────────────────────────────────
# LOAD
# ─────────────────────────────────────────────
def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in df.columns:
        if "date" in col:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    print(f"[✓] Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


# ─────────────────────────────────────────────
# 1. TIME-BASED FEATURES
# ─────────────────────────────────────────────
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal patterns from order/shipping dates.
    Business rationale: demand is seasonal; late deliveries cluster on weekends.
    """
    date_col = next((c for c in df.columns if "order_date" in c), None)
    if date_col is None:
        print("  [skip] No order_date column found.")
        return df

    dt = df[date_col]
    df["order_year"]      = dt.dt.year
    df["order_month"]     = dt.dt.month
    df["order_quarter"]   = dt.dt.quarter
    df["order_dayofweek"] = dt.dt.dayofweek          # 0 = Monday
    df["order_week"]      = dt.dt.isocalendar().week.astype(int)
    df["is_weekend_order"]= dt.dt.dayofweek.isin([5, 6]).astype(int)

    # Quarter label for readability in dashboards
    df["quarter_label"]   = "Q" + df["order_quarter"].astype(str) + "-" + df["order_year"].astype(str)

    # Month name (useful for Power BI slicer labels)
    df["month_name"] = dt.dt.strftime("%b")

    print(f"  [time] Added 7 temporal features from '{date_col}'.")
    return df


# ─────────────────────────────────────────────
# 2. DELIVERY PERFORMANCE FEATURES
# ─────────────────────────────────────────────
def add_delivery_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Business rationale: delivery performance directly impacts NPS/CSAT.
    Segment severity of lateness for targeted intervention.
    """
    if "delivery_delay_days" not in df.columns:
        if "days_for_shipping_real" in df.columns and "days_for_shipment_scheduled" in df.columns:
            df["delivery_delay_days"] = (
                df["days_for_shipping_real"] - df["days_for_shipment_scheduled"]
            )

    if "delivery_delay_days" in df.columns:
        # Severity bucket
        df["delay_severity"] = pd.cut(
            df["delivery_delay_days"],
            bins=[-np.inf, 0, 2, 5, np.inf],
            labels=["On-Time / Early", "Slight Delay (1-2d)", "Moderate Delay (3-5d)", "Severe Delay (5d+)"]
        )

        # Binary flag (already created in cleaning; ensure it exists)
        df["is_late_delivery"] = (df["delivery_delay_days"] > 0).astype(int)

    # Shipping efficiency ratio: scheduled vs actual
    if "days_for_shipping_real" in df.columns and "days_for_shipment_scheduled" in df.columns:
        df["shipping_efficiency"] = (
            df["days_for_shipment_scheduled"] / df["days_for_shipping_real"].replace(0, np.nan)
        ).clip(0, 3)                          # cap at 3× to handle near-zero denominators

    print("  [delivery] Added delay severity, is_late_delivery, shipping_efficiency.")
    return df


# ─────────────────────────────────────────────
# 3. FINANCIAL FEATURES
# ─────────────────────────────────────────────
def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Profitability signals critical for portfolio/category management decisions.
    """
    # Gross margin (%) per order line
    if "benefit_per_order" in df.columns and "sales" in df.columns:
        df["gross_margin_pct"] = (
            df["benefit_per_order"] / df["sales"].replace(0, np.nan) * 100
        ).clip(-200, 200)                     # winsorise extreme accounting anomalies

    # Discount impact flag: heavy discounts (>20%) that still lose money
    if "order_item_discount_rate" in df.columns and "benefit_per_order" in df.columns:
        df["loss_on_discount"] = (
            (df["order_item_discount_rate"] > 0.20) & (df["benefit_per_order"] < 0)
        ).astype(int)

    # Revenue tier (for RFM-style segmentation in dashboard)
    if "sales" in df.columns:
        df["revenue_tier"] = pd.qcut(
            df["sales"], q=4,
            labels=["Low", "Medium", "High", "Premium"],
            duplicates="drop"
        )

    print("  [finance] Added gross_margin_pct, loss_on_discount, revenue_tier.")
    return df


# ─────────────────────────────────────────────
# 4. CUSTOMER RFM SCORES (order-level proxy)
# ─────────────────────────────────────────────
def add_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recency-Frequency-Monetary segmentation at the customer level.
    Business rationale: identify high-value & at-risk customer segments.
    """
    cust_col  = next((c for c in ["customer_id", "customer_email"] if c in df.columns), None)
    date_col  = next((c for c in df.columns if "order_date" in c), None)
    sales_col = "sales" if "sales" in df.columns else None

    if not all([cust_col, date_col, sales_col]):
        print("  [rfm] Skipped — required columns missing.")
        return df

    snapshot = df[date_col].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby(cust_col)
          .agg(
              recency   = (date_col,  lambda x: (snapshot - x.max()).days),
              frequency = (date_col,  "count"),
              monetary  = (sales_col, "sum"),
          )
          .reset_index()
    )

    # Score each dimension 1-4 (quartile rank, higher = better)
    rfm["r_score"] = pd.qcut(rfm["recency"],   4, labels=[4, 3, 2, 1], duplicates="drop").astype(int)
    rfm["f_score"] = pd.qcut(rfm["frequency"], 4, labels=[1, 2, 3, 4], duplicates="drop").astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"],  4, labels=[1, 2, 3, 4], duplicates="drop").astype(int)

    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    rfm["rfm_segment"] = pd.cut(
        rfm["rfm_score"],
        bins=[0, 5, 7, 9, 12],
        labels=["At Risk", "Potential Loyalist", "Loyal", "Champion"]
    )

    df = df.merge(rfm[[cust_col, "rfm_score", "rfm_segment"]], on=cust_col, how="left")
    print(f"  [rfm] RFM segments computed for {rfm[cust_col].nunique():,} customers.")
    return df


# ─────────────────────────────────────────────
# 5. GEOGRAPHIC RISK SCORE
# ─────────────────────────────────────────────
def add_geo_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate late-delivery rate per region → risk score.
    Flags high-risk corridors for logistics optimisation.
    """
    reg_col = next((c for c in ["order_region", "order_country"] if c in df.columns), None)
    if reg_col is None or "is_late_delivery" not in df.columns:
        return df

    region_late = (
        df.groupby(reg_col)["is_late_delivery"]
          .mean()
          .rename("region_late_rate")
          .reset_index()
    )

    df = df.merge(region_late, on=reg_col, how="left")
    df["geo_risk_label"] = pd.cut(
        df["region_late_rate"],
        bins=[0, 0.40, 0.60, 0.80, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk", "Critical"]
    )
    print(f"  [geo] Geographic risk scores added for {region_late.shape[0]} regions.")
    return df


# ─────────────────────────────────────────────
# 6. PRODUCT CATEGORY PERFORMANCE
# ─────────────────────────────────────────────
def add_category_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Category-level revenue & margin aggregates joined back to order level.
    Enables product portfolio analysis in dashboard.
    """
    cat_col = next((c for c in ["category_name", "product_category_id"] if c in df.columns), None)
    if cat_col is None or "sales" not in df.columns:
        return df

    cat_agg = (
        df.groupby(cat_col)
          .agg(
              cat_total_revenue = ("sales", "sum"),
              cat_avg_margin    = ("gross_margin_pct", "mean") if "gross_margin_pct" in df.columns else ("sales", "count"),
              cat_order_count   = ("sales", "count"),
          )
          .reset_index()
    )

    # Revenue rank within categories
    cat_agg["cat_revenue_rank"] = cat_agg["cat_total_revenue"].rank(ascending=False).astype(int)
    df = df.merge(cat_agg, on=cat_col, how="left")
    print(f"  [category] Category-level aggregates added ({cat_agg.shape[0]} categories).")
    return df


# ─────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────
def run_feature_engineering() -> pd.DataFrame:
    print("=" * 60)
    print("  STEP 3 — FEATURE ENGINEERING")
    print("=" * 60)

    df = load(CLEAN_DATA)

    df = add_time_features(df)
    df = add_delivery_features(df)
    df = add_financial_features(df)
    df = add_rfm_features(df)
    df = add_geo_risk_score(df)
    df = add_category_features(df)

    os.makedirs(os.path.dirname(FEATURED_DATA), exist_ok=True)
    df.to_csv(FEATURED_DATA, index=False)
    print(f"\n[✓] Featured dataset saved → {FEATURED_DATA}")
    print(f"    Final shape: {df.shape[0]:,} rows × {df.shape[1]} cols\n")
    return df


if __name__ == "__main__":
    run_feature_engineering()
