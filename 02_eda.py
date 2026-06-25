"""
=============================================================================
SUPPLY CHAIN ANALYTICS - MODULE 2: EXPLORATORY DATA ANALYSIS
=============================================================================
Project  : Supply Chain & Delivery Performance Analytics
Dataset  : DataCo Global Supply Chain Dataset (Kaggle)
Author   : [Your Name] | IIT Delhi, Mechanical Engineering
Purpose  : Univariate, bivariate, and time-series EDA with publication-quality
           visualisations saved to reports/
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                          # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CLEAN_DATA  = "data/processed/supply_chain_clean.csv"
REPORT_DIR  = "reports/"
os.makedirs(REPORT_DIR, exist_ok=True)

# House style — mimics a professional BI report
PALETTE = {
    "primary"    : "#1A3C5E",
    "accent"     : "#F4A022",
    "positive"   : "#2ECC71",
    "negative"   : "#E74C3C",
    "neutral"    : "#95A5A6",
    "bg"         : "#F8F9FA",
    "grid"       : "#E0E0E0",
}

plt.rcParams.update({
    "figure.facecolor" : PALETTE["bg"],
    "axes.facecolor"   : PALETTE["bg"],
    "axes.edgecolor"   : PALETTE["neutral"],
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.grid"        : True,
    "grid.color"       : PALETTE["grid"],
    "grid.linewidth"   : 0.6,
    "font.family"      : "DejaVu Sans",
    "font.size"        : 10,
    "axes.titlesize"   : 12,
    "axes.titleweight" : "bold",
    "axes.labelsize"   : 10,
})


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def savefig(name: str) -> None:
    path = os.path.join(REPORT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {path}")


def fmt_k(x, _):
    """Format axis tick as 1K / 1M."""
    if abs(x) >= 1_000_000:
        return f"{x/1e6:.1f}M"
    if abs(x) >= 1_000:
        return f"{x/1e3:.0f}K"
    return str(int(x))


# ─────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────
def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=True)
    # Re-parse any date columns
    for col in df.columns:
        if "date" in col or "day" in col:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    print(f"[✓] Loaded clean data: {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


# ─────────────────────────────────────────────
# 2. UNIVARIATE — numeric distributions
# ─────────────────────────────────────────────
def plot_numeric_distributions(df: pd.DataFrame) -> None:
    """Grid of histograms + KDE for key numeric KPIs."""
    cols = [c for c in [
        "sales", "benefit_per_order", "order_item_quantity",
        "delivery_delay_days", "profit_margin_pct", "days_for_shipping_real"
    ] if c in df.columns]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle("Distribution of Key Numeric KPIs", fontsize=14, fontweight="bold", y=1.01)

    for ax, col in zip(axes.flat, cols):
        data = df[col].dropna()
        ax.hist(data, bins=40, color=PALETTE["primary"], alpha=0.75, density=True, edgecolor="white", linewidth=0.4)
        # Overlay KDE manually (no seaborn dependency)
        from scipy.stats import gaussian_kde
        try:
            kde = gaussian_kde(data)
            xs  = np.linspace(data.min(), data.max(), 300)
            ax.plot(xs, kde(xs), color=PALETTE["accent"], lw=2)
        except Exception:
            pass
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel("")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
        ax.axvline(data.median(), color=PALETTE["negative"], lw=1.5, linestyle="--", label=f"Median: {data.median():.1f}")
        ax.legend(fontsize=8)

    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)

    plt.tight_layout()
    savefig("01_numeric_distributions.png")


# ─────────────────────────────────────────────
# 3. CATEGORICAL — top-N bar charts
# ─────────────────────────────────────────────
def plot_categorical_overview(df: pd.DataFrame) -> None:
    """Horizontal bar charts for top categories."""
    cat_targets = {
        "market"              : "Revenue by Market",
        "order_region"        : "Top Regions by Order Volume",
        "category_name"       : "Top 10 Product Categories (Revenue)",
        "shipping_mode"       : "Shipments by Shipping Mode",
        "customer_segment"    : "Customer Segment Distribution",
        "delivery_status"     : "Delivery Status Breakdown",
    }

    existing = {k: v for k, v in cat_targets.items() if k in df.columns}
    n = len(existing)
    if n == 0:
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Categorical KPI Overview", fontsize=14, fontweight="bold")

    for ax, (col, title) in zip(axes.flat, existing.items()):
        if "revenue" in title.lower() or "sales" in title.lower():
            agg = df.groupby(col)["sales"].sum().nlargest(10).sort_values()
            xlabel = "Total Sales ($)"
        else:
            agg = df[col].value_counts().head(10).sort_values()
            xlabel = "Order Count"

        colors = [PALETTE["accent"] if i == len(agg) - 1 else PALETTE["primary"]
                  for i in range(len(agg))]
        agg.plot(kind="barh", ax=ax, color=colors, edgecolor="white", linewidth=0.4)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))

    for ax in axes.flat[len(existing):]:
        ax.set_visible(False)

    plt.tight_layout()
    savefig("02_categorical_overview.png")


# ─────────────────────────────────────────────
# 4. TIME-SERIES — monthly revenue & late-delivery trend
# ─────────────────────────────────────────────
def plot_time_series(df: pd.DataFrame) -> None:
    """Monthly revenue trend + late-delivery rate overlay."""
    date_col = next((c for c in df.columns if "order_date" in c or "shipping_date" in c), None)
    if date_col is None:
        print("  [skip] No date column found for time-series plot.")
        return

    df["_month"] = df[date_col].dt.to_period("M")
    monthly = (
        df.groupby("_month")
          .agg(
              revenue       = ("sales", "sum"),
              late_pct      = ("is_late_delivery", "mean") if "is_late_delivery" in df.columns else ("sales", "count")
          )
          .reset_index()
    )
    monthly["_month_dt"] = monthly["_month"].dt.to_timestamp()

    fig, ax1 = plt.subplots(figsize=(14, 5))
    fig.suptitle("Monthly Revenue & Late-Delivery Rate", fontsize=13, fontweight="bold")

    ax1.fill_between(monthly["_month_dt"], monthly["revenue"],
                     alpha=0.25, color=PALETTE["primary"])
    ax1.plot(monthly["_month_dt"], monthly["revenue"],
             color=PALETTE["primary"], lw=2, marker="o", markersize=3)
    ax1.set_ylabel("Monthly Revenue ($)", color=PALETTE["primary"])
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
    ax1.tick_params(axis="y", labelcolor=PALETTE["primary"])

    if "late_pct" in monthly.columns and "is_late_delivery" in df.columns:
        ax2 = ax1.twinx()
        ax2.plot(monthly["_month_dt"], monthly["late_pct"] * 100,
                 color=PALETTE["negative"], lw=1.8, linestyle="--",
                 marker="s", markersize=3, label="Late Delivery %")
        ax2.set_ylabel("Late Delivery Rate (%)", color=PALETTE["negative"])
        ax2.tick_params(axis="y", labelcolor=PALETTE["negative"])
        ax2.set_ylim(0, 100)

    ax1.set_xlabel("Month")
    plt.tight_layout()
    savefig("03_monthly_trends.png")
    df.drop(columns=["_month"], inplace=True)


# ─────────────────────────────────────────────
# 5. BIVARIATE — profit margin vs discount rate
# ─────────────────────────────────────────────
def plot_discount_profit(df: pd.DataFrame) -> None:
    """Scatter + trend line: discount rate vs profit margin."""
    xcol = "order_item_discount_rate"
    ycol = "profit_margin_pct"
    if xcol not in df.columns or ycol not in df.columns:
        return

    sample = df[[xcol, ycol]].dropna().sample(min(5000, len(df)), random_state=42)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(sample[xcol], sample[ycol],
               alpha=0.3, s=12, color=PALETTE["primary"], rasterized=True)

    # OLS trend line
    z = np.polyfit(sample[xcol].values, sample[ycol].values, 1)
    p = np.poly1d(z)
    xs = np.linspace(sample[xcol].min(), sample[xcol].max(), 200)
    ax.plot(xs, p(xs), color=PALETTE["negative"], lw=2, label=f"Trend (slope={z[0]:.2f})")

    ax.axhline(0, color=PALETTE["neutral"], lw=0.8, linestyle=":")
    ax.set_xlabel("Discount Rate")
    ax.set_ylabel("Profit Margin (%)")
    ax.set_title("Discount Rate vs Profit Margin\n(each point = one order line)")
    ax.legend()
    plt.tight_layout()
    savefig("04_discount_vs_profit.png")


# ─────────────────────────────────────────────
# 6. DELIVERY PERFORMANCE — heatmap by market & shipping mode
# ─────────────────────────────────────────────
def plot_late_delivery_heatmap(df: pd.DataFrame) -> None:
    if "is_late_delivery" not in df.columns:
        return
    row_col = next((c for c in ["market", "order_region"] if c in df.columns), None)
    col_col = next((c for c in ["shipping_mode"] if c in df.columns), None)
    if row_col is None or col_col is None:
        return

    pivot = (
        df.groupby([row_col, col_col])["is_late_delivery"]
          .mean()
          .unstack(fill_value=np.nan)
          * 100
    )

    fig, ax = plt.subplots(figsize=(10, max(4, len(pivot) * 0.6 + 1)))
    im = ax.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                        fontsize=8, color="white" if val > 60 else "black")

    plt.colorbar(im, ax=ax, label="Late Delivery Rate (%)")
    ax.set_title("Late Delivery Rate (%) — Market × Shipping Mode", fontweight="bold")
    plt.tight_layout()
    savefig("05_late_delivery_heatmap.png")


# ─────────────────────────────────────────────
# 7. CORRELATION MATRIX
# ─────────────────────────────────────────────
def plot_correlation_matrix(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include=[np.number])
    # Keep only meaningful columns
    keep = [c for c in num_df.columns if num_df[c].std() > 0][:15]
    corr = num_df[keep].corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(keep)))
    ax.set_xticklabels([c.replace("_", "\n") for c in keep], fontsize=7, rotation=45, ha="right")
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([c.replace("_", "\n") for c in keep], fontsize=7)

    for i in range(len(keep)):
        for j in range(len(keep)):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(val) > 0.6 else "black")

    plt.colorbar(im, ax=ax)
    ax.set_title("Pearson Correlation Matrix — Numeric Features", fontweight="bold")
    plt.tight_layout()
    savefig("06_correlation_matrix.png")


# ─────────────────────────────────────────────
# 8. PROFIT BY CUSTOMER SEGMENT × MARKET
# ─────────────────────────────────────────────
def plot_segment_market_profit(df: pd.DataFrame) -> None:
    seg_col = next((c for c in ["customer_segment"] if c in df.columns), None)
    mkt_col = next((c for c in ["market"] if c in df.columns), None)
    if not seg_col or not mkt_col or "benefit_per_order" not in df.columns:
        return

    pivot = df.groupby([seg_col, mkt_col])["benefit_per_order"].sum().unstack(fill_value=0)
    pivot /= 1_000                                # convert to $K

    ax = pivot.plot(kind="bar", figsize=(12, 5), colormap="tab10",
                    edgecolor="white", linewidth=0.4, width=0.75)
    ax.set_title("Total Profit ($K) by Customer Segment & Market", fontweight="bold")
    ax.set_xlabel("Customer Segment")
    ax.set_ylabel("Profit ($K)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}K"))
    ax.legend(title="Market", bbox_to_anchor=(1, 1))
    plt.xticks(rotation=15)
    plt.tight_layout()
    savefig("07_segment_market_profit.png")


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────
def run_eda() -> None:
    print("=" * 60)
    print("  STEP 2 — EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    df = load(CLEAN_DATA)

    print("\n[1/6] Numeric distributions …")
    plot_numeric_distributions(df)

    print("[2/6] Categorical overview …")
    plot_categorical_overview(df)

    print("[3/6] Time-series trends …")
    plot_time_series(df)

    print("[4/6] Discount vs profit …")
    plot_discount_profit(df)

    print("[5/6] Late delivery heatmap …")
    plot_late_delivery_heatmap(df)

    print("[6/6] Correlation matrix …")
    plot_correlation_matrix(df)

    plot_segment_market_profit(df)

    print(f"\n[✓] All EDA charts saved to '{REPORT_DIR}'.\n")


if __name__ == "__main__":
    run_eda()
