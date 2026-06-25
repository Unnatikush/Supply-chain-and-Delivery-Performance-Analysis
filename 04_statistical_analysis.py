"""
=============================================================================
SUPPLY CHAIN ANALYTICS - MODULE 4: STATISTICAL ANALYSIS
=============================================================================
Project  : Supply Chain & Delivery Performance Analytics
Author   : [Your Name] | IIT Delhi, Mechanical Engineering
Purpose  : Hypothesis testing, ANOVA, regression, and time-series decomposition
           to derive statistically rigorous business insights.
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

FEATURED_DATA = "data/processed/supply_chain_featured.csv"
REPORT_DIR    = "reports/"
os.makedirs(REPORT_DIR, exist_ok=True)


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in df.columns:
        if "date" in col:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def savefig(name: str) -> None:
    plt.savefig(os.path.join(REPORT_DIR, name), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [saved] reports/{name}")


# ─────────────────────────────────────────────
# HELPER: Pretty print test result
# ─────────────────────────────────────────────
def report_test(test_name: str, statistic: float, p_value: float,
                alpha: float = 0.05, extra: str = "") -> None:
    sig = "✅ SIGNIFICANT" if p_value < alpha else "❌ NOT SIGNIFICANT"
    print(f"\n  ┌─ {test_name}")
    print(f"  │  Statistic : {statistic:.4f}")
    print(f"  │  p-value   : {p_value:.4e}")
    print(f"  │  α = {alpha}   → {sig}")
    if extra:
        print(f"  │  {extra}")
    print(f"  └{'─'*50}")


# ─────────────────────────────────────────────
# 1. T-TEST: Mean sales — Late vs On-Time deliveries
# ─────────────────────────────────────────────
def test_sales_late_vs_ontime(df: pd.DataFrame) -> None:
    """
    Hypothesis: Orders with late deliveries have lower average sales
    (customers may cancel or return; late = smaller, low-value orders).
    H0: μ_late == μ_on_time
    H1: μ_late != μ_on_time  (two-tailed)
    """
    if "is_late_delivery" not in df.columns or "sales" not in df.columns:
        return
    late     = df[df["is_late_delivery"] == 1]["sales"].dropna()
    on_time  = df[df["is_late_delivery"] == 0]["sales"].dropna()
    t, p     = stats.ttest_ind(late, on_time, equal_var=False)  # Welch's t-test

    report_test(
        "Welch's t-Test: Sales — Late vs On-Time Deliveries",
        t, p,
        extra=(f"Late mean=${late.mean():.2f}  |  On-time mean=${on_time.mean():.2f}  "
               f"|  n_late={len(late):,}  n_on_time={len(on_time):,}")
    )


# ─────────────────────────────────────────────
# 2. ONE-WAY ANOVA: Profit margin across shipping modes
# ─────────────────────────────────────────────
def test_anova_margin_by_shipping(df: pd.DataFrame) -> None:
    """
    H0: All shipping modes produce equal mean profit margin.
    H1: At least one mode differs.
    """
    if "shipping_mode" not in df.columns or "gross_margin_pct" not in df.columns:
        return
    groups  = [grp["gross_margin_pct"].dropna().values
                for _, grp in df.groupby("shipping_mode")]
    groups  = [g for g in groups if len(g) > 30]
    if len(groups) < 2:
        return
    f, p    = stats.f_oneway(*groups)
    labels  = df["shipping_mode"].dropna().unique()[:len(groups)]
    means   = [g.mean() for g in groups]
    extra   = "  |  ".join(f"{l}: {m:.1f}%" for l, m in zip(labels, means))
    report_test("One-way ANOVA: Profit Margin by Shipping Mode", f, p, extra=extra)

    # Box plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(groups, labels=labels, patch_artist=True,
               boxprops=dict(facecolor="#1A3C5E", alpha=0.6),
               medianprops=dict(color="#F4A022", lw=2))
    ax.set_title("Profit Margin Distribution by Shipping Mode\n(ANOVA p={:.4f})".format(p),
                 fontweight="bold")
    ax.set_ylabel("Gross Margin (%)")
    ax.axhline(df["gross_margin_pct"].median(), color="#E74C3C",
               ls="--", lw=1, label="Overall median")
    ax.legend()
    plt.tight_layout()
    savefig("08_anova_margin_shipping.png")


# ─────────────────────────────────────────────
# 3. CHI-SQUARE: Shipping mode vs Late delivery
# ─────────────────────────────────────────────
def test_chi2_shipping_vs_late(df: pd.DataFrame) -> None:
    """
    H0: Shipping mode and late-delivery status are independent.
    H1: There is an association.
    """
    if "shipping_mode" not in df.columns or "is_late_delivery" not in df.columns:
        return
    ct      = pd.crosstab(df["shipping_mode"], df["is_late_delivery"])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    cramers = np.sqrt(chi2 / (ct.sum().sum() * (min(ct.shape) - 1)))
    report_test(
        "Chi-Square Test: Shipping Mode × Late Delivery",
        chi2, p, extra=f"Cramér's V = {cramers:.4f}  (0=no assoc, 1=perfect assoc)  dof={dof}"
    )

    # Stacked bar — observed vs expected
    obs_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    obs_pct.plot(kind="bar", stacked=True, figsize=(9, 5),
                 color=["#2ECC71", "#E74C3C"], edgecolor="white")
    plt.title(f"Late Delivery Rate by Shipping Mode\n(χ²={chi2:.2f}, p={p:.4e})",
              fontweight="bold")
    plt.xlabel("Shipping Mode")
    plt.ylabel("Percentage (%)")
    plt.xticks(rotation=20)
    plt.legend(["On-Time (0)", "Late (1)"], title="Delivery Status")
    plt.tight_layout()
    savefig("09_chi2_shipping_late.png")


# ─────────────────────────────────────────────
# 4. PEARSON CORRELATION: Discount rate vs Profit margin
# ─────────────────────────────────────────────
def test_correlation_discount_profit(df: pd.DataFrame) -> None:
    x_col, y_col = "order_item_discount_rate", "gross_margin_pct"
    if x_col not in df.columns or y_col not in df.columns:
        return
    clean = df[[x_col, y_col]].dropna()
    r, p  = stats.pearsonr(clean[x_col], clean[y_col])
    report_test(
        "Pearson Correlation: Discount Rate vs Gross Margin",
        r, p, extra=f"r = {r:.4f}  →  {'negative' if r < 0 else 'positive'} linear relationship"
    )


# ─────────────────────────────────────────────
# 5. ORDINARY LEAST SQUARES REGRESSION
#    Target: days_for_shipping_real
#    Features: scheduled days, discount rate, order quantity
# ─────────────────────────────────────────────
def run_ols_regression(df: pd.DataFrame) -> None:
    """
    Simple multi-feature OLS to explain actual shipping days.
    Shows understanding of regression assumptions & diagnostics.
    """
    target  = "days_for_shipping_real"
    features = [c for c in [
        "days_for_shipment_scheduled",
        "order_item_discount_rate",
        "order_item_quantity",
        "is_weekend_order"
    ] if c in df.columns]

    if target not in df.columns or len(features) < 2:
        print("  [OLS] Skipped — insufficient columns.")
        return

    subset = df[[target] + features].dropna()
    X = subset[features].values
    y = subset[target].values

    # Add intercept column
    X_int = np.column_stack([np.ones(len(X)), X])

    # OLS: β = (XᵀX)⁻¹ Xᵀy
    betas, residuals, rank, sv = np.linalg.lstsq(X_int, y, rcond=None)

    y_pred   = X_int @ betas
    ss_res   = np.sum((y - y_pred) ** 2)
    ss_tot   = np.sum((y - y.mean()) ** 2)
    r_sq     = 1 - ss_res / ss_tot
    n, k     = len(y), len(features)
    r_sq_adj = 1 - (1 - r_sq) * (n - 1) / (n - k - 1)

    print("\n  ┌─ OLS Regression: Actual Shipping Days")
    print(f"  │  R²          = {r_sq:.4f}")
    print(f"  │  Adjusted R² = {r_sq_adj:.4f}")
    print(f"  │  n           = {n:,}")
    print(f"  │  Coefficients:")
    print(f"  │    Intercept : {betas[0]:.4f}")
    for feat, coef in zip(features, betas[1:]):
        print(f"  │    {feat:<35} : {coef:+.4f}")
    print(f"  └{'─'*50}")

    # Residual plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].scatter(y_pred, y - y_pred, alpha=0.3, s=8, color="#1A3C5E")
    axes[0].axhline(0, color="#E74C3C", lw=1.5)
    axes[0].set_xlabel("Fitted Values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Fitted", fontweight="bold")

    # Q-Q plot
    residuals_norm = (y - y_pred) / np.std(y - y_pred)
    (osm, osr), (slope, intercept, _) = stats.probplot(residuals_norm)
    axes[1].scatter(osm, osr, alpha=0.4, s=8, color="#1A3C5E")
    xs_q = np.array([min(osm), max(osm)])
    axes[1].plot(xs_q, slope * xs_q + intercept, color="#E74C3C", lw=2)
    axes[1].set_xlabel("Theoretical Quantiles")
    axes[1].set_ylabel("Sample Quantiles")
    axes[1].set_title("Q-Q Plot of Residuals", fontweight="bold")

    plt.tight_layout()
    savefig("10_ols_diagnostics.png")


# ─────────────────────────────────────────────
# 6. TIME-SERIES DECOMPOSITION (manual)
# ─────────────────────────────────────────────
def decompose_monthly_revenue(df: pd.DataFrame) -> None:
    """
    Decompose monthly revenue into Trend + Seasonality + Residual
    using a centred moving average (classical additive decomposition).
    """
    date_col = next((c for c in df.columns if "order_date" in c), None)
    if date_col is None or "sales" not in df.columns:
        return

    monthly = (
        df.set_index(date_col)["sales"]
          .resample("M")
          .sum()
          .rename("revenue")
    )

    if len(monthly) < 13:
        print("  [decompose] Not enough months for decomposition (need ≥ 13).")
        return

    # 12-month centred moving average as trend
    trend = monthly.rolling(window=12, center=True).mean()

    # Detrended series
    detrended = monthly - trend

    # Seasonal component: average by month number
    seasonal_vals = detrended.groupby(detrended.index.month).mean()
    seasonal = detrended.index.month.map(seasonal_vals)
    seasonal = pd.Series(seasonal.values, index=detrended.index)

    # Residual
    residual = detrended - seasonal

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    fig.suptitle("Monthly Revenue — Classical Additive Decomposition", fontweight="bold")

    for ax, series, label, color in zip(
        axes,
        [monthly, trend, seasonal, residual],
        ["Observed", "Trend", "Seasonality", "Residual"],
        ["#1A3C5E", "#F4A022", "#2ECC71", "#95A5A6"]
    ):
        ax.plot(series.index, series.values, color=color, lw=1.8)
        ax.set_ylabel(label, fontsize=9)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x/1e6:.1f}M" if abs(x) >= 1e6 else f"{x/1e3:.0f}K"
        ))

    plt.tight_layout()
    savefig("11_time_series_decomposition.png")


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────
def run_statistical_analysis() -> None:
    print("=" * 60)
    print("  STEP 4 — STATISTICAL ANALYSIS")
    print("=" * 60)

    df = load(FEATURED_DATA)

    print("\n[1] T-Test: Sales — Late vs On-Time")
    test_sales_late_vs_ontime(df)

    print("\n[2] ANOVA: Profit Margin by Shipping Mode")
    test_anova_margin_by_shipping(df)

    print("\n[3] Chi-Square: Shipping Mode vs Late Delivery")
    test_chi2_shipping_vs_late(df)

    print("\n[4] Pearson Correlation: Discount vs Profit")
    test_correlation_discount_profit(df)

    print("\n[5] OLS Regression: Actual Shipping Days")
    run_ols_regression(df)

    print("\n[6] Time-Series Decomposition")
    decompose_monthly_revenue(df)

    print("\n[✓] Statistical analysis complete.\n")


if __name__ == "__main__":
    run_statistical_analysis()
