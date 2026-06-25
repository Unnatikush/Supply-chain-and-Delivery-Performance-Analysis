"""
=============================================================================
SUPPLY CHAIN ANALYTICS - MODULE 6: BUSINESS INSIGHTS DASHBOARD
=============================================================================
Project  : Supply Chain & Delivery Performance Analytics
Author   : Unnati Kushwah | IIT Delhi, Mechanical Engineering
Purpose  : Create a multi-page matplotlib "executive dashboard" summarising
           all key business findings. Suitable for the project report/README.
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import os, warnings
warnings.filterwarnings("ignore")

SQL_DIR    = "data/sql/"
REPORT_DIR = "reports/"
os.makedirs(REPORT_DIR, exist_ok=True)

# ─── House style ────────────────────────────
C = dict(
    navy   = "#1A3C5E",
    amber  = "#F4A022",
    green  = "#27AE60",
    red    = "#E74C3C",
    slate  = "#7F8C8D",
    cream  = "#F8F9FA",
    border = "#DEE2E6",
)

plt.rcParams.update({
    "figure.facecolor" : C["cream"],
    "axes.facecolor"   : C["cream"],
    "axes.edgecolor"   : C["border"],
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.grid"        : True,
    "grid.color"       : C["border"],
    "grid.linewidth"   : 0.5,
    "font.family"      : "DejaVu Sans",
    "font.size"        : 9,
})


def savefig(name):
    plt.savefig(os.path.join(REPORT_DIR, name), dpi=160, bbox_inches="tight")
    plt.close()
    print(f"  [saved] reports/{name}")


def fmt_k(x, _):
    if abs(x) >= 1e6: return f"${x/1e6:.1f}M"
    if abs(x) >= 1e3: return f"${x/1e3:.0f}K"
    return f"${x:.0f}"


def load_sql(fname):
    path = os.path.join(SQL_DIR, fname)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


# ─────────────────────────────────────────────
# PAGE 1 — Executive KPI Dashboard
# ─────────────────────────────────────────────
def page_exec_kpi():
    kpi = load_sql("q15_exec_kpi.csv")
    mkt = load_sql("q01_market_kpi.csv")
    cat = load_sql("q02_top_categories.csv")

    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor(C["cream"])
    gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.55, wspace=0.4)

    # ── KPI Cards ─────────────────────────────
    if kpi is not None and len(kpi):
        row = kpi.iloc[0]
        kpi_items = [
            ("Total Revenue",     f"${row.get('total_revenue',0)/1e6:.2f}M",  C["navy"]),
            ("Total Profit",      f"${row.get('total_profit',0)/1e6:.2f}M",   C["green"]),
            ("Avg Margin",        f"{row.get('overall_margin_pct',0):.1f}%",  C["amber"]),
            ("Late Delivery",     f"{row.get('overall_late_pct',0):.1f}%",    C["red"]),
        ]
        for i, (label, value, color) in enumerate(kpi_items):
            ax = fig.add_subplot(gs[0, i])
            ax.set_facecolor(color)
            ax.text(0.5, 0.65, value, ha="center", va="center",
                    fontsize=22, fontweight="bold", color="white",
                    transform=ax.transAxes)
            ax.text(0.5, 0.25, label, ha="center", va="center",
                    fontsize=10, color="white", alpha=0.9,
                    transform=ax.transAxes)
            ax.axis("off")

    # ── Revenue by Market ─────────────────────
    if mkt is not None:
        ax2 = fig.add_subplot(gs[1, :2])
        colors = [C["amber"] if i == 0 else C["navy"] for i in range(len(mkt))]
        ax2.barh(mkt["market"], mkt["total_revenue"], color=colors, edgecolor="white")
        ax2.set_title("Total Revenue by Market", fontweight="bold")
        ax2.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
        ax2.invert_yaxis()

    # ── Late Delivery % by Market ─────────────
    if mkt is not None:
        ax3 = fig.add_subplot(gs[1, 2:])
        bar_colors = [C["red"] if v > 60 else C["amber"] if v > 40 else C["green"]
                      for v in mkt["late_delivery_pct"]]
        ax3.barh(mkt["market"], mkt["late_delivery_pct"], color=bar_colors, edgecolor="white")
        ax3.set_title("Late Delivery Rate (%) by Market", fontweight="bold")
        ax3.axvline(mkt["late_delivery_pct"].mean(), color=C["navy"],
                    ls="--", lw=1.2, label="Average")
        ax3.set_xlabel("%")
        ax3.legend(fontsize=8)
        ax3.invert_yaxis()

    # ── Top Categories ────────────────────────
    if cat is not None:
        ax4 = fig.add_subplot(gs[2, :])
        top10 = cat.head(10)
        ax4.bar(range(len(top10)), top10["revenue"],
                color=C["navy"], edgecolor="white", alpha=0.85)
        ax2_twin = ax4.twinx()
        ax2_twin.plot(range(len(top10)), top10["cumulative_pct"],
                      color=C["amber"], lw=2, marker="o", markersize=4,
                      label="Cumulative %")
        ax2_twin.axhline(80, color=C["red"], ls="--", lw=1, label="80% line")
        ax2_twin.set_ylabel("Cumulative Revenue %")
        ax2_twin.legend(loc="lower right", fontsize=8)
        ax4.set_xticks(range(len(top10)))
        ax4.set_xticklabels(top10["category_name"], rotation=25, ha="right", fontsize=8)
        ax4.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
        ax4.set_title("Top 10 Product Categories — Pareto Chart", fontweight="bold")
        ax4.set_ylabel("Revenue")

    fig.suptitle("Supply Chain Analytics — Executive Dashboard",
                 fontsize=15, fontweight="bold", y=1.01, color=C["navy"])
    savefig("12_executive_dashboard.png")


# ─────────────────────────────────────────────
# PAGE 2 — Delivery Performance Deep-Dive
# ─────────────────────────────────────────────
def page_delivery_performance():
    mode  = load_sql("q03_shipping_mode_perf.csv")
    delay = load_sql("q08_delay_vs_margin.csv")
    risk  = load_sql("q07_revenue_at_risk.csv")

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("Delivery Performance Deep-Dive", fontsize=13,
                 fontweight="bold", y=1.01, color=C["navy"])

    # ── Late % by Shipping Mode ───────────────
    if mode is not None:
        ax = axes[0, 0]
        bar_c = [C["red"] if v > 55 else C["amber"] if v > 40 else C["green"]
                 for v in mode["late_pct"]]
        ax.bar(mode["shipping_mode"], mode["late_pct"], color=bar_c, edgecolor="white")
        ax.set_title("Late Delivery % by Shipping Mode", fontweight="bold")
        ax.set_ylabel("Late %")
        ax.set_ylim(0, 100)
        for bar, val in zip(ax.patches, mode["late_pct"]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{val:.0f}%", ha="center", fontsize=9, fontweight="bold")
        plt.setp(ax.get_xticklabels(), rotation=15)

    # ── Actual vs Scheduled Ship Days ─────────
    if mode is not None:
        ax = axes[0, 1]
        x  = np.arange(len(mode))
        w  = 0.35
        ax.bar(x - w/2, mode["avg_scheduled_days"], w,
               label="Scheduled", color=C["green"], edgecolor="white")
        ax.bar(x + w/2, mode["avg_actual_days"],    w,
               label="Actual",    color=C["red"],   edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels(mode["shipping_mode"], rotation=15)
        ax.set_ylabel("Days")
        ax.set_title("Scheduled vs Actual Shipping Days", fontweight="bold")
        ax.legend()

    # ── Delay Severity vs Margin ──────────────
    if delay is not None:
        ax = axes[1, 0]
        sev_order = ["On-Time / Early", "Slight Delay (1-2d)",
                     "Moderate Delay (3-5d)", "Severe Delay (5d+)"]
        delay = delay[delay["delay_severity"].isin(sev_order)]
        delay["delay_severity"] = pd.Categorical(delay["delay_severity"],
                                                  categories=sev_order, ordered=True)
        delay = delay.sort_values("delay_severity")
        cmap  = [C["green"], C["amber"], C["red"], "#8B0000"]
        ax.bar(delay["delay_severity"], delay["avg_margin_pct"],
               color=cmap[:len(delay)], edgecolor="white")
        ax.axhline(0, color=C["navy"], lw=0.8, ls=":")
        ax.set_title("Avg Profit Margin (%) by Delay Severity", fontweight="bold")
        ax.set_ylabel("Profit Margin %")
        plt.setp(ax.get_xticklabels(), rotation=20, fontsize=8)

    # ── Top Regions — Revenue at Risk ─────────
    if risk is not None:
        ax = axes[1, 1]
        top7 = risk.head(7).sort_values("revenue_at_risk")
        ax.barh(top7["order_region"], top7["revenue_at_risk"],
                color=C["red"], alpha=0.8, edgecolor="white")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_k))
        ax.set_title("Revenue at Risk (Late Deliveries)\nTop 7 Regions", fontweight="bold")
        ax.set_xlabel("Revenue at Risk ($)")

    plt.tight_layout()
    savefig("13_delivery_performance.png")


# ─────────────────────────────────────────────
# PAGE 3 — Financial & Discount Analysis
# ─────────────────────────────────────────────
def page_financial_analysis():
    disc  = load_sql("q06_discount_impact.csv")
    seg   = load_sql("q05_segment_profit.csv")
    rfm   = load_sql("q09_rfm_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Financial & Customer Analytics", fontsize=13,
                 fontweight="bold", y=1.01, color=C["navy"])

    # ── Discount Bucket Impact ────────────────
    if disc is not None:
        ax = axes[0]
        ax2 = ax.twinx()
        x   = np.arange(len(disc))
        ax.bar(x, disc["avg_margin_pct"], color=C["navy"], alpha=0.75,
               edgecolor="white", label="Avg Margin %")
        ax2.plot(x, disc["loss_order_pct"], color=C["red"],
                 lw=2, marker="D", ms=6, label="Loss Order %")
        ax.set_xticks(x)
        ax.set_xticklabels(disc["discount_bucket"], rotation=15, fontsize=8)
        ax.set_ylabel("Avg Margin (%)", color=C["navy"])
        ax2.set_ylabel("Loss Order %", color=C["red"])
        ax.set_title("Discount Rate vs Profitability", fontweight="bold")
        lines1, l1 = ax.get_legend_handles_labels()
        lines2, l2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, l1 + l2, fontsize=8, loc="lower left")

    # ── Customer Segment Profit ───────────────
    if seg is not None:
        ax = axes[1]
        colors = [C["amber"] if i == 0 else C["navy"] for i in range(len(seg))]
        ax.bar(seg["customer_segment"], seg["total_profit"] / 1e6,
               color=colors, edgecolor="white")
        ax.set_title("Total Profit by Customer Segment", fontweight="bold")
        ax.set_ylabel("Profit ($M)")
        plt.setp(ax.get_xticklabels(), rotation=15)

    # ── RFM Segment Distribution ──────────────
    if rfm is not None and "rfm_segment" in rfm.columns:
        ax = axes[2]
        rfm_sorted = rfm.sort_values("total_revenue", ascending=False)
        slice_colors = [C["green"], C["amber"], C["navy"], C["red"]][:len(rfm_sorted)]
        ax.pie(
            rfm_sorted["total_revenue"],
            labels=rfm_sorted["rfm_segment"],
            colors=slice_colors,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops=dict(edgecolor="white", linewidth=1.5),
            textprops=dict(fontsize=9),
        )
        ax.set_title("Revenue Share by RFM Segment", fontweight="bold")

    plt.tight_layout()
    savefig("14_financial_analysis.png")


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────
def run_dashboards():
    print("=" * 60)
    print("  STEP 6 — BUSINESS INSIGHT DASHBOARDS")
    print("=" * 60)

    print("\n[1/3] Executive KPI Dashboard …")
    page_exec_kpi()

    print("[2/3] Delivery Performance …")
    page_delivery_performance()

    print("[3/3] Financial Analysis …")
    page_financial_analysis()

    print(f"\n[✓] All dashboard pages saved to '{REPORT_DIR}'.\n")


if __name__ == "__main__":
    run_dashboards()
