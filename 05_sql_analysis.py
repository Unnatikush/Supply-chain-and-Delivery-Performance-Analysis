"""
=============================================================================
SUPPLY CHAIN ANALYTICS - MODULE 5: SQL ANALYSIS
=============================================================================
Project  : Supply Chain & Delivery Performance Analytics
Author   : Unnati Kushwah | IIT Delhi, Mechanical Engineering
Purpose  : Load clean data into SQLite; run 15 business-grade SQL queries
           spanning window functions, CTEs, CASE statements, and subqueries.
           Results are exported to CSV for Power BI consumption.
=============================================================================
"""

import pandas as pd
import sqlite3
import os
import warnings
warnings.filterwarnings("ignore")

FEATURED_DATA = "data/processed/supply_chain_featured.csv"
DB_PATH       = "data/sql/supply_chain.db"
SQL_OUT       = "data/sql/"
os.makedirs(SQL_OUT, exist_ok=True)


# ─────────────────────────────────────────────
# SETUP DB
# ─────────────────────────────────────────────
def setup_database(csv_path: str, db_path: str) -> sqlite3.Connection:
    """Load clean CSV into SQLite and create indexed views."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    df = pd.read_csv(csv_path, low_memory=False)

    # Normalise column names for SQL compatibility
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(r"[^a-z0-9_]", "_", regex=True)
    )

    conn = sqlite3.connect(db_path)
    df.to_sql("orders", conn, if_exists="replace", index=False)

    # Create indexes on frequently joined / filtered columns
    for col in ["shipping_mode", "market", "order_region",
                "category_name", "customer_segment", "is_late_delivery"]:
        if col in df.columns:
            try:
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{col} ON orders({col})")
            except Exception:
                pass
    conn.commit()
    print(f"[✓] SQLite DB created at '{db_path}'  ({len(df):,} rows loaded)")
    return conn


# ─────────────────────────────────────────────
# HELPER: Run query, print results, save CSV
# ─────────────────────────────────────────────
def run_query(conn: sqlite3.Connection, title: str,
              sql: str, save_as: str = None) -> pd.DataFrame:
    print(f"\n{'─'*60}")
    print(f"  QUERY: {title}")
    print(f"{'─'*60}")
    df = pd.read_sql_query(sql, conn)
    print(df.to_string(index=False, max_rows=15))
    if save_as:
        out = os.path.join(SQL_OUT, save_as)
        df.to_csv(out, index=False)
        print(f"  → Saved: {out}")
    return df


# ─────────────────────────────────────────────
# SQL QUERIES
# ─────────────────────────────────────────────

# 1. Revenue & Profit KPI summary by Market
Q1 = """
SELECT
    market,
    COUNT(*)                                    AS total_orders,
    ROUND(SUM(sales), 2)                        AS total_revenue,
    ROUND(SUM(benefit_per_order), 2)            AS total_profit,
    ROUND(AVG(gross_margin_pct), 2)             AS avg_margin_pct,
    ROUND(AVG(is_late_delivery) * 100, 2)       AS late_delivery_pct
FROM orders
GROUP BY market
ORDER BY total_revenue DESC;
"""

# 2. Top 10 product categories by revenue with running total (window function)
Q2 = """
WITH category_rev AS (
    SELECT
        category_name,
        ROUND(SUM(sales), 2)  AS revenue,
        COUNT(*)               AS order_lines
    FROM orders
    GROUP BY category_name
)
SELECT
    category_name,
    revenue,
    order_lines,
    ROUND(
        SUM(revenue) OVER (ORDER BY revenue DESC
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
        2
    ) AS running_total_revenue,
    ROUND(
        revenue / SUM(revenue) OVER () * 100,
        2
    ) AS revenue_pct
FROM category_rev
ORDER BY revenue DESC
LIMIT 10;
"""

# 3. Late delivery rate by shipping mode with confidence intervals (approx)
Q3 = """
SELECT
    shipping_mode,
    COUNT(*)                                             AS shipments,
    SUM(is_late_delivery)                                AS late_count,
    ROUND(AVG(is_late_delivery) * 100, 2)                AS late_pct,
    ROUND(AVG(days_for_shipping_real), 2)                AS avg_actual_days,
    ROUND(AVG(days_for_shipment_scheduled), 2)           AS avg_scheduled_days,
    ROUND(AVG(days_for_shipping_real)
          - AVG(days_for_shipment_scheduled), 2)         AS avg_delay_days
FROM orders
GROUP BY shipping_mode
ORDER BY late_pct DESC;
"""

# 4. Monthly revenue trend with MOM % change (window function)
Q4 = """
WITH monthly AS (
    SELECT
        SUBSTR(order_date_dateorders, 1, 7)     AS month,
        ROUND(SUM(sales), 2)                    AS revenue
    FROM orders
    WHERE order_date_dateorders IS NOT NULL
    GROUP BY SUBSTR(order_date_dateorders, 1, 7)
)
SELECT
    month,
    revenue,
    LAG(revenue) OVER (ORDER BY month)          AS prev_month_revenue,
    ROUND(
        (revenue - LAG(revenue) OVER (ORDER BY month))
        / LAG(revenue) OVER (ORDER BY month) * 100,
        2
    )                                            AS mom_growth_pct
FROM monthly
ORDER BY month;
"""

# 5. Customer segment profitability ranking (DENSE_RANK)
Q5 = """
SELECT
    customer_segment,
    ROUND(SUM(sales), 2)                         AS total_revenue,
    ROUND(SUM(benefit_per_order), 2)             AS total_profit,
    ROUND(AVG(gross_margin_pct), 2)              AS avg_margin_pct,
    COUNT(DISTINCT order_id)                     AS unique_orders,
    DENSE_RANK() OVER (ORDER BY SUM(benefit_per_order) DESC) AS profit_rank
FROM orders
GROUP BY customer_segment
ORDER BY total_profit DESC;
"""

# 6. Discount impact — orders with deep discount that are still loss-making
Q6 = """
SELECT
    CASE
        WHEN order_item_discount_rate = 0        THEN 'No Discount'
        WHEN order_item_discount_rate <= 0.10    THEN 'Low (≤10%)'
        WHEN order_item_discount_rate <= 0.20    THEN 'Medium (11-20%)'
        ELSE 'High (>20%)'
    END                                          AS discount_bucket,
    COUNT(*)                                     AS orders,
    ROUND(AVG(gross_margin_pct), 2)              AS avg_margin_pct,
    SUM(CASE WHEN benefit_per_order < 0
             THEN 1 ELSE 0 END)                  AS loss_orders,
    ROUND(SUM(CASE WHEN benefit_per_order < 0
                   THEN 1.0 ELSE 0 END)
          / COUNT(*) * 100, 2)                   AS loss_order_pct
FROM orders
GROUP BY discount_bucket
ORDER BY avg_margin_pct DESC;
"""

# 7. Top 10 regions with worst late-delivery AND highest revenue (risk matrix)
Q7 = """
SELECT
    order_region,
    market,
    COUNT(*)                                     AS orders,
    ROUND(SUM(sales), 2)                         AS revenue,
    ROUND(AVG(is_late_delivery) * 100, 2)        AS late_pct,
    ROUND(SUM(sales) * AVG(is_late_delivery), 2) AS revenue_at_risk
FROM orders
GROUP BY order_region, market
HAVING orders > 100
ORDER BY revenue_at_risk DESC
LIMIT 10;
"""

# 8. Cohort-style analysis: delay severity vs profit margin
Q8 = """
SELECT
    delay_severity,
    COUNT(*)                                     AS orders,
    ROUND(AVG(sales), 2)                         AS avg_order_value,
    ROUND(AVG(gross_margin_pct), 2)              AS avg_margin_pct,
    ROUND(AVG(order_item_discount_rate) * 100, 2) AS avg_discount_pct
FROM orders
WHERE delay_severity IS NOT NULL
GROUP BY delay_severity
ORDER BY avg_margin_pct DESC;
"""

# 9. RFM segment revenue summary
Q9 = """
SELECT
    rfm_segment,
    COUNT(DISTINCT customer_id)                  AS customers,
    ROUND(SUM(sales), 2)                         AS total_revenue,
    ROUND(AVG(sales), 2)                         AS avg_order_value,
    ROUND(AVG(gross_margin_pct), 2)              AS avg_margin_pct
FROM orders
WHERE rfm_segment IS NOT NULL
GROUP BY rfm_segment
ORDER BY total_revenue DESC;
"""

# 10. Rolling 3-month average revenue per market (subquery approach)
Q10 = """
WITH mkt_monthly AS (
    SELECT
        market,
        SUBSTR(order_date_dateorders, 1, 7) AS month,
        SUM(sales)                           AS revenue
    FROM orders
    WHERE order_date_dateorders IS NOT NULL
    GROUP BY market, SUBSTR(order_date_dateorders, 1, 7)
)
SELECT
    market,
    month,
    ROUND(revenue, 2)                        AS monthly_revenue,
    ROUND(AVG(revenue) OVER (
        PARTITION BY market
        ORDER BY month
        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
    ), 2)                                    AS rolling_3m_avg
FROM mkt_monthly
ORDER BY market, month;
"""

# 11. Product subcategory Pareto (80/20 rule check)
Q11 = """
WITH cat_rev AS (
    SELECT
        category_name,
        ROUND(SUM(sales), 2)  AS revenue
    FROM orders
    GROUP BY category_name
),
ranked AS (
    SELECT *,
        ROUND(
            SUM(revenue) OVER (ORDER BY revenue DESC
                               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            / SUM(revenue) OVER () * 100, 2
        ) AS cumulative_pct,
        ROW_NUMBER() OVER (ORDER BY revenue DESC) AS rn
    FROM cat_rev
)
SELECT category_name, revenue, cumulative_pct, rn
FROM ranked
WHERE cumulative_pct <= 80 OR rn = 1
ORDER BY rn;
"""

# 12. Geographic risk tier summary
Q12 = """
SELECT
    geo_risk_label,
    COUNT(DISTINCT order_region)                 AS regions,
    COUNT(*)                                     AS orders,
    ROUND(SUM(sales), 2)                         AS total_revenue,
    ROUND(AVG(is_late_delivery) * 100, 2)        AS avg_late_pct
FROM orders
WHERE geo_risk_label IS NOT NULL
GROUP BY geo_risk_label
ORDER BY avg_late_pct DESC;
"""

# 13. Shipping mode efficiency per market (cross-tab via CASE)
Q13 = """
SELECT
    market,
    ROUND(AVG(CASE WHEN shipping_mode = 'First Class'   THEN is_late_delivery END) * 100, 2) AS first_class_late_pct,
    ROUND(AVG(CASE WHEN shipping_mode = 'Second Class'  THEN is_late_delivery END) * 100, 2) AS second_class_late_pct,
    ROUND(AVG(CASE WHEN shipping_mode = 'Standard Class'THEN is_late_delivery END) * 100, 2) AS standard_class_late_pct,
    ROUND(AVG(CASE WHEN shipping_mode = 'Same Day'      THEN is_late_delivery END) * 100, 2) AS same_day_late_pct
FROM orders
GROUP BY market
ORDER BY market;
"""

# 14. Year-over-year growth per market
Q14 = """
WITH yearly AS (
    SELECT
        market,
        CAST(SUBSTR(order_date_dateorders, 1, 4) AS INTEGER) AS yr,
        ROUND(SUM(sales), 2)                                  AS revenue
    FROM orders
    WHERE order_date_dateorders IS NOT NULL
    GROUP BY market, yr
)
SELECT
    market,
    yr,
    revenue,
    LAG(revenue) OVER (PARTITION BY market ORDER BY yr) AS prev_yr_revenue,
    ROUND(
        (revenue - LAG(revenue) OVER (PARTITION BY market ORDER BY yr))
        / LAG(revenue) OVER (PARTITION BY market ORDER BY yr) * 100,
        2
    ) AS yoy_growth_pct
FROM yearly
ORDER BY market, yr;
"""

# 15. Executive summary KPI card
Q15 = """
SELECT
    COUNT(*)                                              AS total_orders,
    ROUND(SUM(sales), 2)                                  AS total_revenue,
    ROUND(SUM(benefit_per_order), 2)                      AS total_profit,
    ROUND(AVG(gross_margin_pct), 2)                       AS overall_margin_pct,
    ROUND(AVG(is_late_delivery) * 100, 2)                 AS overall_late_pct,
    ROUND(AVG(days_for_shipping_real), 2)                 AS avg_actual_ship_days,
    COUNT(DISTINCT order_region)                          AS regions_served,
    COUNT(DISTINCT category_name)                         AS product_categories
FROM orders;
"""


# ─────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────
QUERY_PLAN = [
    ("Revenue & Profit KPIs by Market",                 Q1,  "q01_market_kpi.csv"),
    ("Top 10 Categories — Revenue + Running Total",     Q2,  "q02_top_categories.csv"),
    ("Late Delivery Rate by Shipping Mode",             Q3,  "q03_shipping_mode_perf.csv"),
    ("Monthly Revenue + MOM Growth",                   Q4,  "q04_monthly_trend.csv"),
    ("Customer Segment Profitability (DENSE_RANK)",     Q5,  "q05_segment_profit.csv"),
    ("Discount Bucket Impact on Margin",               Q6,  "q06_discount_impact.csv"),
    ("Top 10 Regions — Revenue at Risk",               Q7,  "q07_revenue_at_risk.csv"),
    ("Delay Severity vs Profit Margin",                Q8,  "q08_delay_vs_margin.csv"),
    ("RFM Segment Summary",                            Q9,  "q09_rfm_summary.csv"),
    ("Rolling 3-Month Revenue by Market",              Q10, "q10_rolling_revenue.csv"),
    ("Pareto: 80% Revenue from N Categories",          Q11, "q11_pareto.csv"),
    ("Geographic Risk Tier Summary",                   Q12, "q12_geo_risk.csv"),
    ("Shipping Mode × Market Late % (Pivot)",          Q13, "q13_mode_market_pivot.csv"),
    ("Year-over-Year Growth by Market",                Q14, "q14_yoy_growth.csv"),
    ("Executive KPI Summary Card",                     Q15, "q15_exec_kpi.csv"),
]


def run_sql_analysis() -> None:
    print("=" * 60)
    print("  STEP 5 — SQL ANALYSIS (SQLite)")
    print("=" * 60)

    conn = setup_database(FEATURED_DATA, DB_PATH)

    for title, sql, fname in QUERY_PLAN:
        try:
            run_query(conn, title, sql, save_as=fname)
        except Exception as e:
            print(f"  [ERROR] {title}: {e}")

    conn.close()
    print(f"\n[✓] All SQL results saved to '{SQL_OUT}'.\n")


if __name__ == "__main__":
    run_sql_analysis()
