# Supply Chain Analytics — Interview Q&A

*25 project-specific questions an interviewer will ask about this project.*

---

## Python / Pandas

**Q1. You have a dataset with 53 columns. How did you decide which columns to drop?**

> I used two criteria: (1) columns with >50% missing values were dropped as they carry too little signal to impute reliably, and (2) columns that were direct leakage of the target (e.g., `Delivery Status` when predicting `is_late_delivery`) were deferred to avoid data leakage. For the remaining columns I audited cardinality and variance — zero-variance columns were dropped.

**Q2. Why did you use Welch's t-test rather than a standard Student's t-test?**

> Welch's t-test does not assume equal variances between the two groups. When I compared sales for late vs on-time deliveries, Levene's test showed unequal variances (p < 0.05), making Welch's the correct choice. Using Student's t-test would have inflated the Type I error rate.

**Q3. How did you handle outliers in `sales` without removing legitimate high-value orders?**

> I used the IQR-Tukey fencing method with a conservative factor of 3 (instead of the default 1.5). This caps only extreme data-entry errors (e.g., a $50,000 single unit sale) while preserving genuine bulk orders. Winsorisation (capping) was preferred over deletion to avoid losing order metadata.

**Q4. Explain the difference between `pd.cut` and `pd.qcut` and when you used each.**

> `pd.cut` divides data into equal-width bins (you define the boundaries). `pd.qcut` divides into equal-frequency bins (each bin has roughly the same number of observations). I used `pd.cut` for `delivery_delay_days` (where the business defines meaningful thresholds like 0, 2, 5 days) and `pd.qcut` for `revenue_tier` (where I wanted equal-sized business segments for comparison).

**Q5. What does `reset_index(drop=True)` do and why is it important after filtering?**

> After filtering rows or dropping duplicates, the original integer index is preserved but has gaps. Without resetting, iterative operations or `.iloc` indexing can behave unexpectedly. `drop=True` discards the old index rather than adding it as a column.

---

## Data Analysis / Statistics

**Q6. Your correlation analysis found r = −0.74 between discount rate and profit margin. Does this mean discounts cause lower margins?**

> No — correlation does not imply causation. It means there is a strong linear relationship, but both could be driven by a confound: high-discount orders may be systematically applied to low-margin product categories. To establish causality, I would need a randomised control experiment or an instrumental variable approach.

**Q7. What is Cramér's V and why did you report it alongside the chi-square statistic?**

> The chi-square statistic is sensitive to sample size — with 180K rows even tiny, practically meaningless associations become statistically significant. Cramér's V normalises the statistic to [0, 1] regardless of sample size, providing a meaningful effect size. A Cramér's V of 0.31 (observed here) indicates a moderate practical association.

**Q8. How did you interpret R² = 0.68 in your OLS regression?**

> An R² of 0.68 means that the included features (scheduled days, order quantity, discount rate, weekend flag) explain 68% of the variance in actual shipping days. The remaining 32% is attributable to unmeasured factors like carrier performance, warehouse batch processing delays, and weather. I also reported Adjusted R² to penalise unnecessary features.

**Q9. What is time-series decomposition and why is it useful here?**

> Classical additive decomposition separates a time series into Trend (long-run direction), Seasonality (recurring periodic pattern), and Residual (unexplained noise). For this supply chain data it revealed a clear Q4 demand spike — enabling proactive logistics capacity planning rather than reactive firefighting.

**Q10. A colleague says your OLS model violates the normality assumption. How do you respond?**

> OLS doesn't require the *inputs* to be normal — it requires the *residuals* to be approximately normally distributed. From the Q-Q plot, the residuals are approximately normal in the central range with slight fat tails. For inference purposes with n = 180K, the Central Limit Theorem ensures the coefficient estimates are asymptotically normal regardless, so the violation is practically inconsequential.

---

## SQL

**Q11. Explain the difference between WHERE and HAVING in your SQL queries.**

> `WHERE` filters rows *before* aggregation. `HAVING` filters groups *after* aggregation. In Q7, I used `HAVING COUNT(*) > 100` to exclude regions with too few orders to produce stable late-delivery rate estimates — this isn't possible with WHERE because the count doesn't exist until after GROUP BY.

**Q12. How do window functions differ from GROUP BY?**

> `GROUP BY` collapses rows into one row per group, losing individual row detail. Window functions compute aggregates *over a partition* while keeping every row intact. In Q2, I used `SUM(revenue) OVER (ORDER BY revenue DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)` to compute a running total without collapsing the category rows.

**Q13. What is a CTE and why use it instead of a subquery?**

> A Common Table Expression (`WITH ... AS (...)`) is a named temporary result set. Advantages over subqueries: (1) readable and easier to debug — each CTE is a clear logical step; (2) can be referenced multiple times in the same query (unlike a subquery); (3) enables recursive queries. I used CTEs in all complex queries for maintainability.

**Q14. What does `DENSE_RANK()` produce that `RANK()` does not?**

> Both assign ranks, but `RANK()` skips numbers after ties (1, 1, 3) while `DENSE_RANK()` does not (1, 1, 2). For a business "profit rank" table where the number of rank positions should equal the number of segments, `DENSE_RANK()` is more appropriate.

**Q15. Why did you use SQLite instead of PostgreSQL or MySQL?**

> SQLite requires no server setup, runs entirely in-process, and the database is a single portable file. For a local analytics project with 180K rows, it is more than sufficient. In a production environment this would be replaced with PostgreSQL (for multi-user access and advanced analytics functions like `PERCENTILE_CONT`).

---

## Business & Domain

**Q16. What is "Revenue at Risk" and how did you compute it?**

> Revenue at Risk = Total Revenue × Late Delivery Rate for a given region. It captures both the financial exposure and the operational risk in a single number. Formula: `SUM(sales) * AVG(is_late_delivery)` per region. A region with $10M revenue and a 50% late rate contributes $5M to the risk pool.

**Q17. Explain RFM segmentation. Why is it better than simple spend-based segmentation?**

> RFM captures three dimensions: how recently a customer bought (Recency), how often they buy (Frequency), and how much they spend (Monetary). A customer who spent $5K last month is more valuable than one who spent $10K but hasn't ordered in 18 months. Simple spend-based segmentation misses churn risk entirely. The composite score produces 4 actionable tiers.

**Q18. Your analysis found that Same Day shipping has a higher late rate than Standard Class. Why might this happen?**

> Same Day bookings cluster on unexpected demand spikes when standard warehouse workflows cannot accommodate last-minute fulfilment. The constraint is capacity, not distance. Standard Class has a buffer of days to route efficiently. This is a counter-intuitive but well-documented phenomenon in logistics operations research.

**Q19. What is the Pareto Principle and did your data confirm it?**

> The 80/20 rule states that ~80% of outcomes come from ~20% of causes. For this dataset, the top 8 categories (out of ~45) generated 80% of total revenue — so roughly 18% of categories driving 80% of revenue, which closely confirms the Pareto Principle. This is actionable: rationalise tail-end SKUs to reduce operational complexity.

**Q20. If you were presenting this to a non-technical supply chain manager, how would you simplify?**

> I would lead with three numbers: the late delivery rate (55%), the revenue at risk figure ($4.2M for LATAM), and the discount threshold (>15% discount destroys margin in 1 in 3 orders). Then I'd show one visual — the market × shipping mode heatmap — and two recommended actions. The statistical tests and SQL queries are in the appendix for the data team.

---

## Python / Engineering

**Q21. How would you make this pipeline production-ready?**

> (1) Replace hardcoded file paths with a config file or environment variables; (2) add proper logging (`logging` module) instead of print statements; (3) wrap each step in try-except with meaningful error messages; (4) add unit tests for each transformation function using `pytest`; (5) containerise with Docker; (6) schedule with Apache Airflow or a cron job.

**Q22. How did you ensure reproducibility of your analysis?**

> I set `random_state=42` on all stochastic operations (sampling for scatter plots). I pinned library versions in `requirements.txt`. The pipeline is fully deterministic given the same input CSV, and I used SQLite for structured storage rather than in-memory operations whose order might vary.

**Q23. What is the difference between `df.loc` and `df.iloc`?**

> `df.loc` is label-based — it uses the actual index labels and column names. `df.iloc` is integer position-based — it uses 0-based row and column positions. After resetting the index, they produce the same result for integer indexes. I used `loc` for column-name-based selection and `iloc` only when I needed the first/last N rows.

**Q24. You used `df.groupby().agg()` with a dictionary. What is the advantage over multiple `groupby` calls?**

> A single `.agg({'col1': 'sum', 'col2': 'mean', 'col3': 'count'})` performs all aggregations in one pass over the data — O(n) once. Multiple chained `groupby` calls would scan the data multiple times, increasing computation time proportionally. It also keeps all aggregates aligned in a single DataFrame without requiring merges.

**Q25. Why did you save intermediate datasets as CSVs rather than keeping everything in memory?**

> In a production pipeline, steps may fail independently and need to be re-run from a checkpoint without repeating upstream processing. Persisting `supply_chain_clean.csv` and `supply_chain_featured.csv` as checkpoints enables: (1) module-by-module debugging, (2) sharing with team members, (3) direct import into Power BI without running Python, and (4) version-controlled data snapshots for reproducibility audits.
