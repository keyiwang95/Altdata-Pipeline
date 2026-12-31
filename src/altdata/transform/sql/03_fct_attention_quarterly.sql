-- Aligns daily attention to each company's own fiscal quarters with a range
-- join, then compares the quarter with the same window a year earlier.
--
-- Year-over-year on the identical window removes seasonality without a model.
-- Daily means (not sums) make the ratio robust to a few missing days, and a
-- coverage floor drops windows that are too sparse to trust.
--
-- `window` distinguishes the full quarter from its first 60 days: the second
-- is known a month before the quarter even ends.
CREATE OR REPLACE TABLE fct_attention_quarterly AS
WITH windows AS (
    SELECT ticker, period_end, period_start AS w_start, period_end AS w_end, 'full' AS "window"
    FROM dim_fiscal_quarter
    UNION ALL
    SELECT ticker, period_end, period_start,
           CAST(period_start + INTERVAL 59 DAY AS DATE), 'first_60d'
    FROM dim_fiscal_quarter
),
cur AS (
    SELECT
        w.ticker, w.period_end, w."window",
        avg(d.views_adj) AS mean_views,
        count(*) AS days_observed,
        sum(CAST(d.is_anomaly AS INT)) AS anomaly_days,
        max(d.date) AS last_observed
    FROM windows w
    JOIN stg_company_daily d
      ON d.ticker = w.ticker AND d.date BETWEEN w.w_start AND w.w_end
    GROUP BY ALL
),
prior AS (
    SELECT
        w.ticker, w.period_end, w."window",
        avg(d.views_adj) AS mean_views,
        count(*) AS days_observed
    FROM windows w
    JOIN stg_company_daily d
      ON d.ticker = w.ticker
     AND d.date BETWEEN w.w_start - INTERVAL 1 YEAR AND w.w_end - INTERVAL 1 YEAR
    GROUP BY ALL
)
SELECT
    w.ticker,
    w.period_end,
    w."window",
    cur.mean_views,
    cur.anomaly_days,
    cur.last_observed,
    cur.days_observed / (date_diff('day', w.w_start, w.w_end) + 1.0) AS coverage,
    CASE
        WHEN cur.days_observed >= 0.9 * (date_diff('day', w.w_start, w.w_end) + 1)
         AND prior.days_observed >= 0.9 * (date_diff('day', w.w_start, w.w_end) + 1)
         AND cur.mean_views > 0 AND prior.mean_views > 0
        THEN ln(cur.mean_views / prior.mean_views)
    END AS attention_yoy
FROM windows w
LEFT JOIN cur USING (ticker, period_end, "window")
LEFT JOIN prior USING (ticker, period_end, "window");
