-- Quarterly revenue with year-over-year log growth.
-- lag(4) is only a year ago if no quarter is missing, so the date gap is
-- checked explicitly instead of trusted.
CREATE OR REPLACE TABLE fct_revenue_quarterly AS
WITH lagged AS (
    SELECT
        *,
        lag(revenue, 4) OVER w AS revenue_year_ago,
        lag(period_end, 4) OVER w AS period_end_year_ago
    FROM stg_revenue
    WINDOW w AS (PARTITION BY ticker ORDER BY period_end)
)
SELECT
    ticker,
    period_start,
    period_end,
    revenue,
    filed,
    form,
    derived,
    CASE
        WHEN date_diff('day', period_end_year_ago, period_end) BETWEEN 350 AND 380
        THEN ln(revenue / revenue_year_ago)
    END AS revenue_yoy
FROM lagged;
