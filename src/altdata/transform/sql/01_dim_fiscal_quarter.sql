-- One row per company fiscal quarter: every reported quarter, plus the next
-- quarter that has not been reported yet. That projected row is the one the
-- nowcast is for.
CREATE OR REPLACE TABLE dim_fiscal_quarter AS
WITH reported AS (
    SELECT ticker, period_start, period_end, TRUE AS is_reported
    FROM stg_revenue
),
last_q AS (
    SELECT ticker, max(period_end) AS last_end
    FROM reported
    GROUP BY ticker
),
projected AS (
    SELECT
        ticker,
        CAST(last_end + INTERVAL 1 DAY AS DATE) AS period_start,
        -- last_end + 1 day + 3 months - 1 day keeps month-end fiscal calendars aligned
        CAST(last_end + INTERVAL 1 DAY + INTERVAL 3 MONTH - INTERVAL 1 DAY AS DATE) AS period_end,
        FALSE AS is_reported
    FROM last_q
)
SELECT * FROM reported
UNION ALL
SELECT * FROM projected;
