-- The research table: one row per company fiscal quarter with the target
-- (revenue growth), the signal (attention growth) and the baseline feature
-- (last quarter's revenue growth).
--
-- lead_days is how long the full-quarter signal was available before the
-- company reported: the point of the exercise.
CREATE OR REPLACE TABLE mart_signal AS
WITH att AS (
    SELECT
        ticker,
        period_end,
        max(CASE WHEN "window" = 'full' THEN attention_yoy END) AS attention_yoy,
        max(CASE WHEN "window" = 'first_60d' THEN attention_yoy END) AS attention_yoy_60d,
        max(CASE WHEN "window" = 'full' THEN coverage END) AS coverage,
        max(CASE WHEN "window" = 'full' THEN anomaly_days END) AS anomaly_days
    FROM fct_attention_quarterly
    GROUP BY ticker, period_end
),
joined AS (
    SELECT
        q.ticker,
        c.name,
        c.sector,
        q.period_start,
        q.period_end,
        q.is_reported,
        r.revenue,
        r.revenue_yoy,
        r.filed,
        r.derived,
        a.attention_yoy,
        a.attention_yoy_60d,
        a.coverage,
        a.anomaly_days
    FROM dim_fiscal_quarter q
    JOIN stg_company c USING (ticker)
    LEFT JOIN fct_revenue_quarterly r USING (ticker, period_end)
    LEFT JOIN att a USING (ticker, period_end)
)
SELECT
    *,
    lag(revenue_yoy) OVER (PARTITION BY ticker ORDER BY period_end) AS prev_revenue_yoy,
    date_diff('day', period_end, filed) AS lead_days,
    -- Calendar bucket for cross-sectional comparisons across fiscal calendars.
    CAST(year(period_end) AS VARCHAR) || 'Q' || CAST(quarter(period_end) AS VARCHAR)
        AS calendar_quarter
FROM joined
ORDER BY ticker, period_end;
