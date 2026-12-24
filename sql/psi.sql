-- Population Stability Index of one column, by month, against the training months 0-3.
-- Bins are training deciles; NULL is its own bin; empty cells are floored at 1e-4.
WITH edges AS (
    SELECT list_distinct(quantile_cont({col}::DOUBLE, [.1,.2,.3,.4,.5,.6,.7,.8,.9])) AS e
    FROM {table} WHERE month <= 3
), binned AS (
    SELECT month, CASE WHEN {col} IS NULL THEN -1
                       ELSE len(list_filter(e, lambda x: x < {col})) END AS bin
    FROM {table}, edges
), ref AS (
    SELECT bin, count(*) / sum(count(*)) OVER () AS q FROM binned WHERE month <= 3 GROUP BY bin
), cur AS (
    SELECT month, bin, count(*) / sum(count(*)) OVER (PARTITION BY month) AS p
    FROM binned WHERE month > 3 GROUP BY month, bin
), grid AS (
    SELECT m.month, b.bin FROM (SELECT DISTINCT month FROM cur) m
    CROSS JOIN (SELECT bin FROM ref UNION SELECT bin FROM cur) b
)
SELECT g.month,
       sum((greatest(coalesce(p, 0), 1e-4) - greatest(coalesce(q, 0), 1e-4))
           * ln(greatest(coalesce(p, 0), 1e-4) / greatest(coalesce(q, 0), 1e-4))) AS psi
FROM grid g LEFT JOIN cur USING (month, bin) LEFT JOIN ref USING (bin)
GROUP BY g.month ORDER BY g.month;
