-- Monthly monitoring table from the saved scores of the candidate model.
-- (Parameter 1: alert threshold frozen on month 5.)
SELECT month,
       count(*)                                                       AS applications,
       avg(y)                                                         AS fraud_rate,
       avg(p)                                                         AS mean_score,
       avg((p >= $1)::INT)                                            AS alert_rate,
       avg(CASE WHEN y = 0 THEN (p >= $1)::INT END)                   AS fpr,
       avg(CASE WHEN y = 1 THEN (p >= $1)::INT END)                   AS recall,
       sum(((p >= $1) AND y = 1)::INT) / NULLIF(sum((p >= $1)::INT), 0) AS precision
FROM scores GROUP BY month ORDER BY month;
