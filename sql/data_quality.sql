-- Development months only (0-5): the test months are not inspected before evaluation.
SELECT month,
       count(*)                                        AS applications,
       sum(fraud_bool)                                 AS frauds,
       avg(fraud_bool)                                 AS fraud_rate,
       avg((customer_age >= 50)::INT)                  AS share_age_50_plus,
       avg((prev_address_months_count IS NULL)::INT)   AS missing_prev_address,
       avg((intended_balcon_amount IS NULL)::INT)      AS missing_balcon_amount,
       avg((bank_months_count IS NULL)::INT)           AS missing_bank_months,
       avg(velocity_4w)                                AS mean_velocity_4w
FROM features WHERE month <= 5 GROUP BY month ORDER BY month;
