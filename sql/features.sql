-- Row-level cleaning and features. Uses only the application's own row, so no
-- information can flow between months. Sentinel values become NULL (BAF datasheet).
CREATE OR REPLACE VIEW features AS
SELECT
    row_number() OVER () AS application_id,
    fraud_bool, month, customer_age, income, name_email_similarity,
    CASE WHEN prev_address_months_count    < 0 THEN NULL ELSE prev_address_months_count    END AS prev_address_months_count,
    CASE WHEN current_address_months_count < 0 THEN NULL ELSE current_address_months_count END AS current_address_months_count,
    days_since_request,
    CASE WHEN intended_balcon_amount       < 0 THEN NULL ELSE intended_balcon_amount       END AS intended_balcon_amount,
    zip_count_4w, velocity_6h, velocity_24h, velocity_4w, bank_branch_count_8w,
    date_of_birth_distinct_emails_4w, credit_risk_score, email_is_free, phone_home_valid, phone_mobile_valid,
    CASE WHEN bank_months_count            < 0 THEN NULL ELSE bank_months_count            END AS bank_months_count,
    has_other_cards, proposed_credit_limit, foreign_request,
    CASE WHEN session_length_in_minutes    < 0 THEN NULL ELSE session_length_in_minutes    END AS session_length_in_minutes,
    keep_alive_session,
    CASE WHEN device_distinct_emails_8w    < 0 THEN NULL ELSE device_distinct_emails_8w    END AS device_distinct_emails_8w,
    velocity_6h  / NULLIF(velocity_4w, 0) AS velocity_ratio_6h_4w,
    velocity_24h / NULLIF(velocity_4w, 0) AS velocity_ratio_24h_4w,
    proposed_credit_limit / NULLIF(income, 0) AS credit_limit_per_income,
    payment_type, employment_status, housing_status, source, device_os
FROM read_csv_auto('{csv}');
