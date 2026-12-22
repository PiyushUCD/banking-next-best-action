-- Repair missing amounts, best evidence first:
--   1. RECONSTRUCTED     balance after this transaction minus balance after the previous one (exact)
--   2. CUSTOMER_MEDIAN   this customer's usual amount in the category (needs 2+ examples)
--   3. CATEGORY_MEDIAN   the usual amount in the category across all customers
CREATE OR REPLACE TABLE clean_transactions AS
WITH deduplicated AS (
    SELECT * FROM raw_transactions
    QUALIFY ROW_NUMBER() OVER (PARTITION BY txn_id ORDER BY txn_ts) = 1
),
with_previous AS (
    SELECT *,
        LAG(balance_after) OVER (PARTITION BY customer_id ORDER BY txn_ts, txn_id) AS previous_balance
    FROM deduplicated
),
reconstructed AS (
    SELECT *, COALESCE(amount, ROUND(balance_after - previous_balance, 2)) AS known_amount
    FROM with_previous
),
customer_medians AS (
    SELECT customer_id, category, MEDIAN(known_amount) AS typical
    FROM reconstructed WHERE known_amount IS NOT NULL
    GROUP BY customer_id, category HAVING COUNT(*) >= 2
),
category_medians AS (
    SELECT category, MEDIAN(known_amount) AS typical
    FROM reconstructed WHERE known_amount IS NOT NULL GROUP BY category
)
SELECT
    r.txn_id, r.customer_id, r.txn_ts, r.category, r.channel, r.balance_after,
    COALESCE(r.known_amount, cu.typical, ca.typical) AS amount,
    CASE
        WHEN r.amount IS NOT NULL       THEN 'ORIGINAL'
        WHEN r.known_amount IS NOT NULL THEN 'RECONSTRUCTED'
        WHEN cu.typical IS NOT NULL     THEN 'CUSTOMER_MEDIAN'
        ELSE 'CATEGORY_MEDIAN'
    END AS amount_source
FROM reconstructed r
LEFT JOIN customer_medians cu USING (customer_id, category)
LEFT JOIN category_medians ca USING (category);
