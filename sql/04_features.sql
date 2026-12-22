-- One row per customer, as known on the snapshot date. The source tables are parameters so that
-- exactly the same logic can run on raw and on cleaned data for a fair comparison.
CREATE OR REPLACE TABLE {target} AS
WITH behaviour AS (
    SELECT
        customer_id,
        COUNT(*)                                          AS txn_count,
        SUM(amount)                                       AS net_flow,
        ARG_MAX(balance_after, txn_ts)                    AS latest_balance,
        DATE_DIFF('day', MAX(txn_ts), DATE '{snapshot}')  AS days_since_last_txn,
        AVG((channel = 'ONLINE')::INT)                    AS online_share,
{category_columns}
    FROM {transactions}
    WHERE txn_ts < DATE '{snapshot}' + INTERVAL 1 DAY
    GROUP BY customer_id
),
holdings AS (
    SELECT
        customer_id,
        COUNT(DISTINCT product_code) AS products_held,
{holding_columns}
    FROM {holdings}
    GROUP BY customer_id
)
SELECT
    c.customer_id, c.age, c.annual_income, c.tenure_months, c.app_logins_90d,
    c.is_homeowner::INT AS is_homeowner, c.has_children::INT AS has_children,
    c.in_arrears::INT AS in_arrears,
    (c.employment_status = 'EMPLOYED')::INT AS is_employed,
    (c.employment_status = 'RETIRED')::INT  AS is_retired,
    (c.region = 'DUBLIN')::INT              AS is_dublin,
    COALESCE(b.txn_count, 0) AS txn_count,
    COALESCE(b.net_flow, 0) AS net_flow,
    b.latest_balance,
    b.days_since_last_txn,
    COALESCE(b.online_share, 0) AS online_share,
{category_select}
    COALESCE(h.products_held, 0) AS products_held,
{holding_select}
FROM raw_customers c
LEFT JOIN behaviour b USING (customer_id)
LEFT JOIN holdings h USING (customer_id)
ORDER BY c.customer_id;
