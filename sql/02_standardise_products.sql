-- One product, many spellings: 'cc001', ' CC001 ', 'CC-001' and the legacy 'CRD01' are all CC001.
-- Strip formatting to get a key, then look the key up in the mapping table.
CREATE OR REPLACE VIEW product_events_mapped AS
WITH events AS (
    SELECT 'HOLDING' AS source, * FROM raw_holdings
    UNION ALL
    SELECT 'OPENING' AS source, * FROM raw_openings
)
SELECT
    e.source,
    e.customer_id,
    e.product_code AS raw_code,
    m.product_code,
    e.opened_date
FROM events e
LEFT JOIN product_code_map m
    ON m.code_key = UPPER(REGEXP_REPLACE(e.product_code, '[^A-Za-z0-9]', '', 'g'));

CREATE OR REPLACE TABLE clean_holdings AS
SELECT DISTINCT customer_id, product_code
FROM product_events_mapped WHERE source = 'HOLDING' AND product_code IS NOT NULL;

CREATE OR REPLACE TABLE clean_openings AS
SELECT customer_id, product_code, MIN(opened_date) AS opened_date
FROM product_events_mapped WHERE source = 'OPENING' AND product_code IS NOT NULL
GROUP BY customer_id, product_code;

-- Codes that cannot be mapped are kept for investigation, never guessed.
CREATE OR REPLACE TABLE rejected_product_codes AS
SELECT source, customer_id, raw_code, opened_date
FROM product_events_mapped WHERE product_code IS NULL;
