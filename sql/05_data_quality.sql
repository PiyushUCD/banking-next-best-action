-- Before-and-after data quality figures, one metric per row.
CREATE OR REPLACE TABLE data_quality AS
SELECT 'transactions received' AS metric, COUNT(*)::DOUBLE AS value FROM raw_transactions
UNION ALL SELECT 'duplicate transactions removed',
    (SELECT COUNT(*) FROM raw_transactions) - (SELECT COUNT(*) FROM clean_transactions)
UNION ALL SELECT 'amounts missing before', COUNT(*) FROM clean_transactions WHERE amount_source <> 'ORIGINAL'
UNION ALL SELECT 'amounts reconstructed from balances', COUNT(*) FROM clean_transactions WHERE amount_source = 'RECONSTRUCTED'
UNION ALL SELECT 'amounts filled with customer median', COUNT(*) FROM clean_transactions WHERE amount_source = 'CUSTOMER_MEDIAN'
UNION ALL SELECT 'amounts filled with category median', COUNT(*) FROM clean_transactions WHERE amount_source = 'CATEGORY_MEDIAN'
UNION ALL SELECT 'amounts missing after', COUNT(*) FROM clean_transactions WHERE amount IS NULL
UNION ALL SELECT 'distinct product codes before', COUNT(DISTINCT raw_code) FROM product_events_mapped
UNION ALL SELECT 'distinct product codes after', COUNT(DISTINCT product_code) FROM product_events_mapped
UNION ALL SELECT 'product records needing a code fix', COUNT(*) FROM product_events_mapped WHERE product_code IS NOT NULL AND raw_code <> product_code
UNION ALL SELECT 'product records rejected', COUNT(*) FROM rejected_product_codes;
