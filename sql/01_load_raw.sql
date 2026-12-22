-- Load the raw extracts exactly as received. Nothing is fixed here.
CREATE OR REPLACE TABLE raw_customers    AS SELECT * FROM read_parquet('{data}/raw_customers.parquet');
CREATE OR REPLACE TABLE raw_transactions AS SELECT * FROM read_parquet('{data}/raw_transactions.parquet');
CREATE OR REPLACE TABLE raw_holdings     AS SELECT * FROM read_parquet('{data}/raw_holdings.parquet');
CREATE OR REPLACE TABLE raw_openings     AS SELECT * FROM read_parquet('{data}/raw_openings.parquet');
CREATE OR REPLACE TABLE product_code_map AS
SELECT * FROM read_csv('{sql}/seeds/product_code_map.csv', header = true, all_varchar = true);
