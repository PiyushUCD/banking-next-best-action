-- Queries to explore in the DuckDB file after a run. Not needed by the pipeline.

-- 1. How many customers hold each product, and how many opened it in the outcome period?
SELECT product_code, COUNT(DISTINCT h.customer_id) AS holders,
       ANY_VALUE(o.openings) AS openings
FROM clean_holdings h
LEFT JOIN (SELECT product_code, COUNT(*) AS openings FROM clean_openings GROUP BY 1) o USING (product_code)
GROUP BY product_code ORDER BY openings DESC;

-- 2. Which product does each age band open most?
WITH counts AS (
    SELECT CASE WHEN age < 30 THEN '18-29' WHEN age < 45 THEN '30-44'
                WHEN age < 65 THEN '45-64' ELSE '65+' END AS age_band,
           product_code, COUNT(*) AS openings
    FROM clean_openings JOIN raw_customers USING (customer_id) GROUP BY 1, 2
)
SELECT * FROM counts
QUALIFY RANK() OVER (PARTITION BY age_band ORDER BY openings DESC) <= 3
ORDER BY age_band, openings DESC;

-- 3. Which existing product goes with which new one? (lift above 1 = bought together more than chance)
WITH n AS (SELECT COUNT(*)::DOUBLE AS total FROM raw_customers),
held AS (SELECT product_code, COUNT(*) AS c FROM clean_holdings GROUP BY 1),
opened AS (SELECT product_code, COUNT(*) AS c FROM clean_openings GROUP BY 1)
SELECT h.product_code AS already_holds, o.product_code AS then_opens, COUNT(*) AS customers,
       ROUND(COUNT(*) * ANY_VALUE(n.total) / (ANY_VALUE(held.c) * ANY_VALUE(opened.c)), 2) AS lift
FROM clean_holdings h
JOIN clean_openings o USING (customer_id)
JOIN held ON held.product_code = h.product_code
JOIN opened ON opened.product_code = o.product_code
CROSS JOIN n
GROUP BY 1, 2 HAVING COUNT(*) >= 100
ORDER BY lift DESC LIMIT 10;
