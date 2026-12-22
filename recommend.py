"""Look up the stored offers for test customers: python recommend.py 7 42"""
import sys

import duckdb

from src.config import DB_PATH

if len(sys.argv) < 2 or not all(a.isdigit() for a in sys.argv[1:]):
    sys.exit("Usage: python recommend.py CUSTOMER_ID [CUSTOMER_ID ...]")
con = duckdb.connect(str(DB_PATH), read_only=True)
for customer_id in map(int, sys.argv[1:]):
    row = con.execute("SELECT * FROM recommendations WHERE customer_id = ?", [customer_id]).df()
    if row.empty:
        print(f"Customer {customer_id}: not in the test set, so no stored recommendation.")
        continue
    r = row.iloc[0]
    print(f"Customer {customer_id}")
    for k in (1, 2, 3):
        if r[f"offer_{k}"]:
            print(f"  {k}. {r[f'offer_{k}']:<17} chance {r[f'probability_{k}']:.1%}, "
                  f"expected value €{r[f'expected_value_{k}_eur']:.2f}")
