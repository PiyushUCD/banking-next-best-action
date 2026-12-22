"""Run the SQL files in order and build the feature tables."""
import duckdb

from src.config import CATEGORIES, DATA_DIR, DB_PATH, PRODUCTS, SNAPSHOT_DATE, SQL_DIR

# Each variant switches one repair on, so its effect on recall can be measured separately.
VARIANTS = {
    "raw": ("raw_transactions", "raw_holdings", "raw_openings"),
    "amounts_only": ("clean_transactions", "raw_holdings", "raw_openings"),
    "codes_only": ("raw_transactions", "clean_holdings", "clean_openings"),
    "clean": ("clean_transactions", "clean_holdings", "clean_openings"),
}


def feature_sql(target, transactions, holdings):
    cats = [c.lower() for c in CATEGORIES]
    ps = [p.lower() for p in PRODUCTS]
    return (SQL_DIR / "04_features.sql").read_text().format(
        target=target, transactions=transactions, holdings=holdings, snapshot=SNAPSHOT_DATE,
        category_columns=",\n".join(
            f"        SUM(ABS(amount)) FILTER (category = '{c.upper()}') AS spend_{c}" for c in cats),
        category_select="\n".join(f"    COALESCE(b.spend_{c}, 0) AS spend_{c}," for c in cats),
        holding_columns=",\n".join(
            f"        MAX((product_code = '{p.upper()}')::INT) AS has_{p}" for p in ps),
        holding_select=",\n".join(f"    COALESCE(h.has_{p}, 0) AS has_{p}" for p in ps))


def build(data_dir=DATA_DIR, db_path=DB_PATH):
    con = duckdb.connect(str(db_path))
    for name in ["01_load_raw", "02_standardise_products", "03_clean_transactions"]:
        sql = (SQL_DIR / f"{name}.sql").read_text()
        if name == "01_load_raw":
            sql = sql.format(data=data_dir.as_posix(), sql=SQL_DIR.as_posix())
        con.execute(sql)
    for variant, (txn, holdings, _) in VARIANTS.items():
        con.execute(feature_sql(f"features_{variant}", txn, holdings))
    con.execute((SQL_DIR / "05_data_quality.sql").read_text())
    return con
