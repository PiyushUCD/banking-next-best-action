"""Settings shared by every step. Assumptions live here so they are easy to find and challenge."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
SQL_DIR = ROOT / "sql"
DB_PATH = DATA_DIR / "nba.duckdb"

SEED = 42
N_CUSTOMERS = 100_000

# Behaviour is observed in the first half of the year; purchases are predicted for the second half.
HISTORY_START = "2025-01-01"
SNAPSHOT_DATE = "2025-06-30"
OUTCOME_START = "2025-07-01"

PRODUCTS = ["CC001", "PL001", "MG001", "SV001", "IN001", "HI001", "TI001", "JS001"]
PRODUCT_NAMES = {
    "CC001": "Credit card", "PL001": "Personal loan", "MG001": "Mortgage",
    "SV001": "Regular saver", "IN001": "Investment fund", "HI001": "Home insurance",
    "TI001": "Travel insurance", "JS001": "Junior saver",
}

# ASSUMPTION: average first-year revenue to the bank per product opened, in EUR.
PRODUCT_VALUE = {
    "CC001": 120, "PL001": 350, "MG001": 1200, "SV001": 40,
    "IN001": 260, "HI001": 90, "TI001": 30, "JS001": 25,
}

# ASSUMPTION: a relevant offer raises the chance of purchase by this fraction (0.25 = 25% relative).
CONTACT_EFFECT = 0.25
CONTACT_EFFECT_SENSITIVITY = [0.10, 0.25, 0.50]

CATEGORIES = [
    "SALARY", "RENT", "GROCERIES", "UTILITIES", "DINING", "TRAVEL", "ONLINE_RETAIL",
    "HOME_IMPROVEMENT", "CHILDCARE", "SAVINGS_TRANSFER", "INVESTMENT_TRANSFER", "CASH",
]
TOP_K = 3
