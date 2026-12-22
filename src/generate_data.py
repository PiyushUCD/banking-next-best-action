"""Create a synthetic retail bank: customers, transactions, product holdings and later purchases.

The raw tables contain the faults a real feed has (missing amounts, duplicated rows, inconsistent
product codes). The answers are written to `truth_*` files, which only the evaluation reads.
"""
import numpy as np
import pandas as pd

from src.config import (CATEGORIES, DATA_DIR, HISTORY_START, N_CUSTOMERS, OUTCOME_START,
                        PRODUCTS, SEED)

HISTORY_DAYS = 181
OUTCOME_DAYS = 184


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_customers(rng, n):
    age = np.clip(rng.gamma(7, 6.5, n) + 8, 18, 88).astype(int)
    retired, student = age >= 67, (age < 24) & (rng.random(n) < 0.6)
    unemployed = ~retired & ~student & (rng.random(n) < 0.06)
    employment = np.select([retired, student, unemployed],
                           ["RETIRED", "STUDENT", "UNEMPLOYED"], "EMPLOYED")
    peak = 1 - ((age - 48) / 60) ** 2
    income = np.exp(rng.normal(10.25 + 0.6 * peak, 0.4, n))
    income *= np.select([retired, student, unemployed], [0.6, 0.35, 0.4], 1.0)
    homeowner = rng.random(n) < sigmoid(-4.2 + 0.07 * age + 0.6 * np.log(income / 40_000))
    children = rng.random(n) < 0.55 * np.exp(-((age - 40) / 11) ** 2)
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": age,
        "employment_status": employment,
        "annual_income": income.round(-2),
        "region": rng.choice(["DUBLIN", "LEINSTER", "MUNSTER", "CONNACHT", "ULSTER"], n,
                             p=[0.30, 0.25, 0.25, 0.12, 0.08]),
        "tenure_months": np.minimum(rng.exponential(80, n), (age - 16) * 12).astype(int) + 1,
        "is_homeowner": homeowner,
        "has_children": children,
        "app_logins_90d": rng.poisson(np.clip(55 - 0.5 * age, 4, None) * rng.gamma(2, 0.5, n)),
        "in_arrears": rng.random(n) < sigmoid(-3.6 - 0.8 * np.log(income / 40_000)),
    })


def make_transactions(rng, c):
    """Return transactions and each customer's true spend per category."""
    n = len(c)
    rel_income = np.log(c.annual_income.to_numpy() / 40_000)
    taste = rng.gamma(1.5, 1 / 1.5, (n, 4))  # hidden interest: travel, online, home, investing
    working = c.employment_status.isin(["EMPLOYED", "RETIRED"]).to_numpy()
    own, kids = c.is_homeowner.to_numpy(), c.has_children.to_numpy()
    rate = np.column_stack([  # expected transactions in six months, one column per category
        6 * working,
        5 * (~own & (c.age.to_numpy() > 21)),
        np.full(n, 6.0),
        np.full(n, 2.5),
        2.5 * np.exp(0.3 * rel_income),
        1.4 * taste[:, 0] * np.exp(0.5 * rel_income),
        2.5 * taste[:, 1],
        (0.3 + 0.9 * own) * taste[:, 2],
        2.0 * kids,
        1.2 * np.exp(0.5 * rel_income),
        0.5 * taste[:, 3] * np.exp(0.8 * rel_income),
        np.full(n, 1.5),
    ])
    typical = np.log([0, 850, 70, 95, 38, 260, 55, 180, 320, 200, 300, 60],
                     where=np.arange(12) > 0, out=np.zeros(12))
    counts = rng.poisson(rate)
    cust_idx = np.repeat(np.tile(np.arange(n), 12), counts.T.ravel())
    cat_idx = np.repeat(np.repeat(np.arange(12), n), counts.T.ravel())
    m = len(cust_idx)
    amount = np.exp(typical[cat_idx] + 0.35 * rel_income[cust_idx] + rng.normal(0, 0.45, m))
    salary = cat_idx == 0
    monthly = c.annual_income.to_numpy() / 12 * 0.75
    amount[salary] = monthly[cust_idx[salary]] * rng.normal(1, 0.03, salary.sum())
    amount = np.round(np.where(salary, amount, -amount), 2)

    spend = np.zeros((n, 12))
    np.add.at(spend, (cust_idx, cat_idx), np.abs(amount))

    t = pd.DataFrame({
        "customer_id": cust_idx + 1,
        "txn_ts": pd.Timestamp(HISTORY_START)
        + pd.to_timedelta(rng.integers(0, HISTORY_DAYS * 86_400, m), unit="s"),
        "category": np.array(CATEGORIES)[cat_idx],
        "channel": rng.choice(["CARD", "ONLINE", "LEGACY_FEED"], m, p=[0.5, 0.25, 0.25]),
        "amount": amount,
    }).sort_values(["customer_id", "txn_ts"], ignore_index=True)
    opening = np.round(rng.gamma(1.5, 1500, n) * np.exp(0.6 * rel_income), 2)
    t["balance_after"] = (t.groupby("customer_id").amount.cumsum()
                          + opening[t.customer_id - 1]).round(2)
    t.insert(0, "txn_id", np.arange(1, m + 1))
    return t, spend


def make_products(rng, c, spend):
    """Return what each customer holds, the true chance of each purchase, and the purchases."""
    n = len(c)
    age, kids, own = c.age.to_numpy(), c.has_children.to_numpy(), c.is_homeowner.to_numpy()
    inc = np.log(c.annual_income.to_numpy() / 40_000)
    app = np.log1p(c.app_logins_90d.to_numpy()) - 3
    s = {k: np.log1p(spend[:, i]) for i, k in enumerate(CATEGORIES)}

    hold_logit = np.column_stack([
        -0.6 + 0.6 * inc, -2.0 + 0.0 * inc, np.where(own & (age < 65), 0.0, -9.0),
        -0.4 + 0.3 * inc, -2.2 + 1.0 * inc + 0.02 * (age - 45),
        np.where(own, -0.3, -4.0), -1.6 + 0.4 * inc, np.where(kids, -0.8, -7.0)])
    held = rng.random((n, 8)) < sigmoid(hold_logit)
    has = {p: held[:, i] for i, p in enumerate(PRODUCTS)}

    logit = np.column_stack([
        # Credit card: online shoppers and travellers, younger, active in the app
        -5.2 + 0.28 * s["ONLINE_RETAIL"] + 0.18 * s["TRAVEL"] + 0.3 * app - 0.02 * (age - 40),
        # Personal loan: renovating or renting, mid income, few savings
        -4.6 + 0.30 * s["HOME_IMPROVEMENT"] - 0.12 * s["SAVINGS_TRANSFER"] - 0.5 * inc ** 2
        + 0.3 * has["CC001"],
        # Mortgage: renters aged 27-45 who are saving
        -5.6 + 0.16 * s["RENT"] + 0.22 * s["SAVINGS_TRANSFER"] + 0.9 * inc
        - ((age - 35) / 9) ** 2 / 2 - 3.0 * own,
        # Regular saver: salary paid in, little saved so far
        -3.9 + 0.12 * s["SALARY"] - 0.10 * s["SAVINGS_TRANSFER"] + 0.25 * app,
        # Investment fund: already moving money to investments, older, higher income
        -5.3 + 0.38 * s["INVESTMENT_TRANSFER"] + 0.8 * inc + 0.015 * (age - 45)
        + 0.4 * has["SV001"],
        # Home insurance: owners, more so with a mortgage or building work
        np.where(own, -3.6, -6.5) + 0.8 * has["MG001"] + 0.15 * s["HOME_IMPROVEMENT"],
        # Travel insurance: travel spend, stronger over 50
        -5.2 + s["TRAVEL"] * (0.34 + 0.10 * (age > 50)),
        # Junior saver: parents paying for childcare
        np.where(kids, -3.4, -8.0) + 0.24 * s["CHILDCARE"],
    ]) + rng.normal(0, 0.5, (n, 8))  # part of every decision that no data would reveal
    p = sigmoid(logit)
    p[held] = 0
    p[c.in_arrears.to_numpy()[:, None] & np.isin(PRODUCTS, ["CC001", "PL001", "MG001"])] = 0
    return held, p, rng.random((n, 8)) < p


LEGACY_CODES = {"CC001": "CRD01", "PL001": "LN-PERS", "MG001": "HOMELOAN", "SV001": "SAV_REG",
                "IN001": "FUND01", "HI001": "INS-HOME", "TI001": "INS-TRVL", "JS001": "KIDSAVE"}


def mess_up_codes(rng, codes):
    """70% clean, 20% formatting variants, 9.5% legacy system codes, 0.5% unrecoverable."""
    out = codes.astype(object).copy()
    kind = rng.choice(6, len(codes), p=[0.70, 0.07, 0.07, 0.06, 0.095, 0.005])
    for i in np.flatnonzero(kind):
        code = codes[i]
        out[i] = [None, code.lower(), f" {code} ", f"{code[:2]}-{code[2:]}",
                  LEGACY_CODES[code], "UNKNOWN"][kind[i]]
    return out


def product_rows(rng, flags, start, days):
    row, col = np.nonzero(flags)
    return pd.DataFrame({
        "customer_id": row + 1,
        "product_code": mess_up_codes(rng, np.array(PRODUCTS)[col]),
        "opened_date": pd.Timestamp(start) + pd.to_timedelta(rng.integers(0, days, len(row)),
                                                             unit="D"),
    })


def generate(n=N_CUSTOMERS, seed=SEED, out_dir=DATA_DIR):
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    customers = make_customers(rng, n)
    txns, spend = make_transactions(rng, customers)
    held, p_true, bought = make_products(rng, customers, spend)

    # Faults. The legacy feed loses the amount far more often than the others.
    lost = rng.random(len(txns)) < np.where(txns.channel == "LEGACY_FEED", 0.30, 0.05)
    truth_amounts = txns.loc[lost, ["txn_id", "amount"]]
    txns.loc[lost, "amount"] = np.nan
    txns.loc[rng.random(len(txns)) < 0.15, "balance_after"] = np.nan
    txns = pd.concat([txns, txns.sample(frac=0.01, random_state=seed)], ignore_index=True)

    customers.to_parquet(out_dir / "raw_customers.parquet", index=False)
    txns.to_parquet(out_dir / "raw_transactions.parquet", index=False)
    product_rows(rng, held, "2018-01-01", 2_500).to_parquet(
        out_dir / "raw_holdings.parquet", index=False)
    product_rows(rng, bought, OUTCOME_START, OUTCOME_DAYS).to_parquet(
        out_dir / "raw_openings.parquet", index=False)

    truth_amounts.to_parquet(out_dir / "truth_amounts.parquet", index=False)
    for name, values in {"truth_prob": p_true, "truth_bought": bought, "truth_held": held}.items():
        frame = pd.DataFrame(values, columns=PRODUCTS)
        frame.insert(0, "customer_id", customers.customer_id)
        frame.to_parquet(out_dir / f"{name}.parquet", index=False)
    return {"customers": n, "transactions": len(txns), "purchases": int(bought.sum()),
            "customers_who_bought": int(bought.any(axis=1).sum())}


if __name__ == "__main__":
    print(generate())
