"""Checks on a small generated bank. Run with: python -m pytest"""
import numpy as np
import pandas as pd
import pytest

from src import model, simulate
from src.config import PRODUCTS
from src.generate_data import generate
from src.pipeline import build


@pytest.fixture(scope="module")
def bank(tmp_path_factory):
    path = tmp_path_factory.mktemp("bank")
    generate(n=3_000, seed=1, out_dir=path)
    con = build(path, path / "test.duckdb")
    yield con, path
    con.close()


def test_transactions_are_unique_and_complete(bank):
    con, _ = bank
    rows, ids, missing = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT txn_id), COUNT(*) FILTER (amount IS NULL) "
        "FROM clean_transactions").fetchone()
    assert rows == ids and missing == 0


def test_original_amounts_are_untouched(bank):
    con, _ = bank
    changed = con.execute(
        "SELECT COUNT(*) FROM clean_transactions c JOIN raw_transactions r USING (txn_id) "
        "WHERE r.amount IS NOT NULL AND r.amount <> c.amount").fetchone()[0]
    assert changed == 0


def test_reconstructed_amounts_match_the_truth(bank):
    con, path = bank
    worst = con.execute(
        f"SELECT MAX(ABS(c.amount - t.amount)) FROM clean_transactions c "
        f"JOIN read_parquet('{(path / 'truth_amounts.parquet').as_posix()}') t USING (txn_id) "
        f"WHERE amount_source = 'RECONSTRUCTED'").fetchone()[0]
    assert worst < 0.02


def test_every_product_code_is_mapped_or_rejected(bank):
    con, _ = bank
    codes = con.execute("SELECT DISTINCT product_code FROM clean_holdings").df().product_code
    assert set(codes) == set(PRODUCTS)
    assert con.execute("SELECT DISTINCT raw_code FROM rejected_product_codes").fetchall() == [
        ("UNKNOWN",)]


def test_cleaned_products_match_the_truth(bank):
    con, path = bank
    held = pd.read_parquet(path / "truth_held.parquet")[PRODUCTS].to_numpy()
    X, _ = model.load_variant(con, "clean", "clean_openings")
    found = X[[f"has_{p.lower()}" for p in PRODUCTS]].to_numpy() == 1
    assert not (found & ~held).any()
    assert found.sum() / held.sum() > 0.98


def test_features_have_one_row_per_customer_and_no_future_data(bank):
    con, _ = bank
    assert con.execute("SELECT COUNT(*), COUNT(DISTINCT customer_id) FROM features_clean"
                       ).fetchone() == (3_000, 3_000)
    assert con.execute("SELECT MIN(days_since_last_txn) FROM features_clean").fetchone()[0] >= 0


def test_held_products_and_credit_in_arrears_are_never_offered(bank):
    con, _ = bank
    X, y = model.load_variant(con, "clean", "clean_openings")
    train, _, _ = model.split_customers(len(X))
    prob, _ = model.fit_predict("logistic_regression", X, y, train)
    held = X[[f"has_{p.lower()}" for p in PRODUCTS]].to_numpy() == 1
    assert (prob[held] == 0).all()
    assert (prob[X.in_arrears == 1][:, :3] == 0).all()


def test_split_has_no_overlap():
    parts = model.split_customers(1_000)
    assert [len(p) for p in parts] == [600, 200, 200]
    assert len(set(np.concatenate(parts))) == 1_000


def test_recall_counts_only_top_k():
    scores = np.array([[0.9, 0.5, 0.1], [0.2, 0.3, 0.4]])
    bought = np.array([[1, 0, 1], [0, 0, 1]])
    assert model.recall_at_k(scores, bought, 1) == pytest.approx(2 / 3)
    assert model.recall_at_k(scores, bought, 3) == 1


def test_same_offers_give_zero_lift():
    p = np.full((50, len(PRODUCTS)), 0.1)
    offer = np.zeros(50, dtype=int)
    assert simulate.simulate(p, offer, offer, runs=10)["lift"] == 0
