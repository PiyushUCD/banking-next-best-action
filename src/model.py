"""Train one purchase model per product and rank products for each customer."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.config import PRODUCTS, SEED, TOP_K

CREDIT_PRODUCTS = ["CC001", "PL001", "MG001"]


def split_customers(n, seed=SEED):
    """60% train, 20% validation (choose the model), 20% test (reported once)."""
    order = np.random.default_rng(seed).permutation(n)
    return np.split(order, [int(n * 0.6), int(n * 0.8)])


def load_variant(con, variant, openings_table):
    X = con.execute(f"SELECT * FROM features_{variant} ORDER BY customer_id").df()
    opened = con.execute(f"SELECT customer_id, product_code FROM {openings_table}").df()
    opened = opened[opened.product_code.isin(PRODUCTS)]
    y = np.zeros((len(X), len(PRODUCTS)), dtype=int)
    y[opened.customer_id - 1, opened.product_code.map(PRODUCTS.index)] = 1
    return X.drop(columns="customer_id"), y


def eligible(X):
    """No offers for products already held, and no new credit for customers in arrears."""
    held = X[[f"has_{p.lower()}" for p in PRODUCTS]].to_numpy() == 1
    no_credit = (X.in_arrears.to_numpy()[:, None] == 1) & np.isin(PRODUCTS, CREDIT_PRODUCTS)
    return ~held & ~no_credit


def make_model(kind):
    if kind == "gradient_boosting":
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                              min_samples_leaf=100, l2_regularization=1.0,
                                              early_stopping=False, random_state=SEED)
    signed_log = FunctionTransformer(lambda x: np.sign(x) * np.log1p(np.abs(x)))
    return make_pipeline(signed_log, StandardScaler(), LogisticRegression(max_iter=500))


def fit_predict(kind, X, y, train_idx):
    """Purchase probability for every customer and product; zero where not eligible."""
    ok, X = eligible(X), X.fillna(0)
    prob = np.zeros(y.shape)
    models = {}
    for j, product in enumerate(PRODUCTS):
        rows = train_idx[ok[train_idx, j]]  # learn only from customers who could have bought it
        models[product] = make_model(kind).fit(X.iloc[rows], y[rows, j])
        prob[:, j] = models[product].predict_proba(X)[:, 1]
    return np.where(ok, prob, 0.0), models


def popularity_scores(X, y, train_idx):
    return np.where(eligible(X), y[train_idx].mean(axis=0), 0.0)


def recall_at_k(scores, bought, k=TOP_K):
    """Of all products customers went on to buy, the share that were in their top k."""
    return recall_by_product(scores, bought, k)[0]


def recall_by_product(scores, bought, k=TOP_K):
    top = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(top, np.argsort(-scores, axis=1)[:, :k], True, axis=1)
    hits = top & (scores > 0) & (bought == 1)
    return hits.sum() / bought.sum(), hits.sum(axis=0) / np.maximum(bought.sum(axis=0), 1)
