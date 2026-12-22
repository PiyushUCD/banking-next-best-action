"""Estimate the revenue effect of choosing each customer's offer with the model.

Every customer receives exactly one offer under both policies, so contact volume is identical and
only the choice of product differs. An offer multiplies the true purchase probability (known here
because the data is synthetic) by 1 + contact effect. Revenue includes purchases that would have
happened anyway, which is why the percentage is smaller than the lift on campaign revenue alone.
"""
import numpy as np

from src.config import CONTACT_EFFECT, PRODUCT_VALUE, PRODUCTS, SEED

VALUE = np.array([PRODUCT_VALUE[p] for p in PRODUCTS], dtype=float)


def rule_based_offer(X, ok):
    """Stand-in for current practice: life-stage rules a marketing team might use."""
    order = np.tile([PRODUCTS.index(p) for p in
                     ["CC001", "SV001", "PL001", "IN001", "TI001", "HI001", "JS001", "MG001"]],
                    (len(X), 1))
    def first(mask, product):
        j = PRODUCTS.index(product)
        for i in np.flatnonzero(mask):
            order[i] = [j] + [x for x in order[i] if x != j]
    first(X.has_children.to_numpy() == 1, "JS001")
    first(X.is_homeowner.to_numpy() == 1, "HI001")
    first((X.age.to_numpy() >= 50) & (X.annual_income.to_numpy() > 40_000), "IN001")
    first((X.is_homeowner.to_numpy() == 0) & (X.annual_income.to_numpy() > 40_000)
          & X.age.between(27, 45).to_numpy(), "MG001")
    ranked_ok = np.take_along_axis(ok, order, axis=1)
    return order[np.arange(len(X)), ranked_ok.argmax(axis=1)]


def boosted(p_true, offer, effect):
    p = p_true.copy()
    rows = np.arange(len(p))
    p[rows, offer] = np.minimum(p[rows, offer] * (1 + effect), 1)
    return p


def simulate(p_true, nba_offer, base_offer, effect=CONTACT_EFFECT, runs=1000, seed=SEED):
    """Expected revenue per policy, with a 95% interval for the lift from resampling customers."""
    base = boosted(p_true, base_offer, effect) @ VALUE
    nba = boosted(p_true, nba_offer, effect) @ VALUE
    organic = p_true @ VALUE
    rng = np.random.default_rng(seed)
    lifts = []
    for _ in range(runs):
        i = rng.integers(0, len(base), len(base))
        lifts.append(nba[i].sum() / base[i].sum() - 1)
    return {"contact_effect": effect, "revenue_no_campaign": organic.sum(),
            "revenue_rules": base.sum(), "revenue_nba": nba.sum(),
            "lift": nba.sum() / base.sum() - 1,
            "lift_low": np.percentile(lifts, 2.5), "lift_high": np.percentile(lifts, 97.5),
            "campaign_only_lift": (nba - organic).sum() / (base - organic).sum() - 1}
