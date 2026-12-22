"""Run the whole project: python run_pipeline.py"""
import json
import time

import numpy as np
import pandas as pd

from src import charts, model, simulate
from src.config import (CONTACT_EFFECT_SENSITIVITY, DATA_DIR, DB_PATH, OUTPUT_DIR, PRODUCT_NAMES,
                        PRODUCTS, TOP_K)
from src.generate_data import generate
from src.pipeline import VARIANTS, build


def read_truth(name):
    return pd.read_parquet(DATA_DIR / f"{name}.parquet")[PRODUCTS].to_numpy()


def imputation_check(con):
    """How close the repaired amounts are to the real ones, by repair method."""
    return con.execute(f"""
        SELECT amount_source, COUNT(*) AS repaired,
               ROUND(MEDIAN(ABS(c.amount - t.amount) / ABS(t.amount)) * 100, 1) AS median_error_pct
        FROM clean_transactions c
        JOIN read_parquet('{(DATA_DIR / "truth_amounts.parquet").as_posix()}') t USING (txn_id)
        GROUP BY 1 ORDER BY 2 DESC""").df()


def main():
    start = time.time()
    step = lambda text: print(f"[{time.time() - start:5.0f}s] {text}", flush=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    DB_PATH.unlink(missing_ok=True)

    step("Generating synthetic bank data")
    results = {"data": generate()}
    step("Running SQL pipeline")
    con = build()
    quality = con.execute("SELECT * FROM data_quality").df()
    repairs = imputation_check(con)
    bought, p_true = read_truth("truth_bought"), read_truth("truth_prob")
    train, valid, test = model.split_customers(len(bought))

    step("Choosing the model on validation customers")
    X, y = model.load_variant(con, "clean", "clean_openings")
    fitted = {k: model.fit_predict(k, X, y, train)
              for k in ["logistic_regression", "gradient_boosting"]}
    validation = {k: model.recall_at_k(prob[valid], y[valid]) for k, (prob, _) in fitted.items()}
    best = max(validation, key=validation.get)
    prob = fitted[best][0]
    results.update(model=best, validation_recall_at_3=validation)

    step(f"Testing {best} on raw and cleaned inputs")
    ablation = {}
    for variant, (_, _, openings) in VARIANTS.items():
        if variant == "clean":
            scores = prob
        else:
            scores, _ = model.fit_predict(best, *model.load_variant(con, variant, openings), train)
        ablation[variant] = {f"recall_at_{k}": model.recall_at_k(scores[test], bought[test], k)
                             for k in (1, TOP_K)}
    popular = model.popularity_scores(X, y, train)
    ablation["popularity_baseline"] = {
        f"recall_at_{k}": model.recall_at_k(popular[test], bought[test], k) for k in (1, TOP_K)}
    results["test_recall"] = ablation

    step("Simulating revenue")
    ok, X_test = model.eligible(X)[test], X.iloc[test]
    keep = ok.any(axis=1)  # customers with nothing left to offer are not contacted
    value = prob[test] * simulate.VALUE
    nba_offer = value.argmax(axis=1)[keep]
    rules_offer = simulate.rule_based_offer(X_test[keep], ok[keep])
    results["simulation"] = [simulate.simulate(p_true[test][keep], nba_offer, rules_offer, e)
                             for e in CONTACT_EFFECT_SENSITIVITY]

    results["recall_at_3_when_ranked_by_value"] = model.recall_at_k(value, bought[test])
    _, by_product = model.recall_by_product(prob[test], bought[test])
    products = pd.DataFrame({
        "product_code": PRODUCTS, "product": [PRODUCT_NAMES[p] for p in PRODUCTS],
        "actual_purchases": bought[test].sum(axis=0),
        "recall_at_3": by_product.round(3),
        "predicted_purchases": prob[test].sum(axis=0).round(0),
        "predicted_revenue_eur": value.sum(axis=0).round(0),
        "times_best_offer": np.bincount(nba_offer, minlength=len(PRODUCTS)),
    }).sort_values("predicted_revenue_eur", ascending=False)

    ranked = np.argsort(-value, axis=1)[:, :TOP_K]
    rows = np.arange(len(test))
    recs = pd.DataFrame({"customer_id": test + 1})
    for k in range(TOP_K):
        j, has_offer = ranked[:, k], value[rows, ranked[:, k]] > 0
        recs[f"offer_{k + 1}"] = np.where(has_offer, np.array(list(PRODUCT_NAMES.values()))[j], "")
        recs[f"probability_{k + 1}"] = prob[test][rows, j].round(4)
        recs[f"expected_value_{k + 1}_eur"] = value[rows, j].round(2)
    recs = recs.sort_values("customer_id")

    step("Writing outputs")
    quality.to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    repairs.to_csv(OUTPUT_DIR / "amount_repair_accuracy.csv", index=False)
    products.to_csv(OUTPUT_DIR / "top_products.csv", index=False)
    recs.to_csv(OUTPUT_DIR / "recommendations_test_customers.csv", index=False)
    con.execute("CREATE OR REPLACE TABLE recommendations AS SELECT * FROM recs")
    con.close()
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    charts.draw(results, products)
    print(json.dumps(results, indent=2, default=float))
    for table in (quality, repairs, products):
        print("\n" + table.to_string(index=False))
    step("Done")


if __name__ == "__main__":
    main()
