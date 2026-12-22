"""Two static charts for the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import CONTACT_EFFECT, OUTPUT_DIR

INK, MUTED, BLUE, GREY = "#191919", "#666666", "#257de0", "#b8b8b8"


def bars(labels, values, texts, highlight, title, subtitle, filename):
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(labels) + 1.5), dpi=150)
    colors = [BLUE if i == highlight else GREY for i in range(len(labels))]
    ax.barh(range(len(labels)), values, height=0.55, color=colors)
    for i, (v, t) in enumerate(zip(values, texts)):
        ax.text(v + max(values) * 0.012, i, t, va="center", color=INK, fontsize=10)
    ax.set_yticks(range(len(labels)), labels, color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=13, fontweight="bold")
    fig.text(0.02, 1 - 0.62 / fig.get_figheight(), subtitle, color=MUTED, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.65 / fig.get_figheight()))
    fig.savefig(OUTPUT_DIR / filename, facecolor="white")
    plt.close(fig)


def draw(results, products):
    names = {"popularity_baseline": "Most popular products", "raw": "Model, raw data",
             "amounts_only": "Model, amounts repaired", "codes_only": "Model, codes standardised",
             "clean": "Model, both fixes"}
    recall = [results["test_recall"][k]["recall_at_3"] for k in names]
    bars(list(names.values()), recall, [f"{r:.1%}" for r in recall], 4,
         "Cleaning the data improves recommendations",
         "Recall@3 on 20,000 unseen customers (synthetic data)", "recall_by_data_quality.png")

    sim = next(s for s in results["simulation"] if s["contact_effect"] == CONTACT_EFFECT)
    revenue = [sim[k] / 1000 for k in ("revenue_no_campaign", "revenue_rules", "revenue_nba")]
    bars(["No campaign", "Rule-based offers", "Next Best Action"], revenue,
         [f"€{r:,.0f}k" for r in revenue], 2,
         f"Next Best Action earns {sim['lift']:.1%} more than rule-based offers",
         f"Simulated six-month cross-sell revenue, assuming an offer raises purchase chance by "
         f"{CONTACT_EFFECT:.0%}", "simulated_revenue.png")
