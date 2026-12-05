import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
PRED_FILE = ROOT / "results" / "predictions.csv"
OUT_DIR = ROOT / "results"

CRITERIA = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]
CONDITIONS = ["full", "names", "shuffled"]
SYSTEMS = ["baseline"] + CONDITIONS
N_BOOT = 1000
SEED = 42

COMPARISONS = [
    ("H1", "full", "names"),
    ("H2", "full", "shuffled"),
    ("H3", "full", "baseline"),
    ("H3", "names", "baseline"),
    ("H3", "shuffled", "baseline"),
]


def qwk(human, pred):
    return cohen_kappa_score((human * 2).astype(int), (pred * 2).astype(int), weights="quadratic")


def mae(human, pred):
    return np.abs(human - pred).mean()


def load_data():
    preds_long = pd.read_csv(PRED_FILE)
    df = pd.read_csv(ROOT / "data" / "train.csv").set_index("text_id")
    train_ids = (ROOT / "splits" / "train_ids.txt").read_text().split()

    runs = sorted(int(r) for r in preds_long["run"].unique())
    per_essay = preds_long.groupby("text_id").size()
    ids = sorted(per_essay[per_essay == len(CONDITIONS) * len(runs) * len(CRITERIA)].index)
    print(f"Essays with complete predictions: {len(ids)}  Runs: {runs}")

    human = {c: df.loc[ids, c].to_numpy() for c in CRITERIA}

    preds = {}
    for cond in CONDITIONS:
        rows = preds_long[preds_long["condition"] == cond]
        table = rows.pivot_table(index=["run", "text_id"], columns="criterion", values="score")
        preds[cond] = {c: np.stack([table.loc[r].loc[ids, c].to_numpy() for r in runs])
                       for c in CRITERIA}

    train_mean = df.loc[train_ids, CRITERIA].mean()
    preds["baseline"] = {c: np.full((1, len(ids)), round(train_mean[c] * 2) / 2) for c in CRITERIA}
    return human, preds


def average_over_runs(metric, human, runs, idx):
    return np.mean([metric(human[idx], run[idx]) for run in runs])


def main() -> None:
    human, preds = load_data()
    n = len(human[CRITERIA[0]])
    ceiling = json.loads((ROOT / "rubric.json").read_text(encoding="utf-8"))["human_agreement_ceiling"]["values"]

    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, n, size=(N_BOOT, n))
    all_essays = np.arange(n)

    metric_rows, boot_qwk = [], {}
    for c in CRITERIA:
        for s in SYSTEMS:
            runs = preds[s][c]
            row = {"criterion": c, "system": s}
            for name, metric in [("QWK", qwk), ("MAE", mae)]:
                boot = np.array([average_over_runs(metric, human[c], runs, idx) for idx in resamples])
                row[name] = average_over_runs(metric, human[c], runs, all_essays)
                row[f"{name}_low"], row[f"{name}_high"] = np.percentile(boot, [2.5, 97.5])
                if name == "QWK":
                    boot_qwk[(c, s)] = boot
            row["QWK_run_sd"] = np.std([qwk(human[c], run) for run in runs])
            metric_rows.append(row)
        metric_rows.append({"criterion": c, "system": "human ceiling", "QWK": ceiling[c]})

    diff_rows = []
    for hyp, a, b in COMPARISONS:
        for c in CRITERIA:
            boot = boot_qwk[(c, a)] - boot_qwk[(c, b)]
            point = next(r["QWK"] for r in metric_rows if r["criterion"] == c and r["system"] == a) \
                - next(r["QWK"] for r in metric_rows if r["criterion"] == c and r["system"] == b)
            low, high = np.percentile(boot, [2.5, 97.5])
            diff_rows.append({"hypothesis": hyp, "comparison": f"{a} - {b}", "criterion": c,
                              "QWK_diff": point, "low": low, "high": high,
                              "real": low > 0})

    metrics = pd.DataFrame(metric_rows).round(3)
    diffs = pd.DataFrame(diff_rows).round(3)
    OUT_DIR.mkdir(exist_ok=True)
    metrics.to_csv(OUT_DIR / "metrics.csv", index=False)
    diffs.to_csv(OUT_DIR / "differences.csv", index=False)

    print("\nQWK and MAE per criterion (95% CI)")
    print(metrics.to_string(index=False))
    print("\nPaired differences in QWK")
    print(diffs.to_string(index=False))

    print("\nHypotheses")
    wins = diffs.groupby("comparison")["real"].sum()
    for hyp in ["H1", "H2", "H3"]:
        comps = [f"{a} - {b}" for h, a, b in COMPARISONS if h == hyp]
        supported = all(wins[comp] >= 4 for comp in comps)
        detail = ", ".join(f"{comp}: {wins[comp]}/6" for comp in comps)
        print(f"{hyp}: {'SUPPORTED' if supported else 'NOT supported'}  ({detail})")

    plot_qwk(metrics)


def plot_qwk(metrics: pd.DataFrame) -> None:
    colors = {"full": "#257de0", "names": "#f47230", "shuffled": "#00b894"}
    x = np.arange(len(CRITERIA))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, cond in enumerate(CONDITIONS):
        m = metrics[metrics["system"] == cond].set_index("criterion").loc[CRITERIA]
        err = [m["QWK"] - m["QWK_low"], m["QWK_high"] - m["QWK"]]
        ax.bar(x + (i - 1) * width, m["QWK"], width - 0.02, yerr=err, capsize=3,
               color=colors[cond], label=cond, error_kw={"elinewidth": 1})

    ceil = metrics[metrics["system"] == "human ceiling"].set_index("criterion").loc[CRITERIA]
    ax.scatter(x, ceil["QWK"], marker="_", s=900, color="black", zorder=3,
               label="human agreement (ELLIPSE)")
    ax.axhline(0, color="gray", linewidth=1)

    ax.set_xticks(x, CRITERIA)
    ax.set_ylabel("QWK (95% CI)")
    ax.set_title("Agreement with human scores per criterion (baseline = 0)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()

    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "figures" / "qwk_per_criterion.png", dpi=150)
    print(f"\nSaved {OUT_DIR / 'figures' / 'qwk_per_criterion.png'}")


if __name__ == "__main__":
    main()
