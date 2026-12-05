from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
CRITERIA = ["cohesion", "syntax", "vocabulary", "phraseology", "grammar", "conventions"]
CONDITIONS = ["full", "names", "shuffled"]


def load() -> pd.DataFrame:
    preds = pd.read_csv(OUT_DIR / "predictions.csv")
    human = pd.read_csv(ROOT / "data" / "train.csv").set_index("text_id")[CRITERIA]
    human_long = human.stack().rename("human").rename_axis(["text_id", "criterion"]).reset_index()
    preds = preds.merge(human_long, on=["text_id", "criterion"])
    preds["error"] = preds["score"] - preds["human"]
    preds["abs_error"] = preds["error"].abs()
    return preds


def mean_correlation(wide: pd.DataFrame) -> float:
    corr = wide[CRITERIA].corr().to_numpy()
    return corr[np.triu_indices(len(CRITERIA), k=1)].mean()


def main() -> None:
    df = load()
    full = df[df["condition"] == "full"]

    distribution = pd.DataFrame({
        "model": full["score"].value_counts(normalize=True),
        "human": full["human"].value_counts(normalize=True),
    }).reindex(np.arange(1.0, 5.5, 0.5)).fillna(0).rename_axis("score")

    by_level = full.groupby("human").agg(model_mean=("score", "mean"), n=("score", "size"))

    confidence = pd.DataFrame({
        cond: {
            "mean_confidence": d["confidence"].mean(),
            "confidence_when_exact": d.loc[d["abs_error"] == 0, "confidence"].mean(),
            "confidence_when_off_by_1+": d.loc[d["abs_error"] >= 1, "confidence"].mean(),
            "share_off_by_1+": (d["abs_error"] >= 1).mean(),
            "corr_confidence_abs_error": d["confidence"].corr(d["abs_error"]),
        }
        for cond, d in df.groupby("condition")
    }).T.loc[CONDITIONS]

    human_wide = df.drop_duplicates(["text_id", "criterion"]).pivot(
        index="text_id", columns="criterion", values="human")
    correlation = {"human": mean_correlation(human_wide)}
    for cond in CONDITIONS:
        runs = [df[(df["condition"] == cond) & (df["run"] == r)].pivot(
                    index="text_id", columns="criterion", values="score")
                for r in sorted(df["run"].unique())]
        correlation[cond] = np.mean([mean_correlation(w) for w in runs])
    correlation = pd.Series(correlation, name="mean_inter_criterion_correlation")

    tables = {
        "failure_score_distribution": distribution,
        "failure_by_human_level": by_level,
        "failure_confidence": confidence,
        "failure_criterion_correlation": correlation,
    }
    for name, table in tables.items():
        table = table.round(3)
        table.to_csv(OUT_DIR / f"{name}.csv")
        print(f"\n{name}\n{table.to_string()}")

    plot_by_level(by_level)


def plot_by_level(by_level: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([1, 5], [1, 5], color="gray", linestyle="--", linewidth=1)
    ax.text(4.6, 4.75, "model = human", color="gray", ha="right")
    ax.plot(by_level.index, by_level["model_mean"], marker="o", color="#257de0", linewidth=2)
    ax.text(4.9, 2.6, "model (full rubric)", color="#257de0", ha="right")

    ax.set_xlabel("Human score")
    ax.set_ylabel("Mean model score")
    ax.set_title("Strong essays get about 3.0 from the model")
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0.8, 5.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "figures" / "model_vs_human_level.png", dpi=150)
    print(f"\nSaved {OUT_DIR / 'figures' / 'model_vs_human_level.png'}")


if __name__ == "__main__":
    main()
