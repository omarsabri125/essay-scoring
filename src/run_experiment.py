import csv
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.scorer import CRITERIA, MODEL, score_essay

ROOT = Path(__file__).resolve().parents[1]
OUT_FILE = ROOT / "results" / "predictions.csv"
CONDITIONS = ["full", "names", "shuffled"]
RUNS = [0, 1, 2]
COLUMNS = ["text_id", "condition", "run", "criterion", "score", "confidence", "quote"]


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "train.csv")
    subset_ids = (ROOT / "splits" / "test_subset_ids.txt").read_text().split()
    essays = df[df["text_id"].isin(subset_ids)]

    done = set()
    if OUT_FILE.exists():
        old = pd.read_csv(OUT_FILE)
        done = set(zip(old["text_id"], old["condition"], old["run"]))

    jobs = [(row, c, r) for _, row in essays.iterrows() for c in CONDITIONS for r in RUNS
            if (row["text_id"], c, r) not in done]
    print(f"Model: {MODEL}  Essays: {len(essays)}  Done: {len(done)}  To do: {len(jobs)}")

    OUT_FILE.parent.mkdir(exist_ok=True)
    new_file = not OUT_FILE.exists()
    with open(OUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(COLUMNS)

        for row, condition, run in tqdm(jobs):
            try:
                scores = score_essay(row["full_text"], condition, seed=run)
            except Exception as e:
                print(f"\nFailed {row['text_id']} {condition} run {run}: {e}")
                continue
            for c in CRITERIA:
                s = scores[c]
                writer.writerow([row["text_id"], condition, run, c,
                                 s["score"], s["confidence"], s["quote"]])
            f.flush()


if __name__ == "__main__":
    main()
