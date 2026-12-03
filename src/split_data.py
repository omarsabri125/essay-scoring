"""Make the fixed 80/20 train/test split of data/train.csv.

The Kaggle file data/test.csv has only 3 essays and no human scores,
so it cannot be used as a held-out test set. We split train.csv instead.

Only essay IDs are saved (not the essays), so the split files can be
committed without redistributing the data.

Run: python -m src.split_data
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "train.csv"
SPLIT_DIR = ROOT / "splits"
SEED = 42
TEST_SIZE = 0.20


def main() -> None:
    df = pd.read_csv(DATA_FILE)
    train_ids, test_ids = train_test_split(
        df["text_id"], test_size=TEST_SIZE, random_state=SEED
    )

    SPLIT_DIR.mkdir(exist_ok=True)
    (SPLIT_DIR / "train_ids.txt").write_text("\n".join(sorted(train_ids)) + "\n")
    (SPLIT_DIR / "test_ids.txt").write_text("\n".join(sorted(test_ids)) + "\n")

    print(f"Total essays: {len(df)}")
    print(f"Train: {len(train_ids)}  Test: {len(test_ids)}  (seed={SEED})")


if __name__ == "__main__":
    main()
