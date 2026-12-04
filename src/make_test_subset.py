"""Pick the fixed random subset of the test split that the LLM conditions are run on.

The full test split (783 essays x 3 conditions x 3 runs) would take about
24 hours on the local GPU, so we use 200 essays (about 6 hours).
This file is committed before the experiment is run.

Run: python -m src.make_test_subset
"""

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "splits"
SUBSET_SIZE = 200
SEED = 42


def main() -> None:
    test_ids = sorted((SPLIT_DIR / "test_ids.txt").read_text().split())
    subset = random.Random(SEED).sample(test_ids, SUBSET_SIZE)

    (SPLIT_DIR / "test_subset_ids.txt").write_text("\n".join(sorted(subset)) + "\n")
    print(f"Test split: {len(test_ids)}  Subset: {len(subset)}  (seed={SEED})")


if __name__ == "__main__":
    main()
