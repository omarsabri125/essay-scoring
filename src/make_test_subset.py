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
