from src import evaluate, failure_analysis, make_test_subset, run_experiment, split_data


def main() -> None:
    for name, step in [
        ("Split data", split_data.main),
        ("Make test subset", make_test_subset.main),
        ("Run experiment", run_experiment.main),
        ("Evaluate", evaluate.main),
        ("Failure analysis", failure_analysis.main),
    ]:
        print(f"\n=== {name} ===")
        step()


if __name__ == "__main__":
    main()
