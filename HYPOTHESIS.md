# Hypothesis and Analysis Plan

This file is committed before any experiment is run. The commit history shows the order.

## Research question
Does rubric-aware prompting improve criterion-level essay scoring?

## Hypotheses
- **H1:** Scoring with the full rubric descriptors agrees better with human
  raters (higher QWK, lower MAE) than scoring with criterion names only.
- **H2:** Scoring with the full rubric agrees better with human raters than
  scoring with a shuffled (wrong) rubric. If the shuffled rubric performs
  as well as the full rubric, the model is not using the rubric content.
- **H3:** All three LLM conditions beat the mean-prediction baseline.

## Conditions
1. **Full rubric:** criterion name + descriptors for each score level (from the
   ELLIPSE paper), stored in `rubric.json`.
2. **Names only:** criterion names, no descriptors.
3. **Shuffled rubric:** descriptors swapped between criteria (wrong rubric).

Everything else (model, essays, output format, temperature) is identical
across conditions.

## Data split
- Kaggle *Feedback Prize – English Language Learning* `train.csv` (~3,900 essays).
- Fixed 80/20 train/test split with random seed 42, saved to file before
  any experiment.
- The 80% part is used only for prompt development and for computing the
  baseline mean. The 20% test set is not used for prompt development.
- Because of local compute limits, the LLM conditions are evaluated on a
  fixed random subset of the test set (size and seed decided and saved
  before running). This is reported as a limitation.

## Model
- Local open-weight model via Ollama (named in the README).
- Each condition is run 3 times per essay to measure run-to-run variation.

## Metrics
- Per criterion (6 criteria): Quadratic Weighted Kappa (QWK) and Mean
  Absolute Error (MAE).
- 95% confidence intervals by bootstrap (1,000 resamples of essays).
- Differences between conditions (full vs. names, full vs. shuffled) tested
  with paired bootstrap on the same essays; a difference counts as real if
  its 95% CI excludes zero.
- **Baseline:** always predict the training-set mean for each criterion.
- **Ceiling:** human inter-rater reliability reported in the ELLIPSE paper.

## What would count as support / no support
- **H1** is supported if full-rubric QWK is higher than names-only QWK, with a
  95% CI on the difference that excludes zero, on at least 4 of the 6 criteria.
- **H2** is supported if full-rubric QWK is higher than shuffled-rubric QWK,
  with a 95% CI on the difference that excludes zero, on at least 4 of the
  6 criteria.
- **H3** is supported if each LLM condition has higher QWK than the baseline,
  with a 95% CI on the difference that excludes zero, on at least 4 of the
  6 criteria.
- Any hypothesis that does not meet its rule is reported as a negative result.
