# Criterion-Level Essay Scoring with a Local LLM

**Research question:** Does rubric-aware prompting improve criterion-level essay scoring?

A local model scores essays on six criteria (cohesion, syntax, vocabulary,
phraseology, grammar, conventions) under three prompt conditions:

| Condition | What the prompt contains |
|---|---|
| `full` | criterion names + the rubric descriptors for each score level |
| `names` | criterion names only |
| `shuffled` | descriptors moved to the wrong criterion |

The hypotheses and the analysis plan are in [HYPOTHESIS.md](HYPOTHESIS.md).
They were committed before any experiment was run.

## Results

200 test essays x 3 conditions x 3 runs. QWK per criterion (95% CIs are in
`results/metrics.csv`):

| Criterion | full | names | shuffled | Human agreement |
|---|---|---|---|---|
| cohesion | 0.559 | 0.482 | 0.521 | 0.562 |
| syntax | 0.451 | 0.300 | 0.459 | 0.559 |
| vocabulary | 0.432 | 0.334 | 0.398 | 0.518 |
| phraseology | 0.360 | 0.240 | 0.265 | 0.561 |
| grammar | 0.206 | 0.145 | 0.231 | 0.593 |
| conventions | 0.393 | 0.168 | 0.287 | 0.580 |

The mean baseline has QWK 0 on every criterion.

- **H1 supported:** full beats names-only on 6 of 6 criteria.
- **H2 not supported:** full beats shuffled on only 2 of 6 criteria
  (phraseology, conventions). A wrong rubric works almost as well as the right one.
- **H3 supported:** all three conditions beat the mean baseline on 6 of 6 criteria.

![QWK per criterion](results/figures/qwk_per_criterion.png)

**Main failure:** the model almost never gives 4 or more (2% of its scores,
against 15% for humans), so strong essays get about 3. Its confidence is
about 0.9 whether it is right or wrong. See `results/failure_*.csv` and
`results/figures/model_vs_human_level.png`.

## Setup

1. **Python 3.12** and the packages:
   ```
   python -m venv .venv
   .venv\Scripts\activate        (Windows)   or   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Ollama** from https://ollama.com, then the model:
   ```
   ollama pull gemma4:e2b
   ```
3. **Data:** the essays are not in this repository (Kaggle rules: do not
   redistribute). With a free Kaggle account, accept the rules of
   [Feedback Prize - English Language Learning](https://www.kaggle.com/competitions/feedback-prize-english-language-learning),
   download `train.csv` and put it at `data/train.csv`.

## Model

- `gemma4:e2b`, an open-weight model run locally through Ollama.
- Context length 8,192 tokens, default sampling settings.
- Each condition is run 3 times per essay, with seeds 0, 1 and 2.
- Hardware used: a laptop RTX 3050 (6 GB). One call takes about 12 seconds.

## Reproduce the results

One command regenerates every table and figure:

```
python -m src.run_all
```

| Step | Output |
|---|---|
| `split_data` | `splits/train_ids.txt`, `splits/test_ids.txt` (80/20, seed 42) |
| `make_test_subset` | `splits/test_subset_ids.txt` (200 test essays, seed 42) |
| `run_experiment` | `results/predictions.csv` |
| `evaluate` | `results/metrics.csv`, `results/differences.csv`, `results/figures/qwk_per_criterion.png` |
| `failure_analysis` | `results/failure_*.csv`, `results/figures/model_vs_human_level.png` |

With the saved `results/predictions.csv` it takes about 2 minutes.
Without it, the experiment (1,800 model calls) takes about 6 hours.
If it stops, run it again: finished calls are skipped.

## Demo

```
python -m src.demo
```

Then open http://127.0.0.1:7860. Paste an essay, choose a condition and
click **Score**. You get the six scores, a confidence and a quote for each.
**Random test essay** loads an essay the model has never scored. If the text
is an original essay from the data, the human scores are shown too.

The first call takes about 1.5 minutes while the model loads; later calls
take about 15 to 20 seconds.

## Project structure

| Path | What it does |
|---|---|
| `HYPOTHESIS.md` | Question, hypotheses and analysis plan |
| `rubric.json` | The rubric as JSON, and the human agreement values |
| `src/split_data.py` | Fixed 80/20 train/test split |
| `src/make_test_subset.py` | Fixed 200-essay test subset |
| `src/scorer.py` | Builds the prompt and scores one essay |
| `src/run_experiment.py` | Runs all essays, conditions and runs |
| `src/evaluate.py` | QWK, MAE, bootstrap CIs, paired differences |
| `src/failure_analysis.py` | Where the model disagrees with humans |
| `src/run_all.py` | Runs every step above |
| `src/demo.py` | Live demo (Gradio) |
| `notebooks/` | Data analysis and the first scorer trial |

## Method in short

- **Split:** 80/20 on Kaggle `train.csv`. The 80% part is used only for the
  baseline mean and for trying the prompt on 5 essays.
- **Baseline:** always predict the training mean, rounded to the half-point scale.
- **Metrics:** QWK and MAE per criterion, computed for each run and averaged.
- **CIs:** 1,000 bootstrap resamples of essays (seed 42). The same resamples
  are used for every system, so differences are paired.
- **Decision rule:** a difference is real if its 95% CI is above zero; a
  hypothesis is supported if that holds on at least 4 of 6 criteria.
- **Ceiling:** human agreement from the ELLIPSE paper (Crossley et al., 2023).

## Limitations

1. The LLM conditions were run on 200 of the 783 test essays (time on a
   local GPU), so the confidence intervals are wider.
2. The human agreement values from the ELLIPSE paper may not be quadratic
   weighted, and were measured before unreliable essays were removed. The
   comparison with QWK is only rough.
3. The shuffled rubric moves descriptors between criteria but keeps the level
   order, so it still tells the model what a good essay looks like.
4. Only one small model was tested; results may differ for larger models.
5. 30 paired comparisons were made without correction for multiple testing.

## AI declaration

I used Claude Code (Anthropic) as a coding assistant. It helped me write and
debug the code and explain the statistics. I made the research decisions:
the question, the hypotheses, the 200-essay subset and the model. I reviewed
every line and can explain it.
