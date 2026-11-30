# CineMatch experiments

The final app uses the conditional item-neighbour model from [cm-20261119-full-knn-conditional](records/cm-20261119-full-knn-conditional.json). Its implementation is in [campaign_neighbors.py](campaign_neighbors.py); [export_conditional_ios.py](export_conditional_ios.py) produces the on-device bundle. The selected configuration uses positive co-occurrence, conditional similarity, shrinkage 10 and 100 neighbours per film. The [export manifest](integration/ios_export_manifest.json) records 9,021 graph nodes and 8,937 films eligible for the app.

The [src/cinematch package](../src/cinematch) and `cinematch` command implement the earlier matrix-factorisation baseline. The final model, later comparisons and export tools live in this directory.

## Model comparisons

- The [matched model comparison](comparisons/app-model-comparison-20261119-v1/REPORT.md) refitted conditional neighbours and Anton's model on the same 3,788-film catalogue. With five positive opinions from each of 2,000 held-out users, NDCG@5 was 0.584141 for conditional neighbours, 0.489307 for rating-count popularity and 0.380903 for Anton's model.
- The [rank-blend experiment](comparisons/app-model-ensemble-20261119-v1/REPORT.md) used fifteen positive opinions, new held-out users and refitted models. The selected blend scored 0.517325 versus 0.518893 for conditional neighbours alone, so the app retained conditional neighbours.
- The earlier [campaign final evaluation](final-results/cinematch-systematic-20261119.json) used 500 held-out users and the fixed 9,021-film catalogue. Conditional neighbours scored 0.485361 versus 0.380212 for popularity. This evaluation is complete.

These are separate benchmarks with different profiles, users or catalogues. Their absolute scores are not directly comparable. The reports include the sampling rules, uncertainty estimates and audit results. They measure recovery of recorded MovieLens likes; they do not measure viewing or enjoyment in the app.

## Set up and run tests

From the CineMatch repository root, use Python 3.12 and install both dependency snapshots:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install \
  -r experiments/requirements.lock \
  -r experiments/comparisons/app-model-comparison-20261119-v1/requirements.lock \
  -e '.[dev]'
.venv/bin/python -B -m pytest -q
```

The campaign snapshot supplies Torch and SciPy. The comparison snapshot adds scikit-learn, joblib and threadpoolctl for Anton's model and the comparison tests. Individual runs also retain their dependency versions and source snapshots.

## Systematic campaign, 19 November 2026

The campaign records and methods are indexed here:

- [Campaign review](CAMPAIGN_REVIEW.md): findings, regressions, trade-offs and decisions.
- [Experiment journal](JOURNAL.md): every attempted configuration, including status and immediate-parent comparisons.
- [Machine-readable leaderboard](leaderboard.json): all validation attempts and all fixed reference metrics. Every validation row is exploratory, including full-data confirmations.
- [Methods](METHODS.md): objectives, scoring, feedback definitions and deployment constraints.
- [Campaign plan](campaigns/cinematch-systematic-20261119.json), [full-data confirmations](campaigns/cinematch-systematic-20261119-confirmation.json), and [removal tests](campaigns/cinematch-systematic-20261119-removals.json).
- [Final holdout results](final-results/cinematch-systematic-20261119.json) are separate from the validation leaderboard.

The campaign ran 27 initial configurations across seven change families, followed by 13 controlled refinements, full-data confirmations and removal tests. Correctness tests use synthetic data and are not counted as model experiments. The earlier `diagnostic-cold-bias` artifact remains a historical initialization diagnostic (saved validation NDCG 0.36361, epoch 1, only seven distinct recommendations); its executed-source provenance is incomplete, so it is not a clean campaign comparison or the current model.

Replay an individual run with a fresh unique ID:

```sh
.venv/bin/python -B -u experiments/run_campaign.py \
  --replay cm-20261119-full-knn-conditional --run-id replay-conditional-example
```

Replay copies the original run's archived executed source and retains its configuration, data definition and reference comparisons. Training data and parent artifacts must be available locally. Existing run IDs are rejected. For a new configuration, pass a proposal JSON matching the campaign plan schema with `--config`. The runner updates `run.log`, the record, journal and leaderboard during execution.

The completed campaign evaluation used [final_evaluation.py](final_evaluation.py) to freeze the candidate and evaluate it once. Its start marker prevents a second evaluation in the same run, including after a failed or interrupted attempt.

Tracking corrections made during implementation are recorded in affected run records, while their pre-execution `plan.json` files remain unchanged. They correct refinement-parent links and replay command dispatch; numerical results are preserved. Early snapshots predate additional input-hash and interruption checks; the final audit verifies that their recorded inputs remained unchanged.

## Records and artifacts

Small records and reports are kept in this directory. Large datasets, model files and archived source copies live under the ignored `artifacts/` directory. Include the required artifacts in a separate archive when sharing a reproducible run; the JSON records do not contain the model weights.

| Location | Contents |
| --- | --- |
| `records/<run-id>.json` | Question, parent run, decisions, settings, benchmark identity, status and results |
| `../artifacts/experiments/<run-id>/plan.json` | Original experiment plan, preserved before training |
| `../artifacts/experiments/<run-id>/source/` | Exact executed model source, runner, dependency files and Git diff; the revision is in the record |
| `../artifacts/experiments/<run-id>/data/` | Training arrays, frozen evaluation profiles, reserved holdout and checksums |
| `../artifacts/experiments/<run-id>/model/` | Selected checkpoint, configuration, learning history and validation metrics |
| `../artifacts/experiments/<run-id>/comparison.json` | Paired validation comparisons against the parent model and popularity |
| `../artifacts/experiments/<run-id>/run.log` | Progress and errors |
| `../artifacts/experiments/<run-id>/result.json` | Final status and results; failed runs remain recorded |
| `../artifacts/experiments/<run-id>/review.json` | Interpretation of the result, uncertainty, verification and adoption status |

The historical sample run is recorded in [records/mf16-sample-20261023.json](records/mf16-sample-20261023.json). Its original code revision was not embedded in the checkpoint; the record explicitly preserves that uncertainty.

## Historical full-data matrix-factorisation comparison

The [17 November full-user experiment](records/mf16-full-users-fixed-catalog-20261117.json) used 30,495,721 ratings from 199,447 users. Early stopping selected epoch 3 after 6 epochs. Both models were compared on the same 500 validation users, of whom 498 had relevant targets.

| Validation measure | Original sample model | Full-user model | Popularity |
| --- | ---: | ---: | ---: |
| NDCG at 5 | 0.1519 | 0.1675 | 0.3795 |
| Hit rate at 5 | 38.15% | 40.96% | 74.30% |
| Distinct recommended movies | 231 | 441 | 8 |
| Rating RMSE | 0.9247 | 0.9291 | Not applicable |

Popularity fitted on the old and expanded training sets produced the same aggregate ranking metrics on this benchmark. The model's observed NDCG gain was 0.0156, or 10.3% relative, but the paired 95% bootstrap interval was [-0.0059, 0.0370]. The improvement was inconclusive. Coverage increased and rating RMSE was slightly worse; more data alone did not close the gap to popularity. Neither test group was evaluated during this experiment. The later campaign and comparisons above contain the subsequent model selection and final evaluations.

### Data and controls

The experiment retained the existing 9,021-movie catalogue to isolate the effect of adding training users and their ratings.

It also retained 16 factors, the rating-prediction objective, training settings, fold-in search, random seed and early-stopping policy from the sample run. Validation users, their five onboarding ratings, remaining targets, candidate order, exclusions and metric implementation were unchanged.

The original preparation command cannot provide this comparison just by changing `--train-users`: its held-out users depend on the training-user count. The experiment runner instead copies the original evaluation profiles and explicitly excludes their users from training.

The data preparation applied these controls:

- Reserved 500 previously unused users for the later campaign final test before expanding training. They were also absent from the old training sample.
- Excluded the original inspected test users from training and used validation data for this comparison.
- Recomputed popularity from the expanded training ratings and reported both the old and new popularity controls.

This run used all available training users with ratings inside the fixed catalogue. Ratings outside that catalogue and ratings belonging to reserved evaluation users were excluded. One eligible training user had no ratings inside the catalogue and contributed no training examples.

More ratings also mean more updates per epoch. The same random seed can produce different initial movie vectors when the user table changes size. This experiment therefore compares data scale under the same training policy; it does not hold compute or every initial parameter fixed.

### Replay the historical full-data run

From the repository root:

```sh
.venv/bin/python -B -u experiments/run_full_data.py --run-id mf16-full-users-replay
```

The original default run ID, `mf16-full-users-fixed-catalog-20261117`, is already used. Choose an unused `--run-id`; the runner preserves the original record and artifacts. Calling `cinematch train` directly does not add an experiment record.

## Comparing further changes

Record the proposed change, comparison model, fixed data and selection criterion before training. Compare NDCG@5 with popularity on the same users and candidate catalogue, retain per-user results, and report paired uncertainty. Rating RMSE applies only to models that predict ratings. Catalogue coverage measures exposure and does not establish recommendation quality by itself.

Changing onboarding, candidate movies, relevance rules or evaluation users creates a different benchmark. Rerun the reference models under the same conditions. If several implementation choices change together, report them together rather than attributing the result to one change. A bootstrap over users from one training run does not cover variation across training seeds or datasets.

The historical and later confirmation cohorts have already been evaluated. The `cinematch evaluate` command loads the original `test.npz`; the campaign's `fresh_test.npz` was evaluated separately by `final_evaluation.py`. Existing results can be reproduced, but further tuning needs a new confirmation cohort before making a final performance claim.
