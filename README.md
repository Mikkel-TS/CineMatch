# CineMatch models and evaluation

This repository contains the Python models, offline benchmarks, and export tools for CineMatch. The iOS app uses the **conditional item-neighbour model** in [`experiments/campaign_neighbors.py`](experiments/campaign_neighbors.py). The matrix-factorisation package in `src/cinematch` is the earlier baseline and remains available through the `cinematch` command.

The SwiftUI app is a separate project at [`../peter/CineMatch`](../peter/CineMatch). It scores recommendations locally from an exported model. Supabase stores user opinions and preferences; TMDB supplies metadata and streaming availability. Local scoring does not make the entire app flow offline.

## Code and saved results

| Location | Purpose |
| --- | --- |
| [`src/cinematch/`](src/cinematch) | Historical matrix-factorisation model, data preparation, evaluation, and command-line interface |
| [`experiments/campaign_neighbors.py`](experiments/campaign_neighbors.py) | Training and scoring for the selected conditional-neighbour model |
| [`experiments/export_conditional_ios.py`](experiments/export_conditional_ios.py) | Export of the graph, verified movie identities, and Python/Swift reference cases |
| [`experiments/run_app_comparison.py`](experiments/run_app_comparison.py) | Matched comparison against Anton's rating model and popularity baselines |
| [`experiments/run_app_ensemble.py`](experiments/run_app_ensemble.py) | Separate rank-blend experiment |
| [`tests/`](tests) | Model, data-boundary, metric, export, and experiment tests |
| [`experiments/README.md`](experiments/README.md) | Experiment records and replay instructions |
| [`experiments/FRONTEND_INTEGRATION.md`](experiments/FRONTEND_INTEGRATION.md) | App integration, scoring contract, and remaining limitations |
| `artifacts/` | Prepared data, trained models, archived source, and per-user results; ignored by Git |

## Set up

Run commands from this repository's root. The recorded experiments used Python 3.12 on macOS arm64. Create an environment if one is not already available:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' \
  -r experiments/requirements.lock \
  -r experiments/comparisons/app-model-comparison-20261119-v1/requirements.lock
```

Both dependency files are needed for the complete experiment and test suite: the first includes Torch and SciPy; the second adds scikit-learn, joblib, and threadpoolctl for the comparator. The root `requirements.lock` records the earlier MF-only environment. Other platforms may need different compatible package versions.

Run the tests with:

```sh
python -B -m pytest -q -p no:cacheprovider
```

The optional figure script [`experiments/paper/build_model_figures.py`](experiments/paper/build_model_figures.py) also requires ReportLab. It reads saved results without training or evaluating models.

## Data and artifacts required

The scripts expect this workspace layout:

```text
workspace/
  CineMatch/
    Dataset/ml-32m/
    artifacts/
  extra_data/
    id_mapping.csv
    archive/
  peter/CineMatch/
```

MovieLens files belong in `Dataset/ml-32m/`; their source, format, and licence are described in [`Dataset/ml-32m/README.txt`](Dataset/ml-32m/README.txt). The comparator uses Letterboxd movie, genre, theme, studio, country, language, cast, crew, and release tables in `../extra_data/archive/`. The exporter also reads `../extra_data/id_mapping.csv` and the app's earlier bundle to translate legacy opinions.

These external files and ignored artifacts are not restored by cloning this repository. Supply them separately, retaining the versions and checksums recorded with each experiment. Existing model bundles and saved predictions can be inspected without repeating training or live TMDB requests.

## Selected model and app export

The selected model is [`artifacts/experiments/cm-20261119-full-knn-conditional/model/model.npz`](artifacts/experiments/cm-20261119-full-knn-conditional/model/model.npz). It retains 100 directed neighbours per film, with support shrinkage 10, across 9,021 MovieLens films. Training treats ratings of at least four as positive. At inference, each supplied rating contributes `max(rating - 3, 0)` times its stored neighbour weights.

All rated films are excluded from recommendations. Ratings of three or below do not subtract from candidate scores. If the full score vector is zero before exclusions, ranking falls back to training rating counts. Ties use the original catalogue order.

The app's [`cinematch_knn.json`](../peter/CineMatch/CineMatch/Core/Resources/cinematch_knn.json) retains the full graph and exposes 8,937 movies with verified TMDB identities. The [export manifest](experiments/integration/ios_export_manifest.json) records model and bundle checksums; [reference cases](../peter/CineMatch/ml/conditional_knn/reference_cases.json) support Python/Swift score checks. The app does not use the historical `cinematch recommend` MF command.

The exporter requires a complete TMDB verification report no more than seven days old by default. The stored verification dates from 19 November 2026, so rebuilding an export later requires renewed verification. Inspecting the existing export does not require that step. The integration guide documents a remaining legacy alias collision between *Missing* and *The Missing*: the benchmark excludes that alias, but the saved app bundle still contains it.

## Benchmarks

The [matched comparison](experiments/comparisons/app-model-comparison-20261119-v1/REPORT.md) refitted the algorithms on a shared 3,788-film catalogue. Its 2,000 held-out users supplied five positive opinions each:

| Method | Test NDCG@5 |
| --- | ---: |
| Conditional neighbours | 0.584141 |
| Rating-count popularity | 0.489307 |
| Anton's updated rating model | 0.380903 |
| Smoothed training mean rating | 0.336564 |

The comparator is the pinned [`rating_model.score_candidates`](experiments/vendor/anton_6e85958/rating_model.py) implementation, which predicts ratings on a 1-4 scale. It is distinct from the older mean/max-similarity recommender in the same vendor directory.

The [matched benchmark artifacts](artifacts/experiments/app-model-comparison-20261119-v1) contain the fitted models, prepared inputs, predictions, and frozen source. They are separate from the 9,021-film deployment model. The [rank-blend experiment](experiments/comparisons/app-model-ensemble-20261119-v1/REPORT.md) used another cohort and found no gain over conditional neighbours alone. Compare methods within each experiment; catalogue, cohort, and onboarding differences prevent direct comparisons between their absolute scores.

The benchmark report provides replay commands. In addition to its prepared inputs, training currently expects `artifacts/app-comparison/anton-content-index.joblib` and its matching `.manifest.json`. On a fresh workspace, build that cache first with `anton_adapter.build_content_index` or restore the recorded pair: the runner checks the manifest before reaching the cache-building call. A replay of an existing cohort checks reproducibility; it is not a new independent test.

## Historical matrix-factorisation baseline

The following results and commands describe the earlier MF implementation. They use MovieLens IDs and half-star ratings; the active app instead uses TMDB IDs and five-point verdicts.

On 23 October 2026, the pipeline was run locally on 1,500,603 training ratings from 10,000 users, with 9,021 eligible movies. Validation and test each used 500 different users with five onboarding ratings. The saved checkpoint is `artifacts/mf16/model.pt`; the selected epoch was 6, with fold-in regularization 1. The full test report is `artifacts/mf16/test.json`.

| Method | Test NDCG@5 | Catalogue coverage@5 |
| --- | ---: | ---: |
| Matrix factorisation with onboarding | 0.1328 | 2.90% |
| Regularized rating-bias baseline | 0.0619 | 0.067% |
| Rating-count popularity | 0.3721 | 0.078% |
| Trained movie prior without a personal vector | 0.0055 | 0.055% |

Onboarding improved this model over its movie-prior control, but it did not beat popularity. The inspected test group is now historical evidence. The first run recorded ten passing tests and verified catalogue search and recommendations; the current suite also covers the later experiments.

Saved artifacts are local and untracked. The commands below use new output paths for a replay; choose different names if those paths already exist. A separate `artifacts/diagnostic-cold-bias` run records an earlier initialization diagnostic and is not the recommended checkpoint.

### Prepare the baseline data

```sh
cinematch prepare --data-dir Dataset/ml-32m --output artifacts/replay-mf-data \
  --train-users 10000 --validation-users 500 --test-users 500 \
  --support-count 5 --min-item-ratings 10 --seed 42
```

Preparation scans the whole ratings file in chunks and samples **users**, retaining their histories. Training, validation, and test users are disjoint. The candidate catalogue contains movies with at least ten ratings from the training users. This restriction makes the first experiment manageable; it does not solve recommendation for new or obscure movies.

Each evaluation user contributes exactly five randomly selected onboarding ratings. Remaining eligible ratings are targets. Users with fewer than six eligible ratings are excluded and counted in the manifest. Item counts, eligibility, ID mappings, and global rating averages come from training data only. Unknown ratings remain unknown; no zero-filled dense user/movie matrix is created.

The output directory contains training arrays, separate validation and test profiles, a catalogue, and a manifest with user IDs, configuration, counts, and file checksums. Existing directories are never overwritten; use a new output path for another split. To sample all remaining users, pass `--train-users 0`. This changes the initial split; use the [full-user experiment runner](experiments/run_full_data.py) to preserve the established catalogue and evaluation groups. Full-data runs need more memory and time; preparation retains selected ratings in memory after the chunked scan.

### Train and select on validation data

```sh
cinematch train --data artifacts/replay-mf-data --output artifacts/replay-mf16 \
  --factors 16 --epochs 20 --batch-size 4096 --learning-rate 0.001 \
  --regularization 0.01 --fold-in-grid 1 5 20 --patience 3
```

The prediction is `global mean + user bias + movie bias + dot(user profile, movie profile)`.

User/movie biases are first initialized from a regularized bias fit on training ratings. Training then jointly updates biases and vectors to minimize mean squared error on **observed** ratings plus a per-rating L2 penalty on the participating user/movie vectors and biases. Adam performs the updates. The training regularization parameter applies to this specific loss definition; it is not interchangeable with penalties from other libraries.

After each epoch, the pipeline fits new-user profiles from the five validation onboarding ratings. It evaluates the supplied fold-in penalties and retains the epoch/penalty with highest validation NDCG@5 (lower RMSE breaks ties). Early stopping occurs after three epochs without improvement. Training never loads test profiles.

Fold-in minimizes the **sum** of squared onboarding errors plus L2 penalties on the new user's vector and bias. The default bias penalty is 5. These parameters are separate from the training penalty and should be tuned on validation users. Strong regularization matters when there are only a few ratings.

Outputs include `model.pt`, `catalog.csv`, `config.json`, `history.json`, and `validation.json`. The checkpoint includes ID mappings, parameters, the selected fold-in penalty, versions, and the fingerprint of the prepared dataset. The best checkpoint may come from an earlier epoch than the final one.

To compare configurations, keep the same prepared data and use distinct run directories. For example:

```sh
cinematch train --data artifacts/replay-mf-data --output artifacts/replay-mf32 --factors 32
```

Compare `validation.json` across runs, including three controls: the separate rating-bias baseline, a rating-count popularity ranking, and the trained model's own movie prior without a personal taste vector. A high score accompanied by very low catalogue coverage can reflect recommending the same well-known films to everyone. These comparisons motivated the later neighbour-model experiments.

### Evaluate the baseline

After selecting a run using validation results:

```sh
cinematch evaluate --model artifacts/replay-mf16/model.pt --data artifacts/replay-mf-data \
  --output artifacts/replay-mf16/test.json
```

This compares the selected model with the three controls above. All use the same candidate catalogue and watched-item exclusions. Bias-based methods estimate a user intercept from the onboarding ratings; that intercept changes rating predictions but not ranking. The popularity control ranks by training rating count and has no meaningful star-rating RMSE. The report includes NDCG@5, Recall@5, Hit Rate@5, catalogue coverage, macro RMSE where applicable, and paired user-bootstrap intervals for the NDCG differences.

- A held-out rating of at least four stars counts as relevant.
- Ranking scores are unclipped; watched/onboarding movies are excluded. Ties use ascending movie ID.
- Users without relevant targets are excluded from ranking averages only and counted in the report.
- RMSE clips predicted ratings to 0.5–5 and gives each user equal weight.
- Unrated movies have **unknown relevance**. These metrics measure recovery of observed likes, not real-world satisfaction.
- This is retrospective reconstruction, not future prediction. Random disclosed ratings do not simulate self-selected favourites perfectly.
- After using test results to change a model, reserve fresh test users for a final claim. Do not repeatedly tune against the test report.

The eligible catalogue omits movies with weak training support. Record that limitation when reporting results. Report files cannot silently overwrite previous evaluations.

MovieLens also contains some TV/miniseries entries. Its provided metadata has no reliable media-type field, so this implementation does not guarantee feature-film-only results. Explicitly exclude verified non-movie IDs if the product requires that restriction.

### Search and score with the historical CLI

First find eligible MovieLens IDs:

```sh
cinematch search --model artifacts/mf16/model.pt --query 'Toy Story'
```

Supply actual ratings (the following IDs/ratings are illustrative; check your model's catalogue):

```sh
cinematch recommend --model artifacts/mf16/model.pt \
  --rating 1=4.5 --rating 356=5 --rating 296=3 \
  --rating 318=5 --rating 593=2 --top-k 5
```

`--rating` may be repeated for any number of known movies. Supply half-star ratings from 0.5 through 5. Duplicate or unsupported movie IDs are rejected with an explanation. Add `--exclude 50 260` to exclude additional watched films. Omit ratings for a non-personalized movie-prior list. If fewer than five eligible unseen movies remain, the command returns those available.

The result contains movie IDs, titles, genres, and raw ranking scores. Scores are not probabilities or guaranteed star predictions. Genres are display metadata, not model inputs.

To use the historical MF model from Python, load `cinematch.recommend.Recommender` once with the checkpoint path and call `recommend([(movie_id, rating), ...])`. Pass the current profile on each call. A user ID from MovieLens is not required. The model does not persist app profiles or provide an API server.
