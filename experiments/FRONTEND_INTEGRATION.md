# CineMatch frontend integration

The integration completed on **19 November 2026** connects Swipe, Search, onboarding and recommendations in `peter/CineMatch` to the conditional-neighbour model and a catalogue of **8,937 IMDb-verified TMDB movies**. The frozen training graph is unchanged. Portable Python and Swift checks passed; a full iOS build, device testing and authenticated backend writes were not validated. The exported legacy bridge also has a known identity collision described below.

## Active model and app flow

The selected artifact is [`cm-20261119-full-knn-conditional/model/model.npz`](../artifacts/experiments/cm-20261119-full-knn-conditional/model/model.npz): positive conditional neighbours, shrinkage 10 and 100 stored neighbours per movie. Its final-holdout NDCG@5 was **0.485361**, versus popularity's **0.380212** (27.66% relative improvement). These are historical-rating retrieval results, not measured improvements in app satisfaction or decision time. See the [campaign review](CAMPAIGN_REVIEW.md) and [frozen final result](final-results/cinematch-systematic-20261119.json).

| Export property | Recorded value |
| --- | --- |
| Model version | `cm-20261119-full-knn-conditional+tmdb-eba502308c73` |
| Graph | 9,021 MovieLens nodes; 902,100 directed edges |
| Eligible app movies | 8,937 unique TMDB IDs |
| Legacy bridge | 3,789 Letterboxd-to-TMDB mappings, including the unresolved collision below |
| JSON bundle size | 22,984,443 bytes |

The [export manifest](integration/ios_export_manifest.json) records the source NPZ SHA-256 `1b7a90f95036324bf87502032b662e846d955decee39d538bffe2eac4dbbf8ba` and bundle SHA-256 `a4bc91bd5796cbc04d9789657e9a6985202f421f6ff7caeafd8c2b2b64c89085`, plus verification and catalogue hashes. The frontend copy is in [`ml/conditional_knn/manifest.json`](../../peter/CineMatch/ml/conditional_knn/manifest.json); the [integration contract](../../peter/CineMatch/ml/conditional_knn/INTEGRATION.md) documents the bundle schema and fixtures.

The active screens use `container.swipe`, backed by the conditional model, shared catalogue and supported-opinion adapter:

```text
Swipe / Search / recommendation feedback
    -> stored numeric verdicts
    -> supported TMDB opinions
    -> on-device conditional ranking
    -> streaming filter and daily pick
    -> recommendations
```

[AppContainer](../../peter/CineMatch/CineMatch/App/AppContainer.swift) and [MainTabView](../../peter/CineMatch/CineMatch/App/MainTabView.swift) contain the wiring. Supabase supplies authentication, stored opinions and recommendation events; TMDB supplies posters and Danish streaming availability. Scoring is local, but recomputation reads opinions from Supabase, so the complete flow is not offline. The older `OnDeviceRecommender` and MF implementation remain historical alternatives rather than the active scorer.

The original selection campaign compared conditional neighbours with MF and popularity. The [later matched comparison](comparisons/app-model-comparison-20261119-v1/REPORT.md) refitted conditional neighbours and Anton's updated rating model on a shared 3,788-film catalogue, yielding NDCG@5 of 0.584141 and 0.380903 respectively. It did not replace or evaluate the unchanged production bundles under live app conditions.

## Scoring and rating contract

The [Swift scorer](../../peter/CineMatch/CineMatch/Core/ML/ConditionalNeighborRecommender.swift) implements [score_neighbors](campaign_neighbors.py):

```text
score[candidate] = sum(max(rating[seed] - 3, 0)
                       * stored_weight[seed, candidate])
```

| Verdict | Saved value | Model weight | Exclude as watched |
| --- | ---: | ---: | --- |
| Haven't seen | 0 | Not passed as a rating | No |
| Horrible | 1 | 0 | Yes |
| Bad | 2 | 0 | Yes |
| Neutral | 3 | 0 | Yes |
| Great | 4 | 1 | Yes |
| Fantastic | 5 | 2 | Yes |

All original graph positions and directed weights are retained, including zero-score candidates. If the complete score vector is zero, training rating counts replace it **before** watched exclusions. Eligibility and watched filters precede sorting by descending score, with original catalogue order breaking ties. The export preserves stored Float32 weights as JSON numbers; Python and Swift accumulate in Double with the same input order. Scores are ranking values, not predicted stars or match percentages.

The [recommendation service](../../peter/CineMatch/CineMatch/Core/Services/Local/ConditionalNeighborRecommendationService.swift) requires five supported positive ratings and returns 50 candidates. It uses numeric verdicts, preserving the distinction between Great and Fantastic. The older scorer's 25-like cap, mean/maximum combination, quality bonus and title deduplication are not part of this algorithm. The core scorer separately supports no-signal fallback.

The presentation layer selects a daily pick and ten results, expandable to twenty, and filters candidates by streaming service. A pool of 50 does not guarantee enough streaming matches. Requesting further candidates when that pool is exhausted remains a separate integration improvement. Displayed order can also differ from model order through daily-pick promotion.

## Movie identities and stored opinions

MovieLens IDs and positions identify internal graph nodes; TMDB IDs identify app-facing movies, opinions, posters and events. Catalogue membership and identity verification are separate: finding a film in MovieLens does not mean the selected model supports it.

The completed [TMDB verification report](integration/tmdb_verification_report.json) uses policy `tmdb-movie-matching-imdb-v2`. Of 9,021 graph entries, three lacked links and four belonged to duplicate-TMDB groups. The remaining 9,014 entries were checked live: 8,937 matched IMDb identity, 61 were unavailable, 15 had conflicting IMDb IDs and one lacked confirming evidence. No unresolved network failures remained in the exported report. Exclusions affect app eligibility without removing graph nodes. Verified TMDB identity does not establish Danish streaming availability.

New opinions and events use the existing `stars` TMDB namespace. The [supported-opinion adapter](../../peter/CineMatch/CineMatch/Core/Services/Local/SupportedCatalogueTasteSignalService.swift) translates legacy `swipe` and `search` Letterboxd records on read and selects the latest supported verdict per movie. Original records and timestamps are preserved; unresolved records remain available for later recovery. No bulk user migration was performed. Daily picks use `dailyPick.tmdb.knn.v1.<user>`; the one-time transition preserves answered-day/streak history without reusing old Letterboxd movie references.

**Known legacy collision:** the shipped bridge maps both Letterboxd **1001148** (*Missing*, 2023) and **1020663** (*The Missing*, 2023) to TMDB **768362** / MovieLens **282843**. These are distinct films. The [comparison data preparation](prepare_app_comparison.py) rejects 1020663 using runtime and plot evidence, but that correction has not been applied to the production exporter or bundle. Article-normalized title/year agreement is therefore insufficient for this legacy entry, even though the target MovieLens-to-TMDB identity is verified. See the [comparison data audit](comparisons/app-model-comparison-20261119-v1/data_audit.json) and [exported legacy mapping record](integration/legacy_mapping_verified.json). Correct the bridge before treating all 3,789 translations as reliable.

Historical verdict interpretation also depends on [`0006_neutral_verdict.sql`](../../peter/CineMatch/Supabase/migrations/0006_neutral_verdict.sql), which moves old Great=3 entries to Great=4. Its presence does not establish deployment. Existing half-star conversion rounds to verdicts; retaining fractional evidence would require the original numeric ratings. [Verdict](../../peter/CineMatch/CineMatch/Core/Models/Verdict.swift) and [TasteSignal](../../peter/CineMatch/CineMatch/Core/Models/TasteSignal.swift) define the current values.

### Historical identity audit

The earlier [identity audit](integration/identity_audit_summary.json) is a structural, **unverified** snapshot; its `live verification unperformed` status predates the completed sweep above. It examined the previous 8,000-film Letterboxd bundle:

| Historical mapping condition | Films |
| --- | ---: |
| Any MovieLens mapping | 5,700 |
| Unique mapping into the selected model | 3,347 |
| Of those, exact title/year | 3,275 |
| Of those, year-offset matches | 72 |
| Mapped to MovieLens but outside the model | 2,353 |
| No existing mapping | 2,300 |

Among the 2,300 unmapped films, [candidate generation](integration/identity_mapping_candidates.json) found 645 possible links into the model, 74 outside it, one ambiguous title/year key and 1,580 unmatched films. Those candidates were not accepted identities or measured recoveries of user opinions. The raw MovieLens catalogue had 87,585 entries, of which 87,461 had TMDB links; the selected model had 9,018 links representing 9,016 distinct TMDB IDs. These link counts must not be substituted for the final 8,937 verified movies.

The selected 9,021-film catalogue originally required at least ten ratings among 10,000 sampled training users. Full-data experiments retained it for comparability; see [data preparation](../src/cinematch/data.py) and [catalogue checks](campaign_common.py). Expanding it requires a separately trained and evaluated model.

## Verification and export prerequisites

Run verification/export from the ML repository with its dependencies installed and the recorded source files available:

- The exact selected NPZ, MovieLens `movies.csv` and `links.csv`.
- The sibling frontend at `../peter/CineMatch`, including its old `cinematch_model.json`, and `../extra_data/id_mapping.csv` for the legacy bridge.
- The verification cache/report under `experiments/integration/`. Live refresh requires `TMDB_READ_ACCESS_TOKEN` or `TMDB_API_KEY`, or the frontend's ignored `Secrets.plist`.

```sh
.venv/bin/python experiments/verify_tmdb_catalogue.py
.venv/bin/python experiments/export_conditional_ios.py
```

These commands refresh verification and write export artifacts; they are not required merely to inspect the submitted bundle. The default cache/report age limit is **seven days**, so the retained 19 November evidence cannot indefinitely support a new default export. `--cached-only` reclassifies fresh cached responses without credentials; expired or unresolved responses cannot produce a complete report. Authentication failures stop verification, and temporary request failures are not treated as missing films.

The exporter checks the exact selected-model checksum, source-file checksums, complete aligned verification rows, recent API timestamps, retained identity evidence and unique eligible TMDB IDs. It writes the production JSON, manifest and eight reference profiles without retraining or reading holdout profiles. The [verifier](verify_tmdb_catalogue.py), [exporter](export_conditional_ios.py) and [frontend contract](../../peter/CineMatch/ml/conditional_knn/INTEGRATION.md) describe the command options and test-only fixtures.

## Recorded validation and remaining work

The [19 November validation record](integration/frontend_validation.json) reports:

| Check | Result and boundary |
| --- | --- |
| Python repository suite | 73 passed, including verification and export checks |
| Portable Swift checks | 34 passed across seven suites, including eight production Python/Swift profiles; compiled actual scorer/services/view model/remote adapters with Supabase 2.55.3 |
| Backend schema read | Expected endpoints responded to zero-row requests; no user records returned |
| Full iOS build and device checks | Not performed; Xcode and iOS simulator SDK were unavailable during this validation |
| Authenticated writes and SQL constraints | Not tested or inspected |

The portable Swift runner is `python3 ml/conditional_knn/check_swift.py --with-supabase` from the frontend repository. Its passing result is not a full SwiftUI app build or a measured device-performance result.

Remaining integration work is to correct the known legacy collision, verify migration deployment and authenticated writes, build and test the complete app in Xcode, and measure device loading, memory and scoring. End-to-end checks should cover rating correction, restart/account changes, daily picks and streaming-filter exhaustion. A live evaluation must measure choice, decision time and enjoyment under users' own onboarding inputs; offline gains do not establish those outcomes.

Negative-feedback modelling is separate future work. The sample cosine graph's signed-weight variant reduced validation NDCG@5 from 0.463983 to 0.435832; 16 profiles produced negative but no positive candidate scores, leaving 80 top-five slots filled by zero-score catalogue-order ties. See the [signed experiment](records/cm-20261119-knn-signed.json) and [screening audit](campaigns/cinematch-systematic-20261119-screening-audit.json). This does not establish that dislikes are useless or that the result transfers to the full conditional graph. Any replacement needs validation-selected parameters and fresh confirmation evidence; the inspected final holdout must not become a tuning set.
