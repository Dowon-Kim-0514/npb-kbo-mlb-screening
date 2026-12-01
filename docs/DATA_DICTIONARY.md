# Data dictionary

The processed inputs that [`rebuild_v14.py`](../rebuild_v14.py) reads, described by column. No values are included. The column list is taken from the builder's code, so it is complete for the release check. The synthetic generator in [`screening/synthetic.py`](../screening/synthetic.py) produces a table with the screen columns and invented values; results on synthetic data do not match the paper.

## `screen_subjects.csv`

One row per candidate, window and screen variant. The builder keeps rows where `window` is `three_year`, `variant` is `S3` and `transfer` is false.

| Column | Meaning | Used for |
| --- | --- | --- |
| `key` | Candidate identifier | Join key and final tie-break |
| `name` | Player name | Display |
| `league` | `NPB` or `KBO` | League factor |
| `group` | Batting or pitching | Display role |
| `window` | Evaluation window, `single` or `three_year` | Row filter |
| `variant` | Baserunning screen variant, `S1` to `S3` or pitcher variants | Row filter |
| `transfer` | Whether the player already transferred | Row filter |
| `domestic` | Domestic screen percentile | Score, 0.7 weight, and second sort key |
| `trait` | Elite-trait score | Score, 0.3 weight |
| `age` | Acquisition age; missing means unverified | Review status |
| `age_factor` | Multiplier from the fitted MLB age curve | Score |
| `evidence` | Evidence reliability factor | Score and review status |
| `score` | Frozen screen score | Checked against the formula, then used for rank |
| `window_n` | Seasons in the window | Display |

The builder recomputes `(0.7 x domestic + 0.3 x trait) x league factor x age_factor x evidence` and stops if it differs from `score` by more than 1e-8.

## `candidate_metadata.csv`

| Column | Meaning | Used for |
| --- | --- | --- |
| `target_id` | Candidate identifier, matching `key` | Join key |
| `source_tier_percentile` | Domestic tier percentile | Review status (below 30) |
| `mlb_acquisition_trait_gate` | Whether the trait gate is passed | Review status |
| `farm_primary_proxy` | Whether the record is mainly minor league play | Review status (must be false) |
| `sample_reliability_score` | Sample reliability score | Review status (at least 45) |
| `evidence_seasons` | Seasons of usable evidence | Review status (at least 3) |

## `previous_display.json`

Display fields carried from the earlier board, keyed by `id`: `firstTeamTeam`, `position`, `age`, `performanceTier`, `domesticScore`, `sourceWar`, `predictedWar3yr` and `moveProfileScore`. The final public site no longer shows `sourceWar`.

## `archive_processed.json`

The processed historical archive behind the site's historical explorer. [`rebuild_archive.mjs`](../rebuild_archive.mjs) re-serializes it unchanged. Each record has `playerName`, `league`, `role`, `season`, `team`, `performanceTier`, `seasonLeagueFitScore`, `careerLeagueFitScore` and `careerSeasonsUsed`.

## Review statuses

| Status | Rule, checked in this order |
| --- | --- |
| Age unverified | `age` is missing. |
| Veteran review | `age` is 35 or older. |
| Prospect watch | `age` is below 24, or `evidence_seasons` is below 3. |
| Recommended | Age 24 to below 35, at least 3 evidence seasons, `source_tier_percentile` below 30, trait gate passed, not a farm proxy, `sample_reliability_score` at least 45, `evidence` at least 0.65 and `score` at least 60. |
| Watchlist | Everyone else. |

All thresholds are POLICY. [`tests/test_screening.py`](../tests/test_screening.py) checks that the packaged rules match the builder's source.
