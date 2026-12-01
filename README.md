# From NPB and KBO to MLB

### A screening board, and why it shows no prices

[![Status: final](https://img.shields.io/badge/status-final%2C%20frozen-black)](#status)
[![Data through 2025](https://img.shields.io/badge/data-through%202025-black)](#data)
[![Live board](https://img.shields.io/badge/live-screening%20board-black)](https://asia-mlb-scouting-report.bonny-joy-3923.chatgpt.site/)
[![Paper](https://img.shields.io/badge/paper-12%20pages-black)](docs/final_paper.pdf)
[![Rights](https://img.shields.io/badge/rights-all%20rights%20reserved-black)](#data-rights-and-acknowledgments)
[![checks](https://github.com/Dowon-Kim-0514/npb-kbo-mlb-screening/actions/workflows/checks.yml/badge.svg)](https://github.com/Dowon-Kim-0514/npb-kbo-mlb-screening/actions/workflows/checks.yml)
[![Version](https://img.shields.io/badge/version-1.0.0-black)](#status)

An independent research project on players in Japan's Nippon Professional Baseball (NPB) and Korea's KBO League. It set out to answer two questions an MLB club faces with these players: whose domestic record justifies a closer look, and what his first MLB contract will cost. The first question produced a working screening board of 707 candidates. The second did not produce a number worth publishing, and the repository documents why in the same detail as what worked.

<p align="center">
  <img src="docs/figures/board_header.png" width="88%" alt="Header of the released screening board">
</p>

| Read | Format |
| --- | --- |
| [Live screening board](https://asia-mlb-scouting-report.bonny-joy-3923.chatgpt.site/) | Interactive website, 707 candidates |
| [Full paper](docs/final_paper.pdf) | 12 pages, with related work, methods, results and references |
| [Research summary](docs/summary.pdf) | 2 pages |
| [Poster](docs/poster.pdf) ([PNG](docs/poster.png)) | 1 page |
| [Research log](docs/RESEARCH_LOG.md) | How the project changed from July to November 2026 |
| [Data dictionary](docs/DATA_DICTIONARY.md) | Every input column the release builder reads |

## Contents

1. [At a glance](#at-a-glance)
2. [Why this is hard](#why-this-is-hard)
3. [Data](#data)
4. [How results were judged](#how-results-were-judged)
5. [The screening board](#the-screening-board)
6. [Translation to MLB WAR](#translation-to-mlb-war)
7. [Pricing: why the board shows no prices](#pricing-why-the-board-shows-no-prices)
8. [Results that did not survive stronger checks](#results-that-did-not-survive-stronger-checks)
9. [Defects found and fixed](#defects-found-and-fixed)
10. [Working with practitioner feedback](#working-with-practitioner-feedback)
11. [Limitations](#limitations)
12. [Practical takeaways](#practical-takeaways)
13. [Pipeline](#pipeline)
14. [Try it without the data](#try-it-without-the-data)
15. [Reproducing the v14 board](#reproducing-the-v14-board)
16. [Methods and tools](#methods-and-tools)
17. [Repository structure](#repository-structure)
18. [Data availability](#data-availability)
19. [Citation](#citation)
20. [Data, rights and acknowledgments](#data-rights-and-acknowledgments)

## At a glance

| Question | Answer | Basis |
| --- | --- | --- |
| Which players merit MLB review? | A ranked board of 707 candidates, 48 flagged for review. | The age curve and the input checks are EVIDENCE. The window, the baserunning rule and the review cut are POLICY. |
| Do NPB and KBO numbers translate to MLB WAR better than a simple rule? | No dependable improvement was found. | The simple baseline was kept for all 4 targets. |
| What will the first MLB contract be? | Not answerable with this data. No price is shown. | 62 usable contracts, 21 of them in the later test period. |

The most useful finding is a method one. Several results that looked like improvements on one slice of the data failed a later, stricter test, so every component on the board carries a label saying whether a test supports it.

<a id="status"></a>
This is version 1.0.0, final and frozen in November 2026, with data through the 2025 season. No further updates are planned.

## Why this is hard

Only a small number of players move from NPB or the KBO League to MLB, and they are not a random sample: clubs pursue the players they already like. We found no peer-reviewed study that translates NPB or KBO statistics into MLB performance. The closest is Albright (2004), and later estimates come from analysts working with a few dozen players at most (Davenport, 2009; Rosenblum, 2025).

Contracts are harder still. Since 2018, an MLB club that signs a posted NPB player pays the Japanese club 20% of the first $25 million guaranteed, 17.5% of the next $25 million and 15% above $50 million (MLB.com, n.d.-a). Players under 25, or with fewer than six seasons in a foreign professional league, are held to international bonus pool limits, so their amounts are set largely by rule. Public forecasts also miss: MLB Trade Rumors projected 8 years and $180 million for Munetaka Murakami, who signed for 2 years and $34 million (Adams et al., 2025; MLB.com, 2025).

## Data

<p align="center">
  <img src="docs/figures/fig1_sample_funnel.svg" width="80%" alt="Sample construction from player seasons to usable training cases">
</p>

The panel combines NPB, KBO and MLB player seasons from 1993 through 2025, with coverage that varies by league. It is large, and the part that matters for prediction is small:

| Stage | Count |
| --- | ---: |
| Player seasons (one row per player, season and role) | 85,000+ |
| Confirmed NPB or KBO transfers to MLB | 118 |
| Developed domestically | 89 |
| Historical training sample | 76 (66 NPB, 10 KBO) |
| Complete three-year target window | 68 |
| Usable role-specific outcome target | 22 hitters, 46 pitchers |

A complete target window means that enough calendar time has passed since the move. A usable target means the outcome could be measured. Passing one check does not imply passing the other.

All performance data come from [1point02.jp](https://1point02.jp/), used with permission for non commercial research. No raw or player-level data are included in this repository. See [DATA.md](DATA.md).

## How results were judged

Every scoring component carries one of two labels.

| Label | Meaning |
| --- | --- |
| EVIDENCE | An empirical test supports the component, within the limits of that test. |
| POLICY | The component is a design choice made for review. No test shows that it improves prediction. |

The tests themselves follow a few rules.

- Models and rules were chosen on earlier cases and tested on later ones, because a random split flatters a model that will meet future players (Roberts et al., 2017).
- Among models within one standard error of the best cross-validated error, the simplest was kept (Hastie et al., 2009). Selecting on the same results used to judge a model makes it look better than it is (Varma & Simon, 2006).
- Competing methods were compared on the same bootstrap resamples, so each 95% interval describes their difference (Efron & Tibshirani, 1993). An interval that contains zero means the data cannot tell the methods apart.
- Ranking checks used player pairs fixed before any alternative was scored, so a better score could not come from changing who was compared.
- Contract matching was compared with deals drawn at random from the same pool. Matching that does no better than chance adds no information.
- Ranking quality was measured with average precision, which summarizes how early the true positives appear in a ranked list (Davis & Goadrich, 2006).

## The screening board

### How a score is built

```
screen score = (0.7 x domestic screen percentile + 0.3 x elite-trait score)
               x league factor x age factor x evidence reliability
```

| Component | Label | What it does |
| --- | --- | --- |
| Age curve | EVIDENCE | MLB player fixed-effects curve with a shared shape; peak at age 26. |
| Three-season window | POLICY | Weights of 43.24%, 32.43% and 24.32%, newest to oldest, adjusted for playing time, with shrinkage for short histories. |
| Baserunning rule | POLICY | Hitters below the comparison-group median are penalized; running above it earns no credit. |
| Screen blend | POLICY | 0.7 times the domestic screen percentile plus 0.3 times the elite-trait score. |
| League factors | POLICY | NPB 1.0; KBO 0.9. |
| Evidence reliability | POLICY | Scales the screen by the amount of playing evidence behind it. |
| Recommended subset | POLICY | 48 candidates meet the review rules, which include veteran and prospect review. |
| Input separation | EVIDENCE | Screen changes leave contract inputs byte-identical, and a negative control detects contamination. |

Domestic tier and domestic score on the board describe the 2025 season only, while rank reflects the multi-season screen. A player can therefore rank high with a modest 2025 tier.

### Age curve (EVIDENCE)

The board began with a ranking that practitioners who evaluate players for a living questioned: Okamoto, the more productive hitter, ranked well below Tatsumi. Decomposing both scores traced the gap to the age factor, which had been set by hand.

<p align="center">
  <img src="docs/figures/fig2_age_curve.svg" width="85%" alt="Hand-set age factors compared with the fitted MLB age curve">
</p>

The replacement is a curve fitted on MLB player seasons with player fixed effects, which estimate the age pattern after removing stable differences between players. Between ages 29 and 30, the old multiplier fell by 8.89% and the fitted curve falls by 1.14%. The change resolved 81 of 83 selected inversions in which a small age gap had outweighed a large production gap, and in the age-only comparison Okamoto moved from rank 27 to 3. The fitted peak at 26 sits at the early end of published estimates and matches the estimate obtained when seasons lost to players leaving the league are imputed (Nguyen & Matthews, 2022).

### Three-season window (POLICY)

Practitioners who evaluate players for a living requested a multi year window of about three seasons, with the most recent season weighted most heavily. The board weights seasons 43.24%, 32.43% and 24.32%, newest to oldest, before adjusting for playing time. These weights lean slightly more on the latest season than the 5/4/3 scheme of the Marcel projection system (Tango, 2004). Okamoto's 2025 covered 69 games, compared with 118 to 143 games per season from 2018 to 2024, and under the window that partial season carries 27.07% of his evaluation.

On a ranking check with 3,550 player pairs fixed in advance, the window alone had a time-aligned inversion rate of 10.25%. The single-season structure it replaced had 12.48% and ranked 8 of 8 structures tested. Predictive accuracy was measured separately, and the two roles must be read together:

| Role | Change in average precision | Transferred players | Reading |
| --- | --- | ---: | --- |
| Hitters | 0.624 to 0.630 | 5 | No paired interval was computed, so this is not evidence of a change. |
| Pitchers | -0.045 (95% interval -0.178 to +0.071) | 11 | The interval includes zero, and the change is not an improvement. |

### Baserunning (POLICY)

Baserunning drove a large share of the remaining disagreements: giving both hitters in a flagged pair the same running score resolved 146 of 226 inversions. Every running variant tested produced a paired difference in average precision whose interval included zero, so the data could not choose among them. The decision went to the practitioners, and the adopted rule records their preference.

### How the two players moved

<p align="center">
  <img src="docs/figures/fig3_rank_paths.svg" width="85%" alt="Rank paths for Okamoto and Tatsumi across model stages">
</p>

The age change rests on a test. The window and the running rule rest on stated review preferences, and Tatsumi's fall to 39 at the final stage comes from the baserunning rule.

### Released board

The released board (v14) ranks 707 candidates and flags 48 for review. No player in the top 30 is 35 or older; the oldest is 32. Every contract field reads "Not enough evidence to price." Candidates are those as of the end of the 2025 season. Murakami and Okamoto, both on the board, signed MLB contracts in the 2025-26 offseason (MLB.com, 2025, 2026). The board was built afterward, so their placement is not evidence that the screen predicts transfers.

Review statuses, as implemented in [`rebuild_v14.py`](rebuild_v14.py), are all POLICY:

| Status | Rule |
| --- | --- |
| Age unverified | Acquisition age is unknown. |
| Veteran review | Age 35 or older. |
| Prospect watch | Younger than 24, or fewer than 3 seasons of evidence. |
| Recommended | Passes every review condition in the builder, including a screen score of at least 60. |
| Watchlist | Everyone else. |

## Translation to MLB WAR

Complex models did not establish a dependable improvement. Model selection kept the simple single-feature baseline for all 4 targets: hitter run creation, hitter cumulative wins above replacement (WAR), pitcher fielding-independent performance and pitcher cumulative WAR.

One early result looked like an exception. With incomplete ages, a quadratic age term cut the mean absolute error (MAE) of hitter WAR from 3.059 to 2.424. Once ages were recovered for the whole transfer training sample, the selected hitter model was back at 3.059, and no alternative beat the baseline under the one standard error rule.

A later recheck compared the existing WAR recipe with a constant median:

| Target | Validation design | Players | Existing recipe MAE | Constant median MAE |
| --- | --- | ---: | ---: | ---: |
| Hitters | Random nested | 22 | 4.518 | 3.897 |
| Pitchers | Time-ordered | 27 | 3.116 | 3.150 |

The rows use different designs and cannot be compared across roles. Projected MLB WAR therefore appears on the board as a secondary column, and the board does not sort on it.

## Pricing: why the board shows no prices

> Several method-family point errors were lower than the median benchmark. Some comparable designs had higher raw coverage than random. No pricing display passed the adoption standard.

The contract sample has 62 usable first MLB guarantees, and the time-ordered holdout for the total-guarantee model has 21. A contract counted only with a documented guarantee and a verified pre-transfer feature row. Missing or undocumented guarantees, international amateur bonus pool signings and conditional MLB salaries were excluded, and posting fees were not part of the target.

| Approach | Main result | Median dollar error | Adopted |
| --- | --- | ---: | --- |
| Direct regression on log total guarantee | Log MAE 0.962 | $10.9M | No |
| Direct regression on total guarantee in dollars | Log MAE 1.016 | $18.2M | No |
| Log term and annual value models, multiplied | Log MAE 0.962 | $10.9M | No |
| Dollar-scale term and annual value models, multiplied | Log MAE 0.953 | $17.2M | No |
| Historical Asian-transfer comparable ranges | 24 variants; no locked display rule passed | n/a | No |
| Historical Asian-transfer coarse price bands | Later accuracy 33.3% matched vs 46.4% random | n/a | No |
| Empirical prediction intervals for the total guarantee | Median width 4.5 times the point estimate at 80% coverage | n/a | No |

The median benchmark has a log MAE of 1.145 and a median dollar error of $8.5M on the same holdout.

### A mixed result for the best model

On the later holdout the total-guarantee model had a log MAE of 0.962 against 1.145 for the constant median, but the paired interval for that difference included zero. Its median absolute dollar error was worse, $10.9M against $8.5M, while its mean absolute dollar error was lower, with an interval entirely below zero. A lower mean with a higher median usually means smaller misses on a few large contracts and larger misses on typical ones.

| Sample | Measure | n | Model minus benchmark | 95% paired interval | Includes zero |
| --- | --- | ---: | ---: | ---: | --- |
| Development | Log MAE | 41 | -0.294 | -0.507 to -0.080 | No |
| Development | Mean dollar error | 41 | -$5.2M | -$9.0M to -$2.1M | No |
| Later holdout | Log MAE | 21 | -0.183 | -0.416 to 0.044 | Yes |
| Later holdout | Mean dollar error | 21 | -$3.9M | -$8.3M to -$0.5M | No |

### Comparable deals and price bands

<p align="center">
  <img src="docs/figures/fig4_price_bands.svg" width="80%" alt="Coarse price band accuracy before and after 2018">
</p>

Matching each player to the most similar past transfers was the route that avoids modeling. The pre-specified three-deal rule contained the actual contract in 50% of 40 deals, against 52% for deals drawn at random. A coarse three-band version scored 68.2% against 48.9% for random comparables before 2018, then 33.3% against 46.4% on 18 later signings. Calibrated prediction intervals were too wide to use: 4.5 times the point estimate at 80% coverage and more than 8 times at 90%.

Murakami's contract shows the difficulty. He signed for $34 million over 2 years, well below the $100M-plus projections floated early in that offseason (Karasawa, 2026). Those were public estimates, and the board was built after the signing, so the case is an illustration only.

## Results that did not survive stronger checks

| Earlier result | Outcome of the stronger check |
| --- | --- |
| Quadratic age adjustment for hitter WAR | The improvement disappeared once ages were complete. |
| Reduced baserunning weights | Lower running weights did better in development and worse on later cases. |
| Total-guarantee model | Later log point error stayed lower, but its paired interval included zero, and median dollar error was higher. |
| Coarse price bands | The development advantage over random comparables did not carry into the later period. |
| Earlier contract recipes | They looked better than the median benchmark under random cross-validation and lost that edge under time-ordered evaluation. |

Sample size is the common thread. With 22 usable hitters, 5 transferred hitters in the window evaluation and 21 later contracts, almost any change can look better on one slice of the data.

## Defects found and fixed

| Defect | Size | What it would have done | Fix |
| --- | --- | --- | --- |
| Missing NPB ages | 24,551 integration rows | Age-sensitive comparisons would have depended on which ages happened to be recorded. | Ages recovered for the transfer training sample. |
| KBO hitters dropped by a cohort filter | 3,232 seasons, 6 later transfers | The test population was missing a league's hitters. | Restored, which changed the test population. |
| Contract model reading stale WAR | Pipeline input | Contract features came from an older pipeline state. | Input synchronized and checked. |
| Missing values treated as zero | Unmatched records | An unmatched player could look like zero production. | Missing targets stay unavailable, and the board shows them as unavailable. |
| Weights fitted on the full sample | Category weighting study | Players later used for evaluation had influenced the weights. | Weights refitted on development players only. |

## Working with practitioner feedback

Practitioners who evaluate players for a living reviewed earlier versions of the board and asked about age weighting, a multi-season window, handling older players and the role of baserunning. Each request led to a change: the age factors became a fitted curve, the screen moved to a recency-weighted window, older-player review became an explicit rule, and the running rule followed their stated preference once the predictive comparisons could not settle it. Where a test supported a change, the change is labeled EVIDENCE. Where a change rests on their stated criteria, it is labeled POLICY and reported as their preference.

## Limitations

- The samples are small: 5 transferred hitters and 11 transferred pitchers in the window evaluation, usable targets for 22 hitters and 46 pitchers, and 21 contracts in the pricing holdout.
- Every transfer sample is selected, because only players who attract MLB interest move.
- Average precision is best read against its chance level, the share of positives in the evaluation set (Saito & Rehmsmeier, 2015). The archived results do not record that share, so the values above support comparisons between structures only.
- POLICY components shape most of the ranking. The tests support narrower parts of the board: the domestic tiers, the age curve and the separation of inputs.
- Remaining career length was not modeled, because follow-up time and a defensible mapping from domestic careers to MLB entry were both insufficient.
- The candidate list is a snapshot from the end of 2025, and some listed players had signed MLB contracts before the board was built.

The natural next question is pricing in the domestic MLB free agent market, which has far more contracts than the Asian posting market.

## Practical takeaways

For anyone evaluating NPB or KBO players with public data, the project points to four working rules.

1. Use a screen like this one as a review queue. It ranks candidates consistently and explains each rank, but it has not been shown to predict transfers, and it says nothing about price.
2. Treat any first-contract estimate built from a few dozen past signings as unreliable until it beats a constant median on later signings. None of the approaches here did that well enough to display.
3. Correct age effects with a curve fitted on MLB players. Replacing hand-set age penalties resolved 81 of the 83 selected inversions examined here.
4. Label every rule as tested or chosen. When the data cannot separate two rules, as with baserunning here, the choice belongs to the people using the board, and the label should say so.

## Pipeline

The research ran in this order. Each step lives in its own folder with a README; only the last step was re-executed for the final check.

| Step | What it does | Code |
| --- | --- | --- |
| 1 | Inventory the source files and integrate NPB, KBO and MLB player seasons | [`workspace/pipeline`](workspace/pipeline) (`inventory_sources.py`, `stage1_integration.py`) |
| 2 | Rank each league season into domestic tiers | [`workspace/pipeline`](workspace/pipeline) (`stage2_tiering.py`) |
| 3 | Map confirmed transfers from NPB and KBO to MLB | [`workspace/transition_work`](workspace/transition_work) (`build_transition_mapping.py`) |
| 4 | Patch NPB ages and assemble first-contract records | [`workspace/scripts`](workspace/scripts) |
| 5 | Build, audit and recheck the translation and acquisition models | [`workspace/workbook_work`](workspace/workbook_work) |
| 6 | Research stages from October and November (age curve, window, inversion test, baserunning, comparable deals) | [`workspace/outputs`](workspace/outputs) |
| 7 | Package the v14 board | [`workspace/release_20261103`](workspace/release_20261103), verified by [`rebuild_v14.py`](rebuild_v14.py) |

## Try it without the data

The licensed data cannot be shared, so the screening logic is also packaged in [`screening/`](screening) and runs on invented players. The formula, league factors and review rules are the ones in the release builder, and a test fails if they drift apart.

```sh
python -m pip install -r requirements-dev.txt
python demo.py          # synthetic board, 60 invented candidates
python -m pytest        # 23 tests: formula, ranking, review rules, docs
```

```
Synthetic board: 60 invented candidates (seed 7)

 rank                 name league  age  domestic  trait  score         status
    1 Synthetic player 027    NPB 28.9      79.0   95.1   77.4      Watchlist
    2 Synthetic player 005    NPB 26.1      87.8   50.0   73.5      Watchlist
    3 Synthetic player 039    NPB  NaN      89.8   22.7   65.7 Age unverified
    4 Synthetic player 046    NPB 33.6      67.5   86.5   64.6 Prospect watch
    5 Synthetic player 060    NPB 31.0      90.0   34.1   62.4      Watchlist
```

Every name and number in the demo is random. The demo uses a placeholder age curve, so its scores say nothing about real players and do not match the paper.

## Reproducing the v14 board

The release entry point rebuilds the archived v14 board from frozen processed inputs and checks every output file against the archived SHA-256 digests. The data are not included, so a rebuild needs your own authorized copy of the processed inputs.

```sh
python -m pip install -r requirements.txt
SCREENING_PROCESSED_INPUTS=../authorized-processed-inputs python rebuild_v14.py --output ../v14-rebuild
(cd ../v14-rebuild && shasum -a 256 -c ../npb-kbo-mlb-screening/v14_sha256.txt)
```

The check covers release packaging from processed inputs. It does not recreate provider exports or rerun upstream training. Details are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Methods and tools

| Area | Used here |
| --- | --- |
| Language and libraries | Python 3.12, pandas, NumPy; Node.js for archive serialization |
| Statistical methods | Player fixed-effects aging curve, recency-weighted windows with shrinkage, time-ordered validation, the one standard error rule, paired bootstrap intervals, average precision, conformal prediction intervals, nearest-neighbor comparables against random baselines |
| Verification | Frozen fact register, SHA-256 rebuild check, negative control for input separation, pytest, GitHub Actions |
| Outputs | Static website, 12-page paper, 2-page summary, poster |

## Repository structure

```
npb-kbo-mlb-screening/
├── README.md                  this overview
├── DATA.md                    data sources, credit and access limits
├── REPRODUCIBILITY.md         how the v14 rebuild is verified
├── CITATION.cff               citation metadata
├── docs/
│   ├── final_paper.pdf        full paper, 12 pages
│   ├── summary.pdf            research summary, 2 pages
│   ├── poster.pdf, poster.png one-page poster
│   ├── RESEARCH_LOG.md        stage-by-stage history of the project
│   ├── DATA_DICTIONARY.md     input columns used by the release builder
│   └── figures/               figures used in this README
├── facts/
│   ├── final_facts_v3e.json   frozen register behind every published number
│   └── README.md              status definitions
├── screening/                 packaged screen formula and review rules, plus synthetic data
├── demo.py                    runs the screen on invented players
├── tests/                     pytest suite (formula, rules, docs)
├── rebuild_v14.py             release entry point
├── rebuild_archive.mjs        archive serializer used by the entry point
├── repro_config.py, config.json  input locations
├── v14_sha256.txt             expected digests of the rebuilt files
├── release_assets/            archived static files of the v14 site
└── workspace/                 research code by stage (see workspace/README.md)
    ├── pipeline/, scripts/, transition_work/, workbook_work/, analysis_work/
    ├── outputs/<stage>_<date>/   one folder per research stage
    └── release_20261103/      v14 release builder
```

Every number in the paper, summary, poster and this README traces to an entry in [`facts/final_facts_v3e.json`](facts/final_facts_v3e.json).

## Data availability

The analysis uses player statistics from 1point02.jp under a permission limited to non commercial research, plus contract records that carry their own terms. Neither the raw data nor the player-level processed inputs can be redistributed, so none are included here or in the repository history. Researchers can request access from the provider directly. [DATA.md](DATA.md) lists the sources, [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) describes every column the release builder needs, and the synthetic generator produces a table with the screen columns for testing. The public website shows derived scores and ranks only.

## Citation

```bibtex
@misc{kim2026npbkbo,
  author       = {Kim, Dowon},
  title        = {From {NPB} and {KBO} to {MLB}: A Screening Board, and Why It Shows No Prices},
  year         = {2026},
  howpublished = {\url{https://github.com/Dowon-Kim-0514/npb-kbo-mlb-screening}},
  note         = {Independent student research, data through the 2025 season}
}
```

## Data, rights and acknowledgments

[1point02.jp](https://1point02.jp/), used with permission for non commercial research. Raw data are not included.

Copyright 2026 Dowon Kim. All rights reserved. No license is granted to reuse the code or documents. Independent student research. Not affiliated with any club or agency.

The author thanks the practitioners who evaluate players for a living and who gave feedback on earlier versions of the board.

## References

Adams, S., Franco, A., McDonald, D., & Dierkes, T. (2025, November 6). 2025-26 top 50 MLB free agents with predictions. *MLB Trade Rumors*. https://www.mlbtraderumors.com/2025/11/2025-26-top-50-mlb-free-agents-with-predictions

Albright, J. (2004). Should Sadaharu Oh be in Cooperstown? *SABR Baseball Research Journal*. https://sabr.org/journal/article/should-sadaharu-oh-be-in-cooperstown/

Davenport, C. (2009, February 26). Translation mambo: Japanese imports. *Baseball Prospectus*. https://www.baseballprospectus.com/news/article/8558/translation-mambo-japanese-imports/

Davis, J., & Goadrich, M. (2006). The relationship between precision-recall and ROC curves. In *Proceedings of the 23rd International Conference on Machine Learning* (pp. 233 to 240). https://doi.org/10.1145/1143844.1143874

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning* (2nd ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7

Karasawa, Y. (2026). Murakami, Imai, Okamoto sign MLB deals. *JapanBall*. https://japanball.com/japanese-baseball-news/npb-newsletter/murakami-imai-okamoto-sign-mlb-deals/

MLB.com. (n.d.-a). Japanese posting system. *MLB Glossary*. https://www.mlb.com/glossary/transactions/japanese-posting-system

MLB.com. (2025, December 21). Murakami questions: Why only a 2-year contract? More moves to come for White Sox? https://www.mlb.com/news/munetaka-murakami-white-sox-mark-feinsand

MLB.com. (2026). Japanese star Okamoto agrees to 4-year deal with Blue Jays. https://www.mlb.com/bluejays/news/kazuma-okamoto-blue-jays-deal

Nguyen, Q., & Matthews, G. J. (2022). Filling the gaps: A multiple imputation approach to estimating aging curves in baseball (arXiv:2210.02383). https://arxiv.org/abs/2210.02383

Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913 to 929. https://doi.org/10.1111/ecog.02881

Rosenblum, J. (2025, December 22). Creating a projection for Munetaka Murakami. *FanGraphs*. https://blogs.fangraphs.com/creating-a-projection-for-munetaka-murakami

Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432

Tango, T. (2004, March 10). The 2004 Marcels. https://tangotiger.net/archives/stud0346.shtml

Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, Article 91. https://doi.org/10.1186/1471-2105-7-91

The full reference list, including the remaining sources cited in the paper, is in [docs/final_paper.pdf](docs/final_paper.pdf).
