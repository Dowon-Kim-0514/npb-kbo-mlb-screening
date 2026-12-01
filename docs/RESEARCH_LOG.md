# Research log

How the project changed between July and November 2026. Dates come from the stage folders in [`workspace/`](../workspace). Every number here appears in the [fact register](../facts/final_facts_v3e.json) and in the [paper](final_paper.pdf).

## July: data collection and integration

The project started with public statistics for NPB, KBO and MLB, collected under permission from 1point02.jp for non commercial research. Integration produced a panel of 85,000+ player seasons from 1993 through 2025, one row per player, season and role. A domestic tier system ranked each league season; later it agreed with 63 of 64 award cases, with one disagreement in a KBO season (2023).

Code: [`workspace/pipeline`](../workspace/pipeline) (integration and tiering), [`workspace/analysis_work`](../workspace/analysis_work).

## August: who actually moved

Cross-league mapping identified 118 confirmed NPB or KBO transfers to MLB, of whom 89 developed domestically. The historical training sample settled at 76 players (66 NPB, 10 KBO), with usable outcome targets for 22 hitters and 46 pitchers.

The first serious defect appeared here: age was missing in 24,551 NPB integration rows. An age patch recovered ages for the transfer training sample.

Translation models built over the following weeks seemed to improve when a quadratic age term was added, cutting hitter WAR error from 3.059 to 2.424. Once ages were complete for all 76 players, the gain disappeared, and the simple baseline was kept for all 4 targets.

Code: [`workspace/transition_work`](../workspace/transition_work), [`workspace/scripts`](../workspace/scripts) (age patch and contract records).

## September: audits

An audit rebuild found that a cohort filter had dropped 3,232 KBO hitter seasons, including 6 players who later transferred. It also found that the contract model was reading WAR from an older pipeline state and that some missing values were being treated as zero. All three were fixed.

A generalization audit rechecked the WAR translation recipe against a constant median. The median won for hitters (3.897 against 4.518 MAE). The recipe was slightly ahead for pitchers on a time-ordered split (3.116 against 3.150).

Late in the month, practitioners who evaluate players for a living reviewed the board. Their sharpest question was why Okamoto ranked well below Tatsumi.

Code: [`workspace/workbook_work`](../workspace/workbook_work).

## October: rebuilding the screen

| Date | Stage | What changed |
| --- | --- | --- |
| Oct 2 | [Okamoto and Tatsumi diagnosis](../workspace/outputs/okamoto_tatsumi_diagnosis_20261002) | Score decomposition traced the gap to the hand-set age factor. |
| Oct 2 | [Aging curve](../workspace/outputs/aging_curve_research_20261002) | A fitted MLB player fixed-effects curve replaced the hand-set factors. The 29 to 30 step fell from 8.89% to 1.14%, and 81 of 83 inversions resolved. Okamoto moved from 27 to 3 in the age-only check. |
| Oct 3 | [Category weighting](../workspace/outputs/category_weighting_research_20261003) | Tested reweighting the screen's categories. A later review found that development weights had been fitted on the full sample, and the separation study refitted them on development players only. |
| Oct 5 | [Screen and contract split](../workspace/outputs/split_acquisition_contract_research_20261005) | Separated the acquisition screen from the contract model. The total-guarantee model on 62 usable contracts and a 21-contract holdout gave a mixed result, and prices were withheld. |
| Oct 8 | Practitioner request | A multi year window of about three seasons, with the most recent season weighted most heavily. |
| Oct 9 | [Three-season window](../workspace/outputs/window_career_research_20261009) | Adopted weights of 43.24%, 32.43% and 24.32% with playing-time adjustment and shrinkage (POLICY). Remaining career length was studied and not built. |
| Oct 11 | [Inversion test redesign](../workspace/outputs/inversion_test_redesign_20261011) | The old ranking check was misspecified. The new one fixed 3,550 player pairs in advance; the window had a 10.25% inversion rate against 12.48% for the single-season structure, which ranked 8 of 8. Equalizing baserunning resolved 146 of 226 hitter inversions. |
| Oct 13 | [Baserunning separation](../workspace/outputs/baserunning_separation_20261013) | Every running variant's interval included zero, so the choice went to the practitioners, who approved a penalty below the group median with no credit above in early November (POLICY). Screen changes were shown to leave contract inputs byte-identical, with a negative control. |

## November: release, pricing attempts, and the final package

| Date | Stage | What changed |
| --- | --- | --- |
| Nov 3 | [Release v14](../workspace/release_20261103) | 707 candidates, 48 flagged for review, Okamoto 3rd, Tatsumi 39th, no player 35 or older in the top 30. Every contract field reads "Not enough evidence to price." |
| Nov 3 | [Comparable deals](../workspace/outputs/comparable_deals_research_20261103) | 24 comparable-contract variants. The pre-specified three-deal rule covered the actual contract in 50% of deals against 52% for random deals. Coarse bands led before 2018 (68.2% against 48.9%) and trailed afterward (33.3% against 46.4% on 18 signings). No range could be defended for any candidate. |
| Nov 13 | Reproducibility package | The v14 board was rebuilt from frozen processed inputs, and every output matched the archived SHA-256 digests. |
| Nov 30 | Final package | Every published number was frozen in the fact register. The website gained an About page and a timing note, and a copied source column was removed. The paper, summary, poster and this repository were written from the register. |

## What the log shows

Five apparent improvements did not survive stronger checks: the quadratic age term, reduced baserunning weights, the total-guarantee model, coarse price bands and earlier contract recipes. Each looked better on one slice of the data and lost its edge on later cases or complete data. The same pattern explains why the board shows no prices.
