# From NPB and KBO to MLB

A screening board, and why it shows no prices

This project asks which domestic records warrant MLB review and whether the available data can support a first-contract estimate. The panel contains 85,000+ player seasons. Award comparisons supported the domestic tiers, an age-curve check resolved selected ranking inversions, and changing screening inputs left contract inputs unchanged. More complex WAR translation models did not establish a dependable gain. No contract display was adopted.

## Status

Final and frozen in November 2026, with data through the 2025 season. No further updates.

## Read the work

- [Live screening board](https://asia-mlb-scouting-report.bonny-joy-3923.chatgpt.site/)
- [Paper](docs/final_paper.pdf)
- [Research summary](docs/summary.pdf)
- [Poster](docs/poster.pdf) ([PNG](docs/poster.png))

## Results

| Finding | Result | Label |
| --- | --- | --- |
| Domestic tiers | 63 of 64 award cases agreed. | EVIDENCE |
| Age curve | 81 of 83 inversions resolved. Okamoto moved from rank 27 to 3 in the age-only check. | EVIDENCE |
| Three-season window | Hitters moved from 0.624 to 0.630 in average precision, without a paired interval. Pitchers changed by -0.045 (95% interval -0.178 to +0.071), which includes zero. | POLICY |
| Baserunning | Hitter acquisition screening penalizes running below the comparison-group median and adds zero credit above it. | POLICY |
| Input separation | Screen changes preserved contract inputs. The negative control detected a deliberate change. | EVIDENCE |
| MLB translation | Complex models did not establish a dependable improvement. The existing pitcher recipe had a slightly lower time-ordered MAE than the constant median. | |
| Contract pricing | 62 usable guarantees and 21 later cases. Contract estimates were withheld. | |
| Released board | 707 candidates and 48 flagged for review. The board shows no prices. | POLICY |

## Pricing

Several method-family point errors were lower than the median benchmark. Some comparable designs had higher raw coverage than random. No pricing display passed the adoption standard.

The study had 62 usable guarantees. The total-guarantee holdout had 21 later contracts. The median interval width was 4.5 times the point estimate at 80% nominal coverage and more than 8 times the point estimate at 90%.

Approaches studied:

- Direct regression on log total guarantee
- Direct regression on total guarantee in dollars
- Log term and annual value models, multiplied
- Dollar-scale term and annual value models, multiplied
- Historical Asian-transfer comparable ranges
- Historical Asian-transfer coarse price bands
- Empirical prediction intervals for the total guarantee

## How results were judged

The study tested performance on later cases where available and used the one standard error rule to prefer simpler models. Paired intervals compared methods on the same cases. EVIDENCE marks support from a specific check. POLICY marks a design choice. Rows without a label report model evaluations.

## Data access

1point02.jp, used with permission for non commercial research. Source exports are not included. Obtain your own permissions before using provider data. See [DATA.md](DATA.md) for the data and access boundaries.

## Reproducing the v14 board

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the processed inputs, command, and checksum comparison.

## Repository layout

- `docs/`: paper, research summary, and poster.
- `facts/`: frozen fact register and status definitions.
- `workspace/`: data preparation, historical research, and release code.
- `release_assets/`: archived static inputs for the v14 rebuild.

## Rights

Copyright 2026 Dowon Kim. All rights reserved. No license is granted to reuse the code or documents.

1point02.jp, used with permission for non commercial research. Raw data are not included.

Independent student research. Not affiliated with any club or agency.
