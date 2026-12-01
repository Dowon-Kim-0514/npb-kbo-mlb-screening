# Workspace

Research code, archived by stage. These scripts document how each result was produced. Only [`rebuild_v14.py`](../rebuild_v14.py) at the repository root was re-executed for the final reproducibility check; the stage scripts need inputs that are not included and are kept for inspection. Each folder has its own README with inputs and outputs.

| Folder | Purpose |
| --- | --- |
| [`pipeline/`](pipeline) | Source inventory, league integration, domestic tiering and QA. |
| [`analysis_work/`](analysis_work) | Dataset profiling and cross-league candidate search. |
| [`transition_work/`](transition_work) | NPB and KBO to MLB transfer mapping. |
| [`scripts/`](scripts) | Age patch, transfer lists and contract record preparation. |
| [`workbook_work/`](workbook_work) | Acquisition and contract model iterations, audits and review workbooks. |
| [`outputs/okamoto_tatsumi_diagnosis_20261002/`](outputs/okamoto_tatsumi_diagnosis_20261002) | Score decomposition behind the age review. |
| [`outputs/aging_curve_research_20261002/`](outputs/aging_curve_research_20261002) | Fitted MLB age curve and inversion recheck. |
| [`outputs/category_weighting_research_20261003/`](outputs/category_weighting_research_20261003) | Category weight alternatives and award agreement. |
| [`outputs/split_acquisition_contract_research_20261005/`](outputs/split_acquisition_contract_research_20261005) | Screen and contract separation; total-guarantee models. |
| [`outputs/window_career_research_20261009/`](outputs/window_career_research_20261009) | Three-season window and remaining-career study. |
| [`outputs/inversion_test_redesign_20261011/`](outputs/inversion_test_redesign_20261011) | Fixed-pair ranking check. |
| [`outputs/baserunning_separation_20261013/`](outputs/baserunning_separation_20261013) | Baserunning variants and input independence proof. |
| [`outputs/comparable_deals_research_20261103/`](outputs/comparable_deals_research_20261103) | Comparable-contract ranges and price bands. |
| [`release_20261103/`](release_20261103) | v14 release builder and bundle validation. |

The timeline that connects these stages is in [docs/RESEARCH_LOG.md](../docs/RESEARCH_LOG.md).
