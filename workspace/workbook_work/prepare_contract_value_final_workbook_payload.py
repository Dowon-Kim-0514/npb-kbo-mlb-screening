from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(".")
OUTPUT = PROJECT / "outputs" / "Model_2(contract_value_final)"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUTPUT / name, encoding="utf-8-sig", low_memory=False)


def records(frame: pd.DataFrame) -> list[dict[str, object]]:
    cleaned = frame.replace({np.nan: None})
    return cleaned.to_dict(orient="records")


def main() -> None:
    final_76 = read("contract_value_final_76.csv")
    ranking = read("contract_value_final_ranking.csv")
    cases = read("contract_value_final_case_studies.csv")
    metrics = read("method_a_b_comparison.csv")
    validation = read("contract_value_final_validation_checks.csv")
    deviations = read("contract_value_final_deviations.csv")
    tier_dist = read("contract_value_tier_distribution.csv")
    origin = read("candidate_origin_screen_audit.csv")
    position_rates = read("position_war_premium_reused.csv")
    preservation = read("source_preservation_manifest.csv")
    run_summary = json.loads((OUTPUT / "run_summary.json").read_text(encoding="utf-8"))

    historical_cols = [
        "player_name",
        "role",
        "source_league",
        "source_season",
        "league_fit_score",
        "league_fit_reliability",
        "predicted_war_3yr_lower_90",
        "predicted_war_3yr",
        "predicted_war_3yr_upper_90",
        "position_group_for_valuation",
        "position_dollar_per_war_usd",
        "contract_value_low_usd",
        "contract_value_range_midpoint_usd",
        "contract_value_point_usd",
        "contract_value_high_usd",
        "contract_value_tier",
        "actual_contract_total_guarantee_usd",
        "actual_contract_3yr_equivalent_usd",
        "contract_value_rank",
    ]
    ranking_cols = [
        "contract_value_rank",
        "source_player_name_in_tiering",
        "source_league",
        "source_role",
        "league_fit_score",
        "league_fit_reliability",
        "category_count_used",
        "predicted_war_3yr_lower_90",
        "predicted_war_3yr",
        "predicted_war_3yr_upper_90",
        "position_group_for_valuation",
        "position_dollar_per_war_usd",
        "contract_value_low_usd",
        "contract_value_range_midpoint_usd",
        "contract_value_point_usd",
        "contract_value_high_usd",
        "contract_value_tier",
        "origin_screen_confidence",
    ]
    case_cols = [
        "player_name",
        "role",
        "source_season",
        "predicted_war_3yr",
        "league_fit_score",
        "league_fit_reliability",
        "method_a_contract_value_low_usd",
        "method_a_contract_value_range_midpoint_usd",
        "method_a_contract_value_high_usd",
        "method_b_fit_factor",
        "method_b_contract_value_low_usd",
        "method_b_contract_value_range_midpoint_usd",
        "method_b_contract_value_high_usd",
        "actual_contract_total_guarantee_usd",
        "actual_contract_3yr_equivalent_usd",
        "case_study_note",
    ]
    metric_cols = [
        "method",
        "actual_contract_metric",
        "comparison_n",
        "actual_within_90pct_value_range_n",
        "actual_within_90pct_value_range_rate",
        "mae_usd",
        "median_absolute_error_usd",
        "rmse_usd",
        "spearman_rank_correlation",
        "mean_prediction_interval_width_usd",
        "selected_method",
        "selection_reason",
    ]

    payload = {
        "run_summary": run_summary,
        "historical_headers": historical_cols,
        "historical": records(final_76[historical_cols]),
        "ranking_headers": ranking_cols,
        "ranking": records(ranking[ranking_cols]),
        "case_headers": case_cols,
        "cases": records(cases[case_cols]),
        "metric_headers": metric_cols,
        "metrics": records(metrics[metric_cols]),
        "validation": records(validation),
        "deviations": records(deviations),
        "tier_distribution": records(tier_dist),
        "position_rates": records(
            position_rates[
                [
                    "position_group",
                    "eligible_contract_sample_n",
                    "sample_sufficient",
                    "applied_dollar_per_war_usd",
                    "position_premium_factor_vs_league_value",
                    "application_method",
                ]
            ]
        ),
        "origin_summary": records(
            origin.groupby(
                ["source_league", "player_origin_type", "ranking_eligible"],
                dropna=False,
            )
            .size()
            .rename("row_count")
            .reset_index()
        ),
        "preservation": records(
            preservation[["path", "sha256_before", "sha256_after", "unchanged"]]
        ),
    }
    (OUTPUT / "workbook_payload.json").write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
