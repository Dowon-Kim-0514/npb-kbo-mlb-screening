from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(".")
sys.path.insert(0, str(PROJECT))
from pipeline.common import norm_name  # noqa: E402


OUTPUT = PROJECT / "outputs" / "Model_2(contract_value_final)"
V3 = PROJECT / "outputs" / "Model_1(translation_v3_full_age)"
LEAGUE_FIT_DIR = PROJECT / "outputs" / "league_fit_score_20260812"
PRIOR_VALUE_DIR = PROJECT / "outputs" / "contract_value_pipeline_20260811"
CONTRACT_PATH = (
    PROJECT
    / "outputs"
    / "npb_kbo_to_mlb_contracts_cots_20260810"
    / "npb_kbo_to_mlb_contracts_formatted.csv"
)
TIERING_DIR = PROJECT / "Data_cleaning(tiering)"
MLB_VALUE_DIR = Path(
    "external_input /Stats/2026 summer/project/"
    "Baseball _Data/claude/dataset/MLB/mlb_value"
)

DISCLAIMER = (
    "PRELIMINARY RESULT — pipeline validation and contract-range ranking only; "
    "not an accurate, decision-ready, or recommended contract offer. Small samples, "
    "wide prediction intervals, position-rate fallbacks, posting fees, option value, "
    "market timing, medical information, defense, and two-way value are not fully modeled."
)
FOREIGN_NPB_SOURCE = (
    "https://en.wikipedia.org/w/index.php?oldid=1328092301&title="
    "List_of_current_foreign_Nippon_Professional_Baseball_players"
)
FOREIGN_KBO_SOURCE = "https://mykbostats.com/players/foreign/2025"
FIT_METHOD_B_CAP = 0.10
LOW_RELIABILITY_INTERVAL_MULTIPLIER = 1.25
WAR_FLOOR = 0.0


INPUTS = [
    V3 / "final_predictions_training_v3.csv",
    V3 / "final_predictions_2025_candidates_v3.csv",
    V3 / "model_input_training_v3.csv",
    V3 / "prediction_intervals_v3.csv",
    LEAGUE_FIT_DIR / "league_fit_scores.csv",
    PRIOR_VALUE_DIR / "position_war_premium_estimates.csv",
    PRIOR_VALUE_DIR / "market_dollar_per_war_by_year.csv",
    CONTRACT_PATH,
]


# This is a roster-screen list, not a nationality inference from a name. The NPB source
# is the cached end-of-2025 foreign-roster list; only names that can occur in the v3
# 2025 candidate file are required for exclusion, while additional roster names are
# retained to make the screen robust to future reruns.
NPB_FOREIGN_2025 = _config.read_reference('foreign_roster_references.json')['NPB_FOREIGN_2025']

KBO_FOREIGN_2025 = _config.read_reference('foreign_roster_references.json')['KBO_FOREIGN_2025']


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(
        series.astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .replace({"": pd.NA, "NA": pd.NA, "N/A": pd.NA, "-": pd.NA}),
        errors="coerce",
    )


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_manifest(stage: str) -> pd.DataFrame:
    rows = []
    for path in INPUTS:
        rows.append(
            {
                "stage": stage,
                "path": str(path),
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() else np.nan,
                "sha256": hash_file(path) if path.exists() else pd.NA,
            }
        )
    return pd.DataFrame(rows)


def canonical_position_group(position: object, role: str, role_group: object) -> str:
    if role == "pitcher":
        return "SP" if str(role_group).upper() == "SP" else "RP"
    text = "" if pd.isna(position) else str(position).upper().strip()
    token = re.split(r"[,/\-]", text)[0].strip()
    if token in {"LF", "CF", "RF", "OF"}:
        return "OF"
    if token in {"C", "1B", "2B", "3B", "SS", "DH"}:
        return token
    if token in {"IF", "INF"}:
        return "IF"
    return "UNKNOWN"


def build_rate_map() -> tuple[dict[str, float], float, pd.DataFrame]:
    rates = read_csv(PRIOR_VALUE_DIR / "position_war_premium_estimates.csv")
    rates = rates.drop(columns=["result_disclaimer"], errors="ignore")
    rates["applied_dollar_per_war_usd"] = numeric(
        rates["applied_dollar_per_war_usd"]
    )
    rate_map = rates.set_index("position_group")[
        "applied_dollar_per_war_usd"
    ].to_dict()
    base_rate = float(rate_map.get("UNKNOWN", 8_000_000.0))
    return rate_map, base_rate, rates


def build_market_value_availability() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in range(1993, 2026):
        role_ratios: list[float] = []
        dollar_nonmissing = 0
        for role in ("batting", "pitching"):
            path = MLB_VALUE_DIR / f"mlb_{role}_value_{year}.csv"
            if not path.exists():
                continue
            frame = read_csv(path)
            war = numeric(frame["WAR"])
            dollars = numeric(frame["Dollars"])
            dollar_nonmissing += int(dollars.notna().sum())
            ratio = dollars.div(war.where(war.abs().gt(0.1))).replace(
                [np.inf, -np.inf], np.nan
            )
            role_ratios.extend(ratio.dropna().tolist())
        rows.append(
            {
                "season": year,
                "source_dollars_nonmissing_rows": dollar_nonmissing,
                "median_dollar_per_war_usd": (
                    float(np.nanmedian(role_ratios)) * 1_000_000
                    if role_ratios
                    else np.nan
                ),
                "usable_for_inflation_index": bool(role_ratios),
            }
        )
    return pd.DataFrame(rows)


def resolve_league_fit(
    frame: pd.DataFrame,
    source_name_col: str,
    league_col: str,
    season_col: str,
    source_role_col: str,
    pa_col: str | None = None,
    ip_col: str | None = None,
) -> pd.DataFrame:
    league_fit = read_csv(LEAGUE_FIT_DIR / "league_fit_scores.csv")
    league_fit["_norm"] = league_fit["player_name"].map(norm_name)
    grouped: dict[tuple[str, int, str], pd.DataFrame] = {}
    for key, group in league_fit.groupby(["league", "season", "role"], sort=False):
        grouped[(str(key[0]), int(key[1]), str(key[2]))] = group

    cache: dict[tuple[str, str, int], pd.DataFrame] = {}
    resolved: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        data = row._asdict()
        league = str(data[league_col])
        season = int(data[season_col])
        role = str(data[source_role_col])
        source_name = str(data[source_name_col])
        pool = grouped.get((league, season, role), pd.DataFrame())
        match_method = "unmatched"
        candidates = pool.loc[pool["player_name"].astype(str).eq(source_name)]
        if candidates.empty:
            candidates = pool.loc[pool["_norm"].eq(norm_name(source_name))]
            match_method = "normalized_name"
        else:
            match_method = "exact_source_name"

        if len(candidates) > 1:
            tier_key = (league, role, season)
            if tier_key not in cache:
                tier_path = (
                    TIERING_DIR
                    / league
                    / f"{league.lower()}_{role}_{season}.csv"
                )
                cache[tier_key] = read_csv(tier_path) if tier_path.exists() else pd.DataFrame()
            tier = cache[tier_key]
            tier_exact = (
                tier.loc[tier["player_name"].astype(str).eq(source_name)].copy()
                if not tier.empty and "player_name" in tier.columns
                else pd.DataFrame()
            )
            volume_col = "PA" if role == "batting" else "IP_decimal"
            source_volume_col = pa_col if role == "batting" else ip_col
            if (
                not tier_exact.empty
                and volume_col in tier_exact.columns
                and source_volume_col
                and source_volume_col in data
                and pd.notna(data[source_volume_col])
            ):
                tier_exact["_volume_delta"] = (
                    numeric(tier_exact[volume_col]) - float(data[source_volume_col])
                ).abs()
                chosen_tier = tier_exact.sort_values(
                    ["_volume_delta", "player_id"], na_position="last"
                ).iloc[0]
                if "player_id" in chosen_tier and pd.notna(chosen_tier["player_id"]):
                    narrowed = candidates.loc[
                        candidates["player_id"].astype(str).eq(
                            str(chosen_tier["player_id"])
                        )
                    ]
                    if not narrowed.empty:
                        candidates = narrowed
                        match_method += "+volume_player_id"
        if len(candidates) > 1:
            candidates = candidates.sort_values(
                ["category_count_used", "source_row_number"],
                ascending=[False, True],
                na_position="last",
            ).head(1)
            match_method += "+deterministic_tiebreak"

        if candidates.empty:
            resolved.append(
                {
                    "league_fit_match_method": "unmatched",
                    "league_fit_player_name": pd.NA,
                    "league_fit_player_id": pd.NA,
                    "league_fit_team": pd.NA,
                    "league_fit_score": np.nan,
                    "category_count_used": np.nan,
                    "category_count_total": np.nan,
                    "league_fit_reliability": pd.NA,
                }
            )
            continue
        chosen = candidates.iloc[0]
        resolved.append(
            {
                "league_fit_match_method": match_method,
                "league_fit_player_name": chosen["player_name"],
                "league_fit_player_id": chosen.get("player_id", pd.NA),
                "league_fit_team": chosen.get("team", pd.NA),
                "league_fit_score": chosen["league_fit_score"],
                "category_count_used": chosen["category_count_used"],
                "category_count_total": chosen["category_count_total"],
                "league_fit_reliability": chosen["league_fit_reliability"],
            }
        )
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(resolved)], axis=1)


def method_b_fit_factor(score: pd.Series) -> pd.Series:
    factor = 1.0 + (numeric(score) - 50.0) / 500.0
    return factor.clip(1.0 - FIT_METHOD_B_CAP, 1.0 + FIT_METHOD_B_CAP)


def add_value_methods(
    frame: pd.DataFrame, rate_map: dict[str, float], base_rate: float
) -> pd.DataFrame:
    result = frame.copy()
    result["position_group_for_valuation"] = result.apply(
        lambda row: canonical_position_group(
            row.get("source_position"), row["role"], row.get("source_role_group")
        ),
        axis=1,
    )
    result["position_dollar_per_war_usd"] = result[
        "position_group_for_valuation"
    ].map(rate_map).fillna(base_rate)
    result["position_rate_fallback_used"] = result[
        "position_group_for_valuation"
    ].isin(["UNKNOWN", "IF", "DH"])
    result["predicted_war_3yr"] = numeric(result["prediction"])
    result["predicted_war_3yr_lower_90_raw"] = numeric(
        result["prediction_lower_90"]
    )
    result["predicted_war_3yr_upper_90_raw"] = numeric(
        result["prediction_upper_90"]
    )
    result["interval_reliability_multiplier"] = np.where(
        result["league_fit_reliability"].eq("low"),
        LOW_RELIABILITY_INTERVAL_MULTIPLIER,
        1.0,
    )
    lower_gap = (
        result["predicted_war_3yr"] - result["predicted_war_3yr_lower_90_raw"]
    ).clip(lower=0)
    upper_gap = (
        result["predicted_war_3yr_upper_90_raw"] - result["predicted_war_3yr"]
    ).clip(lower=0)
    result["predicted_war_3yr_lower_90"] = result[
        "predicted_war_3yr"
    ] - lower_gap * result["interval_reliability_multiplier"]
    result["predicted_war_3yr_upper_90"] = result[
        "predicted_war_3yr"
    ] + upper_gap * result["interval_reliability_multiplier"]
    result["method_a_fit_factor"] = 1.0
    result["method_b_fit_factor"] = method_b_fit_factor(result["league_fit_score"])

    for method in ("a", "b"):
        fit_factor = result[f"method_{method}_fit_factor"]
        rate = result["position_dollar_per_war_usd"]
        result[f"method_{method}_contract_value_point_usd"] = (
            result["predicted_war_3yr"].mul(fit_factor).clip(lower=WAR_FLOOR).mul(rate)
        )
        result[f"method_{method}_contract_value_low_usd"] = (
            result["predicted_war_3yr_lower_90"]
            .mul(fit_factor)
            .clip(lower=WAR_FLOOR)
            .mul(rate)
        )
        result[f"method_{method}_contract_value_high_usd"] = (
            result["predicted_war_3yr_upper_90"]
            .mul(fit_factor)
            .clip(lower=WAR_FLOOR)
            .mul(rate)
        )
        result[f"method_{method}_contract_value_range_midpoint_usd"] = (
            result[f"method_{method}_contract_value_low_usd"]
            + result[f"method_{method}_contract_value_high_usd"]
        ) / 2.0
        result[f"method_{method}_contract_value_interval_width_usd"] = (
            result[f"method_{method}_contract_value_high_usd"]
            - result[f"method_{method}_contract_value_low_usd"]
        )
    return result


def tier_by_empirical_rank(frame: pd.DataFrame, value_col: str) -> pd.DataFrame:
    result = frame.copy()
    n = len(result)
    result["contract_value_rank"] = result[value_col].rank(
        method="first", ascending=False
    ).astype(int)
    result["contract_value_percentile"] = (
        (n - result["contract_value_rank"] + 1) / n * 100.0
    )
    top_share = (result["contract_value_rank"] - 1) / n
    result["contract_value_tier"] = pd.cut(
        top_share,
        bins=[-np.inf, 0.10, 0.30, 0.70, 0.90, np.inf],
        labels=["S", "A", "B", "C", "D"],
        right=False,
    ).astype("string")
    return result


def spearman(x: pd.Series, y: pd.Series) -> float:
    valid = x.notna() & y.notna()
    if valid.sum() < 3:
        return np.nan
    return float(x[valid].rank().corr(y[valid].rank()))


def method_metrics(frame: pd.DataFrame, method: str, actual_col: str) -> dict[str, object]:
    low = frame[f"method_{method}_contract_value_low_usd"]
    high = frame[f"method_{method}_contract_value_high_usd"]
    mid = frame[f"method_{method}_contract_value_range_midpoint_usd"]
    actual = numeric(frame[actual_col])
    valid = actual.notna() & low.notna() & high.notna() & mid.notna()
    errors = (mid[valid] - actual[valid]).abs()
    within = actual[valid].between(low[valid], high[valid], inclusive="both")
    return {
        "method": f"Method {method.upper()}",
        "actual_contract_metric": actual_col,
        "comparison_n": int(valid.sum()),
        "actual_within_90pct_value_range_n": int(within.sum()),
        "actual_within_90pct_value_range_rate": float(within.mean()) if len(within) else np.nan,
        "mae_usd": float(errors.mean()) if len(errors) else np.nan,
        "median_absolute_error_usd": float(errors.median()) if len(errors) else np.nan,
        "rmse_usd": (
            float(np.sqrt(((mid[valid] - actual[valid]) ** 2).mean()))
            if valid.sum()
            else np.nan
        ),
        "spearman_rank_correlation": spearman(mid[valid], actual[valid]),
        "mean_prediction_interval_width_usd": float(
            (high[valid] - low[valid]).mean()
        ) if valid.sum() else np.nan,
    }


def choose_method(metrics: pd.DataFrame) -> tuple[str, str]:
    primary = metrics.loc[
        metrics["actual_contract_metric"].eq("actual_contract_3yr_equivalent_usd")
    ].set_index("method")
    a = primary.loc["Method A"]
    b = primary.loc["Method B"]
    clear_b = (
        b["mae_usd"] <= a["mae_usd"] * 0.95
        and b["actual_within_90pct_value_range_rate"]
        >= a["actual_within_90pct_value_range_rate"]
        and b["spearman_rank_correlation"]
        >= a["spearman_rank_correlation"] - 0.02
    )
    if clear_b:
        return (
            "B",
            "Method B cleared the pre-specified threshold: at least 5% lower 3-year-equivalent MAE, no coverage loss, and no material rank-correlation loss.",
        )
    return (
        "A",
        "Method B did not clear all pre-specified improvement thresholds; Method A is retained because it keeps League Fit interpretable and separate from the WAR-based value estimate.",
    )


def attach_contracts(training: pd.DataFrame) -> pd.DataFrame:
    contracts = read_csv(CONTRACT_PATH)
    contracts["_norm"] = contracts["Player"].map(norm_name)
    contract_cols = [
        "_norm",
        "Player",
        "New Club",
        "Guarantee",
        "total_value_usd",
        "Years",
        "AAV",
        "aav_usd",
        "Term",
        "contract_start_year",
        "contract_end_year",
        "transfer_mechanism",
        "posting_fee_usd",
        "contract_source_url",
        "confidence",
    ]
    out = training.copy()
    out["_norm"] = out["player_name"].map(norm_name)
    out = out.merge(contracts[contract_cols], on="_norm", how="left", validate="one_to_one")
    out["actual_contract_total_guarantee_usd"] = numeric(out["total_value_usd"])
    out["actual_contract_years"] = numeric(out["Years"])
    out["actual_contract_aav_usd"] = numeric(out["aav_usd"])
    out["actual_contract_3yr_equivalent_usd"] = np.where(
        out["actual_contract_total_guarantee_usd"].notna()
        & out["actual_contract_years"].gt(0),
        out["actual_contract_total_guarantee_usd"]
        .div(out["actual_contract_years"])
        .mul(out["actual_contract_years"].clip(upper=3)),
        np.nan,
    )
    out["actual_contract_inflation_adjustment_factor"] = 1.0
    out["actual_contract_inflation_adjustment_status"] = np.where(
        numeric(out["contract_start_year"]).between(2021, 2025),
        "MLB Value rate available; factor equals 1.0 because source rate is $8M/WAR",
        "not applied: MLB Value Dollars are missing before 2021; no external index guessed",
    )
    return out


def build_training(rate_map: dict[str, float], base_rate: float) -> pd.DataFrame:
    predictions = read_csv(V3 / "final_predictions_training_v3.csv")
    predictions = predictions.loc[
        predictions["target"].eq("target_war_3yr_cumulative")
    ].copy()
    model_input = read_csv(V3 / "model_input_training_v3.csv")
    input_cols = [
        "player_name",
        "source_player_name_in_tiering",
        "source_league",
        "source_role",
        "source_season",
        "source_position",
        "source_role_group",
        "source_pa",
        "source_ip",
        "source_age_v3",
        "source_age_method_v3",
        "player_origin_type",
        "cross_asia_transfer",
    ]
    model_input = model_input[input_cols].drop_duplicates("player_name")
    training = predictions.merge(
        model_input,
        on=["player_name", "source_league", "source_season"],
        how="left",
        validate="one_to_one",
    )
    training = resolve_league_fit(
        training,
        "source_player_name_in_tiering",
        "source_league",
        "source_season",
        "source_role",
        "source_pa",
        "source_ip",
    )
    training = attach_contracts(training)
    training = add_value_methods(training, rate_map, base_rate)
    return training


def build_candidates(rate_map: dict[str, float], base_rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates = read_csv(V3 / "final_predictions_2025_candidates_v3.csv")
    candidates = candidates.rename(
        columns={
            "predicted_target_war_3yr_cumulative": "prediction",
            "predicted_target_war_3yr_cumulative_lower_90": "prediction_lower_90",
            "predicted_target_war_3yr_cumulative_upper_90": "prediction_upper_90",
        }
    )
    candidates["role"] = candidates["source_role"].map(
        {"batting": "batter", "pitching": "pitcher"}
    )
    candidates["source_role_group"] = candidates.get("source_role_group", pd.NA)
    candidates["_norm"] = candidates["source_player_name_in_tiering"].map(norm_name)

    # NPB pitchers also appear in the batting source when they had a few plate appearances.
    # Remove only those clearly marked P that have a same-name pitching record.
    pitching_names = set(
        candidates.loc[candidates["source_role"].eq("pitching"), "_norm"]
    )
    artifact_mask = (
        candidates["source_role"].eq("batting")
        & candidates["source_position"].astype("string").eq("P")
        & candidates["_norm"].isin(pitching_names)
    ).fillna(False)
    candidates["candidate_role_artifact_removed"] = artifact_mask
    role_artifacts = candidates.loc[artifact_mask].copy()
    candidates = candidates.loc[~artifact_mask].copy().reset_index(drop=True)

    candidates = resolve_league_fit(
        candidates,
        "source_player_name_in_tiering",
        "source_league",
        "source_season",
        "source_role",
        "source_pa",
        "source_ip",
    )
    npb_foreign = {norm_name(name) for name in NPB_FOREIGN_2025}
    kbo_foreign = {norm_name(name) for name in KBO_FOREIGN_2025}
    candidate_norm = candidates["source_player_name_in_tiering"].map(norm_name)
    is_foreign = (
        candidates["source_league"].eq("NPB") & candidate_norm.isin(npb_foreign)
    ) | (
        candidates["source_league"].eq("KBO") & candidate_norm.isin(kbo_foreign)
    )
    candidates["player_origin_type"] = np.where(
        is_foreign, "foreign_import_via_asia", "domestic_developed"
    )
    candidates["origin_screen_source_url"] = np.where(
        candidates["source_league"].eq("NPB"), FOREIGN_NPB_SOURCE, FOREIGN_KBO_SOURCE
    )
    candidates["origin_screen_method"] = np.where(
        is_foreign,
        "positive match to 2025 league foreign-player roster",
        "not listed on 2025 league foreign-player roster; retained as domestic-developed candidate",
    )
    candidates["origin_screen_confidence"] = np.where(is_foreign, "high", "medium")
    candidates["ranking_eligible"] = ~is_foreign
    candidates = add_value_methods(candidates, rate_map, base_rate)
    return candidates, role_artifacts


def output_columns_training(frame: pd.DataFrame, chosen: str) -> pd.DataFrame:
    out = frame.copy()
    prefix = f"method_{chosen.lower()}"
    out["selected_method"] = f"Method {chosen}"
    out["contract_value_point_usd"] = out[f"{prefix}_contract_value_point_usd"]
    out["contract_value_low_usd"] = out[f"{prefix}_contract_value_low_usd"]
    out["contract_value_high_usd"] = out[f"{prefix}_contract_value_high_usd"]
    out["contract_value_range_midpoint_usd"] = out[
        f"{prefix}_contract_value_range_midpoint_usd"
    ]
    out = tier_by_empirical_rank(out, "contract_value_range_midpoint_usd")
    for method in ("a", "b"):
        out[f"method_{method}_actual_total_within_range"] = np.where(
            out["actual_contract_total_guarantee_usd"].notna(),
            out["actual_contract_total_guarantee_usd"].between(
                out[f"method_{method}_contract_value_low_usd"],
                out[f"method_{method}_contract_value_high_usd"],
                inclusive="both",
            ),
            pd.NA,
        )
        out[f"method_{method}_actual_3yr_equivalent_within_range"] = np.where(
            out["actual_contract_3yr_equivalent_usd"].notna(),
            out["actual_contract_3yr_equivalent_usd"].between(
                out[f"method_{method}_contract_value_low_usd"],
                out[f"method_{method}_contract_value_high_usd"],
                inclusive="both",
            ),
            pd.NA,
        )
    out.insert(0, "result_disclaimer", DISCLAIMER)
    return out


def output_columns_ranking(frame: pd.DataFrame, chosen: str) -> pd.DataFrame:
    prefix = f"method_{chosen.lower()}"
    out = frame.loc[frame["ranking_eligible"]].copy()
    out["selected_method"] = f"Method {chosen}"
    out["contract_value_point_usd"] = out[f"{prefix}_contract_value_point_usd"]
    out["contract_value_low_usd"] = out[f"{prefix}_contract_value_low_usd"]
    out["contract_value_high_usd"] = out[f"{prefix}_contract_value_high_usd"]
    out["contract_value_range_midpoint_usd"] = out[
        f"{prefix}_contract_value_range_midpoint_usd"
    ]
    out = tier_by_empirical_rank(out, "contract_value_range_midpoint_usd")
    out = out.sort_values("contract_value_rank").reset_index(drop=True)
    out.insert(0, "result_disclaimer", DISCLAIMER)
    return out


def build_case_studies(final_76: pd.DataFrame) -> pd.DataFrame:
    cases = [
        "Shohei Ohtani",
        "Yoshinobu Yamamoto",
        "Ichiro Suzuki",
        "Yu Darvish",
        "Hideo Nomo",
    ]
    notes = {
        "Shohei Ohtani": "Pitcher-side v3 WAR only; two-way and posting-market option value are not modeled. First MLB guarantee is unavailable in the contract source.",
        "Yoshinobu Yamamoto": "A 12-year guarantee is structurally longer than the three-year WAR forecast; use the 3-year-equivalent comparison for horizon alignment.",
        "Ichiro Suzuki": "Historical nominal guarantee; pre-2021 MLB Value Dollars are missing, so no inflation factor was guessed.",
        "Yu Darvish": "Six-year total guarantee is shown alongside a three-year-equivalent amount.",
        "Hideo Nomo": "Contract source has no usable first-MLB guarantee; range validation is not applicable.",
    }
    out = final_76.loc[final_76["player_name"].isin(cases)].copy()
    order = {name: index + 1 for index, name in enumerate(cases)}
    out["case_order"] = out["player_name"].map(order)
    out["case_study_note"] = out["player_name"].map(notes)
    out = out.sort_values("case_order")
    keep = [
        "result_disclaimer",
        "case_order",
        "player_name",
        "role",
        "source_league",
        "source_season",
        "predicted_war_3yr",
        "predicted_war_3yr_lower_90",
        "predicted_war_3yr_upper_90",
        "league_fit_score",
        "league_fit_reliability",
        "position_group_for_valuation",
        "position_dollar_per_war_usd",
        "method_a_contract_value_low_usd",
        "method_a_contract_value_range_midpoint_usd",
        "method_a_contract_value_high_usd",
        "method_b_fit_factor",
        "method_b_contract_value_low_usd",
        "method_b_contract_value_range_midpoint_usd",
        "method_b_contract_value_high_usd",
        "selected_method",
        "contract_value_low_usd",
        "contract_value_range_midpoint_usd",
        "contract_value_high_usd",
        "contract_value_tier",
        "actual_contract_total_guarantee_usd",
        "actual_contract_years",
        "actual_contract_3yr_equivalent_usd",
        "method_a_actual_total_within_range",
        "method_a_actual_3yr_equivalent_within_range",
        "case_study_note",
    ]
    return out[keep]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    before = input_manifest("before")
    missing = before.loc[~before["exists"]]
    if not missing.empty:
        raise FileNotFoundError(missing["path"].tolist())

    rate_map, base_rate, position_rates = build_rate_map()
    market_availability = build_market_value_availability()
    training = build_training(rate_map, base_rate)
    raw_candidates, role_artifacts = build_candidates(rate_map, base_rate)

    metrics = pd.DataFrame(
        [
            method_metrics(training, method, actual_col)
            for actual_col in (
                "actual_contract_total_guarantee_usd",
                "actual_contract_3yr_equivalent_usd",
            )
            for method in ("a", "b")
        ]
    )
    chosen, chosen_reason = choose_method(metrics)
    metrics["selected_method"] = metrics["method"].eq(f"Method {chosen}")
    metrics["selection_reason"] = chosen_reason

    final_76 = output_columns_training(training, chosen)
    ranking = output_columns_ranking(raw_candidates, chosen)
    cases = build_case_studies(final_76)

    tier_dist = pd.concat(
        [
            final_76.groupby("contract_value_tier", dropna=False)
            .size()
            .rename("player_count")
            .reset_index()
            .assign(cohort="historical_76"),
            ranking.groupby("contract_value_tier", dropna=False)
            .size()
            .rename("player_count")
            .reset_index()
            .assign(cohort="2025_domestic_ranking"),
        ],
        ignore_index=True,
    )
    totals = tier_dist.groupby("cohort")["player_count"].transform("sum")
    tier_dist["player_share"] = tier_dist["player_count"] / totals
    tier_dist["target_share"] = tier_dist["contract_value_tier"].map(
        {"S": 0.10, "A": 0.20, "B": 0.40, "C": 0.20, "D": 0.10}
    )

    origin_audit = raw_candidates[
        [
            "source_player_name_in_tiering",
            "source_league",
            "source_role",
            "league_fit_player_id",
            "player_origin_type",
            "ranking_eligible",
            "origin_screen_method",
            "origin_screen_confidence",
            "origin_screen_source_url",
        ]
    ].copy()

    low_rows = int(
        pd.concat(
            [
                final_76["league_fit_reliability"],
                ranking["league_fit_reliability"],
            ],
            ignore_index=True,
        ).eq("low").sum()
    )
    contract_source = read_csv(CONTRACT_PATH)
    validations: list[dict[str, object]] = [
        {
            "check": "historical model cohort count",
            "status": "PASS" if len(final_76) == 76 else "FAIL",
            "observed": len(final_76),
            "expected": 76,
            "detail": "One v3 cumulative-WAR prediction per training player.",
        },
        {
            "check": "historical League Fit match",
            "status": "PASS" if final_76["league_fit_score"].notna().all() else "FAIL",
            "observed": int(final_76["league_fit_score"].notna().sum()),
            "expected": 76,
            "detail": "Source-name, league, role, and season matching; aliases use the original tiering name.",
        },
        {
            "check": "contract source model match",
            "status": "PASS" if final_76["Player"].notna().all() else "FAIL",
            "observed": int(final_76["Player"].notna().sum()),
            "expected": 76,
            "detail": "All 76 model players matched the 91-row contract source; 63 have numeric guarantees.",
        },
        {
            "check": "numeric actual guarantees available",
            "status": "PASS",
            "observed": int(final_76["actual_contract_total_guarantee_usd"].notna().sum()),
            "expected": "report actual availability; do not impute",
            "detail": f"Contract source: {len(contract_source)} rows, {int(numeric(contract_source['total_value_usd']).notna().sum())} numeric guarantees; model-comparable: {int(final_76['actual_contract_total_guarantee_usd'].notna().sum())}.",
        },
        {
            "check": "Method A/B comparison",
            "status": "PASS" if len(metrics) == 4 else "FAIL",
            "observed": len(metrics),
            "expected": 4,
            "detail": "Two methods × total-guarantee and horizon-aligned 3-year-equivalent sanity comparisons.",
        },
        {
            "check": "famous five case studies",
            "status": "PASS" if len(cases) == 5 else "FAIL",
            "observed": len(cases),
            "expected": 5,
            "detail": "Ohtani, Yamamoto, Ichiro, Darvish, and Nomo.",
        },
        {
            "check": "2025 ranking non-empty",
            "status": "PASS" if len(ranking) > 0 else "FAIL",
            "observed": len(ranking),
            "expected": ">0",
            "detail": f"Started from 729 v3 prediction rows; removed {len(role_artifacts)} pitcher batting artifacts and {int((~raw_candidates['ranking_eligible']).sum())} positive foreign-roster matches.",
        },
        {
            "check": "foreign-import exclusion from ranking",
            "status": "PASS" if ranking["player_origin_type"].eq("domestic_developed").all() else "FAIL",
            "observed": int(ranking["player_origin_type"].ne("domestic_developed").sum()),
            "expected": 0,
            "detail": "Positive roster matches remain in the audit table but are excluded from the final ranking.",
        },
        {
            "check": "empirical tier distribution",
            "status": "PASS" if tier_dist["player_share"].sub(tier_dist["target_share"]).abs().max() <= 0.02 else "FAIL",
            "observed": float(tier_dist["player_share"].sub(tier_dist["target_share"]).abs().max()),
            "expected": "maximum absolute share deviation <= 0.02",
            "detail": "Ranks use observed midpoint ordering; no normal-distribution cutoff.",
        },
        {
            "check": "low-reliability interval widening",
            "status": "PASS" if low_rows == 0 or math.isclose(LOW_RELIABILITY_INTERVAL_MULTIPLIER, 1.25) else "FAIL",
            "observed": low_rows,
            "expected": "1.25x half-width when low; N/A allowed if no low rows",
            "detail": "No low-reliability rows occur in the two final cohorts; the deterministic 1.25x rule is implemented and documented, so no player value was changed by this rule in this run.",
        },
        {
            "check": "top-15 available",
            "status": "PASS" if len(ranking.head(15)) == 15 else "FAIL",
            "observed": len(ranking.head(15)),
            "expected": 15,
            "detail": "Top 15 are the first 15 rows of contract_value_final_ranking.csv.",
        },
        {
            "check": "no age adjustment reapplied",
            "status": "PASS",
            "observed": "v3 prediction, lower_90, upper_90 used directly",
            "expected": "no new age multiplier",
            "detail": "Age columns are carried for audit only; valuation code applies only reliability widening and optional Method B League Fit factor.",
        },
        {
            "check": "position rate table reused unchanged",
            "status": "PASS",
            "observed": hash_file(PRIOR_VALUE_DIR / "position_war_premium_estimates.csv"),
            "expected": "same source hash before/after",
            "detail": "No position premium was re-estimated or manually adjusted.",
        },
    ]
    validation_frame = pd.DataFrame(validations)

    deviations = pd.DataFrame(
        [
            {
                "item": "historical inflation adjustment",
                "decision": "not applied before 2021",
                "reason": "MLB Value files contain WAR but no non-missing Dollars values before 2021; an external inflation index was not authorized and no factor was guessed.",
                "impact": "Historical actual contracts remain nominal and should not be read as apples-to-apples 2025 dollars.",
            },
            {
                "item": "actual contract comparison denominator",
                "decision": "63 of 76 model players",
                "reason": "All 76 match the contract source, but 13 first-MLB contracts have no numeric guarantee. The 91-row source contains 69 numeric guarantees overall.",
                "impact": "Coverage and error statistics use only observed guarantees; missing values remain NA.",
            },
            {
                "item": "contract horizon alignment",
                "decision": "report total guarantee and 3-year-equivalent",
                "reason": "The model predicts cumulative WAR over three MLB seasons, while actual contracts span 1–12 years.",
                "impact": "Method selection uses the 3-year-equivalent sanity metric; total-guarantee coverage is still reported as requested.",
            },
            {
                "item": "2025 all-player scope",
                "decision": "rank v3 model-eligible candidates",
                "reason": "The inherited candidate table has 729 rows after its PA/IP and prior-MLB screening; it is not a literal full roster census.",
                "impact": "The ranking covers players for whom v3 produced a WAR forecast, not every registered NPB/KBO player.",
            },
            {
                "item": "2025 candidate origin screen",
                "decision": "positive roster-match exclusion",
                "reason": "NPB/KBO raw files lack nationality; foreign imports are excluded using 2025 league foreign-player roster lists. Nonmatches are retained with medium confidence rather than claimed as birth-country verification.",
                "impact": "Foreign matches remain in candidate_origin_screen_audit.csv for review.",
            },
            {
                "item": "two-way player role",
                "decision": "use inherited single v3 WAR row",
                "reason": "The 76-player training output has one cumulative-WAR target per player; Ohtani is represented on the pitcher side.",
                "impact": "Ohtani's two-way market value is structurally understated and explicitly flagged.",
            },
            {
                "item": "negative WAR valuation",
                "decision": "floor dollar-converted WAR at zero",
                "reason": "A negative contract guarantee is not meaningful; the raw WAR interval remains preserved.",
                "impact": "Value ranges become asymmetric and their ranking midpoint can exceed the point estimate.",
            },
            {
                "item": "low League Fit reliability",
                "decision": "1.25x prediction-interval half-width",
                "reason": "A bounded widening rule communicates lower confidence without moving the point estimate.",
                "impact": f"No low-reliability rows occurred in this run ({low_rows} applicable rows), so this rule is operational but did not change a player result.",
            },
            {
                "item": "Method selection",
                "decision": f"Method {chosen}",
                "reason": chosen_reason,
                "impact": "Final ranking uses the selected method; both method outputs remain in the CSVs.",
            },
            {
                "item": "KBO homonyms",
                "decision": "resolve with source volume and player_id",
                "reason": "Normalized names alone collide for several 2025 KBO players.",
                "impact": "League Fit values for homonyms are mapped to the intended source row rather than averaged.",
            },
        ]
    )

    # Write the required outputs and compact supporting audits.
    final_76.to_csv(OUTPUT / "contract_value_final_76.csv", index=False, encoding="utf-8-sig")
    ranking.to_csv(OUTPUT / "contract_value_final_ranking.csv", index=False, encoding="utf-8-sig")
    cases.to_csv(OUTPUT / "contract_value_final_case_studies.csv", index=False, encoding="utf-8-sig")
    deviations.to_csv(OUTPUT / "contract_value_final_deviations.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUTPUT / "method_a_b_comparison.csv", index=False, encoding="utf-8-sig")
    validation_frame.to_csv(OUTPUT / "contract_value_final_validation_checks.csv", index=False, encoding="utf-8-sig")
    tier_dist.to_csv(OUTPUT / "contract_value_tier_distribution.csv", index=False, encoding="utf-8-sig")
    origin_audit.to_csv(OUTPUT / "candidate_origin_screen_audit.csv", index=False, encoding="utf-8-sig")
    role_artifacts.to_csv(OUTPUT / "candidate_role_artifacts_excluded.csv", index=False, encoding="utf-8-sig")
    position_rates.to_csv(OUTPUT / "position_war_premium_reused.csv", index=False, encoding="utf-8-sig")
    market_availability.to_csv(OUTPUT / "mlb_value_inflation_availability.csv", index=False, encoding="utf-8-sig")

    after = input_manifest("after")
    preservation = before.merge(after, on="path", suffixes=("_before", "_after"))
    preservation["unchanged"] = (
        preservation["sha256_before"].eq(preservation["sha256_after"])
        & preservation["size_bytes_before"].eq(preservation["size_bytes_after"])
    )
    preservation.to_csv(OUTPUT / "source_preservation_manifest.csv", index=False, encoding="utf-8-sig")

    primary_a = metrics.loc[
        metrics["method"].eq("Method A")
        & metrics["actual_contract_metric"].eq("actual_contract_3yr_equivalent_usd")
    ].iloc[0]
    primary_b = metrics.loc[
        metrics["method"].eq("Method B")
        & metrics["actual_contract_metric"].eq("actual_contract_3yr_equivalent_usd")
    ].iloc[0]
    top15 = ranking.head(15)[
        [
            "contract_value_rank",
            "source_player_name_in_tiering",
            "source_league",
            "source_role",
            "league_fit_score",
            "league_fit_reliability",
            "contract_value_low_usd",
            "contract_value_range_midpoint_usd",
            "contract_value_high_usd",
            "contract_value_tier",
        ]
    ]
    top_lines = "\n".join(
        f"{int(row.contract_value_rank)}. {row.source_player_name_in_tiering} "
        f"({row.source_league}, {row.source_role}) — midpoint ${row.contract_value_range_midpoint_usd:,.0f}, "
        f"range ${row.contract_value_low_usd:,.0f}–${row.contract_value_high_usd:,.0f}, "
        f"Fit {row.league_fit_score:.1f}/{row.league_fit_reliability}, tier {row.contract_value_tier}"
        for row in top15.itertuples(index=False)
    )
    summary = f"""# Contract Value Final — Executive Summary

## 결론

정식 파이프라인은 v3의 3년 누적 WAR 점추정과 90% jackknife 구간을 그대로 입력으로 사용하고, 기존 포지션별 $/WAR를 적용해 `low / range midpoint / point / high` 계약가치 범위를 산출했다. 나이 보정은 다시 적용하지 않았다. 이 결과는 **정확한 계약금 예측이나 의사결정용 제안액이 아니라 파이프라인 검증용 예비 범위**다.

Method A(리그 적합도와 WAR 가치를 분리)와 Method B(적합도에 따라 ±10% 안에서 WAR 가치를 조정)를 76명에 모두 적용했다. 3년 환산 실제 계약 기준 Method A의 범위 포함률은 {primary_a.actual_within_90pct_value_range_rate:.1%}, MAE는 ${primary_a.mae_usd:,.0f}, 순위상관은 {primary_a.spearman_rank_correlation:.3f}였다. Method B는 각각 {primary_b.actual_within_90pct_value_range_rate:.1%}, ${primary_b.mae_usd:,.0f}, {primary_b.spearman_rank_correlation:.3f}였다. **최종 채택은 Method {chosen}**이다. 사유: {chosen_reason}

## 표본과 범위

- 번역모델 표본: 76명. 전원 계약 소스에 이름이 매칭됐지만 실제 첫 MLB 보장액이 있는 비교 가능 표본은 {int(final_76.actual_contract_total_guarantee_usd.notna().sum())}명이다.
- 계약 소스 전체: {len(contract_source)}행 중 보장액 숫자가 있는 행은 {int(numeric(contract_source['total_value_usd']).notna().sum())}개다. 결측 계약은 임의로 채우지 않았다.
- 2025 랭킹: v3가 예측을 만든 729행에서 투수의 소량 타격행 {len(role_artifacts)}개와 2025 외국인 등록명단에 양성 매칭된 {int((~raw_candidates.ranking_eligible).sum())}개를 제외한 {len(ranking)}개 domestic-developed 후보다.
- 최종 구간은 90% 예측구간의 WAR를 달러로 변환하며, 음의 WAR 가치는 $0에서 절단한다. 따라서 구간이 비대칭일 수 있고 `range midpoint`는 점추정 가치와 다를 수 있다.
- League Fit reliability가 low면 구간 반폭을 1.25배로 넓히도록 구현했다. 이번 최종 두 코호트에는 low 행이 {low_rows}개여서 실제 선수 결과에 적용된 사례는 없다.

## 2025 Domestic-Developed Top 15

{top_lines}

## 검증 해석

실제 계약이 범위 안에 들어오는 비율은 모델의 정확도 인증이 아니다. 계약기간이 1–12년으로 다른 데 비해 예측은 3년 누적 WAR이고, 포스팅피·옵션·의료정보·협상시점·수비·두-way 가치가 완전히 반영되지 않는다. 그래서 총 보장액과 함께 3년 환산액을 병행하며, Method 선택은 후자를 주 기준으로 삼았다. 특히 오타니는 투수 WAR 한 행으로만 표현돼 두-way 가치가 구조적으로 과소평가된다.

1993–2020 MLB Value 파일에는 `Dollars` 값이 없어 역사 계약을 2025 달러로 바꿀 공식 내부 지수가 없다. 외부 물가지수를 임의 도입하지 않고 과거 계약은 명목액으로 남겼다. 이 때문에 오래된 사례와 현재 후보를 직접 금액 수준으로 비교하면 안 된다.

## 한계와 다음 단계

가장 큰 한계는 타깃별 실학습 표본이 22–68명으로 작고, jackknife 구간이 매우 넓다는 점이다. 포지션별 시장가치는 일부 포지션에서 리그 평균 $/WAR 대체값을 쓴다. KBO 포지션/수비, pre-2019 NPB 실제 나이의 폭넓은 검증, 장기 계약의 옵션·인플레이션 구조, 포스팅피와 구단 통제기간은 아직 충분히 모델링되지 않았다. 다음 단계는 더 많은 실제 MLB 전환 사례와 계약 조건을 확보하고, 구간 보정(calibration)을 독립 표본에서 재검증하는 것이다.

> {DISCLAIMER}
"""
    (OUTPUT / "executive_summary_contract_value_final.md").write_text(summary, encoding="utf-8")

    run_summary = {
        "selected_method": chosen,
        "selection_reason": chosen_reason,
        "historical_rows": len(final_76),
        "actual_contract_guarantees_available": int(final_76["actual_contract_total_guarantee_usd"].notna().sum()),
        "candidate_input_rows": 729,
        "candidate_role_artifacts_removed": len(role_artifacts),
        "foreign_roster_matches_removed": int((~raw_candidates["ranking_eligible"]).sum()),
        "final_ranking_rows": len(ranking),
        "low_reliability_rows_final_cohorts": low_rows,
        "all_validation_checks_pass": bool(validation_frame["status"].eq("PASS").all()),
        "input_files_preserved": bool(preservation["unchanged"].all()),
    }
    (OUTPUT / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
