#!/usr/bin/env python3
"""Rebuild League Fit as a career-through-endpoint score and refresh comp outputs.

The 2025 acquisition universe remains fixed at 707 active NPB/KBO players.  This
script changes only the temporal scope of League Fit: season-level category
Z-scores remain league/year/role normalized, then are aggregated across every
available Asian-league season through the target endpoint.
"""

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
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


ROOT=_config.ROOT
FIT_SOURCE = ROOT / "outputs" / "league_fit_score_20260812" / "league_fit_scores.csv"
COMP_SOURCE = ROOT / "outputs" / "Model_2(contract_value_comp_based)"
TRANSLATION_SOURCE = ROOT / "outputs" / "Model_1(translation_v3_full_age)"
TIERING_SOURCE = ROOT / "Data_cleaning(tiering)"

OUTPUT = ROOT / "outputs" / "league_fit_career_scope_20260822"
COMP_OUTPUT = ROOT / "outputs" / "Model_2(contract_value_comp_based_career_fit)"

METHODS = {
    "career_equal": "All available seasons receive equal weight.",
    "career_exp_half_life_3": (
        "All available seasons are retained; weights decay exponentially with a three-season half-life."
    ),
}

BATTER_CATEGORIES = [
    "contact_bat_to_ball",
    "plate_discipline",
    "power_impact",
    "fastball_adaptability",
    "secondary_pitch_adaptability",
    "batted_ball_quality",
    "baserunning_athleticism",
    "defense_positional_value",
    "overall_offensive_skill",
]
PITCHER_CATEGORIES = [
    "bat_miss_stuff",
    "command_zone_control",
    "arsenal_portability",
    "pitch_quality",
    "contact_management",
    "durability_role_capacity",
    "run_prevention_quality",
]

FINAL_CONFIG = {
    "k": 5,
    "aggregation": "distance_weighted",
    "distance_method": "euclidean_equal",
    "fit_approach": "X_exclude_fit",
    "era_mode": "plusminus_10",
    "weight_kernel": "inverse",
    "weighted_sd_multiplier": 2.0,
    "value_scale": "log_usd_interval",
}


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, **kwargs)


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def norm_name(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii").lower()
    if "," in text:
        last, first = text.split(",", 1)
        text = f"{first} {last}"
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text).split())


def norm_id(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return text[:-2] if text.endswith(".0") else text


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def percentile(values: pd.Series) -> pd.Series:
    values = numeric(values)
    valid = values.notna()
    n = int(valid.sum())
    out = pd.Series(np.nan, index=values.index, dtype=float)
    if n == 0:
        return out
    if n == 1:
        out.loc[valid] = 50.0
        return out
    ranks = values.loc[valid].rank(method="first", ascending=True)
    out.loc[valid] = (ranks - 1.0) / n * 100.0
    return out


def categories_for_role(role: str) -> list[str]:
    return BATTER_CATEGORIES if role == "batting" else PITCHER_CATEGORIES


def build_identity_keys(scores: pd.DataFrame) -> pd.DataFrame:
    """Use stable source IDs; link cross-league careers only for unambiguous full names."""
    scores = scores.copy()
    scores["normalized_name"] = scores["player_name"].map(norm_name)
    scores["normalized_player_id"] = scores["player_id"].map(norm_id)
    profile = (
        scores.groupby(["role", "normalized_name", "league"], dropna=False)
        .agg(id_count=("normalized_player_id", lambda s: s.replace("", np.nan).nunique()))
        .reset_index()
    )
    global_profile = profile.groupby(["role", "normalized_name"], dropna=False).agg(
        league_count=("league", "nunique"), max_ids_in_one_league=("id_count", "max")
    )
    eligible_global = set(
        global_profile[
            global_profile["league_count"].gt(1)
            & global_profile["max_ids_in_one_league"].le(1)
        ].index
    )

    keys: list[str] = []
    methods: list[str] = []
    for row in scores.itertuples(index=False):
        name_key = (str(row.role), str(row.normalized_name))
        if row.normalized_name and name_key in eligible_global:
            keys.append(f"cross|{row.role}|{row.normalized_name}")
            methods.append("exact_full_name_cross_league")
        elif row.normalized_player_id:
            keys.append(f"local|{row.league}|{row.role}|{row.normalized_player_id}")
            methods.append("league_source_player_id")
        else:
            keys.append(f"local_name|{row.league}|{row.role}|{row.normalized_name}")
            methods.append("league_full_name_fallback")
    scores["career_identity_key"] = keys
    scores["career_identity_link_method"] = methods
    return scores


def weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return np.nan
    return float(np.average(values[valid], weights=weights[valid]))


def method_weights(seasons: np.ndarray, endpoint: int, method: str) -> np.ndarray:
    seasons = seasons.astype(int)
    if method == "career_equal":
        base = np.ones(len(seasons), dtype=float)
    elif method == "career_exp_half_life_3":
        base = np.power(0.5, (endpoint - seasons) / 3.0)
    else:
        raise KeyError(method)
    # If a cross-league player has two rows in the same season, that season still
    # receives one season's total weight rather than being double counted.
    counts = pd.Series(seasons).map(pd.Series(seasons).value_counts()).to_numpy(float)
    return base / counts


def build_career_scores(scores: pd.DataFrame) -> pd.DataFrame:
    scores = build_identity_keys(scores)
    scores["_original_order"] = np.arange(len(scores))
    method_columns: dict[str, list[str]] = {
        method: [f"career_{method}_{cat}_z" for cat in BATTER_CATEGORIES + PITCHER_CATEGORIES]
        for method in METHODS
    }
    for columns in method_columns.values():
        for column in columns:
            scores[column] = np.nan
    for method in METHODS:
        scores[f"career_{method}_overall_z"] = np.nan
        scores[f"career_{method}_category_count_used"] = pd.Series(pd.NA, index=scores.index, dtype="Int64")
        scores[f"career_{method}_effective_seasons"] = np.nan
    scores["career_start_season"] = pd.Series(pd.NA, index=scores.index, dtype="Int64")
    scores["career_seasons_used"] = pd.Series(pd.NA, index=scores.index, dtype="Int64")

    for _, group in scores.groupby("career_identity_key", sort=False):
        group = group.sort_values(["season", "league", "source_row_number"])
        indices = group.index.to_numpy()
        seasons_all = numeric(group["season"]).astype(int).to_numpy()
        for position, row_index in enumerate(indices):
            endpoint = int(seasons_all[position])
            history_mask = seasons_all <= endpoint
            history_indices = indices[history_mask]
            history_seasons = seasons_all[history_mask]
            history = scores.loc[history_indices]
            available_season_mask = history[
                [f"league_fit_{cat}_z" for cat in categories_for_role(str(scores.at[row_index, "role"]))]
            ].notna().any(axis=1).to_numpy()
            usable_seasons = history_seasons[available_season_mask]
            scores.at[row_index, "career_start_season"] = int(usable_seasons.min()) if len(usable_seasons) else endpoint
            scores.at[row_index, "career_seasons_used"] = int(pd.Series(usable_seasons).nunique())

            categories = categories_for_role(str(scores.at[row_index, "role"]))
            for method in METHODS:
                weights = method_weights(history_seasons, endpoint, method)
                normalized_weights = weights / weights.sum() if weights.sum() > 0 else weights
                scores.at[row_index, f"career_{method}_effective_seasons"] = (
                    float(1.0 / np.square(normalized_weights).sum()) if np.square(normalized_weights).sum() > 0 else np.nan
                )
                category_values: list[float] = []
                for category in categories:
                    source_column = f"league_fit_{category}_z"
                    destination = f"career_{method}_{category}_z"
                    value = weighted_average(numeric(history[source_column]).to_numpy(float), weights)
                    scores.at[row_index, destination] = value
                    category_values.append(value)
                valid_categories = np.isfinite(np.asarray(category_values, dtype=float))
                scores.at[row_index, f"career_{method}_category_count_used"] = int(valid_categories.sum())
                scores.at[row_index, f"career_{method}_overall_z"] = (
                    float(np.nanmean(category_values)) if valid_categories.any() else np.nan
                )

    # Convert every career-through-endpoint Z value into an empirical percentile
    # within that endpoint's league/year/role pool, preserving the original score convention.
    group_keys = ["league", "season", "role"]
    for method in METHODS:
        overall_z = f"career_{method}_overall_z"
        score_col = f"career_{method}_score"
        scores[score_col] = scores.groupby(group_keys, group_keys=False)[overall_z].transform(percentile)
        for category in BATTER_CATEGORIES + PITCHER_CATEGORIES:
            z_col = f"career_{method}_{category}_z"
            if z_col not in scores:
                continue
            score_name = f"career_{method}_{category}_score"
            scores[score_name] = scores.groupby(group_keys, group_keys=False)[z_col].transform(percentile)

    scores = scores.sort_values("_original_order").drop(columns="_original_order").reset_index(drop=True)
    return scores


def target_role(value: object) -> str:
    text = str(value).lower()
    return "batting" if text in {"batter", "batting", "hitter"} else "pitching"


def attach_career_fit(targets: pd.DataFrame, career: pd.DataFrame, method: str) -> pd.DataFrame:
    targets = targets.copy()
    lookup = career.copy()
    lookup["_id"] = lookup["player_id"].map(norm_id)
    lookup["_role"] = lookup["role"].map(target_role)
    lookup["_season"] = numeric(lookup["season"]).astype("Int64")
    lookup["_league"] = lookup["league"].astype(str).str.upper()
    lookup = lookup.set_index(["_league", "_role", "_season", "_id"], drop=False)

    matched_rows = []
    for row in targets.itertuples(index=False):
        key = (
            str(getattr(row, "source_league")).upper(),
            target_role(getattr(row, "role")),
            int(getattr(row, "source_season")),
            norm_id(getattr(row, "league_fit_player_id")),
        )
        try:
            match = lookup.loc[key]
            if isinstance(match, pd.DataFrame):
                match = match.iloc[0]
        except KeyError:
            source_name = norm_name(getattr(row, "league_fit_player_name", getattr(row, "player_name")))
            candidates = career[
                career["league"].astype(str).str.upper().eq(key[0])
                & career["role"].map(target_role).eq(key[1])
                & numeric(career["season"]).eq(key[2])
                & career["player_name"].map(norm_name).eq(source_name)
            ]
            if candidates.empty:
                matched_rows.append(None)
                continue
            match = candidates.iloc[0]
        matched_rows.append(match)

    prefix = f"career_{method}"
    targets["season_only_league_fit_score"] = targets["league_fit_score"]
    targets["career_league_fit_score"] = [
        np.nan if match is None else match[f"{prefix}_score"] for match in matched_rows
    ]
    targets["league_fit_score"] = targets["career_league_fit_score"]
    targets["career_seasons_used"] = [
        pd.NA if match is None else match["career_seasons_used"] for match in matched_rows
    ]
    targets["career_start_season"] = [
        pd.NA if match is None else match["career_start_season"] for match in matched_rows
    ]
    targets["career_effective_seasons"] = [
        np.nan if match is None else match[f"{prefix}_effective_seasons"] for match in matched_rows
    ]
    targets["category_count_used"] = [
        pd.NA if match is None else match[f"{prefix}_category_count_used"] for match in matched_rows
    ]
    targets["category_count_total"] = targets["role"].map(
        lambda role: len(BATTER_CATEGORIES) if target_role(role) == "batting" else len(PITCHER_CATEGORIES)
    )
    targets["league_fit_temporal_method"] = method
    targets["limited_track_record"] = numeric(targets["career_seasons_used"]).le(2)

    reliabilities: list[str] = []
    reasons: list[str] = []
    for row in targets.itertuples(index=False):
        seasons = float(row.career_seasons_used) if pd.notna(row.career_seasons_used) else 0.0
        used = float(row.category_count_used) if pd.notna(row.category_count_used) else 0.0
        total = float(row.category_count_total)
        if pd.isna(row.career_league_fit_score) or used == 0:
            reliabilities.append("no_score")
            reasons.append("No scored category was available.")
        elif seasons <= 2:
            reliabilities.append("low")
            reasons.append(f"Limited track record ({int(seasons)} season(s)).")
        elif used < total / 2.0:
            reliabilities.append("low")
            reasons.append(f"Fewer than half of the categories were available ({int(used)}/{int(total)}).")
        elif seasons < 5 or used < total:
            reliabilities.append("medium")
            reasons.append(f"{int(seasons)} career seasons; category coverage {int(used)}/{int(total)}.")
        else:
            reliabilities.append("high")
            reasons.append(f"{int(seasons)} career seasons with complete category coverage.")
    targets["league_fit_reliability"] = reliabilities
    targets["league_fit_reliability_reason"] = reasons
    return targets


def load_comp_module():
    sys.path.insert(0, str(ROOT))
    import workbook_work.build_comp_based_contract_value as comp  # noqa: PLC0415

    return comp


def eligible_comp_pool() -> pd.DataFrame:
    pool = read_csv(COMP_SOURCE / "mlb_comp_candidate_pool.csv")
    eligible = pool["comp_eligible"]
    if eligible.dtype != bool:
        eligible = eligible.astype(str).str.lower().eq("true")
    return pool[eligible].copy()


def run_final_comp(targets: pd.DataFrame, pool: pd.DataFrame):
    comp = load_comp_module()
    config = comp.Config(**FINAL_CONFIG)
    war_mean = float(numeric(pool["pre_contract_war_3yr"]).mean())
    war_std = float(numeric(pool["pre_contract_war_3yr"]).std(ddof=0))
    fit_std = float(numeric(targets["league_fit_score"]).std(ddof=0))
    if not np.isfinite(fit_std) or fit_std <= 0:
        fit_std = 1.0
    result, details = comp.run_config(
        targets, pool, config, war_mean, war_std, fit_std, keep_details=True
    )
    return result, details, comp.metrics(result)


def merge_comp_result(original: pd.DataFrame, targets: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    out = original.copy().set_index("target_id", drop=False)
    targets_idx = targets.set_index("target_id", drop=False)
    result_idx = result.set_index("target_id", drop=False)
    for column in targets_idx.columns:
        if column != "target_id":
            out.loc[targets_idx.index, column] = targets_idx[column]
    for column in result_idx.columns:
        if column != "target_id":
            out.loc[result_idx.index, column] = result_idx[column]
    return out.reset_index(drop=True)


def translation_residual_correlation(targets: pd.DataFrame) -> tuple[float, int]:
    predictions = read_csv(TRANSLATION_SOURCE / "final_predictions_training_v3.csv")
    predictions = predictions[predictions["target"].eq("target_war_3yr_cumulative")].copy()
    predictions["normalized_name"] = predictions["player_name"].map(norm_name)
    scored = targets.copy()
    scored["normalized_name"] = scored["player_name"].map(norm_name)
    merged = predictions.merge(
        scored[["normalized_name", "role", "source_season", "league_fit_score"]],
        on=["normalized_name", "role", "source_season"],
        how="inner",
        validate="one_to_one",
    )
    merged["residual"] = numeric(merged["actual"]) - numeric(merged["prediction"])
    merged["residual_role_z"] = merged.groupby("role")["residual"].transform(
        lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) else 1.0)
    )
    valid = merged[["league_fit_score", "residual_role_z"]].dropna()
    corr = valid["league_fit_score"].rank().corr(valid["residual_role_z"].rank())
    return float(corr), len(valid)


def choose_method(comparison: pd.DataFrame) -> tuple[str, str]:
    ranked = comparison.sort_values("translation_residual_spearman", ascending=False)
    best = ranked.iloc[0]
    equal = comparison[comparison["method"].eq("career_equal")].iloc[0]
    decay = comparison[comparison["method"].eq("career_exp_half_life_3")].iloc[0]
    if (
        pd.notna(best["translation_residual_spearman"])
        and abs(float(decay["translation_residual_spearman"]) - float(equal["translation_residual_spearman"])) >= 0.02
    ):
        return str(best["method"]), (
            "Selected the method with the stronger positive association to out-of-sample MLB WAR residuals; "
            "downstream comp metrics were tied because the adopted comp matcher excludes League Fit from distance."
        )
    return "career_exp_half_life_3", (
        "Downstream comp metrics were tied and the residual-correlation difference was below 0.02; selected the "
        "all-career exponential method because it retains every season while giving current form more relevance."
    )


def first_value(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    result = pd.Series(pd.NA, index=frame.index, dtype="object")
    for column in columns:
        if column in frame:
            result = result.combine_first(frame[column])
    return result


def compact_historical_dataset(career: pd.DataFrame, method: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for (league, source_file), group in career.groupby(["league", "source_file"], sort=False):
        path = TIERING_SOURCE / str(league) / str(source_file)
        source = read_csv(path)
        row_indices = numeric(group["source_row_number"]).astype(int).to_numpy() - 1
        selected = source.iloc[row_indices].reset_index(drop=True)
        base = group.reset_index(drop=True)
        role = str(base.loc[0, "role"])

        if role == "batting":
            tier = first_value(selected, ["tier_final_byposition", "tier_final_leaguewide", "tier_batting_overall_leaguewide"])
            tier_pct = first_value(selected, ["tier_final_byposition_percentile", "tier_final_leaguewide_percentile", "tier_batting_overall_leaguewide_percentile"])
            stats = {
                "PA": first_value(selected, ["PA"]),
                "AVG": first_value(selected, ["AVG"]),
                "OBP": first_value(selected, ["OBP"]),
                "SLG": first_value(selected, ["SLG"]),
                "HR": first_value(selected, ["HR"]),
                "BB%": first_value(selected, ["BB%_final"]),
                "K%": first_value(selected, ["K%_final"]),
                "WAR": first_value(selected, ["WAR", "npb1_value_WAR", "npb1_dashboard_WAR"]),
                "wRC+": first_value(selected, ["npb_intl_advanced_wRC+", "npb1_advanced_wRC+", "npb1_dashboard_wRC+", "advanced_wRC+"]),
            }
        else:
            tier = first_value(selected, ["tier_pitching_overall"])
            tier_pct = first_value(selected, ["tier_pitching_overall_percentile"])
            stats = {
                "G": first_value(selected, ["G"]),
                "GS": first_value(selected, ["GS"]),
                "IP": first_value(selected, ["IP_decimal", "IP"]),
                "ERA": first_value(selected, ["ERA"]),
                "K%": first_value(selected, ["K%_final"]),
                "BB%": first_value(selected, ["BB%_final"]),
                "HR%": first_value(selected, ["HR%_calculated"]),
                "FIP": first_value(selected, ["FIP_final", "NPB_MLB_formula_FIP", "FIP_external", "advanced_FIP"]),
                "WAR": first_value(selected, ["WAR", "npb1_value_WAR", "npb1_dashboard_WAR"]),
            }

        stats_json = []
        for index in range(len(selected)):
            record = {}
            for label, series in stats.items():
                value = series.iloc[index]
                if pd.notna(value):
                    if isinstance(value, (np.integer, int)):
                        value = int(value)
                    elif isinstance(value, (np.floating, float)):
                        value = round(float(value), 4)
                    record[label] = value
            stats_json.append(json.dumps(record, ensure_ascii=True, separators=(",", ":")))

        compact = pd.DataFrame({
            "player_name": base["player_name"],
            "normalized_name": base["player_name"].map(norm_name),
            "player_id": base["player_id"].map(norm_id),
            "league": base["league"],
            "season": numeric(base["season"]).astype("Int64"),
            "role": base["role"].map(lambda value: "Batter" if value == "batting" else "Pitcher"),
            "team": base["team"],
            "position": base["position"],
            "age": first_value(selected, ["age"]),
            "performance_tier": tier,
            "performance_tier_percentile": tier_pct,
            "season_league_fit_score": base["league_fit_score"],
            "career_league_fit_score": base[f"career_{method}_score"],
            "career_seasons_used": base["career_seasons_used"],
            "career_start_season": base["career_start_season"],
            "category_count_used": base[f"career_{method}_category_count_used"],
            "category_count_total": base["role"].map(lambda value: len(categories_for_role(value))),
            "limited_track_record": numeric(base["career_seasons_used"]).le(2),
            "stats_json": stats_json,
        })
        category_payloads = []
        for row_index, base_row in base.iterrows():
            categories = categories_for_role(str(base_row["role"]))
            payload = {
                category.replace("_", " ").title(): (
                    None
                    if pd.isna(base_row.get(f"career_{method}_{category}_score"))
                    else round(float(base_row[f"career_{method}_{category}_score"]), 2)
                )
                for category in categories
            }
            category_payloads.append(json.dumps(payload, ensure_ascii=True, separators=(",", ":")))
        compact["career_category_scores_json"] = category_payloads
        parts.append(compact)
    return pd.concat(parts, ignore_index=True)


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if value is None or pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    COMP_OUTPUT.mkdir(parents=True, exist_ok=True)
    preserved_paths = [
        FIT_SOURCE,
        COMP_SOURCE / "comp_based_contract_value_76.csv",
        COMP_SOURCE / "comp_based_contract_value_ranking_2025.csv",
        TRANSLATION_SOURCE / "final_predictions_training_v3.csv",
    ]
    before_hashes = {str(path): hash_file(path) for path in preserved_paths}

    season_scores = read_csv(FIT_SOURCE)
    career = build_career_scores(season_scores)
    original76 = read_csv(COMP_SOURCE / "comp_based_contract_value_76.csv")
    original707 = read_csv(COMP_SOURCE / "comp_based_contract_value_ranking_2025.csv")
    pool = eligible_comp_pool()

    method_targets: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    method_results: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    comparison_rows = []
    comp = load_comp_module()
    for method, description in METHODS.items():
        target76 = attach_career_fit(original76, career, method)
        target707 = attach_career_fit(original707, career, method)
        result76, detail76, metrics76 = run_final_comp(target76, pool)
        residual_corr, residual_n = translation_residual_correlation(target76)
        comparison_rows.append({
            "method": method,
            "description": description,
            **metrics76,
            "translation_residual_spearman": residual_corr,
            "translation_residual_n": residual_n,
            "fit_nonmissing_76": int(target76["league_fit_score"].notna().sum()),
            "mean_career_seasons_76": float(numeric(target76["career_seasons_used"]).mean()),
            "median_career_seasons_76": float(numeric(target76["career_seasons_used"]).median()),
        })
        method_targets[method] = (target76, target707)
        method_results[method] = (result76, detail76)

    comparison = pd.DataFrame(comparison_rows)
    selected_method, selection_reason = choose_method(comparison)
    comparison["selected"] = comparison["method"].eq(selected_method)
    comparison["selection_reason"] = np.where(comparison["selected"], selection_reason, "Not selected.")
    target76, target707 = method_targets[selected_method]
    result76, detail76 = method_results[selected_method]
    result707, detail707, metrics707 = run_final_comp(target707, pool)

    final76 = merge_comp_result(original76, target76, result76)
    final707 = merge_comp_result(original707, target707, result707)
    final707["comp_based_contract_value_rank"] = numeric(final707["comp_contract_value_point_usd"]).rank(
        method="min", ascending=False
    ).astype("Int64")
    final707 = final707.sort_values("comp_based_contract_value_rank").reset_index(drop=True)

    original_metrics = comp.metrics(original76)
    selected_metrics = comp.metrics(final76)
    metrics_comparison = pd.DataFrame([
        {"version": "existing_single_season_fit", **original_metrics},
        {"version": f"career_fit_{selected_method}", **selected_metrics},
    ])

    famous_norms = {norm_name(name) for name in ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]}
    case_details = detail76[detail76["player_name"].map(norm_name).isin(famous_norms)].copy()
    case_summary_cols = [
        "target_id", "player_name", "role", "position_group", "predicted_war_3yr", "league_fit_score",
        "season_only_league_fit_score", "career_seasons_used", "league_fit_reliability",
        "actual_contract_3yr_equivalent_usd", "comp_contract_value_point_usd",
        "comp_contract_value_low_usd", "comp_contract_value_high_usd", "fallback_level",
    ]
    case_summary = final76[final76["player_name"].map(norm_name).isin(famous_norms)][case_summary_cols]
    case_studies = case_details.merge(
        case_summary,
        on=["target_id", "player_name", "role", "position_group", "predicted_war_3yr", "league_fit_score"],
        how="left",
        validate="many_to_one",
    )

    regression_rows = []
    for name in ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]:
        old = original76[original76["player_name"].map(norm_name).eq(norm_name(name))].iloc[0]
        new = final76[final76["player_name"].map(norm_name).eq(norm_name(name))].iloc[0]
        for metric in [
            "comp_contract_value_point_usd", "comp_contract_value_low_usd", "comp_contract_value_high_usd",
            "predicted_war_3yr", "league_fit_score",
        ]:
            old_value = old.get(metric, np.nan)
            new_value = new.get(metric, np.nan)
            tolerance = 0.01 if metric.endswith("_usd") else 1e-8
            same = (pd.isna(old_value) and pd.isna(new_value)) or (
                pd.notna(old_value)
                and pd.notna(new_value)
                and math.isclose(float(old_value), float(new_value), rel_tol=0, abs_tol=tolerance)
            )
            regression_rows.append({
                "player_name": name,
                "metric": metric,
                "previous_value": old_value,
                "career_fit_value": new_value,
                "unchanged": same,
                "expected_change_reason": (
                    "Career League Fit display changed; the adopted comp matcher excludes League Fit from distance."
                    if metric == "league_fit_score"
                    else "No change expected because translation predictions and comp distance logic were not modified."
                ),
            })
    regression = pd.DataFrame(regression_rows)

    examples = []
    for display_name in ["Jeong Choi", "Baek-ho Kang"]:
        match = final707[final707["player_name"].map(norm_name).eq(norm_name(display_name))]
        if match.empty:
            continue
        row = match.iloc[0]
        examples.append({
            "player_name": row["player_name"],
            "league": row["source_league"],
            "role": row["role"],
            "season_only_league_fit_score": row["season_only_league_fit_score"],
            "career_league_fit_score": row["league_fit_score"],
            "score_change": row["league_fit_score"] - row["season_only_league_fit_score"],
            "career_start_season": row["career_start_season"],
            "career_seasons_used": row["career_seasons_used"],
            "reliability": row["league_fit_reliability"],
            "reliability_reason": row["league_fit_reliability_reason"],
        })
    long_examples = pd.DataFrame(examples)

    rookies = final707[numeric(final707["career_seasons_used"]).le(2)].sort_values(
        ["career_seasons_used", "league_fit_score"], ascending=[True, False]
    ).head(10)
    rookie_examples = rookies[[
        "player_name", "source_league", "role", "source_season", "league_fit_score",
        "career_seasons_used", "limited_track_record", "league_fit_reliability",
        "league_fit_reliability_reason",
    ]].copy()

    historical = compact_historical_dataset(career, selected_method)

    diagnosis = pd.DataFrame([
        {
            "population": "2025 Acquisition Board",
            "rows": len(original707),
            "npb_rows": int(original707["source_league"].eq("NPB").sum()),
            "kbo_rows": int(original707["source_league"].eq("KBO").sum()),
            "existing_fit_seasons_per_player": 1,
            "existing_scope": "Exact 2025 player-season row only",
            "new_mean_career_seasons": float(numeric(final707["career_seasons_used"]).mean()),
            "new_median_career_seasons": float(numeric(final707["career_seasons_used"]).median()),
            "new_min_career_seasons": int(numeric(final707["career_seasons_used"]).min()),
            "new_max_career_seasons": int(numeric(final707["career_seasons_used"]).max()),
        },
        {
            "population": "76 historical validation players",
            "rows": len(original76),
            "npb_rows": int(original76["source_league"].eq("NPB").sum()),
            "kbo_rows": int(original76["source_league"].eq("KBO").sum()),
            "existing_fit_seasons_per_player": 1,
            "existing_scope": "Exact final Asian player-season row only",
            "new_mean_career_seasons": float(numeric(final76["career_seasons_used"]).mean()),
            "new_median_career_seasons": float(numeric(final76["career_seasons_used"]).median()),
            "new_min_career_seasons": int(numeric(final76["career_seasons_used"]).min()),
            "new_max_career_seasons": int(numeric(final76["career_seasons_used"]).max()),
        },
    ])

    old_707_hash = hash_file(COMP_SOURCE / "comp_based_contract_value_ranking_2025.csv")
    after_hashes = {str(path): hash_file(path) for path in preserved_paths}
    preservation = pd.DataFrame([
        {"path": path, "sha256_before": digest, "sha256_after": after_hashes[path], "unchanged": digest == after_hashes[path]}
        for path, digest in before_hashes.items()
    ])

    checks = pd.DataFrame([
        {"check": "fixed_2025_board_population", "status": "PASS" if len(final707) == 707 and final707["source_league"].value_counts().to_dict() == {"NPB": 397, "KBO": 310} else "FAIL", "detail": f"rows={len(final707)}; leagues={final707['source_league'].value_counts().to_dict()}"},
        {"check": "career_fit_available_707", "status": "PASS" if final707["league_fit_score"].notna().all() else "FAIL", "detail": f"nonmissing={final707['league_fit_score'].notna().sum()}/707"},
        {"check": "career_fit_available_76", "status": "PASS" if final76["league_fit_score"].notna().all() else "FAIL", "detail": f"nonmissing={final76['league_fit_score'].notna().sum()}/76"},
        {"check": "historical_scope", "status": "PASS" if historical["league"].eq("NPB").any() and historical["league"].eq("KBO").any() and historical["season"].min() == 1993 and historical["season"].max() == 2025 else "FAIL", "detail": f"rows={len(historical)}; years={historical['season'].min()}-{historical['season'].max()}"},
        {"check": "rookie_low_reliability", "status": "PASS" if rookie_examples["limited_track_record"].all() and rookie_examples["league_fit_reliability"].eq("low").all() else "FAIL", "detail": f"rookie_rows={len(rookie_examples)}"},
        {"check": "original_artifacts_preserved", "status": "PASS" if preservation["unchanged"].all() and old_707_hash == hash_file(COMP_SOURCE / "comp_based_contract_value_ranking_2025.csv") else "FAIL", "detail": f"changed={(~preservation['unchanged']).sum()}"},
        {"check": "five_case_comp_values_stable", "status": "PASS" if regression[~regression["metric"].eq("league_fit_score")]["unchanged"].all() else "FAIL", "detail": f"unexpected_changes={(~regression[~regression['metric'].eq('league_fit_score')]['unchanged']).sum()}"},
    ])

    career.to_csv(OUTPUT / "career_league_fit_scores_all_player_seasons.csv", index=False, encoding="utf-8-sig")
    historical.to_csv(OUTPUT / "historical_player_explorer.csv", index=False, encoding="utf-8-sig")
    diagnosis.to_csv(OUTPUT / "league_fit_temporal_scope_diagnosis.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUTPUT / "career_fit_method_comparison_76.csv", index=False, encoding="utf-8-sig")
    long_examples.to_csv(OUTPUT / "long_career_case_studies.csv", index=False, encoding="utf-8-sig")
    rookie_examples.to_csv(OUTPUT / "limited_track_record_examples.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT / "career_fit_validation_checks.csv", index=False, encoding="utf-8-sig")
    preservation.to_csv(OUTPUT / "source_preservation_manifest.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "decision": "Career weighting method",
        "alternatives_tested": "career_equal; career_exp_half_life_3",
        "quantitative_result": comparison.to_json(orient="records"),
        "final_choice": selected_method,
        "reason": selection_reason,
    }, {
        "decision": "Recent-three-season 50/30/20 proposal",
        "alternatives_tested": "Hard three-season truncation; all-career exponential decay",
        "quantitative_result": "Hard truncation would assign zero weight to earlier career seasons.",
        "final_choice": "All-career exponential decay",
        "reason": "The core requirement explicitly requires the full career; a three-season half-life preserves every season while emphasizing recency.",
    }]).to_csv(OUTPUT / "career_fit_methodology_deviations.csv", index=False, encoding="utf-8-sig")

    final76.to_csv(COMP_OUTPUT / "comp_based_contract_value_76.csv", index=False, encoding="utf-8-sig")
    final707.to_csv(COMP_OUTPUT / "comp_based_contract_value_ranking_2025.csv", index=False, encoding="utf-8-sig")
    detail76.to_csv(COMP_OUTPUT / "comp_based_contract_value_76_comp_details_long.csv", index=False, encoding="utf-8-sig")
    case_studies.to_csv(COMP_OUTPUT / "comp_based_case_studies.csv", index=False, encoding="utf-8-sig")
    metrics_comparison.to_csv(COMP_OUTPUT / "career_fit_vs_existing_comp_validation.csv", index=False, encoding="utf-8-sig")
    regression.to_csv(COMP_OUTPUT / "five_player_regression_check.csv", index=False, encoding="utf-8-sig")
    # The comp pool is processed evidence needed by the web app; copy bytes without altering the source.
    (COMP_OUTPUT / "mlb_comp_candidate_pool.csv").write_bytes((COMP_SOURCE / "mlb_comp_candidate_pool.csv").read_bytes())

    diagnosis_md = f"""# League Fit Temporal-Scope Diagnosis

## Finding

The existing `league_fit_scores.csv` is correctly normalized at the **league × season × role** level, but each row is a single player-season. The existing 707-player ranking matched the exact 2025 row, so every displayed League Fit score used one season. The 76-player validation table likewise matched only each player's final Asian season.

The acquisition universe itself was already correct and remains unchanged: **707 active 2025 players (397 NPB, 310 KBO)**. The patch changes evaluation scope, not roster eligibility.

## Before and after

{markdown_table(diagnosis)}

## Implemented career logic

- Season-level category Z-scores remain normalized within the player's league, season, and role.
- Every available NPB/KBO season through the endpoint is retained.
- Two temporal aggregations were tested on the 76-player sample: all-career equal weighting and all-career exponential weighting with a three-season half-life.
- The selected method is **{selected_method}**. {selection_reason}
- A one- or two-season player is not penalized. The score is shown with `Limited track record (N season(s))` and low reliability.

## Identity controls

Stable source player IDs link seasons inside each league. Exact normalized full names link NPB↔KBO history only when each league has a single unambiguous source ID for that name and role. Ambiguous homonyms remain separate.
"""
    (OUTPUT / "league_fit_temporal_scope_diagnosis.md").write_text(diagnosis_md, encoding="utf-8")

    report = f"""# Career-Weighted League Fit Validation

## Decision

Selected **{selected_method}**. {selection_reason}

## 76-player comparison

{markdown_table(comparison[["method", "validation_n", "median_interval_width_usd", "coverage_rate", "spearman_rank_correlation", "mae_usd", "translation_residual_spearman", "selected"]])}

The final comp matcher uses `X_exclude_fit`: League Fit is reported as a decision-support dimension but is not a comp-distance coordinate. Therefore recalculating League Fit does not mechanically change the comp list, contract range, coverage, interval width, or rank correlation. This is expected—not a failed recomputation.

## Long-career examples

{markdown_table(long_examples)}

## Limited-track-record examples

{markdown_table(rookie_examples.head(5))}
"""
    (OUTPUT / "career_fit_validation_report.md").write_text(report, encoding="utf-8")

    summary = {
        "selected_method": selected_method,
        "selection_reason": selection_reason,
        "ranking_rows": len(final707),
        "ranking_leagues": final707["source_league"].value_counts().to_dict(),
        "historical_rows": len(historical),
        "historical_years": [int(historical["season"].min()), int(historical["season"].max())],
        "validation_metrics": selected_metrics,
        "checks": checks.to_dict("records"),
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if checks["status"].ne("PASS").any():
        failures = checks[checks["status"].ne("PASS")].to_dict("records")
        raise RuntimeError(f"Career League Fit validation failed: {failures}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
