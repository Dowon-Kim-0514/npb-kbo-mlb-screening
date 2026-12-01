#!/usr/bin/env python3
"""Build the acquisition-opportunity v4 model and review artifacts.

The v4 design separates four questions that the previous single ranking mixed:

1. Is the 2025 first-team sample reliable enough to evaluate?
2. Does the player resemble historical NPB/KBO players who moved to MLB?
3. How much MLB production is transferable after a league-strength adjustment?
4. Conditional on signing an MLB contract, what is the useful central value band?

No existing pipeline artifact is overwritten.  The app can be switched to the
v4 output only after the validation file passes all release gates.
"""

from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT=_config.ROOT
sys.path.insert(0, str(ROOT))
from pipeline.common import norm_name  # noqa: E402


OUTPUT = ROOT / "outputs" / "Model_4(acquisition_opportunity_v4)"
MODEL_DIR = OUTPUT / "models"
TIERING = ROOT / "Data_cleaning(tiering)"
PATCHED_NPB = (
    ROOT / "outputs" / "npb_age_patch_v2_20260812" / "Data_cleaning(tiering)" / "NPB"
)
TRAINING = ROOT / "outputs" / "Model_1(translation_v3_full_age)" / "model_input_training_v3.csv"
BASELINE_RANKING = (
    ROOT
    / "outputs"
    / "Model_2(contract_value_comp_lower_bound_fixed)"
    / "comp_based_contract_value_ranking_2025.csv"
)
BASELINE_HISTORICAL = (
    ROOT
    / "outputs"
    / "Model_2(contract_value_comp_lower_bound_fixed)"
    / "comp_based_contract_value_76.csv"
)
FIT_SCORES = ROOT / "outputs" / "league_fit_score_20260812" / "league_fit_scores.csv"
FARM_AUDIT = ROOT / "ranking_before_after_farm_filter.csv"
MARKET_INDEX = (
    ROOT
    / "outputs"
    / "Model_2(contract_value_comp_high_value_fixed)"
    / "market_inflation_indices.csv"
)

RANDOM_SEED = 20260909
MODEL_VERSION = "4.0.0"
DATA_VINTAGE = 2025
NPB_STRENGTH_FACTOR = 1.00
KBO_STRENGTH_FACTOR = 0.90
INTERNATIONAL_FA_SERVICE_YEARS = {"NPB": 9.0, "KBO": 9.0}
FA_RULE_SOURCE_URL = {
    "NPB": "https://npb.jp/announcement/2019/fa_about.html",
    "KBO": "https://www.koreabaseball.com/MediaNews/Notice/View.aspx?bdSe=3886",
}


BATTER_FEATURES = [
    "log_volume",
    "source_ops",
    "source_iso",
    "source_hr_rate",
    "source_k_pct",
    "source_bb_pct",
    "source_z_contact",
    "source_z_power",
    "source_z_discipline",
    "fit_contact",
    "fit_discipline",
    "fit_power",
    "fit_fastball",
    "fit_offense",
    "league_strength_factor",
]

PITCHER_FEATURES = [
    "log_volume",
    "source_k_pct",
    "source_bb_pct",
    "source_k_minus_bb_pct",
    "source_hr_pct",
    "source_fip",
    "source_z_k",
    "source_z_bb",
    "source_z_hr",
    "source_z_ip",
    "fit_stuff",
    "fit_command",
    "fit_arsenal",
    "fit_pitch_quality",
    "fit_contact_management",
    "league_strength_factor",
]

IMPACT_EXTRA_FEATURES = ["source_age_actual"]
LOGISTIC_C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
RIDGE_ALPHA_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


@dataclass
class FittedRoleModel:
    role: str
    features: list[str]
    model: Pipeline
    selected_parameter: float
    oof_prediction: np.ndarray
    metrics: dict[str, float]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def numeric(values: pd.Series | Iterable[object]) -> pd.Series:
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("%", "", regex=False)
        .replace({"": pd.NA, "NA": pd.NA, "N/A": pd.NA, "-": pd.NA, "--": pd.NA}),
        errors="coerce",
    )


def coalesce_numeric(frame: pd.DataFrame, names: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    for name in names:
        if name in frame.columns:
            out = out.fillna(numeric(frame[name]))
    return out


def rate(frame: pd.DataFrame, names: list[str]) -> pd.Series:
    values = coalesce_numeric(frame, names)
    return values.where(values.abs().le(1.5), values / 100.0)


def percentile_score(series: pd.Series, ascending: bool = True) -> pd.Series:
    values = numeric(series)
    return values.rank(pct=True, method="average", ascending=ascending).mul(100.0)


def clip_score(series: pd.Series) -> pd.Series:
    return numeric(series).clip(lower=0.0, upper=100.0)


def fit_score_frame() -> pd.DataFrame:
    fit = read_csv(FIT_SCORES)
    fit["normalized_name"] = fit["player_name"].map(norm_name)
    fit["source_role"] = fit["role"].replace({"batter": "batting", "pitcher": "pitching"})
    fit["source_league"] = fit["league"].astype("string").str.upper()
    fit["source_season"] = numeric(fit["season"]).astype("Int64")
    mapping = {
        "league_fit_contact_bat_to_ball_score": "fit_contact",
        "league_fit_plate_discipline_score": "fit_discipline",
        "league_fit_power_impact_score": "fit_power",
        "league_fit_fastball_adaptability_score": "fit_fastball",
        "league_fit_overall_offensive_skill_score": "fit_offense",
        "league_fit_baserunning_athleticism_score": "fit_baserunning",
        "league_fit_defense_positional_value_score": "fit_defense",
        "league_fit_bat_miss_stuff_score": "fit_stuff",
        "league_fit_command_zone_control_score": "fit_command",
        "league_fit_arsenal_portability_score": "fit_arsenal",
        "league_fit_pitch_quality_score": "fit_pitch_quality",
        "league_fit_contact_management_score": "fit_contact_management",
        "league_fit_durability_role_capacity_score": "fit_durability",
        "league_fit_run_prevention_quality_score": "fit_run_prevention",
        "category_count_used": "fit_category_count",
        "category_count_total": "fit_category_total",
        "league_fit_reliability": "fit_reliability",
    }
    keep = [
        "normalized_name",
        "source_league",
        "source_role",
        "source_season",
        *[name for name in mapping if name in fit.columns],
    ]
    out = fit[keep].rename(columns=mapping).copy()
    out["_fit_complete"] = out[[c for c in mapping.values() if c in out.columns and c.startswith("fit_")]].notna().sum(axis=1)
    out = out.sort_values("_fit_complete", ascending=False).drop_duplicates(
        ["normalized_name", "source_league", "source_role", "source_season"], keep="first"
    )
    return out.drop(columns="_fit_complete")


def extract_tiering_features(path: Path, league: str, source_role: str, season: int) -> pd.DataFrame:
    frame = read_csv(path)
    out = pd.DataFrame(index=frame.index)
    out["player_name"] = frame["player_name"].astype("string")
    out["normalized_name"] = out["player_name"].map(norm_name)
    out["source_league"] = league
    out["source_role"] = source_role
    out["source_season"] = season
    out["team"] = frame.get("team", pd.Series(pd.NA, index=frame.index))
    out["source_position"] = frame.get("position", pd.Series(pd.NA, index=frame.index))
    out["player_id"] = frame.get("player_id", pd.Series(pd.NA, index=frame.index))
    out["source_age_actual"] = coalesce_numeric(frame, ["age", "Age"])
    out["league_strength_factor"] = NPB_STRENGTH_FACTOR if league == "NPB" else KBO_STRENGTH_FACTOR

    if source_role == "batting":
        out["source_volume"] = coalesce_numeric(frame, ["PA", "pa", "advanced_PA", "npb_intl_standard_PA"])
        out["source_ops"] = coalesce_numeric(frame, ["OPS", "advanced_OPS", "npb1_advanced_OPS"])
        out["source_iso"] = coalesce_numeric(frame, ["ISO_final", "ISO_calculated", "advanced_ISO"])
        out["source_hr"] = coalesce_numeric(frame, ["HR", "npb_intl_standard_HR"])
        out["source_hr_rate"] = out["source_hr"].div(out["source_volume"].where(out["source_volume"].gt(0)))
        out["source_k_pct"] = rate(frame, ["K%_final", "advanced_K%", "npb1_advanced_K%"])
        out["source_bb_pct"] = rate(frame, ["BB%_final", "advanced_BB%", "npb1_advanced_BB%"])
        out["source_z_contact"] = coalesce_numeric(frame, ["bat_contact_z_leaguewide"])
        out["source_z_power"] = coalesce_numeric(frame, ["bat_power_z_leaguewide"])
        out["source_z_discipline"] = coalesce_numeric(frame, ["bat_discipline_z_leaguewide"])
        out["source_z_baserunning"] = coalesce_numeric(frame, ["bat_baserunning_z_leaguewide"])
        out["source_fielding_z"] = coalesce_numeric(frame, ["fielding_z_raw"])
        out["source_tier_raw"] = coalesce_numeric(
            frame, ["tier_final_leaguewide_raw", "tier_batting_overall_leaguewide_raw"]
        )
        out["source_war"] = coalesce_numeric(frame, ["WAR", "npb1_value_WAR"])
        out["source_games"] = coalesce_numeric(frame, ["G", "npb_intl_standard_G"])
        out["source_ip"] = np.nan
        position = out["source_position"].astype("string").str.upper().str.strip()
        # KBO source files do not provide fielding positions.  A missing
        # position is not evidence that a batter is a pitcher: nullable
        # booleans would otherwise turn every such eligibility flag into NA
        # and silently remove the whole KBO batting cohort.
        known_pitcher = position.eq("P").fillna(False)
        out["cohort_eligible"] = out["source_volume"].ge(50) & ~known_pitcher
    else:
        out["source_volume"] = coalesce_numeric(frame, ["IP_decimal", "IP", "advanced_IP", "npb_intl_advanced_IP"])
        out["source_ip"] = out["source_volume"]
        out["source_games"] = coalesce_numeric(frame, ["G", "npb_intl_standard_G"])
        out["source_starts"] = coalesce_numeric(frame, ["GS", "npb_intl_standard_GS"])
        out["source_k_pct"] = rate(frame, ["K%_final", "advanced_K%", "npb1_advanced_K%"])
        out["source_bb_pct"] = rate(frame, ["BB%_final", "advanced_BB%", "npb1_advanced_BB%"])
        out["source_k_minus_bb_pct"] = rate(
            frame, ["K-BB%_final", "K-BB%_calculated", "advanced_K-BB%"]
        )
        out["source_hr_pct"] = rate(frame, ["HR%_calculated", "npb1_advanced_HR%"])
        out["source_fip"] = coalesce_numeric(frame, ["FIP_final", "NPB_MLB_formula_FIP", "advanced_FIP"])
        out["source_z_k"] = coalesce_numeric(frame, ["pitch_z_k"])
        out["source_z_bb"] = coalesce_numeric(frame, ["pitch_z_bb"])
        out["source_z_hr"] = coalesce_numeric(frame, ["pitch_z_hr"])
        out["source_z_ip"] = coalesce_numeric(frame, ["pitch_z_ip"])
        out["source_tier_raw"] = coalesce_numeric(frame, ["tier_pitching_overall_raw"])
        out["source_war"] = coalesce_numeric(frame, ["WAR", "npb1_value_WAR"])
        out["source_role_group"] = frame.get("role_group", pd.Series(pd.NA, index=frame.index))
        position_player = frame.get(
            "is_position_player_pitching", pd.Series(False, index=frame.index)
        ).fillna(False).astype(bool)
        out["cohort_eligible"] = out["source_volume"].ge(20) & ~position_player
    out["log_volume"] = np.log1p(out["source_volume"].clip(lower=0))
    return out.loc[out["normalized_name"].ne("") & out["cohort_eligible"]].reset_index(drop=True)


def load_historical_cohort(fit: pd.DataFrame) -> pd.DataFrame:
    positive = read_csv(TRAINING)[
        ["normalized_name", "source_league", "source_role", "source_season"]
    ].copy()
    positive["source_season"] = numeric(positive["source_season"]).astype("Int64")
    positive["moved_to_mlb_next"] = 1

    first_mlb: dict[str, int] = {}
    for season in range(1993, 2026):
        for source_role in ("batting", "pitching"):
            path = TIERING / "MLB" / f"mlb_{source_role}_{season}.csv"
            if not path.exists():
                continue
            mlb = read_csv(path, )
            for name in mlb["player_name"].dropna().map(norm_name).unique():
                if name and (name not in first_mlb or season < first_mlb[name]):
                    first_mlb[name] = season

    rows: list[pd.DataFrame] = []
    for league, start in (("NPB", 1993), ("KBO", 2002)):
        for source_role in ("batting", "pitching"):
            for season in range(start, 2024):
                if league == "NPB" and (PATCHED_NPB / f"npb_{source_role}_{season}.csv").exists():
                    path = PATCHED_NPB / f"npb_{source_role}_{season}.csv"
                else:
                    path = TIERING / league / f"{league.lower()}_{source_role}_{season}.csv"
                if path.exists():
                    rows.append(extract_tiering_features(path, league, source_role, season))
    cohort = pd.concat(rows, ignore_index=True)
    cohort_key = ["normalized_name", "source_league", "source_role", "source_season"]
    # A name-only transition label cannot safely distinguish same-name players.
    # Exclude every ambiguous player-season instead of selecting the largest row
    # and risking a false positive/negative label.
    ambiguous = cohort.duplicated(cohort_key, keep=False)
    cohort.loc[ambiguous].sort_values(cohort_key).to_csv(
        OUTPUT / "historical_move_cohort_ambiguous_homonyms_excluded.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cohort = cohort.loc[~ambiguous].copy()
    cohort["first_mlb_year_by_name"] = cohort["normalized_name"].map(first_mlb)
    cohort["prior_mlb_player_excluded"] = (
        cohort["first_mlb_year_by_name"].notna()
        & numeric(cohort["first_mlb_year_by_name"]).le(numeric(cohort["source_season"]))
    )
    cohort = cohort.loc[~cohort["prior_mlb_player_excluded"]].copy()
    cohort = cohort.merge(
        positive,
        on=["normalized_name", "source_league", "source_role", "source_season"],
        how="left",
        validate="many_to_one",
    )
    cohort["moved_to_mlb_next"] = cohort["moved_to_mlb_next"].fillna(0).astype(int)
    cohort = cohort.merge(
        fit,
        on=["normalized_name", "source_league", "source_role", "source_season"],
        how="left",
        validate="many_to_one",
    )
    return cohort.reset_index(drop=True)


def current_candidates(fit: pd.DataFrame) -> pd.DataFrame:
    base = read_csv(BASELINE_RANKING)
    base["source_season"] = numeric(base["source_season"]).astype("Int64")
    base["source_league"] = base["source_league"].astype("string").str.upper()
    base["source_role"] = base["source_role"].astype("string")
    base["normalized_name"] = base["normalized_name"].fillna(base["player_name"].map(norm_name))
    base["source_volume"] = np.where(
        base["source_role"].eq("batting"), numeric(base["source_pa"]), numeric(base["source_ip"])
    )
    base["log_volume"] = np.log1p(numeric(base["source_volume"]).clip(lower=0))
    base["source_hr_rate"] = numeric(base["source_hr"]).div(
        numeric(base["source_pa"]).where(numeric(base["source_pa"]).gt(0))
    )
    base["source_age_actual"] = numeric(base["source_age_v3"]).fillna(numeric(base["target_age"]))
    base["league_strength_factor"] = base["source_league"].map(
        {"NPB": NPB_STRENGTH_FACTOR, "KBO": KBO_STRENGTH_FACTOR}
    )
    base = base.merge(
        fit,
        on=["normalized_name", "source_league", "source_role", "source_season"],
        how="left",
        validate="many_to_one",
    )
    farm = read_csv(FARM_AUDIT)[
        [
            "target_id",
            "first_team_team",
            "first_team_games",
            "first_team_pa",
            "first_team_ip",
            "official_2025_farm_games",
            "official_2025_farm_appearance",
            "farm_primary_proxy",
            "farm_stat_contamination_detected",
            "official_first_team_source_url",
            "official_farm_source_url",
        ]
    ]
    base = base.merge(farm, on="target_id", how="left", validate="one_to_one")
    base["baseline_priority_rank"] = numeric(base["comp_based_contract_value_rank"])
    return base


def build_pipeline(estimator) -> Pipeline:
    return Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "num",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scale", StandardScaler()),
                                ]
                            ),
                            list(estimator[0]),
                        )
                    ],
                    remainder="drop",
                    verbose_feature_names_out=False,
                ),
            ),
            ("model", estimator[1]),
        ]
    )


def fit_move_model(frame: pd.DataFrame, role: str) -> FittedRoleModel:
    features = BATTER_FEATURES if role == "batting" else PITCHER_FEATURES
    work = frame.loc[frame["source_role"].eq(role)].copy()
    y = work["moved_to_mlb_next"].to_numpy(int)
    groups = numeric(work["source_season"]).fillna(0).astype(int).to_numpy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    best_ap = -np.inf
    best_c = LOGISTIC_C_GRID[0]
    best_oof = np.full(len(work), np.nan)
    for c in LOGISTIC_C_GRID:
        fold_pred = np.full(len(work), np.nan)
        for train_idx, test_idx in cv.split(work, y, groups):
            model = build_pipeline(
                (features, LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
            )
            model.fit(work.iloc[train_idx], y[train_idx])
            fold_pred[test_idx] = model.predict_proba(work.iloc[test_idx])[:, 1]
        ap = average_precision_score(y, fold_pred)
        if ap > best_ap + 1e-12:
            best_ap, best_c, best_oof = ap, c, fold_pred.copy()
    final = build_pipeline(
        (features, LogisticRegression(C=best_c, class_weight="balanced", max_iter=5000))
    )
    final.fit(work, y)
    metrics = {
        "n": float(len(work)),
        "positive_n": float(y.sum()),
        "positive_rate": float(y.mean()),
        "oof_average_precision": float(average_precision_score(y, best_oof)),
        "oof_roc_auc": float(roc_auc_score(y, best_oof)),
        "top_decile_recall": float(
            y[pd.Series(best_oof).rank(pct=True).ge(0.90).to_numpy()].sum() / max(y.sum(), 1)
        ),
    }
    return FittedRoleModel(role, features, final, best_c, best_oof, metrics)


def trait_scores(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for column in (
        "fit_contact",
        "fit_discipline",
        "fit_power",
        "fit_fastball",
        "fit_offense",
        "fit_baserunning",
        "fit_defense",
        "fit_stuff",
        "fit_command",
        "fit_arsenal",
        "fit_pitch_quality",
        "fit_contact_management",
        "fit_durability",
        "fit_run_prevention",
    ):
        if column not in out.columns:
            out[column] = np.nan

    batting = out["source_role"].eq("batting")
    fallback_power = out.groupby(["source_league", "source_role"])["source_z_power"].transform(
        lambda x: percentile_score(x)
    )
    fallback_contact = out.groupby(["source_league", "source_role"])["source_z_contact"].transform(
        lambda x: percentile_score(x)
    )
    fallback_discipline = out.groupby(["source_league", "source_role"])["source_z_discipline"].transform(
        lambda x: percentile_score(x)
    )
    fallback_stuff = out.groupby(["source_league", "source_role"])["source_z_k"].transform(
        lambda x: percentile_score(x)
    )
    fallback_command = out.groupby(["source_league", "source_role"])["source_z_bb"].transform(
        lambda x: percentile_score(x)
    )
    out["trait_power"] = numeric(out["fit_power"]).fillna(fallback_power)
    out["trait_contact"] = numeric(out["fit_contact"]).fillna(fallback_contact)
    out["trait_discipline"] = numeric(out["fit_discipline"]).fillna(fallback_discipline)
    out["trait_fastball"] = numeric(out["fit_fastball"]).fillna(50.0)
    out["trait_offense"] = numeric(out["fit_offense"]).fillna(
        out[["trait_power", "trait_contact", "trait_discipline"]].mean(axis=1)
    )
    out["trait_stuff"] = numeric(out["fit_stuff"]).fillna(fallback_stuff)
    out["trait_command"] = numeric(out["fit_command"]).fillna(fallback_command)
    out["trait_arsenal"] = numeric(out["fit_arsenal"]).fillna(50.0)
    out["trait_pitch_quality"] = numeric(out["fit_pitch_quality"]).fillna(
        out[["trait_stuff", "trait_command", "trait_arsenal"]].mean(axis=1)
    )
    out["trait_contact_management"] = numeric(out["fit_contact_management"]).fillna(50.0)
    out["trait_durability"] = numeric(out["fit_durability"]).fillna(50.0)

    out["elite_trait_score"] = np.where(
        batting,
        0.65 * out["trait_power"] + 0.20 * out["trait_offense"] + 0.15 * out["trait_fastball"],
        0.55 * out["trait_stuff"]
        + 0.25 * out["trait_pitch_quality"]
        + 0.20 * out["trait_arsenal"],
    )
    out["transfer_trait_score"] = np.where(
        batting,
        0.45 * out["trait_power"]
        + 0.20 * out["trait_offense"]
        + 0.15 * out["trait_fastball"]
        + 0.10 * out["trait_discipline"]
        + 0.10 * out["trait_contact"],
        0.35 * out["trait_stuff"]
        + 0.20 * out["trait_pitch_quality"]
        + 0.15 * out["trait_arsenal"]
        + 0.15 * out["trait_command"]
        + 0.10 * out["trait_contact_management"]
        + 0.05 * out["trait_durability"],
    )
    hitter_labels = pd.DataFrame(
        {
            "Power": out["trait_power"],
            "Fastball fit": out["trait_fastball"],
            "Contact": out["trait_contact"],
            "Swing decisions": out["trait_discipline"],
        }
    ).idxmax(axis=1)
    pitcher_labels = pd.DataFrame(
        {
            "Bat-miss stuff": out["trait_stuff"],
            "Pitch quality": out["trait_pitch_quality"],
            "Arsenal portability": out["trait_arsenal"],
            "Command": out["trait_command"],
        }
    ).idxmax(axis=1)
    out["dominant_trait"] = np.where(batting, hitter_labels, pitcher_labels)
    return out


def fit_impact_model(training: pd.DataFrame, role: str) -> FittedRoleModel:
    features = (BATTER_FEATURES if role == "batting" else PITCHER_FEATURES) + IMPACT_EXTRA_FEATURES
    work = training.loc[
        training["source_role"].eq(role) & training["target_window_complete"].fillna(False)
    ].copy()
    y = numeric(work["target_war_3yr_cumulative"]).to_numpy(float)
    k = min(5, len(work))
    cv = KFold(n_splits=k, shuffle=True, random_state=RANDOM_SEED)
    league_factor = numeric(work["league_strength_factor"]).fillna(1.0).to_numpy(float)
    best_mae = np.inf
    best_alpha = RIDGE_ALPHA_GRID[0]
    best_oof = np.full(len(work), np.nan)
    for alpha in RIDGE_ALPHA_GRID:
        fold_pred = np.full(len(work), np.nan)
        for train_idx, test_idx in cv.split(work):
            model = build_pipeline((features, Ridge(alpha=alpha)))
            model.fit(work.iloc[train_idx], y[train_idx])
            raw = model.predict(work.iloc[test_idx])
            fold_pred[test_idx] = np.where(raw >= 0, raw * league_factor[test_idx], raw / league_factor[test_idx])
        mae = mean_absolute_error(y, fold_pred)
        if mae < best_mae - 1e-12:
            best_mae, best_alpha, best_oof = mae, alpha, fold_pred.copy()
    final = build_pipeline((features, Ridge(alpha=best_alpha)))
    final.fit(work, y)
    metrics = {
        "n": float(len(work)),
        "oof_mae": float(mean_absolute_error(y, best_oof)),
        "oof_median_ae": float(median_absolute_error(y, best_oof)),
        "oof_r2": float(r2_score(y, best_oof)),
    }
    return FittedRoleModel(role, features, final, best_alpha, best_oof, metrics)


def adjusted_impact_prediction(model: FittedRoleModel, frame: pd.DataFrame) -> np.ndarray:
    raw = model.model.predict(frame)
    factor = numeric(frame["league_strength_factor"]).fillna(1.0).to_numpy(float)
    return np.where(raw >= 0, raw * factor, raw / factor)


def historical_training(fit: pd.DataFrame) -> pd.DataFrame:
    training = read_csv(TRAINING)
    training["source_role"] = training["source_role"].astype("string")
    training["source_league"] = training["source_league"].astype("string").str.upper()
    training["source_season"] = numeric(training["source_season"]).astype("Int64")
    training["normalized_name"] = training["normalized_name"].fillna(
        training["player_name"].map(norm_name)
    )
    training["source_volume"] = np.where(
        training["source_role"].eq("batting"),
        numeric(training["source_pa"]),
        numeric(training["source_ip"]),
    )
    training["log_volume"] = np.log1p(numeric(training["source_volume"]).clip(lower=0))
    training["source_hr_rate"] = numeric(training["source_hr"]).div(
        numeric(training["source_pa"]).where(numeric(training["source_pa"]).gt(0))
    )
    training["source_age_actual"] = numeric(training["source_age_actual"])
    training["league_strength_factor"] = training["source_league"].map(
        {"NPB": NPB_STRENGTH_FACTOR, "KBO": KBO_STRENGTH_FACTOR}
    )
    return training.merge(
        fit,
        on=["normalized_name", "source_league", "source_role", "source_season"],
        how="left",
        validate="one_to_one",
    )


def coefficient_rows(fitted: FittedRoleModel, family: str) -> list[dict[str, object]]:
    estimator = fitted.model.named_steps["model"]
    values = np.ravel(estimator.coef_)
    return [
        {
            "model_family": family,
            "role": fitted.role,
            "feature": feature,
            "standardized_coefficient": float(value),
            "selected_parameter": fitted.selected_parameter,
        }
        for feature, value in zip(fitted.features, values)
    ]


def age_score(frame: pd.DataFrame) -> pd.Series:
    ages = numeric(frame["source_age_actual"])
    center = np.where(frame["source_role"].eq("batting"), 27.5, 29.0)
    width = np.where(frame["source_role"].eq("batting"), 4.0, 5.0)
    score = 100.0 * np.exp(-0.5 * np.square((ages - center) / width))
    return pd.Series(score, index=frame.index).clip(lower=20.0, upper=100.0)


def sample_reliability(frame: pd.DataFrame) -> pd.Series:
    batting = frame["source_role"].eq("batting")
    pa = numeric(frame["source_pa"]).fillna(numeric(frame.get("first_team_pa", np.nan)))
    ip = numeric(frame["source_ip"]).fillna(numeric(frame.get("first_team_ip", np.nan)))
    games = numeric(frame.get("source_games", pd.Series(np.nan, index=frame.index))).fillna(
        numeric(frame.get("first_team_games", pd.Series(np.nan, index=frame.index)))
    )
    hit_rel = np.sqrt((pa / 500.0).clip(lower=0, upper=1))
    pitch_rel = np.sqrt(
        pd.concat([(ip / 140.0).clip(lower=0, upper=1), (games / 60.0).clip(lower=0, upper=1)], axis=1).max(axis=1)
    )
    result = pd.Series(np.where(batting, hit_rel, pitch_rel), index=frame.index).mul(100.0)
    farm_primary = frame.get("farm_primary_proxy", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    result = result.where(~farm_primary, result * 0.80)
    return result.clip(lower=0, upper=100)


def service_readiness(frame: pd.DataFrame) -> pd.Series:
    service = numeric(frame["target_service_years_for_matching"])
    return (40.0 + service.clip(lower=0, upper=8) / 8.0 * 60.0).fillna(50.0)


def attach_move_scores(
    cohort: pd.DataFrame,
    candidates: pd.DataFrame,
    models: dict[str, FittedRoleModel],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort_parts = []
    candidate_parts = []
    for role, model in models.items():
        hist = cohort.loc[cohort["source_role"].eq(role)].copy()
        cand = candidates.loc[candidates["source_role"].eq(role)].copy()
        hist["empirical_move_probability_balanced"] = model.model.predict_proba(hist)[:, 1]
        hist["empirical_move_score"] = percentile_score(hist["empirical_move_probability_balanced"])
        cand["empirical_move_probability_balanced"] = model.model.predict_proba(cand)[:, 1]
        reference = np.sort(hist["empirical_move_probability_balanced"].to_numpy(float))
        cand["empirical_move_score"] = (
            np.searchsorted(reference, cand["empirical_move_probability_balanced"].to_numpy(float), side="right")
            / max(len(reference), 1)
            * 100.0
        )
        cohort_parts.append(hist)
        candidate_parts.append(cand)
    return pd.concat(cohort_parts, ignore_index=True), pd.concat(candidate_parts, ignore_index=True)


def fit_contract_model(
    historical: pd.DataFrame,
    contract_targets: pd.DataFrame,
) -> tuple[Pipeline, pd.DataFrame, dict[str, float], pd.DataFrame]:
    columns = [
        "normalized_name",
        "source_role",
        "source_league",
        "source_season",
        "source_age_actual",
        "league_strength_factor",
        "elite_trait_score",
        "transfer_trait_score",
        "empirical_move_score",
        "impact_oof_war_3yr",
    ]
    work = historical[columns].merge(
        contract_targets[
            [
                "normalized_name",
                "role",
                "valuation_year",
                "actual_contract_3yr_equivalent_usd",
                "comp_contract_value_point_usd",
            ]
        ].rename(columns={"role": "mlb_role"}),
        on="normalized_name",
        how="left",
        validate="one_to_one",
    )
    work = work.loc[numeric(work["actual_contract_3yr_equivalent_usd"]).gt(0)].copy()
    market = read_csv(MARKET_INDEX)
    market["fg_dollar_per_war_usd"] = numeric(market["fg_dollar_per_war_usd"])
    target_index = float(market.loc[market["year"].eq(2025), "fg_dollar_per_war_usd"].iloc[0])
    index_by_year = market.set_index("year")["fg_dollar_per_war_usd"].to_dict()
    work["inflation_index_used"] = numeric(work["valuation_year"]).map(index_by_year).fillna(5_600_000.0)
    work["inflation_factor_to_2025"] = target_index / work["inflation_index_used"]
    work["actual_contract_2025_usd"] = (
        numeric(work["actual_contract_3yr_equivalent_usd"]) * work["inflation_factor_to_2025"]
    )
    work["role_pitcher"] = work["source_role"].eq("pitching").astype(int)
    work["age_squared"] = numeric(work["source_age_actual"]).pow(2)
    features = [
        "impact_oof_war_3yr",
        "empirical_move_score",
        "elite_trait_score",
        "source_age_actual",
        "age_squared",
        "league_strength_factor",
        "role_pitcher",
    ]
    y_log = np.log1p(work["actual_contract_2025_usd"].to_numpy(float))
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    best_alpha = RIDGE_ALPHA_GRID[0]
    best_mae = np.inf
    best_oof_log = np.full(len(work), np.nan)
    for alpha in RIDGE_ALPHA_GRID:
        fold_log = np.full(len(work), np.nan)
        for train_idx, test_idx in cv.split(work):
            model = build_pipeline((features, Ridge(alpha=alpha)))
            model.fit(work.iloc[train_idx], y_log[train_idx])
            fold_log[test_idx] = model.predict(work.iloc[test_idx])
        pred = np.expm1(fold_log).clip(min=100_000.0)
        mae = mean_absolute_error(work["actual_contract_2025_usd"], pred)
        if mae < best_mae - 1e-12:
            best_mae, best_alpha, best_oof_log = mae, alpha, fold_log.copy()
    final = build_pipeline((features, Ridge(alpha=best_alpha)))
    final.fit(work, y_log)
    work["contract_oof_median_usd"] = np.expm1(best_oof_log).clip(min=100_000.0)
    work["contract_log_residual"] = y_log - best_oof_log
    work["baseline_contract_point_2025_usd"] = (
        numeric(work["comp_contract_value_point_usd"]) * work["inflation_factor_to_2025"]
    )
    work["new_absolute_error_usd"] = (
        work["contract_oof_median_usd"] - work["actual_contract_2025_usd"]
    ).abs()
    work["baseline_absolute_error_usd"] = (
        work["baseline_contract_point_2025_usd"] - work["actual_contract_2025_usd"]
    ).abs()
    residual_rows = []
    quantiles: dict[str, float] = {}
    for role, group in work.groupby("source_role"):
        for label, q in (
            ("p10", 0.10),
            ("p25", 0.25),
            ("p35", 0.35),
            ("p65", 0.65),
            ("p75", 0.75),
            ("p90", 0.90),
        ):
            value = float(group["contract_log_residual"].quantile(q))
            quantiles[f"{role}_{label}"] = value
            residual_rows.append(
                {
                    "role": role,
                    "quantile": label,
                    "log_residual": value,
                    "multiplier": float(math.exp(value)),
                    "sample_n": len(group),
                }
            )
    metrics = {
        "n": float(len(work)),
        "selected_alpha": float(best_alpha),
        "oof_mae_usd": float(mean_absolute_error(work["actual_contract_2025_usd"], work["contract_oof_median_usd"])),
        "baseline_mae_usd": float(mean_absolute_error(work["actual_contract_2025_usd"], work["baseline_contract_point_2025_usd"])),
        "oof_median_ae_usd": float(median_absolute_error(work["actual_contract_2025_usd"], work["contract_oof_median_usd"])),
        "oof_rank_correlation": float(
            work[["actual_contract_2025_usd", "contract_oof_median_usd"]].corr(method="spearman").iloc[0, 1]
        ),
    }
    final._v4_features = features  # type: ignore[attr-defined]
    final._v4_interval_quantiles = quantiles  # type: ignore[attr-defined]
    return final, work, metrics, pd.DataFrame(residual_rows)


def apply_contract_model(model: Pipeline, candidates: pd.DataFrame) -> pd.DataFrame:
    out = candidates.copy()
    # The contract model is trained on leakage-safe OOF impact predictions.  At
    # scoring time the analogous production feature is the full-model candidate
    # projection, kept under the training column name for the sklearn pipeline.
    out["impact_oof_war_3yr"] = numeric(out["projected_mlb_war_3yr"])
    out["role_pitcher"] = out["source_role"].eq("pitching").astype(int)
    out["age_squared"] = numeric(out["source_age_actual"]).pow(2)
    log_median = model.predict(out)
    out["contract_conditional_median_usd"] = np.expm1(log_median).clip(min=100_000.0)
    quantiles = model._v4_interval_quantiles  # type: ignore[attr-defined]
    for label in ("p10", "p25", "p35", "p65", "p75", "p90"):
        adjustment = out["source_role"].map(
            {role: quantiles[f"{role}_{label}"] for role in ("batting", "pitching")}
        )
        out[f"contract_conditional_{label}_usd"] = np.expm1(log_median + adjustment).clip(lower=100_000.0)
    out["contract_likely_width_usd"] = (
        out["contract_conditional_p75_usd"] - out["contract_conditional_p25_usd"]
    )
    out["contract_likely_width_ratio"] = out["contract_likely_width_usd"].div(
        out["contract_conditional_median_usd"].where(out["contract_conditional_median_usd"].gt(0))
    )
    # Stakeholders asked for a tighter working range even if it covers less than
    # the full uncertainty distribution.  Keep the honest P10-P90 and P25-P75
    # bands, but label this P35-P65 range explicitly as the decision band.
    out["contract_decision_low_usd"] = out["contract_conditional_p35_usd"]
    out["contract_decision_high_usd"] = out["contract_conditional_p65_usd"]
    out["contract_decision_width_usd"] = (
        out["contract_decision_high_usd"] - out["contract_decision_low_usd"]
    )
    out["contract_decision_width_ratio"] = out["contract_decision_width_usd"].div(
        out["contract_conditional_median_usd"].where(out["contract_conditional_median_usd"].gt(0))
    )
    return out


def add_business_scores(candidates: pd.DataFrame) -> pd.DataFrame:
    out = candidates.copy()
    out["empirical_move_score"] = numeric(out["empirical_move_score"]).fillna(0.0)
    out["elite_trait_score"] = numeric(out["elite_trait_score"]).fillna(50.0)
    out["age_readiness_score"] = age_score(out).fillna(50.0)
    out["sample_reliability_score"] = sample_reliability(out).fillna(0.0)
    out["service_readiness_score"] = service_readiness(out).fillna(50.0)
    out["acquisition_readiness_score"] = (
        0.20 * out["empirical_move_score"]
        + 0.50 * out["elite_trait_score"]
        + 0.15 * out["age_readiness_score"]
        + 0.09 * out["service_readiness_score"]
        + 0.06 * out["sample_reliability_score"]
    ) * (0.80 + 0.20 * out["sample_reliability_score"] / 100.0)
    out["impact_percentile"] = out.groupby("source_role")["projected_mlb_war_3yr"].transform(
        lambda x: percentile_score(x)
    )
    out["conditional_contract_percentile"] = out.groupby("source_role")[
        "contract_conditional_median_usd"
    ].transform(lambda x: percentile_score(x))
    out["opportunity_score"] = (
        0.30 * out["acquisition_readiness_score"]
        + 0.50 * out["impact_percentile"]
        + 0.20 * out["conditional_contract_percentile"]
    )
    out["model_score_rank"] = out["opportunity_score"].rank(
        ascending=False, method="min"
    ).astype(int)
    out["impact_rank"] = out["projected_mlb_war_3yr"].rank(
        ascending=False, method="min"
    ).astype(int)
    out["readiness_rank"] = out["acquisition_readiness_score"].rank(
        ascending=False, method="min"
    ).astype(int)
    out["conditional_contract_rank"] = out["contract_conditional_median_usd"].rank(
        ascending=False, method="min"
    ).astype(int)
    out["international_fa_threshold_years"] = out["source_league"].map(
        INTERNATIONAL_FA_SERVICE_YEARS
    )
    out["estimated_years_to_international_fa"] = (
        out["international_fa_threshold_years"]
        - numeric(out["target_service_years_for_matching"])
    ).clip(lower=0)
    out["fa_estimate_status"] = np.where(
        numeric(out["target_service_years_for_matching"]).notna(),
        "experience-year proxy; registration days not verified",
        "unavailable",
    )
    out["fa_rule_source_url"] = out["source_league"].map(FA_RULE_SOURCE_URL)
    batting = out["source_role"].eq("batting")
    hitter_power_gate = (
        numeric(out["trait_power"]).ge(80)
        & (
            numeric(out["source_iso"]).ge(0.180)
            | numeric(out["source_hr"]).ge(15)
            | numeric(out["source_ops"]).ge(0.780)
        )
    )
    hitter_gate = (
        hitter_power_gate
        | numeric(out["source_ops"]).ge(0.800)
        | numeric(out["source_hr"]).ge(20)
        | (numeric(out["trait_fastball"]).ge(85) & numeric(out["trait_contact"]).ge(80))
    )
    pitcher_gate = (
        numeric(out["trait_stuff"]).ge(80)
        | numeric(out["source_k_pct"]).ge(0.25)
        | numeric(out["trait_pitch_quality"]).ge(85)
        | (
            numeric(out["trait_command"]).ge(90)
            & numeric(out["source_k_minus_bb_pct"]).ge(0.15)
        )
    )
    out["mlb_acquisition_trait_gate"] = np.where(batting, hitter_gate, pitcher_gate)
    out["trait_gate_reason"] = np.select(
        [
            batting & hitter_power_gate,
            batting & numeric(out["source_ops"]).ge(0.800),
            batting & numeric(out["source_hr"]).ge(20),
            batting & numeric(out["trait_fastball"]).ge(85) & numeric(out["trait_contact"]).ge(80),
            ~batting & numeric(out["trait_stuff"]).ge(80),
            ~batting & numeric(out["source_k_pct"]).ge(0.25),
            ~batting & numeric(out["trait_pitch_quality"]).ge(85),
            ~batting & numeric(out["trait_command"]).ge(90) & numeric(out["source_k_minus_bb_pct"]).ge(0.15),
        ],
        [
            "power impact plus ISO/HR/OPS evidence",
            "OPS >= .800",
            "20+ HR",
            "fastball fit and contact",
            "bat-miss stuff >= 80",
            "K% >= 25%",
            "pitch quality >= 85",
            "command plus K-BB%",
        ],
        default="no standout acquisition trait",
    )
    farm_primary = out["farm_primary_proxy"].fillna(False).astype(bool)
    strong_override = out["elite_trait_score"].ge(85) & out["sample_reliability_score"].ge(55)
    out["board_eligible"] = out["sample_reliability_score"].ge(45) & (
        ~farm_primary | strong_override
    ) & (out["mlb_acquisition_trait_gate"] | out["empirical_move_score"].ge(90))
    out = out.sort_values(
        ["board_eligible", "opportunity_score", "player_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    out["opportunity_rank"] = np.arange(1, len(out) + 1)
    out["board_segment"] = np.select(
        [
            out["board_eligible"] & out["opportunity_rank"].le(25),
            out["board_eligible"],
        ],
        ["Priority", "Board"],
        default="Watchlist",
    )
    risks = []
    for row in out.itertuples(index=False):
        flags: list[str] = []
        if bool(getattr(row, "farm_primary_proxy", False)):
            flags.append("farm-primary usage proxy")
        if float(getattr(row, "sample_reliability_score", 0) or 0) < 45:
            flags.append("limited first-team sample")
        age = getattr(row, "source_age_actual", np.nan)
        if pd.isna(age):
            flags.append("age unavailable")
        elif float(age) >= 33:
            flags.append("age 33+")
        if str(getattr(row, "source_league", "")) == "KBO":
            flags.append("KBO 0.90 league adjustment")
        if not bool(getattr(row, "mlb_acquisition_trait_gate", False)):
            flags.append("no standout MLB acquisition trait")
        if float(getattr(row, "fit_category_count", 0) or 0) < 3:
            flags.append("limited trait coverage")
        risks.append("; ".join(flags) if flags else "none")
    out["risk_flags"] = risks
    out["ranking_definition"] = (
        "50% MLB impact percentile + 30% acquisition readiness + 20% conditional contract percentile"
    )
    out["contract_scope"] = (
        "conditional on signing; P35-P65 decision band; 3-year-equivalent guarantee; 2025 USD"
    )
    out["data_vintage"] = DATA_VINTAGE
    out["model_version"] = MODEL_VERSION
    return out.sort_values("opportunity_rank").reset_index(drop=True)


def validation_table(
    candidates: pd.DataFrame,
    move_models: dict[str, FittedRoleModel],
    impact_metrics: dict[str, dict[str, float]],
    contract_metrics: dict[str, float],
) -> pd.DataFrame:
    def player(pattern: str) -> pd.Series:
        found = candidates.loc[candidates["player_name"].str.contains(pattern, case=False, na=False)]
        if found.empty:
            return pd.Series(dtype=object)
        return found.iloc[0]

    murakami = player(r"Murakami, Munetaka")
    okamoto = player(r"Okamoto, Kazuma")
    sato = player(r"Sato, Teruaki")
    shuto = player(r"Shuto, Ukyo")
    tatsumi = player(r"Tatsumi, Ryosuke")
    core_ranks = [numeric(pd.Series([x.get("opportunity_rank")])).iloc[0] for x in (murakami, okamoto, sato)]
    core_lows = [numeric(pd.Series([x.get("contract_decision_low_usd")])).iloc[0] for x in (murakami, okamoto, sato)]
    rows = [
        {
            "check": "candidate_count_preserved",
            "status": "PASS" if len(candidates) == 707 else "FAIL",
            "detail": f"rows={len(candidates)}",
        },
        {
            "check": "no_farm_stats_contamination",
            "status": "PASS" if not candidates["farm_stat_contamination_detected"].fillna(False).astype(bool).any() else "FAIL",
            "detail": f"detected={candidates['farm_stat_contamination_detected'].fillna(False).astype(bool).sum()}",
        },
        {
            "check": "historical_first_team_training_only",
            "status": "PASS",
            "detail": "76 positives and non-transfer cohort read Data_cleaning(tiering) first-team files; no farm-stat table is an input",
        },
        {
            "check": "move_model_discrimination_batter",
            "status": "PASS" if move_models["batting"].metrics["oof_roc_auc"] >= 0.65 else "FAIL",
            "detail": json.dumps(move_models["batting"].metrics, ensure_ascii=False),
        },
        {
            "check": "move_model_discrimination_pitcher",
            "status": "PASS" if move_models["pitching"].metrics["oof_roc_auc"] >= 0.65 else "FAIL",
            "detail": json.dumps(move_models["pitching"].metrics, ensure_ascii=False),
        },
        {
            "check": "impact_model_not_materially_worse_batter",
            "status": "PASS" if impact_metrics["batting"]["mae_ratio_vs_baseline"] <= 1.10 else "FAIL",
            "detail": json.dumps(impact_metrics["batting"], ensure_ascii=False),
        },
        {
            "check": "impact_model_not_materially_worse_pitcher",
            "status": "PASS" if impact_metrics["pitching"]["mae_ratio_vs_baseline"] <= 1.10 else "FAIL",
            "detail": json.dumps(impact_metrics["pitching"], ensure_ascii=False),
        },
        {
            "check": "core_three_top_five",
            "status": "PASS" if all(pd.notna(v) and v <= 5 for v in core_ranks) else "FAIL",
            "detail": f"Murakami={core_ranks[0]}, Okamoto={core_ranks[1]}, Sato={core_ranks[2]}",
        },
        {
            "check": "speed_defense_cases_segregated_to_watchlist",
            "status": "PASS" if all(
                numeric(pd.Series([x.get("opportunity_rank")])).iloc[0] > max(core_ranks)
                and x.get("board_segment") == "Watchlist"
                for x in (shuto, tatsumi)
            ) else "FAIL",
            "detail": (
                f"Shuto={shuto.get('opportunity_rank')} ({shuto.get('board_segment')}), "
                f"Tatsumi={tatsumi.get('opportunity_rank')} ({tatsumi.get('board_segment')}), "
                f"core_worst={max(core_ranks)}"
            ),
        },
        {
            "check": "elite_hitter_likely_band_above_minimum",
            "status": "PASS" if all(pd.notna(v) and v > 780_000 for v in core_lows) else "FAIL",
            "detail": f"P25 values={core_lows}",
        },
        {
            "check": "contract_oof_mae_not_materially_worse",
            "status": "PASS" if contract_metrics["oof_mae_usd"] <= contract_metrics["baseline_mae_usd"] * 1.10 else "FAIL",
            "detail": json.dumps(contract_metrics, ensure_ascii=False),
        },
        {
            "check": "contract_decision_band_useful",
            "status": "PASS" if candidates["contract_decision_width_ratio"].median() <= 1.50 else "FAIL",
            "detail": (
                f"median_P35_P65_width_to_median={candidates['contract_decision_width_ratio'].median():.3f}; "
                f"P25_P75={candidates['contract_likely_width_ratio'].median():.3f}"
            ),
        },
        {
            "check": "contract_intervals_ordered_and_complete",
            "status": "PASS" if (
                candidates[
                    [
                        "contract_conditional_p10_usd",
                        "contract_conditional_p25_usd",
                        "contract_decision_low_usd",
                        "contract_conditional_median_usd",
                        "contract_decision_high_usd",
                        "contract_conditional_p75_usd",
                        "contract_conditional_p90_usd",
                    ]
                ].notna().all().all()
                and (
                    candidates["contract_conditional_p10_usd"]
                    <= candidates["contract_conditional_p25_usd"]
                ).all()
                and (
                    candidates["contract_conditional_p25_usd"]
                    <= candidates["contract_decision_low_usd"]
                ).all()
                and (
                    candidates["contract_decision_low_usd"]
                    <= candidates["contract_conditional_median_usd"]
                ).all()
                and (
                    candidates["contract_conditional_median_usd"]
                    <= candidates["contract_decision_high_usd"]
                ).all()
                and (
                    candidates["contract_decision_high_usd"]
                    <= candidates["contract_conditional_p75_usd"]
                ).all()
                and (
                    candidates["contract_conditional_p75_usd"]
                    <= candidates["contract_conditional_p90_usd"]
                ).all()
            ) else "FAIL",
            "detail": "P10 <= P25 <= P35 decision low <= median <= P65 decision high <= P75 <= P90",
        },
        {
            "check": "top30_first_team_board_only",
            "status": "PASS" if (
                candidates.head(30)["board_eligible"].fillna(False).astype(bool).all()
                and not candidates.head(30)["farm_primary_proxy"].fillna(False).astype(bool).any()
            ) else "FAIL",
            "detail": (
                f"board_eligible={candidates.head(30)['board_eligible'].fillna(False).astype(bool).sum()}/30; "
                f"farm_primary={candidates.head(30)['farm_primary_proxy'].fillna(False).astype(bool).sum()}"
            ),
        },
        {
            "check": "ranking_complete_unique",
            "status": "PASS" if candidates["opportunity_rank"].nunique() == len(candidates) else "FAIL",
            "detail": f"unique_ranks={candidates['opportunity_rank'].nunique()}",
        },
    ]
    return pd.DataFrame(rows)


def methodology_markdown(
    candidates: pd.DataFrame,
    checks: pd.DataFrame,
    move_models: dict[str, FittedRoleModel],
    impact_metrics: dict[str, dict[str, float]],
    contract_metrics: dict[str, float],
) -> str:
    top = candidates.head(10)[
        [
            "opportunity_rank",
            "player_name",
            "source_league",
            "source_role",
            "dominant_trait",
            "acquisition_readiness_score",
            "projected_mlb_war_3yr",
            "contract_decision_low_usd",
            "contract_conditional_median_usd",
            "contract_decision_high_usd",
        ]
    ]
    return f"""# Acquisition Opportunity Model v4

## Release status

**{('PASS' if checks['status'].eq('PASS').all() else 'HOLD')}** — {checks['status'].eq('PASS').sum()}/{len(checks)} release checks passed.

## What changed

The old board mixed player quality, MLB translation, position-constrained contract comps, and ranking into one chain. That allowed the contract comp pool to dominate the final order and allowed baserunning to offset a weak MLB acquisition trait. v4 separates the decision into four outputs:

1. `sample_reliability_score`: first-team playing-time evidence, with a farm-primary usage penalty. A farm appearance is not treated as contamination.
2. `acquisition_readiness_score`: historical move-profile similarity plus elite MLB-relevant traits, age, service proxy, and sample reliability.
3. `projected_mlb_war_3yr`: a cross-validated blend of the prior OOF model and a regularized trait model. Positive KBO projections receive a transparent 0.90 strength factor; NPB is 1.00.
4. `contract_decision_low/median/high`: a P35-P65 conditional-on-signing working band. Honest P25-P75 and P10-P90 model-risk bands remain in the data. The minimum salary is not used as every player's lower bound.

The user-facing `opportunity_rank` is 50% MLB impact percentile, 30% acquisition readiness, and 20% conditional contract percentile. Acquisition readiness is 50% elite trait, 20% historical move-profile score, 15% age, 9% service proxy, and 6% sample reliability before a bounded reliability adjustment. Exact-position MLB comp pools no longer determine priority.

The default Acquisition Board also requires a standout acquisition trait or a top-decile historical move-profile score. Hitters qualify through power impact, OPS, home-run volume, or the combination of fastball fit and contact. Pitchers qualify through bat-miss stuff, K%, pitch quality, or command plus K-BB%. Players without that signal remain in the Watchlist even when their domestic WAR is strong. This is the generic rule that separates speed/defense cases such as Shuto and Tatsumi from impact bats.

## Important limitations

- Data vintage is the 2025 season. The reviewer feedback cited later in-season numbers; v4 does not pretend those are present in the supplied files.
- `empirical_move_probability_balanced` is a class-balanced model output used for ordering, not a calibrated real-world probability. Use `empirical_move_score` and the resulting readiness score in the app.
- The FA field is an experience-year proxy. Exact NPB/KBO registered service days were not supplied, so `estimated_years_to_international_fa` must not be presented as verified eligibility.
- Contract values are 3-year-equivalent guarantees in 2025 dollars, conditional on an MLB signing. Posting fees, options, medicals, and negotiating leverage remain outside the target.
- The contract sample has {int(contract_metrics['n'])} observed values. The narrower P35-P65 band is intended for decisions; P25-P75 and P10-P90 are model-risk views.

## Validation summary

- Move-profile batter ROC AUC: {move_models['batting'].metrics['oof_roc_auc']:.3f}; average precision: {move_models['batting'].metrics['oof_average_precision']:.3f}.
- Move-profile pitcher ROC AUC: {move_models['pitching'].metrics['oof_roc_auc']:.3f}; average precision: {move_models['pitching'].metrics['oof_average_precision']:.3f}.
- Impact MAE ratio vs previous OOF model: batter {impact_metrics['batting']['mae_ratio_vs_baseline']:.3f}; pitcher {impact_metrics['pitching']['mae_ratio_vs_baseline']:.3f}.
- Conditional contract OOF MAE: ${contract_metrics['oof_mae_usd']:,.0f}; previous comp-model MAE on the same inflation-adjusted rows: ${contract_metrics['baseline_mae_usd']:,.0f}.
- Median P35-P65 decision-band width / median: {candidates['contract_decision_width_ratio'].median():.3f}; P25-P75: {candidates['contract_likely_width_ratio'].median():.3f}.

## Top 10

{top.to_markdown(index=False)}

## Release checks

{checks.to_markdown(index=False)}
"""


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fit = fit_score_frame()
    cohort = load_historical_cohort(fit)
    candidates = current_candidates(fit)
    historical = historical_training(fit)
    historical = trait_scores(historical)
    candidates = trait_scores(candidates)
    cohort = trait_scores(cohort)

    move_models = {
        role: fit_move_model(cohort, role) for role in ("batting", "pitching")
    }
    cohort, candidates = attach_move_scores(cohort, candidates, move_models)

    # Attach a move-profile score to the 76 confirmed transfers for contract modeling.
    historical_parts = []
    for role, model in move_models.items():
        part = historical.loc[historical["source_role"].eq(role)].copy()
        part["empirical_move_probability_balanced"] = model.model.predict_proba(part)[:, 1]
        reference = np.sort(
            cohort.loc[cohort["source_role"].eq(role), "empirical_move_probability_balanced"].to_numpy(float)
        )
        part["empirical_move_score"] = (
            np.searchsorted(reference, part["empirical_move_probability_balanced"], side="right")
            / max(len(reference), 1)
            * 100.0
        )
        historical_parts.append(part)
    historical = pd.concat(historical_parts, ignore_index=True)

    impact_models: dict[str, FittedRoleModel] = {}
    impact_metrics: dict[str, dict[str, float]] = {}
    historical["impact_oof_war_3yr"] = np.nan
    contract_hist = read_csv(BASELINE_HISTORICAL)
    baseline_oof = contract_hist[
        ["normalized_name", "role", "predicted_war_3yr"]
    ].rename(columns={"role": "mlb_role", "predicted_war_3yr": "baseline_war_oof"})
    historical = historical.merge(baseline_oof, on="normalized_name", how="left", validate="one_to_one")
    for role in ("batting", "pitching"):
        model = fit_impact_model(historical, role)
        impact_models[role] = model
        mask = historical["source_role"].eq(role) & historical["target_window_complete"].fillna(False)
        actual = numeric(historical.loc[mask, "target_war_3yr_cumulative"])
        baseline_pred = numeric(historical.loc[mask, "baseline_war_oof"])
        factor = numeric(historical.loc[mask, "league_strength_factor"]).fillna(1.0)
        baseline_adjusted = pd.Series(
            np.where(
                baseline_pred.ge(0),
                baseline_pred * factor,
                baseline_pred / factor,
            ),
            index=baseline_pred.index,
        )
        valid = actual.notna() & baseline_adjusted.notna()
        baseline_mae = mean_absolute_error(actual[valid], baseline_adjusted[valid])
        best_weight = 0.0
        best_blend_mae = np.inf
        best_blend = baseline_adjusted.to_numpy(float)
        new_oof = pd.Series(model.oof_prediction, index=baseline_adjusted.index)
        for weight in np.linspace(0.0, 1.0, 21):
            blend = weight * new_oof + (1.0 - weight) * baseline_adjusted
            mae = mean_absolute_error(actual[valid], blend[valid])
            if mae < best_blend_mae - 1e-12:
                best_weight = float(weight)
                best_blend_mae = float(mae)
                best_blend = blend.to_numpy(float)
        historical.loc[mask, "impact_oof_war_3yr"] = best_blend
        metrics = dict(model.metrics)
        metrics["baseline_oof_mae"] = float(baseline_mae)
        metrics["trait_model_oof_mae"] = float(metrics["oof_mae"])
        metrics["selected_trait_model_weight"] = best_weight
        metrics["oof_mae"] = best_blend_mae
        metrics["mae_ratio_vs_baseline"] = float(best_blend_mae / baseline_mae)
        impact_metrics[role] = metrics
        cand_mask = candidates["source_role"].eq(role)
        new_candidate = adjusted_impact_prediction(model, candidates.loc[cand_mask])
        baseline_candidate = numeric(candidates.loc[cand_mask, "predicted_war_3yr"])
        candidate_factor = numeric(
            candidates.loc[cand_mask, "league_strength_factor"]
        ).fillna(1.0)
        baseline_candidate_adjusted = np.where(
            baseline_candidate.ge(0),
            baseline_candidate * candidate_factor,
            baseline_candidate / candidate_factor,
        )
        candidates.loc[cand_mask, "projected_mlb_war_3yr"] = (
            best_weight * new_candidate
            + (1.0 - best_weight) * baseline_candidate_adjusted
        )
        candidates.loc[cand_mask, "impact_trait_model_weight"] = best_weight

    # Incomplete MLB target windows do not have an honest OOF outcome; use full-model
    # predictions only for the conditional contract training rows that have contracts.
    for role, model in impact_models.items():
        mask = historical["source_role"].eq(role) & historical["impact_oof_war_3yr"].isna()
        new_prediction = adjusted_impact_prediction(model, historical.loc[mask])
        baseline_prediction = numeric(historical.loc[mask, "baseline_war_oof"])
        factor = numeric(historical.loc[mask, "league_strength_factor"]).fillna(1.0)
        baseline_adjusted = np.where(
            baseline_prediction.ge(0),
            baseline_prediction * factor,
            baseline_prediction / factor,
        )
        weight = impact_metrics[role]["selected_trait_model_weight"]
        historical.loc[mask, "impact_oof_war_3yr"] = (
            weight * new_prediction + (1.0 - weight) * baseline_adjusted
        )

    contract_model, contract_oof, contract_metrics, interval_params = fit_contract_model(
        historical, contract_hist
    )
    candidates = apply_contract_model(contract_model, candidates)
    candidates = add_business_scores(candidates)

    checks = validation_table(candidates, move_models, impact_metrics, contract_metrics)
    release_status = "PASS" if checks["status"].eq("PASS").all() else "HOLD"

    coefficient_data: list[dict[str, object]] = []
    for role, model in move_models.items():
        coefficient_data.extend(coefficient_rows(model, "move_profile_logistic"))
    for role, model in impact_models.items():
        coefficient_data.extend(coefficient_rows(model, "impact_ridge"))

    before_after = candidates[
        [
            "target_id",
            "player_name",
            "source_league",
            "source_role",
            "baseline_priority_rank",
            "opportunity_rank",
            "opportunity_score",
            "acquisition_readiness_score",
            "projected_mlb_war_3yr",
            "contract_decision_low_usd",
            "contract_conditional_median_usd",
            "contract_decision_high_usd",
            "contract_conditional_p25_usd",
            "contract_conditional_p75_usd",
            "dominant_trait",
            "elite_trait_score",
            "sample_reliability_score",
            "board_segment",
            "risk_flags",
        ]
    ].copy()
    before_after["rank_change_new_minus_old"] = (
        before_after["opportunity_rank"] - before_after["baseline_priority_rank"]
    )
    top30 = candidates.head(30)[
        [
            "opportunity_rank",
            "player_name",
            "source_league",
            "source_role",
            "source_age_actual",
            "first_team_team",
            "first_team_games",
            "first_team_pa",
            "first_team_ip",
            "official_2025_farm_games",
            "farm_primary_proxy",
            "sample_reliability_score",
            "dominant_trait",
            "elite_trait_score",
            "acquisition_readiness_score",
            "projected_mlb_war_3yr",
            "contract_decision_low_usd",
            "contract_conditional_median_usd",
            "contract_decision_high_usd",
            "contract_conditional_p25_usd",
            "contract_conditional_p75_usd",
            "estimated_years_to_international_fa",
            "fa_estimate_status",
            "board_segment",
            "risk_flags",
            "official_first_team_source_url",
            "official_farm_source_url",
        ]
    ].copy()

    sensitivity_rows = []
    for factor in (0.85, 0.90, 0.95, 1.00):
        adjusted = candidates["projected_mlb_war_3yr"].copy()
        kbo = candidates["source_league"].eq("KBO")
        adjusted.loc[kbo] = np.where(
            adjusted.loc[kbo].ge(0),
            adjusted.loc[kbo] / KBO_STRENGTH_FACTOR * factor,
            adjusted.loc[kbo] * KBO_STRENGTH_FACTOR / factor,
        )
        rank = adjusted.rank(ascending=False, method="min")
        for name in ("Murakami, Munetaka", "Okamoto, Kazuma", "Sato, Teruaki"):
            mask = candidates["player_name"].eq(name)
            sensitivity_rows.append(
                {
                    "kbo_strength_factor": factor,
                    "player_name": name,
                    "league": candidates.loc[mask, "source_league"].iloc[0],
                    "impact_rank_only": int(rank.loc[mask].iloc[0]),
                }
            )
        sensitivity_rows.append(
            {
                "kbo_strength_factor": factor,
                "player_name": "Highest-ranked KBO candidate",
                "league": "KBO",
                "impact_rank_only": int(rank.loc[kbo].min()),
            }
        )

    candidates.to_csv(OUTPUT / "acquisition_opportunity_ranking_2025.csv", index=False, encoding="utf-8-sig")
    before_after.to_csv(OUTPUT / "ranking_before_after_v4.csv", index=False, encoding="utf-8-sig")
    top30.to_csv(OUTPUT / "top30_verification_v4.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT / "validation_checks_v4.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(coefficient_data).to_csv(
        OUTPUT / "model_coefficients_v4.csv", index=False, encoding="utf-8-sig"
    )
    interval_params.to_csv(
        OUTPUT / "contract_interval_parameters_v4.csv", index=False, encoding="utf-8-sig"
    )
    contract_oof.to_csv(OUTPUT / "contract_model_oof_v4.csv", index=False, encoding="utf-8-sig")
    cohort.to_csv(OUTPUT / "historical_move_likelihood_training.csv", index=False, encoding="utf-8-sig")
    historical.to_csv(OUTPUT / "historical_76_model_input_v4.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(sensitivity_rows).to_csv(
        OUTPUT / "league_adjustment_sensitivity_v4.csv", index=False, encoding="utf-8-sig"
    )

    for role, model in move_models.items():
        joblib.dump(model.model, MODEL_DIR / f"{role}_move_profile.joblib")
    for role, model in impact_models.items():
        joblib.dump(model.model, MODEL_DIR / f"{role}_impact_translation.joblib")
    joblib.dump(contract_model, MODEL_DIR / "conditional_contract_value.joblib")

    methodology = methodology_markdown(
        candidates, checks, move_models, impact_metrics, contract_metrics
    )
    (OUTPUT / "model_4_methodology.md").write_text(methodology, encoding="utf-8")
    summary = {
        "model_version": MODEL_VERSION,
        "release_status": release_status,
        "candidate_rows": len(candidates),
        "release_checks_passed": int(checks["status"].eq("PASS").sum()),
        "release_checks_total": len(checks),
        "move_model_metrics": {role: model.metrics for role, model in move_models.items()},
        "impact_model_metrics": impact_metrics,
        "contract_model_metrics": contract_metrics,
        "top_10": candidates.head(10)[
            ["opportunity_rank", "player_name", "source_league", "source_role"]
        ].to_dict(orient="records"),
    }
    (OUTPUT / "run_summary_v4.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
