from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from pipeline.common import norm_name  # noqa: E402


BASEBALL_DIR = Path(
    "external_input /Stats/2026 summer/project/Baseball _Data/codex"
)
MAPPING_DIR = BASEBALL_DIR / "Data_cleaning(mapping)"
TIERING_DIR = BASEBALL_DIR / "Data_cleaning(tiering)"
MAPPING_PATH = MAPPING_DIR / "translation_model_training_pairs.csv"
CONFIRMED_PATH = MAPPING_DIR / "npb_kbo_to_mlb_confirmed.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "translation_model_20260810"

SOURCE_NAME_ALIASES = {
    # NPB source renders Korean surname Lee as Japanese romanization "I".
    "dae ho lee": "deho i",
}


def read_csv(path: Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Unable to read {path}: {last_error}")


def numeric_value(value: object) -> float:
    if value is None or pd.isna(value):
        return np.nan
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    if not text or text.upper() in {"NA", "N/A", "NULL", "-", "--"}:
        return np.nan
    try:
        number = float(text)
    except ValueError:
        return np.nan
    return number if math.isfinite(number) else np.nan


def first_numeric(row: pd.Series, names: Iterable[str]) -> float:
    for name in names:
        if name not in row.index:
            continue
        value = numeric_value(row.get(name))
        if not np.isnan(value):
            return value
    return np.nan


def first_text(row: pd.Series, names: Iterable[str]) -> str | None:
    for name in names:
        if name not in row.index:
            continue
        value = row.get(name)
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text and text.upper() not in {"NA", "N/A", "NULL"}:
            return text
    return None


def rate_value(row: pd.Series, names: Iterable[str]) -> float:
    value = first_numeric(row, names)
    if np.isnan(value):
        return value
    return value / 100.0 if abs(value) > 1.5 else value


def file_path(league: str, role: str, season: int) -> Path:
    league = league.upper()
    return TIERING_DIR / league / f"{league.lower()}_{role}_{season}.csv"


@lru_cache(maxsize=None)
def load_season(league: str, role: str, season: int) -> pd.DataFrame:
    path = file_path(league, role, season)
    if not path.exists():
        return pd.DataFrame()
    frame = read_csv(path)
    if "player_name" not in frame.columns:
        raise ValueError(f"player_name missing in {path}")
    frame = frame.copy()
    frame["_norm_name"] = frame["player_name"].map(norm_name)
    frame["_loose_name"] = frame["player_name"].map(lambda x: norm_name(x, loose=True))
    return frame


def choose_largest_sample(frame: pd.DataFrame, role: str) -> pd.Series:
    if len(frame) == 1:
        return frame.iloc[0]
    if role == "batting":
        candidates = ["pa", "PA", "adv_PA", "npb_intl_standard_PA", "advanced_PA"]
    else:
        candidates = ["IP_decimal", "p_formatted_ip", "IP", "advanced_IP"]
    sample = pd.Series(np.nan, index=frame.index, dtype=float)
    for column in candidates:
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            sample = sample.fillna(values)
    if sample.notna().any():
        return frame.loc[sample.idxmax()]
    return frame.iloc[0]


def find_player_row(
    league: str, role: str, season: int, normalized_name: str
) -> tuple[pd.Series | None, str, int]:
    frame = load_season(league, role, season)
    if frame.empty:
        return None, "source_file_missing", 0
    exact = frame.loc[frame["_norm_name"].eq(normalized_name)]
    if not exact.empty:
        return choose_largest_sample(exact, role), "exact_norm_name", len(exact)
    alias_key = SOURCE_NAME_ALIASES.get(normalized_name)
    if alias_key:
        alias = frame.loc[frame["_norm_name"].eq(alias_key)]
        if len(alias) == 1:
            return alias.iloc[0], "documented_source_name_alias", 1
        if len(alias) > 1:
            return choose_largest_sample(alias, role), "documented_source_name_alias", len(alias)
    loose_key = norm_name(normalized_name, loose=True)
    loose = frame.loc[frame["_loose_name"].eq(loose_key)]
    if len(loose) == 1:
        return loose.iloc[0], "unique_loose_norm_name", 1
    if len(loose) > 1:
        return None, "ambiguous_loose_norm_name", len(loose)
    return None, "name_not_found", 0


def batter_features(row: pd.Series) -> dict[str, Any]:
    pa = first_numeric(row, ["pa", "PA", "adv_PA", "npb_intl_standard_PA", "advanced_PA"])
    avg = first_numeric(row, ["BA", "AVG", "batting_avg", "adv_AVG", "advanced_AVG"])
    obp = first_numeric(row, ["OBP", "on_base_percent", "adv_OBP", "advanced_OBP"])
    slg = first_numeric(row, ["SLG", "slg_percent", "adv_SLG", "advanced_SLG"])
    ops = first_numeric(row, ["OPS", "on_base_plus_slg", "adv_OPS", "advanced_OPS"])
    if np.isnan(ops) and not np.isnan(obp) and not np.isnan(slg):
        ops = obp + slg
    return {
        "source_age": first_numeric(row, ["age", "Age"]),
        "source_pa": pa,
        "source_avg": avg,
        "source_obp": obp,
        "source_slg": slg,
        "source_ops": ops,
        "source_hr": first_numeric(row, ["HR", "home_run"]),
        "source_sb": first_numeric(row, ["SB", "r_total_stolen_base"]),
        "source_war": first_numeric(row, ["WAR", "value_WAR", "npb1_value_WAR"]),
        "source_k_pct": rate_value(row, ["K%_final", "k_percent", "advanced_K%", "adv_K%"]),
        "source_bb_pct": rate_value(row, ["BB%_final", "bb_percent", "advanced_BB%", "adv_BB%"]),
        "source_iso": first_numeric(row, ["ISO_final", "isolated_power", "advanced_ISO", "adv_ISO"]),
        "source_babip": first_numeric(row, ["BABIP_final", "babip", "advanced_BABIP", "adv_BABIP"]),
        "source_z_contact": first_numeric(row, ["bat_contact_z_leaguewide"]),
        "source_z_power": first_numeric(row, ["bat_power_z_leaguewide"]),
        "source_z_discipline": first_numeric(row, ["bat_discipline_z_leaguewide"]),
        "source_z_baserunning": first_numeric(row, ["bat_baserunning_z_leaguewide"]),
        "source_tier_raw": first_numeric(
            row, ["tier_batting_overall_leaguewide_raw", "tier_final_leaguewide_raw"]
        ),
        "source_tier_percentile": first_numeric(
            row,
            [
                "tier_batting_overall_leaguewide_percentile",
                "tier_final_leaguewide_percentile",
            ],
        ),
        "source_fielding_z": first_numeric(row, ["fielding_z_raw"]),
        "source_position": first_text(row, ["position", "tier_pool_position"]),
    }


def pitcher_features(row: pd.Series) -> dict[str, Any]:
    games = first_numeric(row, ["G", "p_game"])
    starts = first_numeric(row, ["GS", "p_starting_p"])
    starter_rate = starts / games if games and not np.isnan(games) and games > 0 else np.nan
    return {
        "source_age": first_numeric(row, ["age", "Age"]),
        "source_ip": first_numeric(row, ["IP_decimal", "p_formatted_ip", "IP", "advanced_IP"]),
        "source_games": games,
        "source_starts": starts,
        "source_starter_rate": starter_rate,
        "source_saves": first_numeric(row, ["SV", "p_save"]),
        "source_holds": first_numeric(row, ["HLD", "p_hold"]),
        "source_war": first_numeric(row, ["WAR", "value_WAR"]),
        "source_k_pct": rate_value(row, ["K%_final", "k_percent", "advanced_K%"]),
        "source_bb_pct": rate_value(row, ["BB%_final", "bb_percent", "advanced_BB%"]),
        "source_k_minus_bb_pct": rate_value(
            row, ["K-BB%_final", "K-BB%_calculated", "advanced_K-BB%"]
        ),
        "source_hr_pct": rate_value(row, ["HR%_calculated"]),
        "source_era": first_numeric(row, ["ERA", "p_era", "advanced_ERA"]),
        "source_fip": first_numeric(row, ["FIP_final", "advanced_FIP"]),
        "source_formula_fip": first_numeric(row, ["NPB_MLB_formula_FIP", "FIP_final"]),
        "source_z_k": first_numeric(row, ["pitch_z_k"]),
        "source_z_bb": first_numeric(row, ["pitch_z_bb"]),
        "source_z_hr": first_numeric(row, ["pitch_z_hr"]),
        "source_z_ip": first_numeric(row, ["pitch_z_ip"]),
        "source_tier_raw": first_numeric(row, ["tier_pitching_overall_raw"]),
        "source_tier_percentile": first_numeric(row, ["tier_pitching_overall_percentile"]),
        "source_role_group": first_text(row, ["role_group"]),
    }


def linear_slope(years: list[int], values: list[float]) -> float:
    pairs = [(year, value) for year, value in zip(years, values) if not np.isnan(value)]
    if len(pairs) < 2:
        return np.nan
    x = np.array([pair[0] for pair in pairs], dtype=float)
    y = np.array([pair[1] for pair in pairs], dtype=float)
    if np.allclose(x, x[0]):
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def recent_trends(
    league: str, role: str, last_season: int, normalized_name: str
) -> tuple[dict[str, float], str]:
    histories: list[tuple[int, dict[str, Any]]] = []
    for season in range(max(1993 if league == "NPB" else 2002, last_season - 4), last_season + 1):
        row, _, _ = find_player_row(league, role, season, normalized_name)
        if row is None:
            continue
        features = batter_features(row) if role == "batting" else pitcher_features(row)
        histories.append((season, features))
    histories = histories[-3:]
    years = [item[0] for item in histories]
    if role == "batting":
        result = {
            "source_recent_ops_slope": linear_slope(
                years, [item[1]["source_ops"] for item in histories]
            ),
            "source_recent_war_slope": linear_slope(
                years, [item[1]["source_war"] for item in histories]
            ),
        }
    else:
        result = {
            "source_recent_fip_slope": linear_slope(
                years, [item[1]["source_formula_fip"] for item in histories]
            ),
            "source_recent_kbb_slope": linear_slope(
                years, [item[1]["source_k_minus_bb_pct"] for item in histories]
            ),
        }
    seasons = ",".join(str(value) for value in years)
    return result, seasons


def compute_age_curves() -> tuple[pd.DataFrame, dict[tuple[str, str], int]]:
    rows: list[dict[str, Any]] = []
    for league in ("NPB", "KBO"):
        start = 1993 if league == "NPB" else 2002
        for role in ("batting", "pitching"):
            observations: list[dict[str, float]] = []
            for season in range(start, 2026):
                frame = load_season(league, role, season)
                if frame.empty:
                    continue
                for _, row in frame.iterrows():
                    if role == "batting":
                        features = batter_features(row)
                        metric = features["source_ops"]
                        weight = features["source_pa"]
                    else:
                        features = pitcher_features(row)
                        metric = first_numeric(row, ["ERA", "p_era", "advanced_ERA"])
                        weight = features["source_ip"]
                    age = features["source_age"]
                    if any(np.isnan(value) for value in (age, metric, weight)):
                        continue
                    if not 21 <= age <= 36 or weight <= 0:
                        continue
                    observations.append({"age": int(round(age)), "metric": metric, "weight": weight})
            obs = pd.DataFrame(observations)
            if obs.empty:
                continue
            for age, group in obs.groupby("age"):
                total_weight = float(group["weight"].sum())
                weighted_metric = float(np.average(group["metric"], weights=group["weight"]))
                rows.append(
                    {
                        "league": league,
                        "role": role,
                        "age": int(age),
                        "weighted_metric": weighted_metric,
                        "total_playing_time": total_weight,
                        "player_season_rows": len(group),
                        "metric": "OPS" if role == "batting" else "ERA",
                    }
                )
    curves = pd.DataFrame(rows)
    peaks: dict[tuple[str, str], int] = {}
    for (league, role), group in curves.groupby(["league", "role"]):
        threshold = (
            3000 if league == "NPB" and role == "batting" else
            1500 if league == "KBO" and role == "batting" else
            1000 if league == "NPB" else 500
        )
        eligible = group.loc[group["total_playing_time"].ge(threshold)]
        if eligible.empty:
            eligible = group
        chosen = (
            eligible.loc[eligible["weighted_metric"].idxmax()]
            if role == "batting"
            else eligible.loc[eligible["weighted_metric"].idxmin()]
        )
        peak_age = int(chosen["age"])
        peaks[(league, role)] = peak_age
        curves.loc[
            curves["league"].eq(league) & curves["role"].eq(role), "eligible_peak_threshold"
        ] = threshold
        curves.loc[
            curves["league"].eq(league) & curves["role"].eq(role), "selected_peak_age"
        ] = peak_age
    for league in ("NPB", "KBO"):
        for role in ("batting", "pitching"):
            peaks.setdefault((league, role), 27)
    return curves, peaks


def mlb_target_window(
    normalized_name: str, role: str, anchor_season: int
) -> dict[str, Any]:
    observed: list[dict[str, float]] = []
    for season in range(anchor_season, anchor_season + 3):
        row, method, candidate_count = find_player_row("MLB", role, season, normalized_name)
        if row is None:
            observed.append(
                {
                    "season": season,
                    "found": False,
                    # Missing season files or ambiguous names are not evidence
                    # of zero MLB production. Plain absence retains the legacy
                    # assumption, but is explicitly flagged below for review.
                    "war": 0.0 if method == "name_not_found" else np.nan,
                    "sample": 0.0,
                    "rate_target": np.nan,
                    "match_method": method,
                    "candidate_count": candidate_count,
                }
            )
            continue
        if role == "batting":
            sample = first_numeric(row, ["pa", "PA", "adv_PA"])
            rate_target = first_numeric(row, ["adv_wRC+"])
        else:
            sample = first_numeric(row, ["IP_decimal", "p_formatted_ip", "IP"])
            rate_target = first_numeric(row, ["FIP_final", "adv_FIP", "FIP"])
        observed.append(
            {
                "season": season,
                "found": True,
                "war": first_numeric(row, ["WAR", "value_WAR"]),
                "sample": sample,
                "rate_target": rate_target,
                "match_method": method,
                "candidate_count": candidate_count,
            }
        )
    war_values = [row["war"] for row in observed if not np.isnan(row["war"])]
    war_complete = all(not np.isnan(row["war"]) for row in observed)
    war_sum = float(sum(war_values)) if war_complete else np.nan
    weights = np.array([row["sample"] for row in observed], dtype=float)
    rates = np.array([row["rate_target"] for row in observed], dtype=float)
    valid = np.isfinite(weights) & np.isfinite(rates) & (weights > 0)
    weighted_rate = float(np.average(rates[valid], weights=weights[valid])) if valid.any() else np.nan
    window_complete = anchor_season + 2 <= 2025
    result = {
        "target_window_start": anchor_season,
        "target_window_end": anchor_season + 2,
        "target_window_complete": window_complete,
        "target_data_complete": war_complete,
        "target_absence_assumption_seasons": ",".join(
            str(row["season"]) for row in observed
            if row["match_method"] == "name_not_found"
        ),
        "target_label_status": (
            "unresolved_source_or_match" if not war_complete else
            "zero_absence_assumption_requires_verification"
            if any(row["match_method"] == "name_not_found" for row in observed)
            else "observed_war_complete"
        ),
        "target_observed_seasons": ",".join(str(row["season"]) for row in observed if row["found"]),
        "target_observed_sample": float(np.nansum(weights)),
        "partial_war_sum": float(sum(war_values)) if war_values else np.nan,
        "partial_rate_weighted": weighted_rate,
        "target_war_3yr_cumulative": war_sum if window_complete else np.nan,
        "target_war_3yr_annual": war_sum / 3.0 if window_complete and not np.isnan(war_sum) else np.nan,
        "target_wrc_plus_3yr": weighted_rate if role == "batting" and window_complete else np.nan,
        "target_fip_3yr": weighted_rate if role == "pitching" and window_complete else np.nan,
        "target_match_detail": ";".join(
            f"{row['season']}:{row['match_method']}:{row['candidate_count']}" for row in observed
        ),
    }
    return result


def position_group(value: object) -> str:
    if value is None or pd.isna(value):
        return "unknown"
    text = str(value).upper()
    if "C" == text or text.startswith("C/"):
        return "catcher"
    if any(token in text for token in ("1B", "2B", "3B", "SS", "IF")):
        return "infield"
    if any(token in text for token in ("LF", "CF", "RF", "OF")):
        return "outfield"
    if "DH" in text:
        return "dh"
    return "unknown"


def role_indicator(value: object) -> float:
    if value is None or pd.isna(value):
        return np.nan
    return 1.0 if "starter" in str(value).lower() else 0.0


def create_feature_record(
    player_name: str,
    normalized_name: str,
    league: str,
    role: str,
    source_season: int,
    peaks: dict[tuple[str, str], int],
    age_override: float | None = None,
    age_override_method: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    row, method, candidate_count = find_player_row(league, role, source_season, normalized_name)
    audit = {
        "player_name": player_name,
        "source_league": league,
        "source_role": role,
        "source_season": source_season,
        "normalized_name": normalized_name,
        "source_match_method": method,
        "source_match_candidate_count": candidate_count,
    }
    if row is None:
        return None, audit
    features = batter_features(row) if role == "batting" else pitcher_features(row)
    if np.isnan(features["source_age"]) and age_override is not None and not np.isnan(age_override):
        features["source_age"] = float(age_override)
        features["source_age_method"] = age_override_method or "age_override"
    else:
        features["source_age_method"] = "tiering_source_age" if not np.isnan(features["source_age"]) else "missing"
    trends, trend_seasons = recent_trends(league, role, source_season, normalized_name)
    features.update(trends)
    features.update(
        {
            "player_name": player_name,
            "normalized_name": normalized_name,
            "source_player_name_in_tiering": row.get("player_name"),
            "source_league": league,
            "source_role": role,
            "source_season": source_season,
            "source_match_method": method,
            "source_match_candidate_count": candidate_count,
            "trend_source_seasons": trend_seasons,
            "league_kbo_indicator": 1.0 if league == "KBO" else 0.0,
            "peak_age_reference": peaks[(league, role)],
            "age_peak_delta": (
                features["source_age"] - peaks[(league, role)]
                if not np.isnan(features["source_age"])
                else np.nan
            ),
        }
    )
    if role == "batting":
        group = position_group(features.get("source_position"))
        features["position_group"] = group
        for name in ("catcher", "infield", "outfield", "dh"):
            features[f"position_{name}"] = 1.0 if group == name else 0.0
    else:
        features["role_starter_indicator"] = role_indicator(features.get("source_role_group"))
    return features, audit


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    mapping = read_csv(MAPPING_PATH)
    if len(mapping) != 76:
        raise ValueError(f"Expected 76 training pairs, found {len(mapping)}")
    if not mapping["player_origin_type"].eq("domestic_developed").all():
        raise ValueError("Training pairs include non-domestic players")
    curves, peaks = compute_age_curves()
    training_rows: list[dict[str, Any]] = []
    source_audits: list[dict[str, Any]] = []
    for _, pair in mapping.iterrows():
        league = str(pair["source_league_for_translation"]).upper()
        role = "batting" if pair["mlb_role"] == "batter" else "pitching"
        source_season = int(float(pair["last_asia_season_before_mlb"]))
        source_norm = str(pair["source_normalized_name_for_translation"])
        anchor = int(float(pair["mlb_target_season_for_translation"]))
        mlb_age_row, _, _ = find_player_row(
            "MLB", role, anchor, str(pair["mlb_normalized_name"])
        )
        mlb_anchor_age = (
            first_numeric(mlb_age_row, ["age", "Age"]) if mlb_age_row is not None else np.nan
        )
        inferred_source_age = (
            mlb_anchor_age - (anchor - source_season)
            if not np.isnan(mlb_anchor_age)
            else np.nan
        )
        feature_row, audit = create_feature_record(
            str(pair["player_name"]),
            source_norm,
            league,
            role,
            source_season,
            peaks,
            age_override=inferred_source_age,
            age_override_method="back_calculated_from_mlb_anchor_age",
        )
        source_audits.append(audit)
        if feature_row is None:
            continue
        target = mlb_target_window(str(pair["mlb_normalized_name"]), role, anchor)
        feature_row.update(target)
        feature_row.update(
            {
                "mlb_normalized_name": pair["mlb_normalized_name"],
                "mlb_role": pair["mlb_role"],
                "first_mlb_year": int(float(pair["first_mlb_year"])),
                "first_meaningful_mlb_year": int(float(pair["first_meaningful_mlb_year"])),
                "model_target_anchor_year": anchor,
                "target_anchor_rule": "mlb_target_season_for_translation_first_meaningful_sample",
                "cross_asia_transfer": pair["cross_asia_transfer"],
                "asia_career_path": pair["asia_career_path"],
            }
        )
        training_rows.append(feature_row)

    training = pd.DataFrame(training_rows)
    source_audit = pd.DataFrame(source_audits)

    npb_peak_rows: list[dict[str, Any]] = []
    for role, role_label in (("batting", "batter"), ("pitching", "pitcher")):
        subset = training.loc[
            training["source_league"].eq("NPB") & training["mlb_role"].eq(role_label)
        ].copy()
        metric_col = "source_ops" if role == "batting" else "source_era"
        weight_col = "source_pa" if role == "batting" else "source_ip"
        usable = subset[["source_age", metric_col, weight_col]].dropna()
        method = "default_age_27_insufficient_npb_age_data"
        peak_age = 27
        if len(usable) >= 8 and usable["source_age"].nunique() >= 4:
            coeff = np.polyfit(
                usable["source_age"].to_numpy(float),
                usable[metric_col].to_numpy(float),
                2,
                w=np.sqrt(np.maximum(usable[weight_col].to_numpy(float), 1.0)),
            )
            ages = np.arange(21, 37, dtype=float)
            fitted = np.polyval(coeff, ages)
            peak_age = int(ages[np.argmax(fitted) if role == "batting" else np.argmin(fitted)])
            method = "npb_transfer_sample_weighted_quadratic_age_curve"
            if peak_age in {21, 36}:
                peak_age = 27
                method = "age_27_fallback_after_quadratic_boundary_solution"
        peaks[("NPB", role)] = peak_age
        training.loc[
            training["source_league"].eq("NPB") & training["mlb_role"].eq(role_label),
            "peak_age_reference",
        ] = peak_age
        npb_mask = training["source_league"].eq("NPB") & training["mlb_role"].eq(role_label)
        training.loc[npb_mask, "age_peak_delta"] = (
            training.loc[npb_mask, "source_age"] - peak_age
        )
        npb_peak_rows.append(
            {
                "league": "NPB",
                "role": role,
                "age": peak_age,
                "weighted_metric": np.nan,
                "total_playing_time": float(usable[weight_col].sum()) if not usable.empty else 0.0,
                "player_season_rows": len(usable),
                "metric": "OPS" if role == "batting" else "ERA",
                "eligible_peak_threshold": np.nan,
                "selected_peak_age": peak_age,
                "peak_estimation_method": method,
            }
        )
    if "peak_estimation_method" not in curves.columns:
        curves["peak_estimation_method"] = "leaguewide_weighted_cross_section"
    else:
        curves["peak_estimation_method"] = curves["peak_estimation_method"].fillna(
            "leaguewide_weighted_cross_section"
        )
    curves = pd.concat([curves, pd.DataFrame(npb_peak_rows)], ignore_index=True, sort=False)
    curves.to_csv(OUTPUT_DIR / "age_peak_reference.csv", index=False, encoding="utf-8-sig")
    training.to_csv(OUTPUT_DIR / "model_input_training.csv", index=False, encoding="utf-8-sig")
    source_audit.to_csv(OUTPUT_DIR / "source_feature_match_audit.csv", index=False, encoding="utf-8-sig")

    confirmed = read_csv(CONFIRMED_PATH)
    confirmed_names: set[str] = set()
    for column in [
        "mlb_normalized_name",
        "normalized_name",
        "source_normalized_name_for_translation",
    ]:
        if column in confirmed.columns:
            confirmed_names.update(confirmed[column].dropna().astype(str))
    for column in [
        "player_name",
        "asia_name",
        "mlb_name",
        "translation_source_player_name",
    ]:
        if column in confirmed.columns:
            confirmed_names.update(confirmed[column].dropna().map(norm_name))
    confirmed_names.update(mapping["source_normalized_name_for_translation"].dropna().astype(str))
    confirmed_loose_names = {norm_name(value, loose=True) for value in confirmed_names if value}
    mlb_ever: set[str] = set()
    mlb_ever_loose: set[str] = set()
    for role in ("batting", "pitching"):
        for season in range(1993, 2026):
            frame = load_season("MLB", role, season)
            if not frame.empty:
                mlb_ever.update(frame["_norm_name"].dropna().astype(str))
                mlb_ever_loose.update(frame["_loose_name"].dropna().astype(str))

    candidate_rows: list[dict[str, Any]] = []
    for league in ("NPB", "KBO"):
        for role in ("batting", "pitching"):
            frame = load_season(league, role, 2025)
            if frame.empty:
                continue
            volume_col = "source_pa" if role == "batting" else "source_ip"
            for name_key, group in frame.groupby("_norm_name"):
                loose_name_key = norm_name(name_key, loose=True)
                if (
                    not name_key
                    or name_key in confirmed_names
                    or name_key in mlb_ever
                    or loose_name_key in confirmed_loose_names
                    or loose_name_key in mlb_ever_loose
                ):
                    continue
                row = choose_largest_sample(group, role)
                feature_row, _ = create_feature_record(
                    str(row["player_name"]), name_key, league, role, 2025, peaks
                )
                if feature_row is None:
                    continue
                threshold = 50.0 if role == "batting" else 20.0
                if np.isnan(feature_row.get(volume_col, np.nan)) or feature_row[volume_col] < threshold:
                    continue
                feature_row["candidate_screen"] = (
                    "not_in_confirmed_mapping_and_not_found_in_1993_2025_mlb_tiering"
                )
                feature_row["origin_scope_warning"] = (
                    "origin_not_available_in_tiering; may include foreign imports"
                )
                candidate_rows.append(feature_row)
    candidates = pd.DataFrame(candidate_rows)
    candidates.to_csv(
        OUTPUT_DIR / "current_asia_2025_features.csv", index=False, encoding="utf-8-sig"
    )

    feature_columns = [column for column in training.columns if column.startswith("source_")]
    missingness = (
        training[feature_columns]
        .isna()
        .mean()
        .rename("missing_rate")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    missingness.to_csv(OUTPUT_DIR / "feature_missingness.csv", index=False, encoding="utf-8-sig")

    target_counts = {
        column: int(training[column].notna().sum())
        for column in [
            "target_war_3yr_cumulative",
            "target_war_3yr_annual",
            "target_wrc_plus_3yr",
            "target_fip_3yr",
        ]
        if column in training.columns
    }
    summary = {
        "mapping_rows": len(mapping),
        "training_feature_rows_created": len(training),
        "source_match_failures": int(len(mapping) - len(training)),
        "source_match_methods": source_audit["source_match_method"].value_counts().to_dict(),
        "role_counts": training["mlb_role"].value_counts().to_dict(),
        "league_counts": training["source_league"].value_counts().to_dict(),
        "complete_target_windows": int(training["target_window_complete"].sum()),
        "right_censored_target_windows": int((~training["target_window_complete"]).sum()),
        "target_nonmissing_counts": target_counts,
        "peak_ages": {f"{league}_{role}": age for (league, role), age in peaks.items()},
        "current_2025_candidate_rows": len(candidates),
        "target_definition": {
            "window": "three calendar seasons starting at mapping mlb_target_season_for_translation",
            "war": "sum across the complete 3-year window; no-appearance seasons contribute zero",
            "war_annual": "3-year cumulative WAR divided by 3",
            "wrc_plus": "PA-weighted average over observed MLB batting rows in the complete window",
            "fip": "IP-weighted average over observed MLB pitching rows in the complete window",
            "right_censoring": "windows ending after 2025 are excluded from scored model evaluation",
        },
    }
    (OUTPUT_DIR / "data_preparation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
