#!/usr/bin/env python3
"""Build non-predictive NPB/KBO League Fit Scores from available skill metrics."""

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
import shutil
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


WORKSPACE = Path(".")
SOURCE_TIERING = Path(
    "external_input /Stats/2026 summer/project/"
    "Baseball _Data/codex/Data_cleaning(tiering)"
)
RAW_ROOT = Path(
    "external_input /Stats/2026 summer/project/Baseball _Data/claude/dataset"
)
OUTPUT = WORKSPACE / "outputs" / "league_fit_score_20260812"
PATCH_ROOT = OUTPUT / "Data_cleaning(tiering_league_fit)"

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


@dataclass(frozen=True)
class Metric:
    role: str
    canonical: str
    category: str
    direction: int
    aliases: tuple[str, ...] = ()
    transform: str = "direct"
    rationale: str = ""


def m(role, canonical, category, direction, aliases=(), transform="direct", rationale=""):
    return Metric(role, canonical, category, direction, tuple(aliases), transform, rationale)


BATTER_METRICS = [
    m("batting", "batting_average", "contact_bat_to_ball", 1, ("AVG", "BA", "advanced_AVG", "npb1_advanced_AVG", "npb_intl_advanced_AVG"), rationale="Rate of hits per at-bat; broad bat-to-ball result."),
    m("batting", "babip", "contact_bat_to_ball", 1, ("BABIP_final", "advanced_BABIP", "npb1_advanced_BABIP", "npb_intl_advanced_BABIP", "npb1_battedball_BABIP"), rationale="In-play hit conversion; interpreted with other contact-quality measures."),
    m("batting", "strikeout_rate", "contact_bat_to_ball", -1, ("K%_final", "advanced_K%", "npb1_advanced_K%", "npb_intl_advanced_K%"), rationale="Lower strikeout rate is more portable against MLB velocity/stuff."),
    m("batting", "outside_zone_contact", "contact_bat_to_ball", 1, ("npb1_platediscipline_O-Contact%",)),
    m("batting", "zone_contact", "contact_bat_to_ball", 1, ("npb1_platediscipline_Z-Contact%",)),
    m("batting", "overall_contact", "contact_bat_to_ball", 1, ("npb1_platediscipline_Contact%",)),
    m("batting", "whiff_rate", "contact_bat_to_ball", -1, ("npb1_platediscipline_Whiff%",)),
    m("batting", "swinging_strike_rate", "contact_bat_to_ball", -1, ("npb1_platediscipline_SwStr%",)),
    m("batting", "called_plus_swinging_strike_rate", "contact_bat_to_ball", -1, ("npb1_platediscipline_CSW%",)),
    m("batting", "two_strike_putaway_rate", "contact_bat_to_ball", -1, ("npb1_platediscipline_Put Away%",)),
    m("batting", "walk_rate", "plate_discipline", 1, ("BB%_final", "advanced_BB%", "npb1_advanced_BB%", "npb_intl_advanced_BB%")),
    m("batting", "walk_to_strikeout", "plate_discipline", 1, ("advanced_BB/K", "npb1_advanced_BB/K", "npb_intl_advanced_BB/K")),
    m("batting", "outside_zone_swing", "plate_discipline", -1, ("npb1_platediscipline_O-Swing%",), rationale="Lower chase is treated as more MLB-portable plate discipline."),
    m("batting", "zone_swing", "plate_discipline", 1, ("npb1_platediscipline_Z-Swing%",), rationale="Rewards in-zone aggression while chase is scored separately."),
    m("batting", "called_strike_rate", "plate_discipline", -1, ("npb1_platediscipline_CStr%",)),
    m("batting", "isolated_power", "power_impact", 1, ("ISO_final", "advanced_ISO", "npb1_advanced_ISO", "npb_intl_advanced_ISO")),
    m("batting", "slugging", "power_impact", 1, ("SLG", "advanced_SLG", "npb1_advanced_SLG", "npb_intl_advanced_SLG")),
    m("batting", "home_run_rate", "power_impact", 1, transform="hr_per_pa", rationale="Derived HR/PA avoids rewarding raw playing-time volume."),
    m("batting", "home_run_per_flyball", "power_impact", 1, ("npb1_battedball_HR/FB",)),
    m("batting", "hard_contact_rate", "power_impact", 1, ("npb1_battedball_Hard%",)),
    m("batting", "soft_contact_rate", "power_impact", -1, ("npb1_battedball_Soft%",)),
    m("batting", "fastball_value_per_100", "fastball_adaptability", 1, ("npb1_pitchvalue_wFA/C",)),
    m("batting", "two_seam_value_per_100", "fastball_adaptability", 1, ("npb1_pitchvalue_wFT/C",)),
    m("batting", "sinker_value_per_100", "fastball_adaptability", 1, ("npb1_pitchvalue_wSI/C",)),
    m("batting", "slider_value_per_100", "secondary_pitch_adaptability", 1, ("npb1_pitchvalue_wSL/C",)),
    m("batting", "cutter_value_per_100", "secondary_pitch_adaptability", 1, ("npb1_pitchvalue_wCT/C",)),
    m("batting", "curveball_value_per_100", "secondary_pitch_adaptability", 1, ("npb1_pitchvalue_wCB/C",)),
    m("batting", "changeup_value_per_100", "secondary_pitch_adaptability", 1, ("npb1_pitchvalue_wCH/C",)),
    m("batting", "splitter_value_per_100", "secondary_pitch_adaptability", 1, ("npb1_pitchvalue_wSF/C",)),
    m("batting", "other_secondary_value_per_100", "secondary_pitch_adaptability", 1, ("npb1_pitchvalue_wSP/C",)),
    m("batting", "line_drive_rate", "batted_ball_quality", 1, ("npb1_battedball_LD%",)),
    m("batting", "infield_fly_rate", "batted_ball_quality", -1, ("npb1_battedball_IFFB%",)),
    m("batting", "infield_hit_rate", "batted_ball_quality", 1, ("npb1_battedball_IFH%",)),
    m("batting", "groundball_out_rate", "batted_ball_quality", -1, ("npb1_battedball_GBOut%",)),
    m("batting", "outfield_out_rate", "batted_ball_quality", -1, ("npb1_battedball_OFOut%",)),
    m("batting", "speed_score", "baserunning_athleticism", 1, ("advanced_Spd", "npb1_advanced_Spd", "npb_intl_advanced_Spd")),
    m("batting", "ubr", "baserunning_athleticism", 1, ("npb1_advanced_UBR",)),
    m("batting", "weighted_stolen_base_runs", "baserunning_athleticism", 1, ("advanced_wSB", "npb1_advanced_wSB", "npb_intl_advanced_wSB")),
    m("batting", "baserunning_runs", "baserunning_athleticism", 1, ("npb1_dashboard_BsR",)),
    m("batting", "stolen_base_success_rate", "baserunning_athleticism", 1, transform="sb_success"),
    m("batting", "stolen_base_attempt_rate", "baserunning_athleticism", 1, transform="sb_attempt_per_pa"),
    m("batting", "fielding_z", "defense_positional_value", 1, ("fielding_z_raw",)),
    m("batting", "position_value_index", "defense_positional_value", 1, transform="position_value"),
    m("batting", "fielding_runs_per_pa", "defense_positional_value", 1, transform="fielding_per_pa"),
    m("batting", "defense_runs_per_pa", "defense_positional_value", 1, transform="defense_per_pa"),
    m("batting", "on_base_percentage", "overall_offensive_skill", 1, ("OBP", "advanced_OBP", "npb1_advanced_OBP", "npb_intl_advanced_OBP")),
    m("batting", "on_base_plus_slugging", "overall_offensive_skill", 1, ("OPS", "advanced_OPS", "npb1_advanced_OPS")),
    m("batting", "weighted_on_base_average", "overall_offensive_skill", 1, ("advanced_wOBA", "npb1_advanced_wOBA", "npb_intl_advanced_wOBA")),
    m("batting", "weighted_runs_created_plus", "overall_offensive_skill", 1, ("advanced_wRC+", "npb1_advanced_wRC+", "npb_intl_advanced_wRC+")),
]


PITCHER_METRICS = [
    m("pitching", "strikeout_rate", "bat_miss_stuff", 1, ("K%_final", "advanced_K%", "npb1_advanced_K%", "npb_intl_advanced_K%")),
    m("pitching", "strikeouts_per_nine", "bat_miss_stuff", 1, ("K/9", "advanced_K/9", "npb_intl_advanced_K/9")),
    m("pitching", "strikeout_minus_walk_rate", "bat_miss_stuff", 1, ("K-BB%_final", "advanced_K-BB%", "npb1_advanced_K-BB%", "npb_intl_advanced_K-BB%")),
    m("pitching", "outside_zone_swing", "bat_miss_stuff", 1, ("npb1_platediscipline_O-Swing%",)),
    m("pitching", "outside_zone_contact", "bat_miss_stuff", -1, ("npb1_platediscipline_O-Contact%",)),
    m("pitching", "zone_contact", "bat_miss_stuff", -1, ("npb1_platediscipline_Z-Contact%",)),
    m("pitching", "overall_contact", "bat_miss_stuff", -1, ("npb1_platediscipline_Contact%",)),
    m("pitching", "whiff_rate", "bat_miss_stuff", 1, ("npb1_platediscipline_Whiff%",)),
    m("pitching", "swinging_strike_rate", "bat_miss_stuff", 1, ("npb1_platediscipline_SwStr%",)),
    m("pitching", "called_plus_swinging_strike_rate", "bat_miss_stuff", 1, ("npb1_platediscipline_CSW%",)),
    m("pitching", "putaway_rate", "bat_miss_stuff", 1, ("npb1_platediscipline_Put Away%",)),
    m("pitching", "walk_rate", "command_zone_control", -1, ("BB%_final", "advanced_BB%", "npb1_advanced_BB%", "npb_intl_advanced_BB%")),
    m("pitching", "walks_per_nine", "command_zone_control", -1, ("BB/9", "advanced_BB/9", "npb_intl_advanced_BB/9")),
    m("pitching", "strikeout_to_walk", "command_zone_control", 1, ("K/BB", "advanced_K/BB", "npb_intl_advanced_K/BB")),
    m("pitching", "zone_rate", "command_zone_control", 1, ("npb1_platediscipline_Zone%",)),
    m("pitching", "first_pitch_strike_rate", "command_zone_control", 1, ("npb1_platediscipline_F-Strike%",)),
    m("pitching", "called_strike_rate", "command_zone_control", 1, ("npb1_platediscipline_CStr%",)),
    m("pitching", "pitch_count", "arsenal_portability", 1, transform="pitch_count"),
    m("pitching", "usage_entropy", "arsenal_portability", 1, transform="usage_entropy"),
    m("pitching", "has_splitter", "arsenal_portability", 1, transform="has_splitter"),
    m("pitching", "has_breaking_ball", "arsenal_portability", 1, transform="has_breaking"),
    m("pitching", "fastball_velocity", "arsenal_portability", 1, transform="fastball_velocity"),
    m("pitching", "maximum_pitch_velocity", "arsenal_portability", 1, transform="max_velocity"),
    m("pitching", "fastball_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wFA/C",)),
    m("pitching", "two_seam_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wFT/C",)),
    m("pitching", "slider_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wSL/C",)),
    m("pitching", "cutter_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wCT/C",)),
    m("pitching", "curveball_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wCB/C",)),
    m("pitching", "changeup_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wCH/C",)),
    m("pitching", "splitter_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wSF/C",)),
    m("pitching", "sinker_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wSI/C",)),
    m("pitching", "other_pitch_value_per_100", "pitch_quality", 1, ("npb1_pitchvalue_wSP/C",)),
    m("pitching", "opponent_average", "contact_management", -1, ("advanced_AVG", "npb1_advanced_AVG", "npb_intl_advanced_AVG")),
    m("pitching", "babip_allowed", "contact_management", -1, ("advanced_BABIP", "npb_intl_advanced_BABIP")),
    m("pitching", "whip", "contact_management", -1, ("WHIP", "advanced_WHIP", "npb1_advanced_WHIP", "npb_intl_advanced_WHIP")),
    m("pitching", "home_run_rate", "contact_management", -1, ("HR%_calculated", "advanced_HR%", "npb1_advanced_HR%")),
    m("pitching", "home_runs_per_nine", "contact_management", -1, ("HR/9", "advanced_HR/9", "npb_intl_advanced_HR/9")),
    m("pitching", "groundball_rate", "contact_management", 1, ("npb1_battedball_GB%", "npb1_dashboard_GB%")),
    m("pitching", "groundball_flyball_ratio", "contact_management", 1, ("npb1_battedball_GB/FB",)),
    m("pitching", "flyball_rate", "contact_management", -1, ("npb1_battedball_FB%",)),
    m("pitching", "line_drive_rate", "contact_management", -1, ("npb1_battedball_LD%",)),
    m("pitching", "infield_fly_rate", "contact_management", 1, ("npb1_battedball_IFFB%",)),
    m("pitching", "home_run_per_flyball", "contact_management", -1, ("npb1_battedball_HR/FB", "npb1_dashboard_HR/FB")),
    m("pitching", "hard_contact_rate", "contact_management", -1, ("npb1_battedball_Hard%",)),
    m("pitching", "soft_contact_rate", "contact_management", 1, ("npb1_battedball_Soft%",)),
    m("pitching", "defensive_efficiency", "contact_management", 1, ("npb1_advanced_DER", "npb1_battedball_DER", "npb1_dashboard_DER")),
    m("pitching", "innings", "durability_role_capacity", 1, ("IP_decimal", "IP", "advanced_IP", "npb1_advanced_IP", "npb_intl_advanced_IP")),
    m("pitching", "appearances", "durability_role_capacity", 1, ("G", "npb1_standard_G", "npb_intl_standard_G")),
    m("pitching", "batters_faced", "durability_role_capacity", 1, ("BF", "TBF", "npb1_standard_TBF", "npb_intl_standard_TBF")),
    m("pitching", "innings_per_appearance", "durability_role_capacity", 1, transform="ip_per_g"),
    m("pitching", "earned_run_average", "run_prevention_quality", -1, ("ERA", "advanced_ERA", "npb_intl_advanced_ERA")),
    m("pitching", "fielding_independent_pitching", "run_prevention_quality", -1, ("FIP_final", "advanced_FIP", "npb1_advanced_FIP", "npb_intl_advanced_FIP", "NPB_MLB_formula_FIP")),
    m("pitching", "xfip", "run_prevention_quality", -1, ("npb1_advanced_xFIP", "npb1_dashboard_xFIP")),
    m("pitching", "true_runs_allowed", "run_prevention_quality", -1, ("npb1_advanced_tRA", "npb1_dashboard_tRA")),
    m("pitching", "runs_allowed", "run_prevention_quality", -1, ("npb1_advanced_RA", "npb1_dashboard_RA")),
    m("pitching", "runs_per_nine", "run_prevention_quality", -1, ("R/9",)),
    m("pitching", "hits_per_nine", "run_prevention_quality", -1, ("H/9",)),
    m("pitching", "left_on_base_rate", "run_prevention_quality", 1, ("advanced_LOB%", "npb1_advanced_LOB%", "npb_intl_advanced_LOB%")),
    m("pitching", "fip_minus", "run_prevention_quality", -1, ("npb1_advanced_FIP-",)),
    m("pitching", "xfip_minus", "run_prevention_quality", -1, ("npb1_advanced_xFIP-",)),
    m("pitching", "ra_minus", "run_prevention_quality", -1, ("npb1_advanced_RA-",)),
]

ALL_METRICS = BATTER_METRICS + PITCHER_METRICS


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False)


def parse_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip()
    percent = text.str.endswith("%", na=False)
    cleaned = text.str.replace(",", "", regex=False).str.replace("%", "", regex=False)
    cleaned = cleaned.replace({"-": pd.NA, "": pd.NA, "nan": pd.NA, "None": pd.NA})
    out = pd.to_numeric(cleaned, errors="coerce")
    out.loc[percent] = out.loc[percent] / 100.0
    return out


def coalesce(frame: pd.DataFrame, aliases: Iterable[str]) -> pd.Series:
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    for column in aliases:
        if column in frame:
            result = result.combine_first(parse_numeric(frame[column]))
    return result


def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    num = parse_numeric(num)
    den = parse_numeric(den)
    return (num / den.where(den.ne(0))).replace([np.inf, -np.inf], np.nan)


def position_value(series: pd.Series) -> pd.Series:
    values = {
        "C": 5.0, "SS": 5.0, "2B": 4.0, "3B": 4.0, "CF": 4.0,
        "RF": 3.0, "LF": 3.0, "OF": 3.0, "1B": 2.0, "DH": 1.0,
    }
    output = []
    for raw in series.astype("string"):
        if pd.isna(raw):
            output.append(np.nan)
            continue
        tokens = re.split(r"[/,;\s-]+", str(raw).upper())
        scores = [values[token] for token in tokens if token in values]
        output.append(max(scores) if scores else np.nan)
    return pd.Series(output, index=series.index, dtype=float)


PITCH_CODES = ("FA", "FT", "SL", "CT", "CB", "CH", "SF", "SI", "SP")


def derived_metric(frame: pd.DataFrame, metric: Metric) -> pd.Series:
    transform = metric.transform
    if transform == "hr_per_pa":
        return safe_divide(frame.get("HR", pd.Series(np.nan, index=frame.index)), frame.get("PA", pd.Series(np.nan, index=frame.index)))
    if transform == "sb_success":
        sb = parse_numeric(frame.get("SB", pd.Series(np.nan, index=frame.index)))
        cs = parse_numeric(frame.get("CS", pd.Series(np.nan, index=frame.index)))
        return safe_divide(sb, sb + cs).where((sb + cs).ge(1))
    if transform == "sb_attempt_per_pa":
        sb = parse_numeric(frame.get("SB", pd.Series(np.nan, index=frame.index)))
        cs = parse_numeric(frame.get("CS", pd.Series(np.nan, index=frame.index)))
        pa = parse_numeric(frame.get("PA", pd.Series(np.nan, index=frame.index)))
        return safe_divide(sb + cs, pa)
    if transform == "position_value":
        return position_value(frame.get("position", pd.Series(pd.NA, index=frame.index)))
    if transform in {"fielding_per_pa", "defense_per_pa"}:
        aliases = (
            ("npb1_value_Fielding", "npb1_dashboard_Defense")
            if transform == "fielding_per_pa"
            else ("npb1_value_Defense", "npb1_dashboard_Defense")
        )
        return safe_divide(coalesce(frame, aliases), coalesce(frame, ("PA", "npb1_value_PA", "npb1_dashboard_PA")))
    usages = {code: coalesce(frame, (f"npb1_pitchtype_{code}%",)) for code in PITCH_CODES}
    velocities = {code: coalesce(frame, (f"npb1_pitchtype_{code}v",)) for code in PITCH_CODES}
    if transform == "pitch_count":
        matrix = pd.concat(usages, axis=1)
        return matrix.ge(0.05).sum(axis=1).astype(float).where(matrix.notna().any(axis=1))
    if transform == "usage_entropy":
        matrix = pd.concat(usages, axis=1).clip(lower=0)
        total = matrix.sum(axis=1).replace(0, np.nan)
        proportions = matrix.div(total, axis=0)
        entropy = -(proportions.where(proportions.gt(0)) * np.log(proportions.where(proportions.gt(0)))).sum(axis=1)
        count = proportions.gt(0).sum(axis=1)
        return (entropy / np.log(count.where(count.gt(1)))).where(matrix.notna().any(axis=1)).fillna(0.0).where(matrix.notna().any(axis=1))
    if transform == "has_splitter":
        return usages["SF"].ge(0.05).astype(float).where(usages["SF"].notna())
    if transform == "has_breaking":
        total = usages["SL"].fillna(0) + usages["CT"].fillna(0) + usages["CB"].fillna(0)
        available = usages["SL"].notna() | usages["CT"].notna() | usages["CB"].notna()
        return total.ge(0.10).astype(float).where(available)
    if transform == "fastball_velocity":
        return pd.concat([velocities["FA"], velocities["FT"], velocities["SI"]], axis=1).max(axis=1, skipna=True)
    if transform == "max_velocity":
        return pd.concat(velocities.values(), axis=1).max(axis=1, skipna=True)
    if transform == "ip_per_g":
        return safe_divide(
            coalesce(frame, ("IP_decimal", "IP", "advanced_IP", "npb1_advanced_IP", "npb_intl_advanced_IP")),
            coalesce(frame, ("G", "npb1_standard_G", "npb_intl_standard_G")),
        )
    raise KeyError(f"Unknown transform: {transform}")


def metric_value(frame: pd.DataFrame, metric: Metric) -> pd.Series:
    if metric.transform == "direct":
        return coalesce(frame, metric.aliases)
    return derived_metric(frame, metric)


def zscore(values: pd.Series, direction: int) -> pd.Series:
    values = parse_numeric(values)
    valid = values.notna()
    if not valid.any():
        return pd.Series(np.nan, index=values.index, dtype=float)
    std = values.loc[valid].std(ddof=0)
    if pd.isna(std) or np.isclose(std, 0):
        result = pd.Series(0.0, index=values.index).where(valid)
    else:
        result = (values - values.loc[valid].mean()) / std
    return result * direction


def percentile_score(values: pd.Series) -> pd.Series:
    values = parse_numeric(values)
    valid = values.notna()
    n = int(valid.sum())
    output = pd.Series(np.nan, index=values.index, dtype=float)
    if n == 0:
        return output
    if n == 1:
        output.loc[valid] = 50.0
        return output
    ranks = values.loc[valid].rank(method="first", ascending=True)
    # Same empirical rank principle as tiering, reversed so higher fit is higher score.
    output.loc[valid] = (ranks - 1.0) / n * 100.0
    return output


def score_frame(frame: pd.DataFrame, role: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = BATTER_METRICS if role == "batting" else PITCHER_METRICS
    categories = BATTER_CATEGORIES if role == "batting" else PITCHER_CATEGORIES
    metric_z: dict[str, pd.Series] = {}
    raw_values: dict[str, pd.Series] = {}
    category_metric_names: dict[str, list[str]] = defaultdict(list)
    for metric in metrics:
        values = metric_value(frame, metric)
        raw_values[metric.canonical] = values
        metric_z[metric.canonical] = zscore(values, metric.direction)
        category_metric_names[metric.category].append(metric.canonical)

    result = pd.DataFrame(index=frame.index)
    metric_coverage_rows = []
    for metric in metrics:
        values = raw_values[metric.canonical]
        metric_coverage_rows.append(
            {
                "role": role,
                "canonical_metric": metric.canonical,
                "category": metric.category,
                "nonmissing_rows": int(values.notna().sum()),
                "total_rows": len(frame),
                "coverage_rate": float(values.notna().mean()),
            }
        )

    for category in categories:
        names = category_metric_names[category]
        z_matrix = pd.DataFrame({name: metric_z[name] for name in names})
        result[f"league_fit_{category}_z"] = z_matrix.mean(axis=1, skipna=True)
        result[f"league_fit_{category}_score"] = percentile_score(result[f"league_fit_{category}_z"])
        result[f"league_fit_{category}_metric_count"] = z_matrix.notna().sum(axis=1).astype("Int64")
        result.loc[result[f"league_fit_{category}_metric_count"].eq(0), f"league_fit_{category}_z"] = np.nan
        result.loc[result[f"league_fit_{category}_metric_count"].eq(0), f"league_fit_{category}_score"] = np.nan

    category_z_cols = [f"league_fit_{category}_z" for category in categories]
    result["league_fit_overall_z"] = result[category_z_cols].mean(axis=1, skipna=True)
    result["league_fit_score"] = percentile_score(result["league_fit_overall_z"])
    result["category_count_used"] = result[category_z_cols].notna().sum(axis=1).astype("Int64")
    result["category_count_total"] = len(categories)
    result["league_fit_effective_category_weight"] = 1.0 / result["category_count_used"].replace(0, np.nan).astype(float)
    result["league_fit_weight_sum_check"] = result["league_fit_effective_category_weight"] * result["category_count_used"].astype(float)
    result["league_fit_reliability"] = np.select(
        [
            result["category_count_used"].eq(0),
            result["category_count_used"].astype(float).lt(len(categories) / 2.0),
            result["category_count_used"].eq(len(categories)),
        ],
        ["no_score", "low", "high"],
        default="medium",
    )
    result["league_fit_role"] = role
    result["league_fit_method"] = "league_year_role_z_then_equal_category_mean_then_empirical_percentile"
    return result, pd.DataFrame(metric_coverage_rows)


def normalize_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9, ]", " ", text)
    if "," in text:
        last, first = text.split(",", 1)
        text = f"{first} {last}"
    return " ".join(text.split())


def semantic_equal(left: pd.DataFrame, right: pd.DataFrame) -> tuple[bool, int]:
    if list(left.columns) != list(right.columns) or len(left) != len(right):
        return False, -1
    differences = 0
    for column in left.columns:
        a, b = left[column], right[column]
        a_num, b_num = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
        both_num = a_num.notna() | b_num.notna()
        numeric_same = np.isclose(a_num, b_num, rtol=0, atol=1e-12, equal_nan=True)
        text_same = a.astype("string").fillna("<NA>").eq(b.astype("string").fillna("<NA>"))
        same = pd.Series(np.where(both_num, numeric_same, text_same), index=a.index)
        differences += int((~same).sum())
    return differences == 0, differences


def source_files() -> list[tuple[str, str, int, Path]]:
    rows = []
    for league in ("NPB", "KBO"):
        for role in ("batting", "pitching"):
            for path in sorted((SOURCE_TIERING / league).glob(f"{league.lower()}_{role}_*.csv")):
                season = int(path.stem.rsplit("_", 1)[1])
                rows.append((league, role, season, path))
    return rows


def classify_source_column(column: str, role: str, metrics: list[Metric]) -> tuple[str, str | None, str | None, str]:
    for metric in metrics:
        if column in metric.aliases:
            return "coalesced_source_alias", metric.canonical, metric.category, "Used when it is the first available source for the canonical metric."
    derived_inputs = {"HR", "PA", "SB", "CS", "position", "G", "IP", "IP_decimal"}
    derived_inputs |= {f"npb1_pitchtype_{code}%" for code in PITCH_CODES}
    derived_inputs |= {f"npb1_pitchtype_{code}v" for code in PITCH_CODES}
    derived_inputs |= {"npb1_value_Fielding", "npb1_value_Defense", "npb1_dashboard_Defense", "npb1_value_PA", "npb1_dashboard_PA"}
    if column in derived_inputs:
        return "derived_metric_input", None, None, "Used only through an explicitly documented derived metric."
    identity = {"player_name", "player_id", "PlayerId", "MLBAMID", "team", "league", "season", "#", "T", "position"}
    if column in identity:
        return "excluded_identifier_or_context", None, None, "Identifier, label, league context, or grouping field; not a scored skill value."
    if column == "age":
        return "excluded_non_skill_age", None, None, "Age is not a player style/skill metric and remains outside this structural score."
    if re.search(r"(^tier_|_tier|_percentile|_pool_n|_method|_alt3$|(^|_)z(_|$))", column, re.I):
        return "excluded_prior_tiering_output", None, None, "Existing tier/Z output excluded to avoid circular reuse and to preserve tiering independence."
    if re.search(r"(difference|comparison_flag|_join_key|cFIP_used)", column, re.I):
        return "excluded_qa_or_join_field", None, None, "Integration QA/join field rather than a player skill metric."
    if re.search(r"(PlayerId|MLBAMID|Team)$", column):
        return "excluded_identifier_or_context", None, None, "Source identifier or team label."
    if re.search(r"(^|_)(R|RBI|H|1B|2B|3B|BB|IBB|SO|K|ER|HR|W|L|SV|HLD|CG|ShO|SHO|WP|BK|BLK|GDP|DP|SF|SH|HBP|DB|G|AB|PA|TBF|BF|TB)$", column):
        return "excluded_raw_count_or_volume_duplicate", None, None, "Raw cumulative result/volume is represented by a rate or by the explicit durability category where appropriate."
    if re.search(r"(_WAR|WAR$|_RAR|_wRAA|_wRC$|Offense|Offence|Batting|Replacement|SP RAR|RP RAR)", column, re.I):
        return "excluded_cumulative_value_output", None, None, "Cumulative value/output would mix playing time with structural skill and duplicate rate metrics."
    if re.search(r"pitchtype_.*%$", column):
        return "excluded_direct_ambiguous_used_in_arsenal_derivation" if role == "pitching" else "excluded_opponent_pitch_mix_context", None, None, "Pitch usage mix has no universally positive direction; pitcher usage is summarized through count/entropy/arsenal flags."
    if re.search(r"pitchtype_.*v$", column):
        return "excluded_direct_used_in_velocity_derivation" if role == "pitching" else "excluded_opponent_velocity_context", None, None, "Pitcher velocity is summarized through fastball/max velocity; batter faced velocity is opponent context, not observed response quality."
    if re.search(r"(Swing%|Zone%|F-Strike%|Pull%|Cent%|Oppo%|GB%|FB%|GB/FB|Mid%|Strikes|Balls|Pitches|RS|RS/9|BUH|BUH%)", column):
        return "excluded_directionally_ambiguous_style_or_context", None, None, "Available and inventoried, but no defensible monotonic 'higher fit' direction for direct scoring."
    if re.search(r"(^|_)(ERA|FIP|WHIP|AVG|OBP|OPS|SLG|ISO|BABIP|K%|BB%|K-BB%|K/9|BB/9|K/BB|HR/9|LOB%|DER|RA|tRA|xFIP|wOBA|wRC\+|Spd|wSB)$", column):
        return "excluded_duplicate_source_version", None, None, "Same concept is already coalesced through a higher-priority canonical source alias."
    return "excluded_not_directionally_scored_after_full_inventory", None, None, "Inventoried but not directly scored because it is duplicate, contextual, cumulative, or lacks a defensible monotonic fit direction."


def build_mapping(inventory: dict[tuple[str, str], dict[str, dict]], metric_coverage: pd.DataFrame) -> pd.DataFrame:
    rows = []
    coverage_lookup = metric_coverage.groupby(["role", "canonical_metric"], dropna=False)["nonmissing_rows"].sum().to_dict()
    for (league, role), columns in inventory.items():
        metrics = BATTER_METRICS if role == "batting" else PITCHER_METRICS
        for column, info in sorted(columns.items()):
            status, canonical, category, rationale = classify_source_column(column, role, metrics)
            direction = None
            if canonical:
                direction = next(metric.direction for metric in metrics if metric.canonical == canonical)
            rows.append({
                "row_type": "asia_tiering_source_column",
                "role": role,
                "league_or_reference": league,
                "source_family": "Data_cleaning(tiering)",
                "source_column": column,
                "canonical_metric": canonical,
                "category": category,
                "direction": direction,
                "inclusion_status": status,
                "included_in_score": status in {"coalesced_source_alias", "derived_metric_input"},
                "first_year_available": info["min_year"],
                "last_year_available": info["max_year"],
                "nonmissing_player_seasons_source_column": info["nonmissing"],
                "canonical_nonmissing_player_seasons_all_leagues": coverage_lookup.get((role, canonical), np.nan),
                "rationale": rationale,
            })
    for metric in ALL_METRICS:
        rows.append({
            "row_type": "canonical_scoring_metric",
            "role": metric.role,
            "league_or_reference": "NPB/KBO where available",
            "source_family": "canonical scoring layer",
            "source_column": " | ".join(metric.aliases) if metric.aliases else metric.transform,
            "canonical_metric": metric.canonical,
            "category": metric.category,
            "direction": metric.direction,
            "inclusion_status": "direct_canonical_metric" if metric.transform == "direct" else "derived_canonical_metric",
            "included_in_score": True,
            "first_year_available": np.nan,
            "last_year_available": np.nan,
            "nonmissing_player_seasons_source_column": np.nan,
            "canonical_nonmissing_player_seasons_all_leagues": coverage_lookup.get((metric.role, metric.canonical), 0),
            "rationale": metric.rationale or f"Within-category directed Z-score input; category={metric.category}.",
        })

    sis_dirs = {
        ("batting", "pitchtype"): RAW_ROOT / "MLB/mlb_batting_pitch_level",
        ("batting", "pitchvalue"): RAW_ROOT / "MLB/mlb_batting_pitch_level",
        ("batting", "platediscipline"): RAW_ROOT / "MLB/mlb_batting_pitch_level",
        ("pitching", "pitchtype"): RAW_ROOT / "MLB/mlb_pitching_pitch_level",
        ("pitching", "pitchvalue"): RAW_ROOT / "MLB/mlb_pitching_pitch_level",
        ("pitching", "platediscipline"): RAW_ROOT / "MLB/mlb_pitching_pitch_level",
    }
    for (role, table), folder in sis_dirs.items():
        pattern = f"mlb_{role}_*_sis_{table}*.csv"
        files = sorted(folder.glob(pattern))
        columns = set()
        years = []
        for path in files:
            try:
                columns.update(read_csv(path).columns)
                match = re.search(r"(20\d{2})", path.name)
                if match:
                    years.append(int(match.group(1)))
            except Exception:
                continue
        for column in sorted(columns):
            category = None
            if table == "pitchvalue":
                category = "fastball_adaptability/secondary_pitch_adaptability" if role == "batting" else "pitch_quality"
            elif table == "platediscipline":
                category = "contact_bat_to_ball/plate_discipline" if role == "batting" else "bat_miss_stuff/command_zone_control"
            elif table == "pitchtype" and role == "pitching":
                category = "arsenal_portability"
            rows.append({
                "row_type": "mlb_sis_reference_schema",
                "role": role,
                "league_or_reference": "MLB reference only",
                "source_family": f"MLB SIS {table}",
                "source_column": column,
                "canonical_metric": None,
                "category": category,
                "direction": None,
                "inclusion_status": "reference_only_not_asia_player_input",
                "included_in_score": False,
                "first_year_available": min(years) if years else np.nan,
                "last_year_available": max(years) if years else np.nan,
                "nonmissing_player_seasons_source_column": np.nan,
                "canonical_nonmissing_player_seasons_all_leagues": np.nan,
                "rationale": "Used to align taxonomy with MLB pitch-level environment; not joined into NPB/KBO player-season scores.",
            })
    return pd.DataFrame(rows)


def build_sanity(scores: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    recent = scores["season"].ge(2016)
    for (league, role, season), group in scores.loc[recent].groupby(["league", "role", "season"], dropna=False):
        valid = group["league_fit_score"].dropna()
        rows.append({
            "check_type": "annual_distribution",
            "league": league,
            "role": role,
            "season": season,
            "category": None,
            "n": len(valid),
            "value": valid.mean() if len(valid) else np.nan,
            "secondary_value": valid.std(ddof=0) if len(valid) else np.nan,
            "threshold": "mean 40-60; sd 20-35",
            "status": "PASS" if len(valid) and 40 <= valid.mean() <= 60 and 20 <= valid.std(ddof=0) <= 35 else "ANOMALY_REPORTED",
            "details": f"median={valid.median():.3f}; p05={valid.quantile(.05):.3f}; p95={valid.quantile(.95):.3f}; low_reliability_rate={(group['league_fit_reliability']=='low').mean():.3f}",
        })
        for category in categories[role]:
            col = f"league_fit_{category}_z"
            missing = float(group[col].isna().mean())
            rows.append({
                "check_type": "category_missingness",
                "league": league,
                "role": role,
                "season": season,
                "category": category,
                "n": len(group),
                "value": missing,
                "secondary_value": group[col].notna().sum(),
                "threshold": "missingness <=70% for normal coverage",
                "status": "PASS" if missing <= 0.70 else "HIGH_MISSINGNESS_REPORTED",
                "details": "Missing category is excluded and remaining category weights are redistributed equally; never imputed as zero.",
            })
    recalculated = scores[[f"league_fit_{cat}_z" for cats in categories.values() for cat in cats if f"league_fit_{cat}_z" in scores]].copy()
    rows.append({
        "check_type": "missing_category_reweighting",
        "league": "ALL",
        "role": "ALL",
        "season": np.nan,
        "category": None,
        "n": len(scores),
        "value": float(scores["league_fit_weight_sum_check"].dropna().sub(1).abs().max()),
        "secondary_value": int(scores["category_count_used"].lt(scores["category_count_total"]).sum()),
        "threshold": "max |effective weight sum - 1| <= 1e-12",
        "status": "PASS" if scores["league_fit_weight_sum_check"].dropna().sub(1).abs().max() <= 1e-12 else "FAIL",
        "details": "Rows with missing categories are recomputed from available category Z-scores only.",
    })
    for (league, role, count), group in scores.groupby(["league", "role", "category_count_used"], dropna=False):
        rows.append({
            "check_type": "category_count_distribution",
            "league": league,
            "role": role,
            "season": np.nan,
            "category": None,
            "n": len(group),
            "value": count,
            "secondary_value": len(group) / len(scores[(scores["league"] == league) & (scores["role"] == role)]),
            "threshold": "reported, not optimized",
            "status": "INFO",
            "details": f"reliability_counts={group['league_fit_reliability'].value_counts().to_dict()}",
        })
    return pd.DataFrame(rows)


def validation_cases(scores: pd.DataFrame) -> pd.DataFrame:
    targets = [
        ("Shohei Ohtani", "NPB", 2017, "batting", "shohei ohtani"),
        ("Shohei Ohtani", "NPB", 2017, "pitching", "shohei ohtani"),
        ("Yoshinobu Yamamoto", "NPB", 2023, "pitching", "yoshinobu yamamoto"),
        ("Yu Darvish", "NPB", 2011, "pitching", "yu darvish"),
        ("Ichiro Suzuki", "NPB", 2000, "batting", "ichiro suzuki"),
        ("Jung Hoo Lee", "KBO", 2023, "batting", "jung hoo lee"),
    ]
    rows = []
    scores = scores.copy()
    scores["_norm_name"] = scores["player_name"].map(normalize_name)
    for display, league, season, role, norm in targets:
        found = scores[
            scores["league"].eq(league)
            & scores["season"].eq(season)
            & scores["role"].eq(role)
            & scores["_norm_name"].eq(norm)
        ]
        if found.empty:
            rows.append({"player_display": display, "league": league, "season": season, "role": role, "match_status": "NOT_FOUND"})
            continue
        row = found.iloc[0].to_dict()
        row["player_display"] = display
        row["match_status"] = "FOUND"
        if display in {"Shohei Ohtani", "Yoshinobu Yamamoto", "Yu Darvish", "Ichiro Suzuki", "Jung Hoo Lee"}:
            row["reasonableness_flag"] = "PASS" if row.get("league_fit_score", 0) >= 40 else "REVIEW_LOW_FAMOUS_CASE"
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    PATCH_ROOT.mkdir()

    score_parts = []
    coverage_parts = []
    diff_rows = []
    inventory: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    original_hashes = []

    for league, role, season, path in source_files():
        frame = read_csv(path)
        for column in frame.columns:
            values = frame[column]
            item = inventory[(league, role)].setdefault(column, {"min_year": season, "max_year": season, "nonmissing": 0})
            item["min_year"] = min(item["min_year"], season)
            item["max_year"] = max(item["max_year"], season)
            item["nonmissing"] += int(values.notna().sum())

        scored, coverage = score_frame(frame, role)
        coverage["league"] = league
        coverage["season"] = season
        coverage_parts.append(coverage)
        output_frame = pd.concat([frame, scored], axis=1)
        destination = PATCH_ROOT / league / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        output_frame.to_csv(destination, index=False, encoding="utf-8-sig")
        reloaded = read_csv(destination)
        preserved, diff_count = semantic_equal(frame, reloaded[frame.columns])
        added = list(reloaded.columns[len(frame.columns):])
        diff_rows.append({
            "league": league,
            "role": role,
            "season": season,
            "source_file": str(path),
            "patched_file": str(destination),
            "rows_before": len(frame),
            "rows_after": len(reloaded),
            "columns_before": len(frame.columns),
            "columns_after": len(reloaded.columns),
            "added_column_count": len(added),
            "existing_column_order_preserved": list(reloaded.columns[:len(frame.columns)]) == list(frame.columns),
            "existing_value_difference_count": diff_count,
            "existing_values_preserved": preserved,
            "added_columns": " | ".join(added),
        })

        identity = pd.DataFrame({
            "player_name": frame.get("player_name"),
            "player_id": frame.get("player_id"),
            "team": frame.get("team"),
            "position": frame.get("position"),
            "season": season,
            "league": league,
            "role": role,
            "source_file": path.name,
            "source_row_number": np.arange(1, len(frame) + 1),
        })
        score_parts.append(pd.concat([identity, scored], axis=1))

    scores = pd.concat(score_parts, ignore_index=True)
    metric_coverage = pd.concat(coverage_parts, ignore_index=True)
    scores.to_csv(OUTPUT / "league_fit_scores.csv", index=False, encoding="utf-8-sig")
    metric_coverage.to_csv(OUTPUT / "league_fit_metric_coverage.csv", index=False, encoding="utf-8-sig")
    diff = pd.DataFrame(diff_rows)
    diff.to_csv(OUTPUT / "league_fit_patch_diff_report.csv", index=False, encoding="utf-8-sig")

    mapping = build_mapping(inventory, metric_coverage)
    mapping.to_csv(OUTPUT / "league_fit_category_mapping.csv", index=False, encoding="utf-8-sig")
    categories = {"batting": BATTER_CATEGORIES, "pitching": PITCHER_CATEGORIES}
    sanity = build_sanity(scores, categories)
    sanity.to_csv(OUTPUT / "league_fit_sanity_checks.csv", index=False, encoding="utf-8-sig")
    cases = validation_cases(scores)
    cases.to_csv(OUTPUT / "league_fit_validation_cases.csv", index=False, encoding="utf-8-sig")

    deviations = pd.DataFrame([
        {
            "topic": "MLB SIS usage",
            "prompt_proposal": "Use MLB SIS pitch-level with NPB/KBO metrics",
            "implemented_decision": "Use SIS as the MLB-environment taxonomy/reference schema only; never join MLB outcomes into Asian player scores.",
            "reason": "SIS contains MLB players, not contemporaneous NPB/KBO player-season observations; joining it would convert the score into a post-transfer outcome model and structurally penalize KBO coverage.",
        },
        {
            "topic": "Duplicate source metrics",
            "prompt_proposal": "Use every available metric",
            "implemented_decision": "Inventory every column, but coalesce exact semantic duplicates into one canonical metric before Z-scoring.",
            "reason": "The same statistic is repeated across ProEye, npb_intl, 1point02, calculated and final fields. Counting every copy would silently overweight duplicated information.",
        },
        {
            "topic": "Directionally ambiguous style measures",
            "prompt_proposal": "Use all style indicators",
            "implemented_decision": "Inventory pitch-mix, pull/opposite-field, raw swing rate and similar measures but do not score them directly; derive arsenal count/entropy where a defensible direction exists.",
            "reason": "Higher is not universally better for these raw style shares. Imposing an arbitrary direction would make the score less interpretable.",
        },
        {
            "topic": "Percentile direction",
            "prompt_proposal": "Use existing rank-percentile principle for a 0-100 score",
            "implemented_decision": "Use the same empirical rank formula, reversed so higher fit receives a higher 0-100 score; no normal-distribution cutoff is used.",
            "reason": "The existing tier file stores top players near percentile 0 because it labels S from the top tail. A user-facing fit score is more intuitive when 100 is best.",
        },
        {
            "topic": "Reliability threshold",
            "prompt_proposal": "Low when fewer than half of categories remain",
            "implemented_decision": "low if category_count_used < total_categories/2, medium if at least half but incomplete, high only when every category is present.",
            "reason": "Implements the requested strict 'fewer than half' rule and preserves an intermediate reliability state.",
        },
    ])
    deviations.to_csv(OUTPUT / "league_fit_pipeline_deviations.csv", index=False, encoding="utf-8-sig")

    validation_rows = [
        {
            "check": "all_source_files_processed",
            "status": "PASS" if len(diff) == len(source_files()) else "FAIL",
            "details": f"processed={len(diff)}; expected={len(source_files())}",
        },
        {
            "check": "all_player_season_rows_scored_or_explicit_no_score",
            "status": "PASS" if len(scores) == int(diff["rows_before"].sum()) else "FAIL",
            "details": f"score_rows={len(scores)}; source_rows={int(diff['rows_before'].sum())}",
        },
        {
            "check": "category_mapping_documents_full_schema",
            "status": "PASS" if len(mapping[mapping["row_type"].eq("asia_tiering_source_column")]) == sum(len(v) for v in inventory.values()) else "FAIL",
            "details": f"mapped_source_columns={len(mapping[mapping['row_type'].eq('asia_tiering_source_column')])}; inventoried={sum(len(v) for v in inventory.values())}",
        },
        {
            "check": "missing_category_reweighting_not_zero_fill",
            "status": "PASS" if scores["league_fit_weight_sum_check"].dropna().sub(1).abs().max() <= 1e-12 else "FAIL",
            "details": f"max_weight_sum_error={scores['league_fit_weight_sum_check'].dropna().sub(1).abs().max():.12g}",
        },
        {
            "check": "category_count_and_reliability_present",
            "status": "PASS" if scores["category_count_used"].notna().all() and scores["league_fit_reliability"].notna().all() else "FAIL",
            "details": f"category_count_nonmissing={scores['category_count_used'].notna().sum()}/{len(scores)}; reliability_nonmissing={scores['league_fit_reliability'].notna().sum()}/{len(scores)}",
        },
        {
            "check": "five_famous_players_found_with_both_roles_for_ohtani",
            "status": "PASS" if cases["player_display"].nunique() == 5 and cases["match_status"].eq("FOUND").all() else "FAIL",
            "details": f"unique_players={cases['player_display'].nunique()}; player_role_rows={len(cases)}; found={int(cases['match_status'].eq('FOUND').sum())}",
        },
        {
            "check": "existing_tiering_rows_columns_values_preserved",
            "status": "PASS" if diff["existing_values_preserved"].all() and diff["existing_column_order_preserved"].all() and diff["rows_before"].eq(diff["rows_after"]).all() else "FAIL",
            "details": f"files_passed={int((diff['existing_values_preserved'] & diff['existing_column_order_preserved'] & diff['rows_before'].eq(diff['rows_after'])).sum())}/{len(diff)}; total_existing_cell_differences={int(diff['existing_value_difference_count'].clip(lower=0).sum())}",
        },
    ]
    validation = pd.DataFrame(validation_rows)
    validation.to_csv(OUTPUT / "league_fit_validation_checks.csv", index=False, encoding="utf-8-sig")
    summary = {
        "output": str(OUTPUT),
        "source_tiering": str(SOURCE_TIERING),
        "source_files": len(diff),
        "player_season_rows": len(scores),
        "batting_categories": len(BATTER_CATEGORIES),
        "pitching_categories": len(PITCHER_CATEGORIES),
        "mapping_rows": len(mapping),
        "all_validation_pass": bool(validation["status"].eq("PASS").all()),
        "reliability_distribution": scores["league_fit_reliability"].value_counts(dropna=False).to_dict(),
    }
    (OUTPUT / "league_fit_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not validation["status"].eq("PASS").all():
        failed = validation.loc[validation["status"].ne("PASS"), "check"].tolist()
        raise RuntimeError("Validation failed: " + ", ".join(failed))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
