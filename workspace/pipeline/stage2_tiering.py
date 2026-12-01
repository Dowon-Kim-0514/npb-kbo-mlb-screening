from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import argparse
import json
import shutil
import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from common import (
    canonical_position,
    first_existing,
    numeric,
    read_csv,
    reorder_identity_columns,
    tier_position,
    write_csv,
)


TIER_ORDER = ["S", "A", "B", "C", "D"]


def value_series(frame: pd.DataFrame, aliases: Iterable[str], is_rate: bool = False) -> pd.Series:
    column = first_existing(frame, list(aliases))
    if column is None:
        return pd.Series(np.nan, index=frame.index)
    values = numeric(frame[column])
    if is_rate:
        finite = values.dropna().abs()
        if not finite.empty and finite.quantile(0.90) > 1.5:
            values = values / 100.0
    return values


def z_from_pool(values: pd.Series, pool: pd.Series, reverse: bool = False) -> pd.Series:
    values = numeric(values)
    valid_pool = pool.fillna(False) & values.notna()
    if valid_pool.sum() == 0:
        return pd.Series(np.nan, index=values.index)
    mean = values[valid_pool].mean()
    std = values[valid_pool].std(ddof=0)
    if pd.isna(std) or np.isclose(std, 0):
        result = pd.Series(0.0, index=values.index).where(values.notna())
    else:
        result = (values - mean) / std
    return -result if reverse else result


def tier_from_percentile(percentile: pd.Series) -> pd.Series:
    conditions = [
        percentile.lt(10),
        percentile.ge(10) & percentile.lt(30),
        percentile.ge(30) & percentile.lt(70),
        percentile.ge(70) & percentile.lt(90),
        percentile.ge(90),
    ]
    return pd.Series(np.select(conditions, TIER_ORDER, default=None), index=percentile.index, dtype="string")


def grade_scores(scores: pd.Series, eligible: pd.Series | None = None, reference_excluded: bool = False) -> tuple[pd.Series, pd.Series, int]:
    scores = numeric(scores)
    if eligible is None:
        eligible = scores.notna()
    pool = eligible.fillna(False) & scores.notna()
    n = int(pool.sum())
    percentile = pd.Series(np.nan, index=scores.index)
    tiers = pd.Series(pd.NA, index=scores.index, dtype="string")
    if n == 0:
        return tiers, percentile, n
    ranks = scores[pool].rank(method="first", ascending=False)
    percentile.loc[pool] = (ranks - 1.0) / n * 100.0
    tiers.loc[pool] = tier_from_percentile(percentile.loc[pool])
    if reference_excluded:
        for index in scores[scores.notna() & ~pool].index:
            percentile.loc[index] = float((scores[pool] > scores.loc[index]).sum()) / n * 100.0
            tiers.loc[index] = tier_from_percentile(pd.Series([percentile.loc[index]], index=[index])).loc[index]
    return tiers, percentile, n


def grade_alt3(scores: pd.Series, eligible: pd.Series | None = None) -> pd.Series:
    scores = numeric(scores)
    if eligible is None:
        eligible = scores.notna()
    pool = eligible.fillna(False) & scores.notna()
    output = pd.Series(pd.NA, index=scores.index, dtype="string")
    n = int(pool.sum())
    if n == 0:
        return output
    percentile = (scores[pool].rank(method="first", ascending=False) - 1.0) / n * 100.0
    output.loc[pool] = np.select(
        [percentile.lt(33.333333), percentile.lt(66.666667)],
        ["A", "B"],
        default="C",
    )
    return output


def grade_within_groups(scores: pd.Series, groups: pd.Series, eligible: pd.Series | None = None) -> tuple[pd.Series, pd.Series, pd.Series]:
    tiers = pd.Series(pd.NA, index=scores.index, dtype="string")
    percentiles = pd.Series(np.nan, index=scores.index)
    sizes = pd.Series(pd.NA, index=scores.index, dtype="Int64")
    if eligible is None:
        eligible = scores.notna()
    for group_value in groups.dropna().unique():
        member = groups.eq(group_value)
        group_tier, group_pct, n = grade_scores(scores.where(member), eligible=eligible & member)
        tiers.loc[member] = group_tier.loc[member]
        percentiles.loc[member] = group_pct.loc[member]
        sizes.loc[member] = n
    return tiers, percentiles, sizes


def batting_metric_values(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "avg": value_series(frame, ["AVG", "BA", "batting_avg"]),
        "babip": value_series(frame, ["BABIP_final", "BABIP", "babip"]),
        "iso": value_series(frame, ["ISO_final", "ISO", "isolated_power"]),
        "slg": value_series(frame, ["SLG", "slg_percent"]),
        "bb": value_series(frame, ["BB%_final", "BB%", "bb_percent"], is_rate=True),
        "k": value_series(frame, ["K%_final", "K%", "k_percent"], is_rate=True),
        "sb": value_series(frame, ["SB", "r_total_stolen_base"]),
        "cs": value_series(frame, ["CS", "r_total_caught_stealing"]),
    }


def add_batting_scores_for_pool(frame: pd.DataFrame, pool_groups: pd.Series | None, suffix: str) -> pd.DataFrame:
    result = pd.DataFrame(index=frame.index)
    metrics = batting_metric_values(frame)
    group_values = pd.Series("ALL", index=frame.index) if pool_groups is None else pool_groups
    valid_groups = group_values.notna()
    z_columns = {name: pd.Series(np.nan, index=frame.index) for name in metrics}
    for group in group_values[valid_groups].unique():
        pool = group_values.eq(group)
        for name, values in metrics.items():
            z_columns[name].loc[pool] = z_from_pool(values, pool, reverse=name in {"k", "cs"}).loc[pool]
    for name, values in z_columns.items():
        result[f"bat_z_{name}_{suffix}"] = values
    result[f"bat_contact_z_{suffix}"] = result[[f"bat_z_avg_{suffix}", f"bat_z_babip_{suffix}"]].mean(axis=1, skipna=True)
    result[f"bat_power_z_{suffix}"] = result[[f"bat_z_iso_{suffix}", f"bat_z_slg_{suffix}"]].mean(axis=1, skipna=True)
    result[f"bat_discipline_z_{suffix}"] = result[[f"bat_z_bb_{suffix}", f"bat_z_k_{suffix}"]].mean(axis=1, skipna=True)
    result[f"bat_baserunning_z_{suffix}"] = result[[f"bat_z_sb_{suffix}", f"bat_z_cs_{suffix}"]].mean(axis=1, skipna=True)
    category_columns = [
        f"bat_contact_z_{suffix}", f"bat_power_z_{suffix}",
        f"bat_discipline_z_{suffix}", f"bat_baserunning_z_{suffix}",
    ]
    result[f"tier_batting_overall_{suffix}_raw"] = result[category_columns].mean(axis=1, skipna=True)
    result.loc[~valid_groups, f"tier_batting_overall_{suffix}_raw"] = np.nan
    if pool_groups is None:
        tier, percentile, sizes = grade_scores(result[f"tier_batting_overall_{suffix}_raw"])
        result[f"tier_batting_overall_{suffix}"] = tier
        result[f"tier_batting_overall_{suffix}_percentile"] = percentile
        result[f"tier_batting_overall_{suffix}_pool_n"] = sizes
    else:
        tier, percentile, sizes = grade_within_groups(result[f"tier_batting_overall_{suffix}_raw"], group_values)
        result[f"tier_batting_overall_{suffix}"] = tier
        result[f"tier_batting_overall_{suffix}_percentile"] = percentile
        result[f"tier_batting_overall_{suffix}_pool_n"] = sizes
    return result


def add_fielding_scores(
    batting: pd.DataFrame,
    detail: pd.DataFrame | None,
    league: str,
    is_dh_type: pd.Series,
) -> pd.DataFrame:
    result = pd.DataFrame(index=batting.index)
    result["fielding_z_raw"] = np.nan
    result["tier_fielding_overall"] = pd.Series(pd.NA, index=batting.index, dtype="string")
    result["tier_fielding_overall_percentile"] = np.nan
    result["fld_metric_used"] = pd.Series(pd.NA, index=batting.index, dtype="string")
    result["tier_fielding_overall_method"] = pd.Series(pd.NA, index=batting.index, dtype="string")
    result["fielding_sample"] = np.nan

    if league == "KBO":
        result["tier_fielding_overall_method"] = "no_source"
        return result

    if detail is None or detail.empty:
        result["tier_fielding_overall_method"] = np.where(is_dh_type, "no_fielding_role", "insufficient_sample")
        return result

    detail = detail.copy()
    detail["_tier_position"] = detail["position"].map(tier_position)
    detail = detail[detail["_tier_position"].notna() & detail["_tier_position"].ne("DH")].copy()
    if league == "MLB":
        sample = value_series(detail, ["fld_Inn"])
        drs = value_series(detail, ["fld_DRS"])
        uzr = value_series(detail, ["fld_UZR"])
        metric = drs.combine_first(uzr)
        metric_used = pd.Series(np.where(drs.notna(), "DRS", np.where(uzr.notna(), "UZR_fallback", None)), index=detail.index, dtype="string")
        eligible = sample.ge(100) & metric.notna()
        key_column = "MLBAMID"
    else:
        sample = value_series(detail, ["fld_G"])
        metric = value_series(detail, ["fld_FPCT"])
        metric_used = pd.Series("FPCT", index=detail.index, dtype="string")
        eligible = sample.ge(10) & metric.notna()
        key_column = "player_id"
    detail["_sample"] = sample
    detail["_metric"] = metric
    detail["_metric_used"] = metric_used
    detail["_eligible"] = eligible
    detail["_position_z"] = np.nan
    for position in detail["_tier_position"].dropna().unique():
        pool = detail["_tier_position"].eq(position) & detail["_eligible"]
        detail.loc[pool, "_position_z"] = z_from_pool(detail["_metric"], pool).loc[pool]

    aggregates: list[dict[str, object]] = []
    for key, group in detail.groupby(key_column, dropna=False, sort=False):
        valid = group["_eligible"] & group["_position_z"].notna() & group["_sample"].gt(0)
        if not valid.any():
            continue
        methods = set(group.loc[valid, "_metric_used"].dropna())
        method = "FPCT_fallback" if league == "NPB" else "mixed_DRS_UZR" if len(methods) > 1 else next(iter(methods))
        aggregates.append({
            "_key": str(key),
            "fielding_z_raw": float(np.average(group.loc[valid, "_position_z"], weights=group.loc[valid, "_sample"])),
            "fielding_sample": float(group.loc[valid, "_sample"].sum()),
            "fld_metric_used": method,
        })
    aggregate = pd.DataFrame(aggregates)
    batting_key = batting[key_column].astype("string") if key_column in batting else batting["player_id"].astype("string")
    if not aggregate.empty:
        lookup = aggregate.set_index("_key")
        result["fielding_z_raw"] = batting_key.map(lookup["fielding_z_raw"])
        result["fielding_sample"] = batting_key.map(lookup["fielding_sample"])
        result["fld_metric_used"] = batting_key.map(lookup["fld_metric_used"]).astype("string")
    result["tier_fielding_overall_method"] = result["fld_metric_used"].astype("string")
    result.loc[result["fielding_z_raw"].isna(), "tier_fielding_overall_method"] = "insufficient_sample"
    result.loc[is_dh_type, "tier_fielding_overall_method"] = "no_fielding_role"
    result.loc[is_dh_type, ["fielding_z_raw", "fielding_sample", "fld_metric_used"]] = [np.nan, np.nan, pd.NA]
    eligible_player = result["fielding_z_raw"].notna()
    tier, percentile, _ = grade_scores(result["fielding_z_raw"], eligible_player)
    result["tier_fielding_overall"] = tier
    result["tier_fielding_overall_percentile"] = percentile
    return result


def tier_batting_file(stage1: pd.DataFrame, detail: pd.DataFrame | None, league: str) -> pd.DataFrame:
    frame = stage1.copy()
    additions = pd.DataFrame(index=frame.index)
    pa = value_series(frame, ["PA", "pa"])
    if league == "MLB":
        fielding_volume = value_series(frame, ["fld_total_innings"]).fillna(0)
        is_dh = pa.ge(200) & fielding_volume.lt(100)
    elif league == "NPB":
        fielding_volume = value_series(frame, ["fld_total_games"]).fillna(0)
        is_dh = pa.ge(200) & (fielding_volume.lt(10) | frame["position"].map(canonical_position).eq("DH"))
    else:
        fielding_volume = pd.Series(np.nan, index=frame.index)
        is_dh = pd.Series(False, index=frame.index)
    additions["is_dh_type"] = is_dh
    additions["fielding_volume_for_dh_rule"] = fielding_volume

    position_groups = frame["position"].map(tier_position)
    position_groups.loc[is_dh] = "DH"
    additions["tier_pool_position"] = position_groups
    leaguewide = add_batting_scores_for_pool(frame, None, "leaguewide")
    if league == "KBO":
        by_position = pd.DataFrame(index=frame.index)
        for column in [
            "tier_batting_overall_byposition_raw", "tier_batting_overall_byposition_percentile",
            "tier_batting_overall_byposition_pool_n",
        ]:
            by_position[column] = np.nan
        by_position["tier_batting_overall_byposition"] = pd.Series(pd.NA, index=frame.index, dtype="string")
        additions["tier_batting_overall_byposition_method"] = "no_position_data"
    else:
        by_position = add_batting_scores_for_pool(frame, position_groups, "byposition")
        additions["tier_batting_overall_byposition_method"] = np.where(position_groups.notna(), "position_pool", "no_position_data")

    fielding = add_fielding_scores(frame, detail, league, is_dh)
    combined = pd.concat([additions, leaguewide, by_position, fielding], axis=1)

    no_fielding_required = combined["tier_fielding_overall_method"].isin(["no_fielding_role", "no_source"])
    valid_fielding = combined["fielding_z_raw"].notna()
    combined["tier_final_leaguewide_raw"] = np.nan
    combined.loc[valid_fielding, "tier_final_leaguewide_raw"] = combined.loc[valid_fielding, ["tier_batting_overall_leaguewide_raw", "fielding_z_raw"]].mean(axis=1)
    combined.loc[no_fielding_required, "tier_final_leaguewide_raw"] = combined.loc[no_fielding_required, "tier_batting_overall_leaguewide_raw"]
    final_tier, final_pct, final_n = grade_scores(combined["tier_final_leaguewide_raw"])
    combined["tier_final_leaguewide"] = final_tier
    combined["tier_final_leaguewide_percentile"] = final_pct
    combined["tier_final_leaguewide_pool_n"] = final_n

    combined["tier_final_byposition_raw"] = np.nan
    if league != "KBO":
        combined.loc[valid_fielding, "tier_final_byposition_raw"] = combined.loc[valid_fielding, ["tier_batting_overall_byposition_raw", "fielding_z_raw"]].mean(axis=1)
        combined.loc[no_fielding_required, "tier_final_byposition_raw"] = combined.loc[no_fielding_required, "tier_batting_overall_byposition_raw"]
        tier, pct, sizes = grade_within_groups(combined["tier_final_byposition_raw"], position_groups)
        combined["tier_final_byposition"] = tier
        combined["tier_final_byposition_percentile"] = pct
        combined["tier_final_byposition_pool_n"] = sizes
    else:
        combined["tier_final_byposition"] = pd.Series(pd.NA, index=frame.index, dtype="string")
        combined["tier_final_byposition_percentile"] = np.nan
        combined["tier_final_byposition_pool_n"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")

    if league == "KBO":
        n = int(combined["tier_batting_overall_leaguewide_raw"].notna().sum())
        combined["tier_batting_overall_leaguewide_alt3"] = grade_alt3(combined["tier_batting_overall_leaguewide_raw"]) if n < 30 else pd.Series(pd.NA, index=frame.index, dtype="string")
        combined["tier_final_leaguewide_alt3"] = grade_alt3(combined["tier_final_leaguewide_raw"]) if n < 30 else pd.Series(pd.NA, index=frame.index, dtype="string")

    overlap = set(frame.columns) & set(combined.columns)
    if overlap:
        raise RuntimeError(f"Tier columns would overwrite stage 1 columns: {sorted(overlap)}")
    return pd.concat([frame, combined], axis=1)


def tier_pitching_file(stage1: pd.DataFrame, batting: pd.DataFrame, league: str) -> pd.DataFrame:
    frame = stage1.copy()
    g = value_series(frame, ["G", "p_game"])
    gs = value_series(frame, ["GS", "p_starting_p"]).fillna(0)
    sv = value_series(frame, ["SV", "S", "p_save"]).fillna(0)
    hld = value_series(frame, ["HLD", "p_hold"]).fillna(0)
    ip = value_series(frame, ["IP_decimal"])
    role = pd.Series("MR", index=frame.index, dtype="string")
    starter = g.gt(0) & gs.div(g.where(g.ne(0))).ge(0.5)
    bullpen = ~starter
    role.loc[starter] = "SP"
    role.loc[bullpen & sv.gt(0) & sv.ge(hld)] = "CL"
    role.loc[bullpen & hld.gt(0) & hld.gt(sv)] = "SU"

    batting_lookup = batting.set_index(batting["player_id"].astype("string"))
    pa = value_series(batting, ["PA", "pa"])
    pa_lookup = pd.Series(pa.to_numpy(), index=batting["player_id"].astype("string"))
    pitching_keys = frame["player_id"].astype("string")
    batting_pa = pitching_keys.map(pa_lookup.groupby(level=0).max())
    position_pitching = batting_pa.ge(50) & ip.lt(5)

    result = pd.DataFrame(index=frame.index)
    result["role_group"] = role
    result["is_position_player_pitching"] = position_pitching
    result["tier_note"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    result.loc[position_pitching, "tier_note"] = "position_player_pitching_excluded_from_pool"

    metrics = {
        "k": value_series(frame, ["K%_final", "K%", "k_percent"], is_rate=True),
        "bb": value_series(frame, ["BB%_final", "BB%", "bb_percent"], is_rate=True),
        "hr": value_series(frame, ["HR%_calculated", "HR%"], is_rate=True),
        "ip": ip,
    }
    result["tier_pitching_overall_raw"] = np.nan
    result["tier_pitching_overall"] = pd.Series(pd.NA, index=frame.index, dtype="string")
    result["tier_pitching_overall_percentile"] = np.nan
    result["tier_pitching_overall_pool_n"] = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    for name in metrics:
        result[f"pitch_z_{name}"] = np.nan

    for group in ("SP", "CL", "SU", "MR"):
        members = role.eq(group)
        pool = members & ~position_pitching
        for name, values in metrics.items():
            result.loc[members, f"pitch_z_{name}"] = z_from_pool(values, pool, reverse=name in {"bb", "hr"}).loc[members]
        raw = result.loc[members, ["pitch_z_k", "pitch_z_bb", "pitch_z_hr", "pitch_z_ip"]].mean(axis=1, skipna=True)
        result.loc[members, "tier_pitching_overall_raw"] = raw
        tiers, percentile, n = grade_scores(result["tier_pitching_overall_raw"].where(members), eligible=pool, reference_excluded=True)
        result.loc[members, "tier_pitching_overall"] = tiers.loc[members]
        result.loc[members, "tier_pitching_overall_percentile"] = percentile.loc[members]
        result.loc[members, "tier_pitching_overall_pool_n"] = n

    if league == "KBO":
        result["tier_pitching_overall_alt3"] = pd.Series(pd.NA, index=frame.index, dtype="string")
        for group in ("SP", "CL", "SU", "MR"):
            members = role.eq(group)
            pool = members & ~position_pitching & result["tier_pitching_overall_raw"].notna()
            if int(pool.sum()) < 30:
                alt = grade_alt3(result["tier_pitching_overall_raw"].where(members), pool)
                result.loc[members, "tier_pitching_overall_alt3"] = alt.loc[members]

    overlap = set(frame.columns) & set(result.columns)
    if overlap:
        raise RuntimeError(f"Tier columns would overwrite stage 1 columns: {sorted(overlap)}")
    return pd.concat([frame, result], axis=1)


def distribution_rows(frame: pd.DataFrame, league: str, role: str, year: int) -> list[dict[str, object]]:
    rows = []
    tier_columns = [
        column for column in frame
        if str(column).startswith(("tier_batting_", "tier_fielding_", "tier_final_", "tier_pitching_"))
        and not str(column).endswith(("_raw", "_percentile", "_pool_n", "_method", "_alt3"))
    ]
    for column in tier_columns:
        groups = frame["role_group"] if role == "pitching" and "role_group" in frame else pd.Series("ALL", index=frame.index)
        if "byposition" in column:
            groups = frame.get("tier_pool_position", groups)
        for group in groups.dropna().unique():
            values = frame.loc[groups.eq(group), column].dropna()
            n = len(values)
            for tier in TIER_ORDER:
                count = int(values.eq(tier).sum())
                target = {"S": 0.10, "A": 0.20, "B": 0.40, "C": 0.20, "D": 0.10}[tier]
                share = count / n if n else np.nan
                rows.append({"league": league, "season": year, "role": role, "tier_column": column, "comparison_group": group, "tier": tier, "count": count, "share": share, "target_share": target, "absolute_deviation": abs(share - target) if n else np.nan, "n": n})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage1_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    stage1_root = args.stage1_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    distributions: list[dict[str, object]] = []
    preservation: list[dict[str, object]] = []
    final_duplication: list[dict[str, object]] = []
    league_position_examples: list[pd.DataFrame] = []
    position_pitchers: list[pd.DataFrame] = []
    role_reports: list[dict[str, object]] = []
    kbo_samples: list[dict[str, object]] = []
    hand_batting: list[pd.DataFrame] = []
    hand_pitching: list[pd.DataFrame] = []
    dh_examples: list[pd.DataFrame] = []
    team_missingness: list[dict[str, object]] = []
    validation: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []

    batting_cache: dict[tuple[str, int], pd.DataFrame] = {}
    years_by_league = {"MLB": range(1993, 2026), "NPB": range(1993, 2026), "KBO": range(2002, 2026)}
    for league, years in years_by_league.items():
        league_lower = league.lower()
        for year in years:
            stage1_path = stage1_root / league / f"{league_lower}_batting_{year}.csv"
            detail_path = stage1_root / league / f"{league_lower}_fielding_detail_{year}.csv"
            try:
                stage1 = read_csv(stage1_path, dtype={"player_id": "string", "PlayerId": "string", "MLBAMID": "string"})
                detail = read_csv(detail_path, dtype={"player_id": "string", "PlayerId": "string", "MLBAMID": "string"}) if detail_path.exists() else None
                tiered = tier_batting_file(stage1, detail, league)
                output_path = output_root / league / stage1_path.name
                write_csv(tiered, output_path)
                batting_cache[(league, year)] = tiered
                team_missingness.append({"league": league, "season": year, "role": "batting", "rows": len(tiered), "team_missing_rate": float(tiered["team"].isna().mean())})
                distributions.extend(distribution_rows(tiered, league, "batting", year))
                preservation.append({"league": league, "season": year, "role": "batting", "stage1_rows": len(stage1), "stage2_rows": len(tiered), "row_count_equal": len(stage1) == len(tiered), "stage1_column_count": len(stage1.columns), "stage2_column_count": len(tiered.columns), "stage1_columns_preserved_in_order": list(tiered.columns[:len(stage1.columns)]) == list(stage1.columns), "stage1_values_preserved": tiered.loc[:, stage1.columns].equals(stage1)})
                applicable = tiered["tier_fielding_overall_method"].isin(["DRS", "UZR_fallback", "mixed_DRS_UZR", "FPCT_fallback"])
                same = tiered.loc[applicable, "tier_final_leaguewide"].eq(tiered.loc[applicable, "tier_batting_overall_leaguewide"])
                final_duplication.append({"league": league, "season": year, "applicable_n": int(applicable.sum()), "same_tier_n": int(same.sum()), "same_tier_rate": same.mean() if len(same) else np.nan, "all_identical_failure": bool(len(same) and same.all())})
                different = tiered[tiered["tier_batting_overall_leaguewide"].notna() & tiered["tier_batting_overall_byposition"].notna() & tiered["tier_batting_overall_leaguewide"].ne(tiered["tier_batting_overall_byposition"])]
                if not different.empty:
                    league_position_examples.append(different[["player_name", "team", "position", "season", "league", "tier_batting_overall_leaguewide", "tier_batting_overall_byposition", "tier_batting_overall_leaguewide_raw", "tier_batting_overall_byposition_raw"]].head(3))
                dh = tiered[tiered["is_dh_type"]]
                if not dh.empty:
                    dh_examples.append(dh[["player_name", "team", "position", "season", "league", "is_dh_type", "tier_batting_overall_byposition", "tier_fielding_overall_method", "tier_final_leaguewide", "tier_final_byposition"]].head(5))
                if len(hand_batting) < 3 and not any(sample.iloc[0]["league"] == league for sample in hand_batting) and not tiered.empty:
                    sample = tiered[tiered["tier_batting_overall_leaguewide"].notna()].head(1)
                    if not sample.empty:
                        hand_batting.append(sample)
                if league == "KBO":
                    n = int(tiered["tier_batting_overall_leaguewide_raw"].notna().sum())
                    kbo_samples.append({"season": year, "role": "batting", "comparison_group": "leaguewide", "n": n, "alt3_applied": n < 30})
                    kbo_ok = tiered["tier_batting_overall_leaguewide"].notna().any() and tiered["tier_final_leaguewide"].notna().any() and tiered["tier_batting_overall_byposition_method"].eq("no_position_data").all()
                    validation.append({"check": "kbo_batting_special_handling", "league": league, "season": year, "status": "PASS" if kbo_ok else "FAIL", "details": f"leaguewide/final populated and byposition no_position_data={kbo_ok}"})
            except Exception as exc:
                failures.append({"league": league, "role": "batting", "season": year, "error": f"{type(exc).__name__}: {exc}"})

    for league, years in years_by_league.items():
        league_lower = league.lower()
        for year in years:
            stage1_path = stage1_root / league / f"{league_lower}_pitching_{year}.csv"
            try:
                stage1 = read_csv(stage1_path, dtype={"player_id": "string", "PlayerId": "string", "MLBAMID": "string"})
                batting = batting_cache[(league, year)]
                tiered = tier_pitching_file(stage1, batting, league)
                output_path = output_root / league / stage1_path.name
                write_csv(tiered, output_path)
                team_missingness.append({"league": league, "season": year, "role": "pitching", "rows": len(tiered), "team_missing_rate": float(tiered["team"].isna().mean())})
                distributions.extend(distribution_rows(tiered, league, "pitching", year))
                preservation.append({"league": league, "season": year, "role": "pitching", "stage1_rows": len(stage1), "stage2_rows": len(tiered), "row_count_equal": len(stage1) == len(tiered), "stage1_column_count": len(stage1.columns), "stage2_column_count": len(tiered.columns), "stage1_columns_preserved_in_order": list(tiered.columns[:len(stage1.columns)]) == list(stage1.columns), "stage1_values_preserved": tiered.loc[:, stage1.columns].equals(stage1)})
                flagged = tiered[tiered["is_position_player_pitching"]]
                if not flagged.empty:
                    position_pitchers.append(flagged[["player_name", "team", "season", "league", "player_id", "IP_decimal", "role_group", "tier_pitching_overall", "tier_note"]])
                for group in ("SP", "CL", "SU", "MR"):
                    members = tiered[tiered["role_group"].eq(group)]
                    role_reports.append({"league": league, "season": year, "role_group": group, "n": len(members), "sv_min": value_series(members, ["SV", "S", "p_save"]).min(), "sv_max": value_series(members, ["SV", "S", "p_save"]).max(), "hld_min": value_series(members, ["HLD", "p_hold"]).min(), "hld_max": value_series(members, ["HLD", "p_hold"]).max(), "cl_zero_save_violation": int((value_series(members, ["SV", "S", "p_save"]).fillna(0).eq(0)).sum()) if group == "CL" else 0})
                if len(hand_pitching) < 2 and not any(sample.iloc[0]["league"] == league for sample in hand_pitching) and not tiered.empty:
                    sample = tiered[tiered["tier_pitching_overall"].notna() & ~tiered["is_position_player_pitching"]].head(1)
                    if not sample.empty:
                        hand_pitching.append(sample)
                if league == "KBO":
                    for group in ("SP", "CL", "SU", "MR"):
                        n = int((tiered["role_group"].eq(group) & ~tiered["is_position_player_pitching"]).sum())
                        kbo_samples.append({"season": year, "role": "pitching", "comparison_group": group, "n": n, "alt3_applied": n < 30})
            except Exception as exc:
                failures.append({"league": league, "role": "pitching", "season": year, "error": f"{type(exc).__name__}: {exc}"})

    for league, years in years_by_league.items():
        for year in years:
            source = stage1_root / league / f"{league.lower()}_fielding_detail_{year}.csv"
            if source.exists():
                destination = output_root / league / source.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)

    distribution_frame = pd.DataFrame(distributions)
    preservation_frame = pd.DataFrame(preservation)
    duplication_frame = pd.DataFrame(final_duplication)
    role_frame = pd.DataFrame(role_reports)
    kbo_frame = pd.DataFrame(kbo_samples)
    team_frame = pd.DataFrame(team_missingness)
    position_frame = pd.concat(position_pitchers, ignore_index=True) if position_pitchers else pd.DataFrame()
    examples_frame = pd.concat(league_position_examples, ignore_index=True).drop_duplicates(["league", "season", "player_name"]).head(30) if league_position_examples else pd.DataFrame()
    dh_frame = pd.concat(dh_examples, ignore_index=True).drop_duplicates(["league", "season", "player_name"]) if dh_examples else pd.DataFrame()

    hand_rows: list[dict[str, object]] = []
    for sample in hand_batting[:3]:
        row = sample.iloc[0]
        hand_rows.append({
            "role": "batting", "league": row["league"], "season": row["season"], "player_name": row["player_name"],
            "component_1": row.get("bat_contact_z_leaguewide"), "component_2": row.get("bat_power_z_leaguewide"),
            "component_3": row.get("bat_discipline_z_leaguewide"), "component_4": row.get("bat_baserunning_z_leaguewide"),
            "manual_mean": np.nanmean([row.get("bat_contact_z_leaguewide"), row.get("bat_power_z_leaguewide"), row.get("bat_discipline_z_leaguewide"), row.get("bat_baserunning_z_leaguewide")]),
            "stored_raw": row.get("tier_batting_overall_leaguewide_raw"), "stored_tier": row.get("tier_batting_overall_leaguewide"),
            "formula": "mean(contact_z,power_z,discipline_z,baserunning_z)",
        })
    for sample in hand_pitching[:2]:
        row = sample.iloc[0]
        hand_rows.append({
            "role": "pitching", "league": row["league"], "season": row["season"], "player_name": row["player_name"],
            "component_1": row.get("pitch_z_k"), "component_2": row.get("pitch_z_bb"),
            "component_3": row.get("pitch_z_hr"), "component_4": row.get("pitch_z_ip"),
            "manual_mean": np.nanmean([row.get("pitch_z_k"), row.get("pitch_z_bb"), row.get("pitch_z_hr"), row.get("pitch_z_ip")]),
            "stored_raw": row.get("tier_pitching_overall_raw"), "stored_tier": row.get("tier_pitching_overall"),
            "formula": "mean(K_z,reverse_BB_z,reverse_HR_z,IP_z)",
        })

    role_categories = set(role_frame.loc[role_frame["n"].gt(0), "role_group"]) if not role_frame.empty else set()
    validation.extend([
        {"check": "all_main_files_created", "league": "ALL", "season": pd.NA, "status": "PASS" if not failures and len(preservation_frame) == 180 else "FAIL", "details": f"created={len(preservation_frame)}, failures={len(failures)}"},
        {"check": "stage1_rows_columns_preserved", "league": "ALL", "season": pd.NA, "status": "PASS" if not preservation_frame.empty and preservation_frame[["row_count_equal", "stage1_columns_preserved_in_order", "stage1_values_preserved"]].all().all() else "FAIL", "details": "row count, column prefix, and values"},
        {"check": "role_groups_all_present", "league": "ALL", "season": pd.NA, "status": "PASS" if role_categories == {"SP", "CL", "SU", "MR"} else "FAIL", "details": "|".join(sorted(role_categories))},
        {"check": "closers_have_saves", "league": "ALL", "season": pd.NA, "status": "PASS" if role_frame["cl_zero_save_violation"].sum() == 0 else "FAIL", "details": f"violations={int(role_frame['cl_zero_save_violation'].sum()) if not role_frame.empty else 0}"},
        {"check": "leaguewide_byposition_examples", "league": "ALL", "season": pd.NA, "status": "PASS" if len(examples_frame) >= 3 else "FAIL", "details": f"examples={len(examples_frame)}"},
        {"check": "hand_calculation_examples", "league": "ALL", "season": pd.NA, "status": "PASS" if len(hand_rows) == 5 and all(np.isclose(row["manual_mean"], row["stored_raw"], equal_nan=True) for row in hand_rows) else "FAIL", "details": f"examples={len(hand_rows)}"},
        {"check": "final_not_always_batting_when_fielding_available", "league": "ALL", "season": pd.NA, "status": "PASS" if not duplication_frame["all_identical_failure"].fillna(False).any() else "FAIL", "details": f"failing_years={int(duplication_frame['all_identical_failure'].fillna(False).sum()) if not duplication_frame.empty else 0}"},
        {"check": "tier_distribution_near_target", "league": "ALL", "season": pd.NA, "status": "PASS" if distribution_frame.loc[distribution_frame["n"].ge(10), "absolute_deviation"].le(0.10).all() else "FAIL", "details": f"max_deviation_n_ge_10={distribution_frame.loc[distribution_frame['n'].ge(10), 'absolute_deviation'].max() if not distribution_frame.empty else np.nan}"},
        {"check": "team_missing_near_zero", "league": "ALL", "season": pd.NA, "status": "PASS" if not team_frame.empty and team_frame["team_missing_rate"].max() <= 0.01 else "FAIL", "details": f"max_missing_rate={team_frame['team_missing_rate'].max() if not team_frame.empty else np.nan}"},
    ])

    write_csv(distribution_frame, output_root / "_tier_distribution_report.csv")
    write_csv(duplication_frame, output_root / "_tier_final_duplication_check.csv")
    write_csv(examples_frame, output_root / "_leaguewide_vs_byposition_examples.csv")
    write_csv(pd.DataFrame(hand_rows), output_root / "_hand_calculation_examples.csv")
    write_csv(kbo_frame, output_root / "_kbo_sample_sizes.csv")
    write_csv(position_frame, output_root / "_position_player_pitching.csv")
    write_csv(role_frame, output_root / "_pitcher_role_validation.csv")
    write_csv(preservation_frame, output_root / "_stage1_preservation_diff.csv")
    write_csv(dh_frame, output_root / "_dh_twoway_validation_examples.csv")
    write_csv(team_frame, output_root / "_team_missingness_report.csv")
    write_csv(pd.DataFrame(failures), output_root / "_tiering_failures.csv")
    shutil.copy2(stage1_root / "_npb_name_matching_report.csv", output_root / "_npb_name_matching_report.csv")
    shutil.copy2(stage1_root / "_npb_name_matching_failures.csv", output_root / "_npb_name_matching_failures.csv")
    validation_frame = pd.DataFrame(validation)
    if failures:
        validation_frame = pd.concat([validation_frame, pd.DataFrame([{"check": "tiering_execution", "league": item["league"], "season": item["season"], "status": "FAIL", "details": item["error"]} for item in failures])], ignore_index=True)
    write_csv(validation_frame, output_root / "_stage2_validation_report.csv")
    summary = {
        "output_root": str(output_root),
        "main_files": len(preservation_frame),
        "expected_main_files": 180,
        "failures": failures,
        "validation_failures": int(validation_frame["status"].eq("FAIL").sum()) if not validation_frame.empty else 0,
    }
    (output_root / "_stage2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
