from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import argparse
import json
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from common import (
    IDENTITY_COLUMNS,
    canonical_position,
    cfip_for_year,
    clean_player_name,
    coalesce,
    first_existing,
    innings_series,
    make_unique_columns,
    norm_name,
    numeric,
    rate,
    read_csv,
    reorder_identity_columns,
    safe_divide,
    stable_first,
    unique_join,
    write_csv,
)


BAT_FINAL_METRICS = {
    "K%": ["K%", "k_percent"],
    "BB%": ["BB%", "bb_percent"],
    "ISO": ["ISO", "isolated_power"],
    "BABIP": ["BABIP", "babip"],
}

PITCH_FINAL_METRICS = {
    "K%": ["K%", "k_percent"],
    "BB%": ["BB%", "bb_percent"],
    "K-BB%": ["K-BB%"],
    "FIP": ["FIP"],
}


def source_schema_records(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in sorted(root.rglob("*.csv")):
        frame = read_csv(path, nrows=0)
        rows.append({
            "source_file": path.relative_to(root).as_posix(),
            "columns": "|".join(map(str, frame.columns)),
            "column_count": len(frame.columns),
        })
    return rows


def exact_file(directory: Path, pattern: str) -> Path | None:
    matches = sorted(directory.glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        raise RuntimeError(f"Expected one file for {directory / pattern}, found {matches}")
    return matches[0]


def canonical_name_series(frame: pd.DataFrame) -> pd.Series:
    column = first_existing(frame, ["NameASCII", "Name", "Player", "last_name, first_name"])
    if column is None:
        return pd.Series(pd.NA, index=frame.index, dtype="string")
    return frame[column].map(clean_player_name).astype("string")


def key_series(frame: pd.DataFrame, prefer_mlbam: bool = False) -> pd.Series:
    candidates = ["MLBAMID", "player_id", "PlayerId"] if prefer_mlbam else ["player_id", "PlayerId", "MLBAMID"]
    column = first_existing(frame, candidates)
    if column is None:
        return canonical_name_series(frame).map(norm_name).astype("string")
    return frame[column].astype("string").str.replace(r"\.0$", "", regex=True)


def prefix_features(
    frame: pd.DataFrame,
    prefix: str,
    exclude: Iterable[str] = (),
) -> pd.DataFrame:
    excluded = {item.lower() for item in exclude} | IDENTITY_COLUMNS
    keep = [column for column in frame.columns if str(column).lower() not in excluded]
    output = frame.loc[:, keep].copy()
    output.columns = [f"{prefix}{column}" for column in keep]
    return output


def dedupe_on_key(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    if not frame.duplicated(key).any():
        return frame
    rows = []
    for _, group in frame.groupby(key, dropna=False, sort=False):
        row = group.iloc[0].copy()
        if "pitch_hand" in group.columns and group["pitch_hand"].nunique(dropna=True) > 1:
            row["pitch_hand"] = "B"
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def merge_by_key(
    base: pd.DataFrame,
    source: pd.DataFrame,
    prefix: str,
    base_key: str = "_join_key",
    source_key: str = "_join_key",
    keep_identity: tuple[str, ...] = ("Team",),
) -> pd.DataFrame:
    source = dedupe_on_key(source, source_key)
    additions = prefix_features(source, prefix)
    for identity in keep_identity:
        column = first_existing(source, [identity])
        if column is not None:
            additions[f"{prefix}{identity}"] = source[column]
    right_key = "__source_join_key"
    additions[right_key] = source[source_key]
    return base.merge(additions, how="left", left_on=base_key, right_on=right_key, validate="one_to_one").drop(columns=[right_key])


def extract_external_metric(frame: pd.DataFrame, candidates: Iterable[str], prefix_order: Iterable[str] = ("",)) -> pd.Series:
    series: list[pd.Series] = []
    by_lower = {str(column).lower(): str(column) for column in frame.columns}
    for prefix in prefix_order:
        for candidate in candidates:
            column = by_lower.get(f"{prefix}{candidate}".lower())
            if column is None:
                continue
            values = rate(frame[column]) if "%" in candidate or "percent" in candidate.lower() else numeric(frame[column])
            series.append(values)
    if not series:
        return pd.Series(np.nan, index=frame.index)
    return coalesce(*series)


def add_calculation_aliases(frame: pd.DataFrame, aliases: dict[str, list[str]]) -> pd.DataFrame:
    frame = frame.copy()
    for canonical, candidates in aliases.items():
        if canonical in frame:
            continue
        column = first_existing(frame, candidates)
        if column is not None:
            frame[canonical] = frame[column]
    return frame


def add_batting_calculations(frame: pd.DataFrame, external_prefixes: Iterable[str]) -> pd.DataFrame:
    frame = frame.copy()
    pa_col = first_existing(frame, ["PA", "pa"])
    ab_col = first_existing(frame, ["AB", "ab"])
    h_col = first_existing(frame, ["H", "hit"])
    hr_col = first_existing(frame, ["HR", "home_run"])
    k_col = first_existing(frame, ["K", "SO", "strikeout"])
    bb_col = first_existing(frame, ["BB", "walk"])
    sf_col = first_existing(frame, ["SF", "p_sac_fly"])
    avg_col = first_existing(frame, ["AVG", "BA", "batting_avg"])
    slg_col = first_existing(frame, ["SLG", "slg_percent"])

    def values(column: str | None) -> pd.Series:
        return numeric(frame[column]) if column else pd.Series(np.nan, index=frame.index)

    pa, ab, hits, hr = values(pa_col), values(ab_col), values(h_col), values(hr_col)
    strikeouts, walks, sac_flies = values(k_col), values(bb_col), values(sf_col)
    avg, slg = values(avg_col), values(slg_col)
    frame["K%_calculated"] = safe_divide(strikeouts, pa)
    frame["BB%_calculated"] = safe_divide(walks, pa)
    frame["ISO_calculated"] = slg - avg
    denominator = ab - strikeouts - hr + sac_flies
    frame["BABIP_calculated"] = (hits - hr).div(denominator.where(denominator.ne(0)))

    for metric, candidates in BAT_FINAL_METRICS.items():
        external = extract_external_metric(frame, candidates, external_prefixes)
        frame[f"{metric}_external"] = external
        frame[f"{metric}_final"] = external.combine_first(frame[f"{metric}_calculated"])
        frame[f"{metric}_difference"] = external - frame[f"{metric}_calculated"]
        frame[f"{metric}_comparison_flag"] = frame[f"{metric}_difference"].abs().gt(0.02) & external.notna() & frame[f"{metric}_calculated"].notna()
    return frame


def add_pitching_calculations(frame: pd.DataFrame, year: int, external_prefixes: Iterable[str]) -> pd.DataFrame:
    frame = frame.copy()
    ip_col = first_existing(frame, ["IP", "p_formatted_ip"])
    bf_col = first_existing(frame, ["BF", "TBF", "pa"])
    k_col = first_existing(frame, ["K", "SO", "strikeout"])
    bb_col = first_existing(frame, ["BB", "walk"])
    hr_col = first_existing(frame, ["HR", "home_run"])
    hbp_col = first_existing(frame, ["HBP", "DB", "p_hit_by_pitch"])

    def values(column: str | None) -> pd.Series:
        return numeric(frame[column]) if column else pd.Series(np.nan, index=frame.index)

    ip = innings_series(frame[ip_col]) if ip_col else pd.Series(np.nan, index=frame.index)
    bf, strikeouts, walks, hr, hbp = values(bf_col), values(k_col), values(bb_col), values(hr_col), values(hbp_col)
    frame["IP_decimal"] = ip
    frame["K%_calculated"] = safe_divide(strikeouts, bf)
    frame["BB%_calculated"] = safe_divide(walks, bf)
    frame["K-BB%_calculated"] = frame["K%_calculated"] - frame["BB%_calculated"]
    frame["HR%_calculated"] = safe_divide(hr, bf)
    numerator = 13 * hr + 3 * (walks + hbp) - 2 * strikeouts
    frame["FIP_component"] = numerator.div(ip.where(ip.ne(0)))
    frame["cFIP_used"] = cfip_for_year(year)
    frame["NPB_MLB_formula_FIP"] = frame["FIP_component"] + frame["cFIP_used"]
    for metric, candidates in PITCH_FINAL_METRICS.items():
        external = extract_external_metric(frame, candidates, external_prefixes)
        calculated_col = "NPB_MLB_formula_FIP" if metric == "FIP" else f"{metric}_calculated"
        frame[f"{metric}_external"] = external
        frame[f"{metric}_final"] = external.combine_first(frame[calculated_col])
        frame[f"{metric}_difference"] = external - frame[calculated_col]
        frame[f"{metric}_comparison_flag"] = frame[f"{metric}_difference"].abs().gt(0.02) & external.notna() & frame[calculated_col].notna()
    return frame


def build_mlb_fielding_detail(root: Path, year: int) -> pd.DataFrame:
    directory = root / "MLB" / "mlb_fielding"
    tabs: dict[str, pd.DataFrame] = {}
    for tab in ("standard", "advanced", "statcast"):
        path = exact_file(directory, f"mlb_fielding_{year}_{tab}.csv")
        if path is None:
            continue
        frame = read_csv(path)
        frame["_join_key"] = key_series(frame).astype("string") + "|" + frame["Pos"].astype("string")
        tabs[tab] = frame
    if not tabs:
        return pd.DataFrame()
    driving_name = "advanced" if "advanced" in tabs else "standard"
    driving = tabs[driving_name]
    output = pd.DataFrame({
        "player_name": canonical_name_series(driving),
        "team": driving[first_existing(driving, ["Team"])].astype("string"),
        "position": driving["Pos"].map(canonical_position),
        "season": year,
        "league": "MLB",
        "PlayerId": driving[first_existing(driving, ["PlayerId"])].astype("string").str.replace(r"\.0$", "", regex=True),
        "MLBAMID": driving[first_existing(driving, ["MLBAMID"])].astype("string").str.replace(r"\.0$", "", regex=True),
        "_join_key": driving["_join_key"],
    })
    for tab, frame in tabs.items():
        additions = prefix_features(frame, f"fld_{'adv' if tab == 'advanced' else 'std' if tab == 'standard' else 'sc'}_")
        additions["_join_key"] = frame["_join_key"]
        additions = dedupe_on_key(additions, "_join_key")
        output = output.merge(additions, on="_join_key", how="outer", validate="one_to_one")
    inn_candidates = [column for column in ("fld_adv_Inn", "fld_std_Inn") if column in output]
    output["fld_Inn"] = coalesce(*(innings_series(output[column]) for column in inn_candidates)) if inn_candidates else np.nan
    output["fld_DRS"] = numeric(output["fld_adv_DRS"]) if "fld_adv_DRS" in output else np.nan
    output["fld_UZR"] = numeric(output["fld_adv_UZR"]) if "fld_adv_UZR" in output else np.nan
    if "fld_adv_ARM" in output:
        output["fld_ARM"] = output["fld_adv_ARM"]
    if "fld_sc_Arm" in output:
        output["fld_Arm"] = output["fld_sc_Arm"]
    output = output.drop(columns=["_join_key"])
    return reorder_identity_columns(output)


def mlb_fielding_summary(detail: pd.DataFrame) -> pd.DataFrame:
    if detail.empty:
        return pd.DataFrame(columns=["MLBAMID", "position", "fld_total_innings", "fld_DRS_weighted", "fld_UZR_weighted"])

    def summarize(group: pd.DataFrame) -> pd.Series:
        innings = numeric(group["fld_Inn"]).fillna(0)
        primary_idx = innings.idxmax() if innings.gt(0).any() else group.index[0]

        def weighted(column: str) -> float:
            values = numeric(group[column])
            valid = values.notna() & innings.gt(0)
            if not valid.any():
                return np.nan
            return float(np.average(values[valid], weights=innings[valid]))

        return pd.Series({
            "position": group.loc[primary_idx, "position"],
            "fld_total_innings": innings.sum(),
            "fld_DRS_weighted": weighted("fld_DRS"),
            "fld_UZR_weighted": weighted("fld_UZR"),
        })

    return detail.groupby("MLBAMID", dropna=False, sort=False).apply(summarize, include_groups=False).reset_index()


def build_mlb(root: Path, output_root: Path, year: int, role: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    directory = root / "MLB" / f"mlb_{role}"
    if year >= 2015:
        path = exact_file(directory, f"mlb_{role}_{year}_savant.csv") if role == "batting" else exact_file(directory, f"mlb_pitching_{year}.csv")
        if path is None:
            raise FileNotFoundError(f"Missing MLB {role} driving file for {year}")
        driving = read_csv(path)
        driving["_join_key"] = key_series(driving).astype("string")
        driving = dedupe_on_key(driving, "_join_key")
        output = driving.copy()
        output.columns = make_unique_columns(output.columns)
        output.insert(0, "player_name", canonical_name_series(driving).map(lambda x: _comma_to_display(x)))
        output.insert(1, "team", pd.Series(pd.NA, index=output.index, dtype="string"))
        output.insert(2, "age", numeric(driving["player_age"]))
        output.insert(3, "position", pd.Series(pd.NA, index=output.index, dtype="string"))
        output.insert(4, "season", year)
        output.insert(5, "league", "MLB")
        output["player_id"] = driving["player_id"].astype("string").str.replace(r"\.0$", "", regex=True)
        output["MLBAMID"] = output["player_id"]
        output["_join_key"] = output["player_id"]
        if role == "batting":
            advanced_path = exact_file(directory, f"mlb_batting_{year}_advanced.csv")
            if advanced_path:
                advanced = read_csv(advanced_path)
                advanced["_join_key"] = key_series(advanced, prefer_mlbam=True)
                output = merge_by_key(output, advanced, "adv_", keep_identity=("Team", "PlayerId"))
                if "adv_PlayerId" in output:
                    output["PlayerId"] = output["adv_PlayerId"].astype("string").str.replace(r"\.0$", "", regex=True)
        external_prefixes = ("", "adv_", "pl_", "value_")
    else:
        dashboard_path = exact_file(directory, f"mlb_{role}_{year}_dashboard.csv")
        if dashboard_path is None:
            raise FileNotFoundError(f"Missing MLB {role} dashboard for {year}")
        driving = read_csv(dashboard_path)
        driving["_join_key"] = key_series(driving)
        output = driving.copy()
        output.columns = make_unique_columns(output.columns)
        output.insert(0, "player_name", canonical_name_series(driving))
        output.insert(1, "team", driving[first_existing(driving, ["Team"])].astype("string"))
        output.insert(2, "age", pd.Series(np.nan, index=output.index))
        output.insert(3, "position", pd.Series(pd.NA, index=output.index, dtype="string"))
        output.insert(4, "season", year)
        output.insert(5, "league", "MLB")
        output.insert(6, "player_id", driving[first_existing(driving, ["PlayerId"])].astype("string").str.replace(r"\.0$", "", regex=True))
        output["PlayerId"] = output["player_id"]
        output["MLBAMID"] = driving[first_existing(driving, ["MLBAMID"])].astype("string").str.replace(r"\.0$", "", regex=True)
        for tab, prefix in (("standard", "std_"), ("batted_ball", "bb_"), ("advanced", "adv_")):
            path = exact_file(directory, f"mlb_{role}_{year}_{tab}.csv")
            if path is None:
                continue
            source = read_csv(path)
            source["_join_key"] = key_series(source)
            output = merge_by_key(output, source, prefix, keep_identity=())
        external_prefixes = ("", "std_", "adv_", "bb_", "pl_", "value_")

    pitch_level_dir = root / "MLB" / f"mlb_{role}_pitch_level"
    if year >= 2002:
        for tab in ("pitchtype", "pitchvalue", "platediscipline"):
            paths = sorted(pitch_level_dir.glob(f"mlb_{role}_{year}_sis_{tab}*.csv"))
            if not paths:
                continue
            source = read_csv(paths[0])
            source["_join_key"] = key_series(source, prefer_mlbam=(year >= 2015))
            output = merge_by_key(output, source, f"pl_{tab}_")

    value_path = exact_file(root / "MLB" / "mlb_value", f"mlb_{role}_value_{year}.csv")
    value_source: pd.DataFrame | None = None
    if value_path:
        value_source = read_csv(value_path)
        value_source["_join_key"] = key_series(value_source, prefer_mlbam=(year >= 2015))
        output = merge_by_key(output, value_source, "value_")
        for canonical in ("WAR", "Dollars"):
            source_column = f"value_{canonical}"
            if source_column in output:
                output[canonical] = numeric(output[source_column])

    if year >= 2015:
        team_candidates = [output["team"]]
        for candidate in ("value_Team", "pl_pitchtype_Team", "pl_pitchvalue_Team", "pl_platediscipline_Team", "adv_Team"):
            if candidate in output:
                team_candidates.append(output[candidate].astype("string"))
        output["team"] = coalesce(*team_candidates)

    field_detail: pd.DataFrame | None = None
    if role == "batting":
        field_detail = build_mlb_fielding_detail(root, year)
        summary = mlb_fielding_summary(field_detail)
        output = output.merge(summary, how="left", on="MLBAMID", validate="one_to_one", suffixes=("", "_fld"))
        if "position_fld" in output:
            output["position"] = output["position"].combine_first(output["position_fld"])
            output = output.drop(columns=["position_fld"])
        pa_column = first_existing(output, ["pa", "PA"])
        if pa_column:
            output = output[numeric(output[pa_column]).gt(0)].copy()
        output = add_calculation_aliases(output, {
            "AB": ["std_AB"], "H": ["std_H"], "BB": ["std_BB"],
            "SO": ["std_SO"], "HBP": ["std_HBP"], "SF": ["std_SF"],
            "CS": ["std_CS"],
        })
        output = add_batting_calculations(output, external_prefixes)
    else:
        output = add_calculation_aliases(output, {
            "BF": ["std_TBF"], "K": ["std_SO"], "BB": ["std_BB"],
            "HR": ["std_HR"], "HBP": ["std_HBP"],
        })
        output = add_pitching_calculations(output, year, external_prefixes)
        g_aliases = {"G": ["G", "p_game"], "GS": ["GS", "p_starting_p"], "SV": ["SV", "p_save"], "HLD": ["HLD", "p_hold"], "BF": ["BF", "TBF", "pa"], "HR": ["HR", "home_run"]}
        for canonical, aliases in g_aliases.items():
            column = first_existing(output, aliases)
            if column and canonical not in output:
                output[canonical] = numeric(output[column])

    output["position"] = output["position"].map(canonical_position)
    output = output.drop(columns=["_join_key"], errors="ignore")
    output = drop_redundant_identity(output, "MLB")
    output = reorder_identity_columns(output).reset_index(drop=True)
    write_csv(output, output_root / "MLB" / f"mlb_{role}_{year}.csv")
    if field_detail is not None:
        write_csv(field_detail, output_root / "MLB" / f"mlb_fielding_detail_{year}.csv")
    return output, value_source


def _comma_to_display(value: object) -> object:
    cleaned = clean_player_name(value)
    if cleaned is pd.NA or pd.isna(cleaned):
        return pd.NA
    text = str(cleaned)
    if "," in text:
        last, first = text.split(",", 1)
        return f"{first.strip()} {last.strip()}"
    return text


def drop_redundant_identity(frame: pd.DataFrame, league: str) -> pd.DataFrame:
    candidates = [
        "Name", "NameASCII", "Team", "Age", "Position", "Season", "Year",
        "last_name, first_name", "player_age", "PlayerID", "Game Type",
    ]
    if league == "MLB":
        candidates.remove("PlayerID")
    return frame.drop(columns=[column for column in candidates if column in frame.columns], errors="ignore")


def aggregate_npb_base(frame: pd.DataFrame, role: str) -> pd.DataFrame:
    frame = frame[frame["Game Type"].eq("Regular Season")].copy()
    frame["Name"] = frame["Name"].map(clean_player_name)
    frame["PlayerID"] = frame["PlayerID"].astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(8)
    count_columns_bat = ["G", "PA", "AB", "R", "RBI", "H", "1B", "2B", "3B", "HR", "TB", "SB", "CS", "BB", "IBB", "K", "DP", "DB", "SH", "SF"]
    count_columns_pitch = ["W", "L", "S", "HLD", "HP", "G", "BF", "H", "R", "ER", "HR", "K", "BB", "IBB", "DB", "WP", "BLK", "CG", "SHO", "No BB", "GS", "GF"]
    counts = count_columns_bat if role == "batting" else count_columns_pitch
    rows: list[pd.Series] = []
    for _, group in frame.groupby("PlayerID", sort=False, dropna=False):
        row = group.iloc[0].copy()
        row["Team"] = unique_join(group["Team"])
        row["Name"] = stable_first(group["Name"])
        for column in counts:
            if column in group:
                row[column] = numeric(group[column]).sum(min_count=1)
        if role == "batting":
            primary = group.loc[numeric(group["G"]).idxmax()]
            row["Position"] = primary["Position"]
            ab = numeric(group["AB"]).sum(min_count=1)
            hits = numeric(group["H"]).sum(min_count=1)
            pa = numeric(group["PA"]).sum(min_count=1)
            row["BA"] = hits / ab if ab else np.nan
            row["OBP"] = stable_first(group["OBP"]) if len(group) == 1 else np.nan
            tb = numeric(group["TB"]).sum(min_count=1)
            row["SLG"] = tb / ab if ab else np.nan
            row["OPS"] = numeric(pd.Series([row["OBP"]])).iloc[0] + numeric(pd.Series([row["SLG"]])).iloc[0] if pd.notna(row["OBP"]) else np.nan
            row["PA"] = pa
        else:
            outs = sum(innings_series(pd.Series([value])).iloc[0] * 3 for value in group["IP"] if pd.notna(value))
            row["IP"] = outs / 3.0
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def build_npb_fielding_detail(root: Path, year: int) -> pd.DataFrame:
    path = exact_file(root / "NPB" / "Player Fielding Stats", f"player_fielding_stats_en_{year}.csv")
    if path is None:
        return pd.DataFrame()
    frame = read_csv(path, dtype={"PlayerID": "string"})
    frame = frame[frame["Game Type"].eq("Regular Season")].copy()
    frame["Name"] = frame["Name"].map(clean_player_name)
    frame["PlayerID"] = frame["PlayerID"].astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(8)
    rows: list[dict[str, object]] = []
    for (player_id, position), group in frame.groupby(["PlayerID", "Position"], sort=False, dropna=False):
        games = numeric(group["G"])
        fpct = numeric(group["FPCT"])
        valid = fpct.notna() & games.gt(0)
        rows.append({
            "player_name": stable_first(group["Name"]),
            "team": unique_join(group["Team"]),
            "position": canonical_position(position),
            "season": year,
            "league": "NPB",
            "player_id": player_id,
            "fld_G": games.sum(min_count=1),
            "fld_FPCT": float(np.average(fpct[valid], weights=games[valid])) if valid.any() else np.nan,
            "fld_PO": numeric(group["PO"]).sum(min_count=1),
            "fld_A": numeric(group["A"]).sum(min_count=1),
            "fld_E": numeric(group["E"]).sum(min_count=1),
            "fld_DP": numeric(group["DP"]).sum(min_count=1),
            "fld_PB": numeric(group["PB"]).sum(min_count=1),
        })
    return pd.DataFrame(rows)


def unique_name_match(base_names: pd.Series, source_names: pd.Series) -> tuple[pd.Series, pd.Series]:
    source_exact: dict[str, list[int]] = {}
    source_loose: dict[str, list[int]] = {}
    for index, name in source_names.items():
        source_exact.setdefault(norm_name(name), []).append(index)
        source_loose.setdefault(norm_name(name, loose=True), []).append(index)
    matched: list[object] = []
    methods: list[str] = []
    for name in base_names:
        exact = source_exact.get(norm_name(name), [])
        if len(exact) == 1:
            matched.append(exact[0])
            methods.append("exact_normalized")
            continue
        loose = source_loose.get(norm_name(name, loose=True), [])
        if len(loose) == 1:
            matched.append(loose[0])
            methods.append("loose_romanization")
            continue
        matched.append(pd.NA)
        methods.append("ambiguous" if len(exact) > 1 or len(loose) > 1 else "unmatched")
    return pd.Series(matched, index=base_names.index, dtype="Int64"), pd.Series(methods, index=base_names.index, dtype="string")


def attach_by_name(
    base: pd.DataFrame,
    source: pd.DataFrame,
    prefix: str,
    name_column: str,
    carry_identity: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.Series]:
    matches, methods = unique_name_match(base["player_name"], source[name_column])
    additions = prefix_features(source, prefix).reindex(matches.astype("Int64").tolist()).reset_index(drop=True)
    additions.index = base.index
    for identity in ("Team", "T", "PlayerId", "MLBAMID", *carry_identity):
        if identity in source:
            additions[f"{prefix}{identity}"] = source[identity].reindex(matches.astype("Int64").tolist()).reset_index(drop=True).set_axis(base.index)
    output = pd.concat([base, additions], axis=1)
    return output, methods


def build_npb(
    root: Path,
    output_root: Path,
    year: int,
    role: str,
    match_reports: list[dict[str, object]],
    match_failures: list[dict[str, object]],
) -> pd.DataFrame:
    base_dir = root / "NPB" / f"Player {role.title()} Stats"
    base_path = exact_file(base_dir, f"player_{role}_stats_en_{year}.csv")
    if base_path is None:
        raise FileNotFoundError(f"Missing NPB {role} base file for {year}")
    base_raw = read_csv(base_path, dtype={"PlayerID": "string"})
    base = aggregate_npb_base(base_raw, role)
    output = base.copy()
    output.insert(0, "player_name", output["Name"].map(clean_player_name))
    output.insert(1, "team", output["Team"].astype("string"))
    output.insert(2, "age", pd.Series(np.nan, index=output.index))
    if role == "batting":
        position = output["Position"].map(canonical_position)
    else:
        position = pd.Series("P", index=output.index, dtype="string")
    output.insert(3, "position", position)
    output.insert(4, "season", year)
    output.insert(5, "league", "NPB")
    output.insert(6, "player_id", output["PlayerID"].astype("string"))

    if year >= 2019:
        for tab in ("standard", "advanced"):
            intl_path = exact_file(base_dir, f"npb_intl_{role}_{year}_{tab}.csv")
            if intl_path is None:
                continue
            intl = read_csv(intl_path)
            before_columns = set(output.columns)
            output, methods = attach_by_name(
                output,
                intl,
                f"npb_intl_{tab}_",
                "NameASCII",
                carry_identity=("Age",),
            )
            matched_count = int(methods.isin(["exact_normalized", "loose_romanization"]).sum())
            match_reports.append({"league": "NPB", "season": year, "role": role, "source": f"npb_intl_{tab}", "base_players": len(output), "matched_players": matched_count, "match_rate": matched_count / len(output) if len(output) else np.nan})
            if tab == "standard":
                for index in methods[~methods.isin(["exact_normalized", "loose_romanization"])].index[:10]:
                    match_failures.append({"season": year, "role": role, "source": "npb_intl", "player_name": output.loc[index, "player_name"], "player_id": output.loc[index, "player_id"], "reason": methods.loc[index]})
            if "Age" in intl and output["age"].isna().any():
                candidate_column = f"npb_intl_{tab}_Age"
                candidate = output.get(candidate_column)
                if candidate is not None:
                    output["age"] = output["age"].combine_first(numeric(candidate))
                    # Age is carried only long enough to populate the canonical
                    # identity column; keep the historical output schema stable.
                    output = output.drop(columns=[candidate_column])

    if year >= 2014:
        one_dir = root / "NPB" / f"npb 1pt02 {role.title()} Stats"
        tabs = ("dashboard", "standard", "advanced", "battedball", "pitchtype", "pitchvalue", "platediscipline", "value")
        for tab in tabs:
            one_path = exact_file(one_dir, f"npb_1pt02_{role}_{year}_{tab}.csv")
            if one_path is None:
                continue
            one = read_csv(one_path)
            output, methods = attach_by_name(output, one, f"npb1_{tab}_", "Player")
            matched_count = int(methods.isin(["exact_normalized", "loose_romanization"]).sum())
            match_reports.append({"league": "NPB", "season": year, "role": role, "source": f"npb_1pt02_{tab}", "base_players": len(output), "matched_players": matched_count, "match_rate": matched_count / len(output) if len(output) else np.nan})
            if tab == "standard":
                for index in methods[~methods.isin(["exact_normalized", "loose_romanization"])].index[:10]:
                    match_failures.append({"season": year, "role": role, "source": "npb_1pt02", "player_name": output.loc[index, "player_name"], "player_id": output.loc[index, "player_id"], "reason": methods.loc[index]})

    field_detail: pd.DataFrame | None = None
    if role == "batting":
        field_detail = build_npb_fielding_detail(root, year)
        if not field_detail.empty:
            summary_rows = []
            for player_id, group in field_detail.groupby("player_id", sort=False):
                games = numeric(group["fld_G"]).fillna(0)
                idx = games.idxmax() if games.gt(0).any() else group.index[0]
                summary_rows.append({"player_id": player_id, "fielding_position": group.loc[idx, "position"], "fld_total_games": games.sum()})
            output = output.merge(pd.DataFrame(summary_rows), on="player_id", how="left", validate="one_to_one")
            base_position = output["position"].map(canonical_position)
            field_position = output["fielding_position"].map(canonical_position)
            specific_base = base_position.where(~base_position.isin(["PH", "PR", "P", "DH"]))
            output["position"] = specific_base.combine_first(field_position).combine_first(base_position)
            output = output.drop(columns=["fielding_position"])
        output = output[numeric(output["PA"]).gt(0)].copy()
        prefixes = (
            "npb1_dashboard_", "npb1_advanced_", "npb1_standard_", "npb1_value_",
            "npb_intl_advanced_", "npb_intl_standard_", "",
        )
        output = add_batting_calculations(output, prefixes)
        war_candidates = [column for column in ("npb1_value_WAR", "npb1_dashboard_WAR") if column in output]
        if war_candidates:
            output["WAR"] = coalesce(*(numeric(output[column]) for column in war_candidates))
    else:
        prefixes = (
            "npb1_dashboard_", "npb1_advanced_", "npb1_standard_", "npb1_value_",
            "npb_intl_advanced_", "npb_intl_standard_", "",
        )
        output = add_pitching_calculations(output, year, prefixes)
        for canonical, aliases in {"G": ["G"], "GS": ["GS"], "SV": ["S", "SV"], "HLD": ["HLD"], "BF": ["BF", "TBF"], "HR": ["HR"]}.items():
            column = first_existing(output, aliases)
            if column and canonical not in output:
                output[canonical] = numeric(output[column])
        war_candidates = [column for column in ("npb1_value_WAR", "npb1_dashboard_WAR") if column in output]
        if war_candidates:
            output["WAR"] = coalesce(*(numeric(output[column]) for column in war_candidates))

    output = drop_redundant_identity(output, "NPB")
    output = reorder_identity_columns(output).reset_index(drop=True)
    write_csv(output, output_root / "NPB" / f"npb_{role}_{year}.csv")
    if field_detail is not None:
        write_csv(field_detail, output_root / "NPB" / f"npb_fielding_detail_{year}.csv")
    return output


def build_kbo(root: Path, output_root: Path, year: int, role: str) -> pd.DataFrame:
    directory = root / "KBO" / f"kbo_{role}"
    standard_path = exact_file(directory, f"kbo_intl_{role}_{year}_standard.csv")
    advanced_path = exact_file(directory, f"kbo_intl_{role}_{year}_advanced.csv")
    if standard_path is None:
        raise FileNotFoundError(f"Missing KBO {role} standard file for {year}")
    standard = read_csv(standard_path)
    standard["_join_key"] = standard["PlayerId"].astype("string").str.replace(r"\.0$", "", regex=True)
    output = standard.copy()
    output.insert(0, "player_name", canonical_name_series(standard))
    output.insert(1, "team", standard["Team"].astype("string"))
    output.insert(2, "age", numeric(standard["Age"]))
    output.insert(3, "position", pd.Series(pd.NA if role == "batting" else "P", index=output.index, dtype="string"))
    output.insert(4, "season", year)
    output.insert(5, "league", "KBO")
    output.insert(6, "player_id", standard["PlayerId"].astype("string").str.replace(r"\.0$", "", regex=True))
    output["PlayerId"] = output["player_id"]
    if advanced_path:
        advanced = read_csv(advanced_path)
        advanced["_join_key"] = advanced["PlayerId"].astype("string").str.replace(r"\.0$", "", regex=True)
        output = merge_by_key(output, advanced, "advanced_", keep_identity=())
    if role == "batting":
        output = output[numeric(output["PA"]).gt(0)].copy()
        output = add_batting_calculations(output, ("advanced_", ""))
    else:
        output = output[innings_series(output["IP"]).gt(0)].copy()
        output = add_pitching_calculations(output, year, ("advanced_", ""))
        for canonical, aliases in {"G": ["G"], "GS": ["GS"], "SV": ["SV"], "HLD": ["HLD"], "BF": ["TBF"], "HR": ["HR"]}.items():
            column = first_existing(output, aliases)
            if column and canonical not in output:
                output[canonical] = numeric(output[column])
    output = output.drop(columns=["_join_key"], errors="ignore")
    output = drop_redundant_identity(output, "KBO")
    output = reorder_identity_columns(output).reset_index(drop=True)
    write_csv(output, output_root / "KBO" / f"kbo_{role}_{year}.csv")
    return output


def value_preservation_samples(source: pd.DataFrame, merged: pd.DataFrame, year: int, role: str) -> list[dict[str, object]]:
    if source is None or source.empty:
        return []
    source = source.copy()
    source["_key"] = key_series(source, prefer_mlbam=(year >= 2015))
    merged_key = merged["MLBAMID"].astype("string") if year >= 2015 else merged["PlayerId"].astype("string")
    lookup = merged.set_index(merged_key)
    rows = []
    for _, row in source.head(5).iterrows():
        key = str(row["_key"])
        if key not in lookup.index:
            continue
        target = lookup.loc[key]
        if isinstance(target, pd.DataFrame):
            target = target.iloc[0]
        rows.append({
            "league": "MLB", "season": year, "role": role,
            "player_name": clean_player_name(row.get("NameASCII", row.get("Name"))),
            "WAR_source": numeric(pd.Series([row.get("WAR")])).iloc[0],
            "WAR_merged": target.get("WAR"),
            "Dollars_source": numeric(pd.Series([row.get("Dollars")])).iloc[0],
            "Dollars_merged": target.get("Dollars"),
            "WAR_equal": bool(np.isclose(numeric(pd.Series([row.get("WAR")])).iloc[0], numeric(pd.Series([target.get("WAR")])).iloc[0], equal_nan=True)),
            "Dollars_equal": bool(np.isclose(numeric(pd.Series([row.get("Dollars")])).iloc[0], numeric(pd.Series([target.get("Dollars")])).iloc[0], equal_nan=True)),
        })
    return rows


def validation_rows(all_frames: dict[tuple[str, str, int], pd.DataFrame]) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    validations: list[dict[str, object]] = []
    missingness: list[dict[str, object]] = []
    fip: list[dict[str, object]] = []
    for (league, role, year), frame in all_frames.items():
        duplicate = int(frame.duplicated(["player_id", "season"]).sum())
        validations.append({"check": "unique_player_season", "league": league, "role": role, "season": year, "status": "PASS" if duplicate == 0 else "FAIL", "value": duplicate, "details": "duplicate rows"})
        if league == "MLB" and role == "batting":
            pa_col = first_existing(frame, ["pa", "PA"])
            bad = int((numeric(frame[pa_col]).isna() | numeric(frame[pa_col]).le(0)).sum()) if pa_col else len(frame)
            validations.append({"check": "mlb_batting_positive_pa", "league": league, "role": role, "season": year, "status": "PASS" if bad == 0 else "FAIL", "value": bad, "details": "PA missing or zero"})
        lowered = [str(column).lower() for column in frame.columns]
        duplicates = [name for name, count in Counter(lowered).items() if count > 1]
        intentional = set(duplicates) <= {"fld_arm"}
        validations.append({"check": "casefold_column_uniqueness", "league": league, "role": role, "season": year, "status": "PASS" if not duplicates or intentional else "FAIL", "value": len(duplicates), "details": "intentional fld_ARM/fld_Arm" if intentional and duplicates else "|".join(duplicates)})
        for column in ("fld_UZR_weighted", "fld_DRS_weighted", "WAR", "Dollars", "K%_final", "team"):
            if column in frame:
                rate_missing = float(frame[column].isna().mean())
                missingness.append({"league": league, "role": role, "season": year, "column": column, "missing_rate": rate_missing, "over_30_percent": rate_missing >= 0.30})
        if role == "pitching" and "FIP_external" in frame:
            valid = frame["FIP_external"].notna() & frame["NPB_MLB_formula_FIP"].notna()
            errors = (numeric(frame.loc[valid, "FIP_external"]) - numeric(frame.loc[valid, "NPB_MLB_formula_FIP"])).abs()
            fip.append({"league": league, "season": year, "n": int(valid.sum()), "mae": errors.mean(), "max_error": errors.max()})
    return validations, missingness, fip


def npb_crossvalidation(all_frames: dict[tuple[str, str, int], pd.DataFrame]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (league, role, year), frame in all_frames.items():
        if league != "NPB" or year < 2019:
            continue
        metrics = ("K%", "BB%", "ISO", "BABIP") if role == "batting" else ("K%", "BB%", "FIP")
        for metric in metrics:
            one_candidates = [column for column in frame if column.lower() in {f"npb1_dashboard_{metric}".lower(), f"npb1_advanced_{metric}".lower(), f"npb1_standard_{metric}".lower()}]
            intl_candidates = [column for column in frame if column.lower() in {f"npb_intl_advanced_{metric}".lower(), f"npb_intl_standard_{metric}".lower()}]
            if not one_candidates or not intl_candidates:
                continue
            one = rate(frame[one_candidates[0]]) if "%" in metric else numeric(frame[one_candidates[0]])
            intl = rate(frame[intl_candidates[0]]) if "%" in metric else numeric(frame[intl_candidates[0]])
            valid = one.notna() & intl.notna()
            difference = (one[valid] - intl[valid]).abs()
            rows.append({"season": year, "role": role, "metric": metric, "n": int(valid.sum()), "mean_absolute_error": difference.mean(), "flag_rate_abs_diff_ge_0_02": difference.ge(0.02).mean() if len(difference) else np.nan})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    schema_rows = source_schema_records(root)
    write_csv(pd.DataFrame(schema_rows), output_root / "_source_schema_inventory.csv")
    cfip_rows = [{"season": year, "cFIP": cfip_for_year(year), "method": "anchor" if year in {2011, 2019, 2023, 2024, 2025} else "nearest_anchor" if year < 2011 else "linear_interpolation"} for year in range(1993, 2026)]
    write_csv(pd.DataFrame(cfip_rows), output_root / "_cfip_by_year.csv")

    all_frames: dict[tuple[str, str, int], pd.DataFrame] = {}
    value_samples: list[dict[str, object]] = []
    match_reports: list[dict[str, object]] = []
    match_failures: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []

    for year in range(1993, 2026):
        for role in ("batting", "pitching"):
            try:
                frame, value_source = build_mlb(root, output_root, year, role)
                all_frames[("MLB", role, year)] = frame
                value_samples.extend(value_preservation_samples(value_source, frame, year, role))
            except Exception as exc:
                failures.append({"league": "MLB", "role": role, "season": year, "error": f"{type(exc).__name__}: {exc}"})
            try:
                frame = build_npb(root, output_root, year, role, match_reports, match_failures)
                all_frames[("NPB", role, year)] = frame
            except Exception as exc:
                failures.append({"league": "NPB", "role": role, "season": year, "error": f"{type(exc).__name__}: {exc}"})
    for year in range(2002, 2026):
        for role in ("batting", "pitching"):
            try:
                frame = build_kbo(root, output_root, year, role)
                all_frames[("KBO", role, year)] = frame
            except Exception as exc:
                failures.append({"league": "KBO", "role": role, "season": year, "error": f"{type(exc).__name__}: {exc}"})

    validations, missingness, fip = validation_rows(all_frames)
    crossvalidation = npb_crossvalidation(all_frames)
    write_csv(pd.DataFrame(match_reports), output_root / "_npb_name_matching_report.csv")
    write_csv(pd.DataFrame(match_failures), output_root / "_npb_name_matching_failures.csv")
    write_csv(pd.DataFrame(value_samples), output_root / "_value_preservation_samples.csv")
    write_csv(pd.DataFrame(missingness), output_root / "_missingness_report.csv")
    write_csv(pd.DataFrame(fip), output_root / "_fip_validation_report.csv")
    write_csv(pd.DataFrame(crossvalidation), output_root / "_npb_crossvalidation_report.csv")
    write_csv(pd.DataFrame(failures), output_root / "_integration_failures.csv")
    validation_frame = pd.DataFrame(validations)
    if failures:
        validation_frame = pd.concat([validation_frame, pd.DataFrame([{"check": "integration_execution", "league": item["league"], "role": item["role"], "season": item["season"], "status": "FAIL", "value": 1, "details": item["error"]} for item in failures])], ignore_index=True)
    write_csv(validation_frame, output_root / "_stage1_validation_report.csv")
    summary = {
        "output_root": str(output_root),
        "main_files": len(all_frames),
        "expected_main_files": 33 * 2 * 2 + 24 * 2,
        "failures": failures,
        "validation_failures": int((validation_frame["status"] == "FAIL").sum()) if not validation_frame.empty else 0,
    }
    (output_root / "_stage1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
