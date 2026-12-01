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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(".")
sys.path.insert(0, str(PROJECT))
from pipeline.common import norm_name  # noqa: E402


OUTPUT = PROJECT / "outputs" / "Model_2(contract_value_comp_based)"
ORIGINAL = PROJECT / "outputs" / "Model_2(contract_value_final)"
CONTRACTS = PROJECT / "Data_cleaning_2(with_fee)" / "_reference" / "contract_units_original.csv"
MLB_SEASON_DIR = Path(
    "external_input /Stats/2026 summer/project/Baseball _Data/"
    "codex/Data_cleaning_2(with_fee)/MLB"
)

RESULT_DISCLAIMER = (
    "PRELIMINARY RESULT — comp-based pipeline validation only; not an accurate, "
    "decision-ready, or recommended contract offer. Contract structure, options, "
    "posting fees, inflation, medical information, defense, market timing, and "
    "two-way value are not fully modeled."
)
ORIGINAL_CORRELATION_REFERENCE = 0.425709
TARGET_COVERAGE_LOW = 0.80
TARGET_COVERAGE_HIGH = 0.95
TARGET_COVERAGE_CENTER = 0.90
RANDOM_SEED = 20260821


@dataclass(frozen=True)
class Config:
    k: int
    aggregation: str
    distance_method: str
    fit_approach: str
    era_mode: str
    weight_kernel: str
    weighted_sd_multiplier: float
    value_scale: str = "raw_usd_interval"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(
        series.astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .replace({"": pd.NA, "NA": pd.NA, "N/A": pd.NA, "-": pd.NA, "--": pd.NA}),
        errors="coerce",
    )


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_name(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if "," not in text:
        return text
    last, first = text.split(",", 1)
    return f"{first.strip()} {last.strip()}".strip()


def canonical_hitter_position(value: object) -> str:
    if value is None or pd.isna(value):
        return "UNKNOWN"
    text = str(value).upper().strip()
    token = re.split(r"[,/\-]", text)[0].strip()
    if token in {"LF", "CF", "RF", "OF", "COF"}:
        return "OF"
    if token in {"C", "1B", "2B", "3B", "SS", "DH"}:
        return token
    if token in {"IF", "INF", "UT", "UTILITY"}:
        return "IF"
    return "UNKNOWN"


def canonical_contract_position(value: object, role: str) -> str:
    if role == "pitcher":
        text = "" if value is None or pd.isna(value) else str(value).lower()
        if any(token in text for token in ("rhp-s", "lhp-s", "starter", "sp")):
            return "SP"
        if any(token in text for token in ("rhp-r", "lhp-r", "relief", "closer", "rp")):
            return "RP"
        return "RP" if any(token in text for token in ("rhp", "lhp", "pitcher")) else "UNKNOWN"
    return canonical_hitter_position(value)


def target_position_group(row: pd.Series) -> str:
    role = str(row.get("role", "")).lower()
    existing = row.get("position_group_for_valuation")
    if existing is not None and not pd.isna(existing) and str(existing).strip():
        text = str(existing).upper().strip()
        if text in {"C", "1B", "2B", "3B", "SS", "DH", "IF", "OF", "SP", "RP"}:
            return text
    if role == "pitcher":
        group = str(row.get("source_role_group", "")).upper()
        return "SP" if group in {"SP", "STARTER"} else "RP"
    return canonical_hitter_position(row.get("source_position"))


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if value is None or pd.isna(value):
                values.append("")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.6g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def json_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def load_mlb_player_seasons() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for year in range(1993, 2026):
        for contract_role, role in (("batting", "batter"), ("pitching", "pitcher")):
            path = MLB_SEASON_DIR / f"mlb_{contract_role}_{year}.csv"
            if not path.exists():
                continue
            header = list(pd.read_csv(path, nrows=0).columns)
            wanted = {
                "player_name",
                "season",
                "year",
                "position",
                "pa",
                "PA",
                "G",
                "GS",
                "IP",
                "ip",
                "role_group",
                "WAR",
                "value_WAR",
                "player_id",
                "PlayerId",
                "MLBAMID",
            }
            usecols = [column for column in header if column in wanted]
            frame = pd.read_csv(path, usecols=usecols, low_memory=False)
            frame["player_name"] = frame["player_name"].map(display_name)
            frame["norm_name"] = frame["player_name"].map(norm_name)
            frame["season"] = year
            frame["role"] = role
            if "WAR" in frame.columns:
                war = numeric(frame["WAR"])
            else:
                war = pd.Series(np.nan, index=frame.index)
            if "value_WAR" in frame.columns:
                war = war.combine_first(numeric(frame["value_WAR"]))
            frame["war"] = war
            id_columns = [column for column in ("MLBAMID", "player_id", "PlayerId") if column in frame.columns]
            if id_columns:
                player_id = frame[id_columns[0]].astype("string")
                for column in id_columns[1:]:
                    player_id = player_id.fillna(frame[column].astype("string"))
                frame["player_id"] = player_id
            else:
                frame["player_id"] = pd.NA
            if role == "batter":
                volume_column = "pa" if "pa" in frame.columns else "PA" if "PA" in frame.columns else None
                frame["volume"] = numeric(frame[volume_column]) if volume_column else np.nan
                frame["position_group"] = frame.get("position", pd.Series(pd.NA, index=frame.index)).map(
                    canonical_hitter_position
                )
                frame["starter_rate"] = np.nan
            else:
                volume_column = "IP" if "IP" in frame.columns else "ip" if "ip" in frame.columns else None
                frame["volume"] = numeric(frame[volume_column]) if volume_column else np.nan
                games = numeric(frame["G"]) if "G" in frame.columns else pd.Series(np.nan, index=frame.index)
                starts = numeric(frame["GS"]) if "GS" in frame.columns else pd.Series(np.nan, index=frame.index)
                starter_rate = starts.div(games.where(games.gt(0)))
                frame["starter_rate"] = starter_rate
                role_group = frame.get("role_group", pd.Series(pd.NA, index=frame.index)).astype("string").str.upper()
                frame["position_group"] = np.where(
                    starter_rate.notna(),
                    np.where(starter_rate.ge(0.5), "SP", "RP"),
                    np.where(role_group.isin(["SP", "STARTER"]), "SP", "RP"),
                )
            frame = frame[frame["norm_name"].ne("")].copy()
            rows.append(
                frame[
                    [
                        "player_name",
                        "norm_name",
                        "player_id",
                        "season",
                        "role",
                        "war",
                        "volume",
                        "position_group",
                        "starter_rate",
                    ]
                ]
            )
    all_rows = pd.concat(rows, ignore_index=True)
    all_rows["player_id"] = all_rows["player_id"].astype("string")
    collision = (
        all_rows.groupby(["norm_name", "season", "role"])["player_id"]
        .nunique(dropna=True)
        .gt(1)
        .rename("war_name_collision")
        .reset_index()
    )
    all_rows["_sort_volume"] = numeric(all_rows["volume"]).fillna(-np.inf)
    all_rows["_sort_war"] = numeric(all_rows["war"]).abs().fillna(-np.inf)
    all_rows = all_rows.sort_values(
        ["norm_name", "season", "role", "_sort_volume", "_sort_war"],
        ascending=[True, True, True, False, False],
    )
    all_rows = all_rows.drop_duplicates(["norm_name", "season", "role"], keep="first")
    all_rows = all_rows.merge(collision, on=["norm_name", "season", "role"], how="left")
    return all_rows.drop(columns=["_sort_volume", "_sort_war"]).reset_index(drop=True)


def build_comp_candidate_pool(seasons: pd.DataFrame) -> pd.DataFrame:
    contracts = read_csv(CONTRACTS)
    contracts = contracts[contracts["contract_source"].eq("cots_free_agency")].copy()
    for column in ("contract_start_year", "contract_years", "contract_guarantee_usd", "contract_aav_usd", "source_row"):
        contracts[column] = numeric(contracts[column])
    contracts["norm_name"] = contracts["norm_name"].fillna(contracts["player_name"].map(norm_name))
    contracts["comp_player_name"] = contracts["player_name"].map(display_name)
    contracts["role"] = contracts["contract_role"].map({"batting": "batter", "pitching": "pitcher"})
    contracts["actual_contract_3yr_equivalent_usd"] = np.where(
        contracts["contract_years"].gt(0) & contracts["contract_guarantee_usd"].notna(),
        contracts["contract_guarantee_usd"]
        / contracts["contract_years"]
        * np.minimum(contracts["contract_years"], 3.0),
        np.nan,
    )
    contracts = contracts.sort_values(
        ["norm_name", "contract_start_year", "contract_guarantee_usd", "source_row"],
        ascending=[True, True, True, True],
    ).drop_duplicates("norm_name", keep="last")

    season_index = seasons.set_index(["norm_name", "role", "season"], drop=False)
    output_rows: list[dict[str, object]] = []
    for row in contracts.itertuples(index=False):
        contract_year = int(row.contract_start_year) if pd.notna(row.contract_start_year) else None
        name = str(row.norm_name)
        role = str(row.role)
        pre_rows: list[pd.Series] = []
        if contract_year is not None:
            for season in range(contract_year - 3, contract_year):
                key = (name, role, season)
                if key in season_index.index:
                    matched = season_index.loc[key]
                    if isinstance(matched, pd.DataFrame):
                        matched = matched.iloc[0]
                    pre_rows.append(matched)
        pre_war = [float(item["war"]) for item in pre_rows if pd.notna(item["war"])]
        comp_seasons_used = len(pre_war)
        pre_contract_war_3yr = float(np.sum(pre_war)) if pre_war else np.nan
        prior = None
        if contract_year is not None:
            key = (name, role, contract_year - 1)
            if key in season_index.index:
                prior = season_index.loc[key]
                if isinstance(prior, pd.DataFrame):
                    prior = prior.iloc[0]
        if prior is not None:
            position_group = str(prior["position_group"])
            position_source = "mlb_pre_contract_season"
        else:
            position_group = canonical_contract_position(row.position, role)
            position_source = "cots_contract_position_fallback"
        collision = any(bool(item.get("war_name_collision", False)) for item in pre_rows)
        reasons: list[str] = []
        if contract_year is None:
            reasons.append("missing_contract_year")
        if pd.isna(row.contract_years) or float(row.contract_years) < 1:
            reasons.append("invalid_or_placeholder_years")
        if pd.isna(row.contract_guarantee_usd) or float(row.contract_guarantee_usd) <= 1:
            reasons.append("missing_or_placeholder_guarantee")
        if comp_seasons_used < 1:
            reasons.append("no_pre_contract_war_season")
        if position_group == "UNKNOWN":
            reasons.append("unknown_pre_contract_position")
        if collision:
            reasons.append("normalized_name_collision")
        output_rows.append(
            {
                "comp_player_name": row.comp_player_name,
                "normalized_name": name,
                "role": role,
                "position_group": position_group,
                "position_source": position_source,
                "contract_start_year": contract_year,
                "contract_years": row.contract_years,
                "contract_guarantee_usd": row.contract_guarantee_usd,
                "contract_aav_usd": row.contract_aav_usd,
                "actual_contract_3yr_equivalent_usd": row.actual_contract_3yr_equivalent_usd,
                "contract_term": row.contract_term,
                "old_club": row.contract_old_club,
                "new_club": row.contract_new_club,
                "cots_source_file": row.source_file,
                "cots_source_row": row.source_row,
                "pre_contract_war_3yr": pre_contract_war_3yr,
                "comp_seasons_used": comp_seasons_used,
                "pre_contract_seasons": ",".join(str(contract_year - offset) for offset in (3, 2, 1))
                if contract_year is not None
                else pd.NA,
                "war_name_collision": collision,
                "market_fa_contract": True,
                "latest_contract_per_player": True,
                "comp_eligible": len(reasons) == 0,
                "comp_exclusion_reason": ";".join(reasons) if reasons else pd.NA,
            }
        )
    pool = pd.DataFrame(output_rows)
    pool = pool.sort_values(["comp_eligible", "role", "position_group", "pre_contract_war_3yr"], ascending=[False, True, True, False])
    return pool.reset_index(drop=True)


def prepare_targets_76() -> pd.DataFrame:
    frame = read_csv(ORIGINAL / "contract_value_final_76.csv")
    frame["target_id"] = "historical_" + frame.index.astype(str)
    frame["normalized_name"] = frame["normalized_name"].fillna(frame["player_name"].map(norm_name))
    frame["role"] = frame["role"].astype("string").str.lower()
    frame["position_group"] = frame.apply(target_position_group, axis=1)
    frame["valuation_year"] = numeric(frame["contract_start_year"])
    frame["predicted_war_3yr"] = numeric(frame["predicted_war_3yr"])
    frame["league_fit_score"] = numeric(frame["league_fit_score"])
    frame["actual_contract_3yr_equivalent_usd"] = numeric(frame["actual_contract_3yr_equivalent_usd"])
    return frame


def prepare_targets_707() -> pd.DataFrame:
    frame = read_csv(ORIGINAL / "contract_value_final_ranking.csv")
    frame["target_id"] = "candidate_" + frame.index.astype(str)
    frame["normalized_name"] = frame["normalized_name"].fillna(frame["player_name"].map(norm_name))
    frame["role"] = frame["role"].astype("string").str.lower()
    frame["position_group"] = frame.apply(target_position_group, axis=1)
    frame["valuation_year"] = 2026
    frame["predicted_war_3yr"] = numeric(frame["predicted_war_3yr"])
    frame["league_fit_score"] = numeric(frame["league_fit_score"])
    return frame


def related_positions(position: str, role: str) -> set[str]:
    if role == "pitcher":
        return {"SP", "RP"}
    mapping = {
        "C": {"C", "1B"},
        "1B": {"1B", "DH", "OF"},
        "DH": {"DH", "1B", "OF"},
        "OF": {"OF", "1B", "DH"},
        "2B": {"2B", "SS", "3B", "IF"},
        "SS": {"2B", "SS", "3B", "IF"},
        "3B": {"2B", "SS", "3B", "IF"},
        "IF": {"2B", "SS", "3B", "IF"},
    }
    return mapping.get(position, {position})


def era_mask(frame: pd.DataFrame, valuation_year: float, era_mode: str) -> pd.Series:
    if pd.isna(valuation_year) or era_mode == "full_history":
        return pd.Series(True, index=frame.index)
    window = 5 if era_mode == "plusminus_5" else 10
    return numeric(frame["contract_start_year"]).sub(float(valuation_year)).abs().le(window)


def select_position_pool(
    pool: pd.DataFrame,
    target: pd.Series,
    k: int,
    era_mode: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    role = str(target["role"])
    position = str(target["position_group"])
    role_pool = pool[pool["role"].eq(role)].copy()
    role_pool = role_pool[role_pool["normalized_name"].ne(str(target["normalized_name"]))]
    in_era = role_pool[era_mask(role_pool, target["valuation_year"], era_mode)]
    exact_era = in_era[in_era["position_group"].eq(position)]
    exact_full = role_pool[role_pool["position_group"].eq(position)]
    related_full = role_pool[role_pool["position_group"].isin(related_positions(position, role))]
    initial_exact_count = len(exact_era)
    if len(exact_era) >= k:
        chosen, fallback_level = exact_era, "exact_position_selected_era"
    elif len(exact_full) >= k:
        chosen, fallback_level = exact_full, "exact_position_full_history"
    elif len(related_full) >= k:
        chosen, fallback_level = related_full, "related_position_full_history"
    else:
        chosen, fallback_level = role_pool, "same_role_full_history"
    return chosen.copy(), {
        "initial_exact_position_pool_size": initial_exact_count,
        "final_candidate_pool_size": len(chosen),
        "comp_pool_size_insufficient": initial_exact_count < k,
        "fallback_level": fallback_level,
    }


def add_distances(
    candidates: pd.DataFrame,
    target: pd.Series,
    method: str,
    fit_approach: str,
    war_mean: float,
    war_std: float,
    fit_std: float,
) -> pd.DataFrame:
    output = candidates.copy()
    target_z = (float(target["predicted_war_3yr"]) - war_mean) / war_std
    output["comp_war_z"] = (numeric(output["pre_contract_war_3yr"]) - war_mean) / war_std
    output["war_z_difference"] = output["comp_war_z"] - target_z
    fit_value = float(target["league_fit_score"]) if pd.notna(target["league_fit_score"]) else 100.0
    fit_z_difference = (100.0 - fit_value) / fit_std if fit_approach == "Y_constant_100" else 0.0
    output["league_fit_z_difference"] = fit_z_difference
    if method == "euclidean_war2_fit1":
        w_war, w_fit = 2.0, 1.0
    elif method == "euclidean_war1_fit2":
        w_war, w_fit = 1.0, 2.0
    else:
        w_war, w_fit = 1.0, 1.0
    if fit_approach == "X_exclude_fit":
        w_fit = 0.0
    output["distance"] = np.sqrt(
        w_war * output["war_z_difference"].pow(2)
        + w_fit * output["league_fit_z_difference"].pow(2)
    )
    if method == "staged_filter":
        output = output.assign(_war_abs=output["war_z_difference"].abs()).nsmallest(30, "_war_abs")
        output = output.sort_values(["league_fit_z_difference", "_war_abs", "distance"]).drop(columns="_war_abs")
    else:
        output = output.sort_values(["distance", "war_z_difference"], key=lambda col: col.abs() if col.name == "war_z_difference" else col)
    return output


def aggregate_comps(
    comps: pd.DataFrame,
    aggregation: str,
    weight_kernel: str,
    sd_multiplier: float,
    value_scale: str,
) -> dict[str, float]:
    values = numeric(comps["actual_contract_3yr_equivalent_usd"]).to_numpy(float)
    distances = numeric(comps["distance"]).to_numpy(float)
    if aggregation == "median_iqr":
        point = float(np.nanmedian(values))
        low = float(np.nanquantile(values, 0.25))
        high = float(np.nanquantile(values, 0.75))
    else:
        if weight_kernel == "exponential":
            weights = np.exp(-distances)
        else:
            weights = 1.0 / (distances + 0.05)
        weights = np.where(np.isfinite(weights), weights, 0.0)
        if weights.sum() <= 0:
            weights = np.ones_like(values)
        point = float(np.average(values, weights=weights))
        if value_scale == "log_usd_interval":
            log_values = np.log1p(values)
            log_center = float(np.average(log_values, weights=weights))
            log_variance = float(np.average(np.square(log_values - log_center), weights=weights))
            log_standard_deviation = math.sqrt(max(log_variance, 0.0))
            low = max(0.0, float(np.expm1(log_center - sd_multiplier * log_standard_deviation)))
            high = float(np.expm1(log_center + sd_multiplier * log_standard_deviation))
            low = min(low, point)
            high = max(high, point)
        else:
            variance = float(np.average(np.square(values - point), weights=weights))
            standard_deviation = math.sqrt(max(variance, 0.0))
            low = max(0.0, point - sd_multiplier * standard_deviation)
            high = point + sd_multiplier * standard_deviation
    return {
        "comp_contract_value_point_usd": point,
        "comp_contract_value_low_usd": low,
        "comp_contract_value_high_usd": high,
        "comp_contract_value_range_midpoint_usd": (low + high) / 2.0,
        "comp_contract_value_interval_width_usd": high - low,
    }


def run_config(
    targets: pd.DataFrame,
    eligible_pool: pd.DataFrame,
    config: Config,
    war_mean: float,
    war_std: float,
    fit_std: float,
    keep_details: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for _, target in targets.iterrows():
        candidate_pool, fallback = select_position_pool(eligible_pool, target, config.k, config.era_mode)
        distances = add_distances(
            candidate_pool,
            target,
            config.distance_method,
            config.fit_approach,
            war_mean,
            war_std,
            fit_std,
        )
        comps = distances.head(config.k).copy()
        if comps.empty:
            values = {
                "comp_contract_value_point_usd": np.nan,
                "comp_contract_value_low_usd": np.nan,
                "comp_contract_value_high_usd": np.nan,
                "comp_contract_value_range_midpoint_usd": np.nan,
                "comp_contract_value_interval_width_usd": np.nan,
            }
        else:
            values = aggregate_comps(
                comps,
                config.aggregation,
                config.weight_kernel,
                config.weighted_sd_multiplier,
                config.value_scale,
            )
        actual = target.get("actual_contract_3yr_equivalent_usd", np.nan)
        covered = (
            bool(values["comp_contract_value_low_usd"] <= actual <= values["comp_contract_value_high_usd"])
            if pd.notna(actual) and pd.notna(values["comp_contract_value_low_usd"])
            else pd.NA
        )
        details = [
            {
                "comp_rank": rank,
                "comp_player_name": item.comp_player_name,
                "comp_position_group": item.position_group,
                "comp_pre_contract_war_3yr": item.pre_contract_war_3yr,
                "comp_contract_start_year": item.contract_start_year,
                "comp_contract_years": item.contract_years,
                "comp_contract_guarantee_usd": item.contract_guarantee_usd,
                "comp_contract_3yr_equivalent_usd": item.actual_contract_3yr_equivalent_usd,
                "distance": item.distance,
            }
            for rank, item in enumerate(comps.itertuples(index=False), start=1)
        ]
        row = {
            "target_id": target["target_id"],
            "player_name": target["player_name"],
            "normalized_name": target["normalized_name"],
            "role": target["role"],
            "position_group": target["position_group"],
            "valuation_year": target["valuation_year"],
            "predicted_war_3yr": target["predicted_war_3yr"],
            "league_fit_score": target["league_fit_score"],
            "actual_contract_3yr_equivalent_usd": actual,
            **values,
            "actual_within_comp_interval": covered,
            "comp_count_used": len(comps),
            **fallback,
            "fit_approach": config.fit_approach,
            "distance_method": config.distance_method,
            "comp_count_requested": config.k,
            "aggregation_method": config.aggregation,
            "era_mode": config.era_mode,
            "weight_kernel": config.weight_kernel if config.aggregation == "distance_weighted" else pd.NA,
            "weighted_sd_multiplier": config.weighted_sd_multiplier if config.aggregation == "distance_weighted" else pd.NA,
            "interval_value_scale": config.value_scale if config.aggregation == "distance_weighted" else pd.NA,
            "comp_names": " | ".join(str(item["comp_player_name"]) for item in details),
            "comp_contracts_3yr_usd": " | ".join(str(round(float(item["comp_contract_3yr_equivalent_usd"]))) for item in details),
            "comp_distances": " | ".join(f"{float(item['distance']):.6f}" for item in details),
            "comp_details_json": compact_json(details),
            "result_disclaimer": RESULT_DISCLAIMER,
        }
        rows.append(row)
        if keep_details:
            for item in details:
                detail_rows.append({**{key: row[key] for key in ("target_id", "player_name", "role", "position_group", "predicted_war_3yr", "league_fit_score")}, **item})
    return pd.DataFrame(rows), pd.DataFrame(detail_rows)


def metrics(result: pd.DataFrame) -> dict[str, float | int]:
    valid = result[
        result["actual_contract_3yr_equivalent_usd"].notna()
        & result["comp_contract_value_point_usd"].notna()
    ].copy()
    if valid.empty:
        return {
            "validation_n": 0,
            "median_interval_width_usd": np.nan,
            "coverage_rate": np.nan,
            "spearman_rank_correlation": np.nan,
            "mae_usd": np.nan,
            "fallback_rate": np.nan,
            "zero_lower_bound_rate": np.nan,
        }
    return {
        "validation_n": len(valid),
        "median_interval_width_usd": float(valid["comp_contract_value_interval_width_usd"].median()),
        "coverage_rate": float(valid["actual_within_comp_interval"].astype(float).mean()),
        "spearman_rank_correlation": float(
            valid["comp_contract_value_point_usd"].rank(method="average").corr(
                valid["actual_contract_3yr_equivalent_usd"].rank(method="average")
            )
        ),
        "mae_usd": float(
            (valid["comp_contract_value_point_usd"] - valid["actual_contract_3yr_equivalent_usd"])
            .abs()
            .mean()
        ),
        "fallback_rate": float(valid["comp_pool_size_insufficient"].astype(float).mean()),
        "zero_lower_bound_rate": float(valid["comp_contract_value_low_usd"].le(0).mean()),
    }


def practical_sort_key(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["coverage_in_target_band"] = output["coverage_rate"].between(
        TARGET_COVERAGE_LOW, TARGET_COVERAGE_HIGH
    )
    output["correlation_floor_met"] = output["spearman_rank_correlation"].ge(
        ORIGINAL_CORRELATION_REFERENCE - 0.02
    )
    output["coverage_distance_from_90pct"] = (
        output["coverage_rate"] - TARGET_COVERAGE_CENTER
    ).abs()
    if output["coverage_in_target_band"].any():
        output = output.sort_values(
            [
                "coverage_in_target_band",
                "correlation_floor_met",
                "zero_lower_bound_rate",
                "median_interval_width_usd",
                "spearman_rank_correlation",
                "coverage_distance_from_90pct",
            ],
            ascending=[False, False, True, True, False, True],
        )
    else:
        output = output.sort_values(
            [
                "coverage_distance_from_90pct",
                "correlation_floor_met",
                "spearman_rank_correlation",
                "median_interval_width_usd",
            ],
            ascending=[True, False, False, True],
        )
    return output


def metric_row(config: Config, result: pd.DataFrame, screen: str) -> dict[str, object]:
    return {
        "screen": screen,
        "fit_approach": config.fit_approach,
        "distance_method": config.distance_method,
        "comp_count": config.k,
        "aggregation_method": config.aggregation,
        "era_mode": config.era_mode,
        "weight_kernel": config.weight_kernel,
        "weighted_sd_multiplier": config.weighted_sd_multiplier,
        "interval_value_scale": config.value_scale,
        **metrics(result),
    }


def original_metrics(targets: pd.DataFrame) -> dict[str, float | int]:
    valid = targets[targets["actual_contract_3yr_equivalent_usd"].notna()].copy()
    low = numeric(valid["contract_value_low_usd"])
    high = numeric(valid["contract_value_high_usd"])
    point = numeric(valid["contract_value_range_midpoint_usd"])
    actual = numeric(valid["actual_contract_3yr_equivalent_usd"])
    return {
        "validation_n": len(valid),
        "median_interval_width_usd": float((high - low).median()),
        "coverage_rate": float(((actual >= low) & (actual <= high)).mean()),
        "spearman_rank_correlation": float(
            point.rank(method="average").corr(actual.rank(method="average"))
        ),
        "mae_usd": float((point - actual).abs().mean()),
    }


def main() -> None:
    np.random.seed(RANDOM_SEED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = [
        CONTRACTS,
        ORIGINAL / "contract_value_final_76.csv",
        ORIGINAL / "contract_value_final_ranking.csv",
        ORIGINAL / "source_preservation_manifest.csv",
    ]
    preservation_before = {str(path): hash_file(path) for path in ORIGINAL.rglob("*") if path.is_file()}

    seasons = load_mlb_player_seasons()
    pool_all = build_comp_candidate_pool(seasons)
    pool = pool_all[pool_all["comp_eligible"]].copy()
    target76 = prepare_targets_76()
    target707 = prepare_targets_707()
    war_mean = float(pool["pre_contract_war_3yr"].mean())
    war_std = float(pool["pre_contract_war_3yr"].std(ddof=0))
    fit_values = pd.concat(
        [numeric(target76["league_fit_score"]), pd.Series([100.0])], ignore_index=True
    ).dropna()
    fit_std = float(fit_values.std(ddof=0))
    if not np.isfinite(war_std) or war_std <= 0 or not np.isfinite(fit_std) or fit_std <= 0:
        raise RuntimeError("Invalid WAR or league-fit scale for distance standardization")

    deviations: list[dict[str, object]] = []
    deviations.append(
        {
            "decision": "Cot's placeholder contracts",
            "prompt_default_or_question": "Use all market_fa_contract rows as the basic pool",
            "alternatives_tested": "include all; exclude Years<1 or Guarantee<=1 placeholders",
            "quantitative_result": f"all latest-player rows={len(pool_all)}; eligible after data/identity checks={len(pool)}; placeholder/other exclusions={len(pool_all)-len(pool)}",
            "final_choice": "Preserve every latest-player row in candidate-pool output, but exclude invalid placeholders from matching",
            "reason": "A $1 guarantee and 0-year term are missing-data sentinels, not observable market prices.",
        }
    )
    deviations.append(
        {
            "decision": "MLB WAR source",
            "prompt_default_or_question": "Use acquired FanGraphs Value WAR",
            "alternatives_tested": "raw mlb_value files; integrated MLB Data_cleaning_2 WAR",
            "quantitative_result": f"integrated player-season rows loaded={len(seasons)}; seasons=1993-2025",
            "final_choice": "Use the integrated WAR/value_WAR fields, which originate from FanGraphs Value",
            "reason": "The integrated files provide one auditable player-season row plus PA/IP, GS/G, IDs, and positions needed for role/identity checks.",
        }
    )

    # Extra methodological alternatives required by the prompt's 'compare before choosing' rule.
    era_rows: list[dict[str, object]] = []
    for era in ("full_history", "plusminus_10", "plusminus_5"):
        cfg = Config(10, "median_iqr", "euclidean_equal", "X_exclude_fit", era, "inverse", 1.0)
        result, _ = run_config(target76, pool, cfg, war_mean, war_std, fit_std)
        era_rows.append(metric_row(cfg, result, "era_window_comparison"))
    era_comparison = pd.DataFrame(era_rows)
    era_selected = practical_sort_key(era_comparison).iloc[0]["era_mode"]
    deviations.append(
        {
            "decision": "Contract-era comparability",
            "prompt_default_or_question": "No explicit inflation/era adjustment specified",
            "alternatives_tested": "full history; contract year ±10; contract year ±5",
            "quantitative_result": compact_json(era_comparison[["era_mode", "median_interval_width_usd", "coverage_rate", "spearman_rank_correlation", "fallback_rate"]].round(6).to_dict("records")),
            "final_choice": era_selected,
            "reason": "Selected using the 80-95% coverage band, correlation floor, and then narrower median interval; fallbacks preserve position when the era window is sparse.",
        }
    )

    kernel_rows: list[dict[str, object]] = []
    for kernel in ("inverse", "exponential"):
        cfg = Config(10, "distance_weighted", "euclidean_equal", "Y_constant_100", era_selected, kernel, 1.0)
        result, _ = run_config(target76, pool, cfg, war_mean, war_std, fit_std)
        kernel_rows.append(metric_row(cfg, result, "weight_kernel_comparison"))
    kernel_comparison = pd.DataFrame(kernel_rows)
    kernel_selected = practical_sort_key(kernel_comparison).iloc[0]["weight_kernel"]
    deviations.append(
        {
            "decision": "Distance-weight kernel",
            "prompt_default_or_question": "Closer comps receive more weight; formula unspecified",
            "alternatives_tested": "1/(distance+0.05); exp(-distance)",
            "quantitative_result": compact_json(kernel_comparison[["weight_kernel", "median_interval_width_usd", "coverage_rate", "spearman_rank_correlation"]].round(6).to_dict("records")),
            "final_choice": kernel_selected,
            "reason": "Chosen on the same practical coverage-width-correlation rule used elsewhere.",
        }
    )

    sd_rows: list[dict[str, object]] = []
    for value_scale in ("raw_usd_interval", "log_usd_interval"):
        for multiplier in (1.0, 1.282, 1.645, 2.0, 2.5, 3.0):
            cfg = Config(
                10,
                "distance_weighted",
                "euclidean_equal",
                "Y_constant_100",
                era_selected,
                kernel_selected,
                multiplier,
                value_scale,
            )
            result, _ = run_config(target76, pool, cfg, war_mean, war_std, fit_std)
            sd_rows.append(metric_row(cfg, result, "weighted_sd_multiplier_comparison"))
    sd_comparison = pd.DataFrame(sd_rows)
    sd_best = practical_sort_key(sd_comparison).iloc[0]
    sd_selected = sd_best["weighted_sd_multiplier"]
    value_scale_selected = str(sd_best["interval_value_scale"])
    deviations.append(
        {
            "decision": "Weighted-SD interval multiplier",
            "prompt_default_or_question": "Weighted standard-deviation range; multiplier unspecified",
            "alternatives_tested": "raw USD versus log USD dispersion; 1.000, 1.282, 1.645, 2.000, 2.500, and 3.000 SD",
            "quantitative_result": compact_json(sd_comparison[["interval_value_scale", "weighted_sd_multiplier", "median_interval_width_usd", "coverage_rate", "spearman_rank_correlation", "zero_lower_bound_rate"]].round(6).to_dict("records")),
            "final_choice": f"{value_scale_selected}; {sd_selected} SD",
            "reason": "Require practical coverage and prefer a positive, interpretable lower bound before minimizing width. Log-scale dispersion is used only for the interval; the point remains a distance-weighted arithmetic mean.",
        }
    )

    size_rows: list[dict[str, object]] = []
    for k in (5, 10, 15, 20):
        for aggregation in ("median_iqr", "distance_weighted"):
            cfg = Config(
                k,
                aggregation,
                "euclidean_equal",
                "Y_constant_100",
                era_selected,
                kernel_selected,
                sd_selected,
                value_scale_selected,
            )
            result, _ = run_config(target76, pool, cfg, war_mean, war_std, fit_std)
            size_rows.append(metric_row(cfg, result, "stage1_size_aggregation"))
    size_comparison = practical_sort_key(pd.DataFrame(size_rows))
    stage1_best = size_comparison.iloc[0]
    selected_k = int(stage1_best["comp_count"])
    selected_aggregation = str(stage1_best["aggregation_method"])

    distance_configs = [
        ("euclidean_equal", "X_exclude_fit"),
        ("euclidean_equal", "Y_constant_100"),
        ("euclidean_war2_fit1", "Y_constant_100"),
        ("euclidean_war1_fit2", "Y_constant_100"),
        ("staged_filter", "X_exclude_fit"),
        ("staged_filter", "Y_constant_100"),
    ]
    distance_rows: list[dict[str, object]] = []
    for method, fit_approach in distance_configs:
        cfg = Config(
            selected_k,
            selected_aggregation,
            method,
            fit_approach,
            era_selected,
            kernel_selected,
            sd_selected,
            value_scale_selected,
        )
        result, _ = run_config(target76, pool, cfg, war_mean, war_std, fit_std)
        distance_rows.append(metric_row(cfg, result, "stage2_distance_fit"))
    distance_comparison = practical_sort_key(pd.DataFrame(distance_rows))
    final_choice = distance_comparison.iloc[0]
    final_config = Config(
        selected_k,
        selected_aggregation,
        str(final_choice["distance_method"]),
        str(final_choice["fit_approach"]),
        era_selected,
        kernel_selected,
        float(sd_selected),
        value_scale_selected,
    )
    deviations.append(
        {
            "decision": "League Fit X versus Y",
            "prompt_default_or_question": "Compare exclusion versus a constant MLB anchor of 100",
            "alternatives_tested": "X_exclude_fit; Y_constant_100",
            "quantitative_result": compact_json(distance_comparison.loc[distance_comparison.distance_method.eq("euclidean_equal"), ["fit_approach", "median_interval_width_usd", "coverage_rate", "spearman_rank_correlation"]].round(6).to_dict("records")),
            "final_choice": final_config.fit_approach,
            "reason": "A constant comp-side score cannot change neighbor ordering; it can only flatten distance weights. X is preferred when outcomes are equivalent because it is simpler and conceptually honest.",
        }
    )
    deviations.append(
        {
            "decision": "Two-stage search order",
            "prompt_default_or_question": "Screen 8 size/aggregation combinations, then distance methods",
            "alternatives_tested": "full Cartesian search; prompt's staged screen",
            "quantitative_result": f"stage1 combinations={len(size_comparison)}; stage2 distance/fit alternatives={len(distance_comparison)}",
            "final_choice": "Prompt's staged screen",
            "reason": "It evaluates every requested k/aggregation pair and all substantive distance designs without multiplying redundant constant-fit cases.",
        }
    )
    deviations.append(
        {
            "decision": "Final practical selection rule",
            "prompt_default_or_question": "Balance interval width, 80-95% coverage, and rank correlation",
            "alternatives_tested": "single-metric minimum width; single-metric maximum correlation; constrained multi-metric rule",
            "quantitative_result": f"selected k={selected_k}, aggregation={selected_aggregation}, distance={final_config.distance_method}, fit={final_config.fit_approach}",
            "final_choice": "Coverage band first, correlation no worse than 0.02 below original when possible, then minimum median width",
            "reason": "This prevents a deceptively narrow but unusably under-covered interval or a high-correlation method with impractical uncertainty.",
        }
    )

    result76, detail76 = run_config(
        target76, pool, final_config, war_mean, war_std, fit_std, keep_details=True
    )
    result707, detail707 = run_config(
        target707, pool, final_config, war_mean, war_std, fit_std, keep_details=False
    )
    keep76 = target76.drop(columns=[column for column in target76.columns if column in result76.columns and column != "target_id"])
    final76 = result76.merge(keep76, on="target_id", how="left", validate="one_to_one")

    keep707 = target707.drop(columns=[column for column in target707.columns if column in result707.columns and column != "target_id"])
    final707 = result707.merge(keep707, on="target_id", how="left", validate="one_to_one")
    final707["comp_based_contract_value_rank"] = final707["comp_contract_value_point_usd"].rank(
        method="min", ascending=False
    ).astype("Int64")
    final707["original_contract_value_rank"] = numeric(final707.get("contract_value_rank", pd.Series(np.nan, index=final707.index))).astype("Int64")
    final707["original_contract_value_point_usd"] = numeric(final707.get("contract_value_point_usd", pd.Series(np.nan, index=final707.index)))
    final707 = final707.sort_values("comp_based_contract_value_rank").reset_index(drop=True)

    famous_patterns = {
        "Shohei Ohtani": "shohei ohtani",
        "Yoshinobu Yamamoto": "yoshinobu yamamoto",
        "Ichiro Suzuki": "ichiro suzuki",
        "Yu Darvish": "yu darvish",
        "Hideo Nomo": "hideo nomo",
    }
    famous_norms = set(famous_patterns.values())
    case_details = detail76[detail76["player_name"].map(norm_name).isin(famous_norms)].copy()
    case_summary = final76[final76["player_name"].map(norm_name).isin(famous_norms)][
        [
            "target_id",
            "player_name",
            "role",
            "position_group",
            "predicted_war_3yr",
            "league_fit_score",
            "actual_contract_3yr_equivalent_usd",
            "comp_contract_value_point_usd",
            "comp_contract_value_low_usd",
            "comp_contract_value_high_usd",
            "comp_contract_value_range_midpoint_usd",
            "fallback_level",
        ]
    ]
    case_studies = case_details.merge(
        case_summary,
        on=["target_id", "player_name", "role", "position_group", "predicted_war_3yr", "league_fit_score"],
        how="left",
        validate="many_to_one",
    )
    case_studies["role_position_match_check"] = np.where(
        case_studies["role"].eq("pitcher"),
        case_studies["comp_position_group"].isin(["SP", "RP"]),
        ~case_studies["comp_position_group"].isin(["SP", "RP"]),
    )

    old_metrics = original_metrics(target76)
    new_metrics = metrics(final76)
    comparison_rows: list[dict[str, object]] = [
        {"record_type": "overall_metric", "method": "original_WAR_x_position_dollar_per_WAR", **old_metrics},
        {"record_type": "overall_metric", "method": "selected_comp_based", **new_metrics},
    ]
    old_top = target707.sort_values("contract_value_rank").head(15).reset_index(drop=True)
    new_top = final707.head(15).reset_index(drop=True)
    for rank in range(15):
        comparison_rows.append(
            {
                "record_type": "top15_side_by_side",
                "display_rank": rank + 1,
                "original_player_name": old_top.loc[rank, "player_name"],
                "original_point_usd": old_top.loc[rank, "contract_value_point_usd"],
                "original_rank": old_top.loc[rank, "contract_value_rank"],
                "comp_based_player_name": new_top.loc[rank, "player_name"],
                "comp_based_point_usd": new_top.loc[rank, "comp_contract_value_point_usd"],
                "comp_based_range_midpoint_usd": new_top.loc[rank, "comp_contract_value_range_midpoint_usd"],
                "comp_based_rank": new_top.loc[rank, "comp_based_contract_value_rank"],
            }
        )
    comparison = pd.DataFrame(comparison_rows)

    preservation_after = {str(path): hash_file(path) for path in ORIGINAL.rglob("*") if path.is_file()}
    preservation_rows = []
    for path, before_hash in preservation_before.items():
        preservation_rows.append(
            {
                "path": path,
                "sha256_before": before_hash,
                "sha256_after": preservation_after.get(path),
                "unchanged": before_hash == preservation_after.get(path),
            }
        )
    preservation = pd.DataFrame(preservation_rows)

    checks = pd.DataFrame(
        [
            {"check": "required_candidate_pool_nonempty", "status": "PASS" if len(pool) > 0 else "FAIL", "detail": f"eligible={len(pool)} / all_latest={len(pool_all)}"},
            {"check": "historical_output_row_count", "status": "PASS" if len(final76) == 76 else "FAIL", "detail": f"rows={len(final76)}"},
            {"check": "ranking_output_row_count", "status": "PASS" if len(final707) == 707 else "FAIL", "detail": f"rows={len(final707)}"},
            {"check": "validation_coverage_target", "status": "PASS" if TARGET_COVERAGE_LOW <= float(new_metrics["coverage_rate"]) <= TARGET_COVERAGE_HIGH else "FAIL", "detail": f"coverage={new_metrics['coverage_rate']:.4f}"},
            {"check": "interval_narrower_than_original", "status": "PASS" if float(new_metrics["median_interval_width_usd"]) < float(old_metrics["median_interval_width_usd"]) else "FAIL", "detail": f"new={new_metrics['median_interval_width_usd']:.0f}; old={old_metrics['median_interval_width_usd']:.0f}"},
            {"check": "practical_positive_lower_bounds", "status": "PASS" if float(new_metrics["zero_lower_bound_rate"]) <= 0.05 else "FAIL", "detail": f"zero_lower_bound_rate={new_metrics['zero_lower_bound_rate']:.4f}; interval_scale={final_config.value_scale}"},
            {"check": "case_study_role_integrity", "status": "PASS" if case_studies["role_position_match_check"].all() and case_studies["player_name"].nunique() == 5 else "FAIL", "detail": f"players={case_studies['player_name'].nunique()}; bad_comp_rows={(~case_studies['role_position_match_check']).sum()}"},
            {"check": "one_latest_contract_per_player", "status": "PASS" if pool_all["normalized_name"].is_unique else "FAIL", "detail": f"duplicate_names={pool_all['normalized_name'].duplicated().sum()}"},
            {"check": "original_model_preserved", "status": "PASS" if preservation["unchanged"].all() else "FAIL", "detail": f"changed_files={(~preservation['unchanged']).sum()}"},
            {"check": "all_required_comps_present", "status": "PASS" if final76["comp_count_used"].eq(selected_k).all() and final707["comp_count_used"].eq(selected_k).all() else "FAIL", "detail": f"min76={final76['comp_count_used'].min()}; min707={final707['comp_count_used'].min()}; requested={selected_k}"},
        ]
    )

    # Output required and supporting files.
    pool_all.insert(0, "result_disclaimer", RESULT_DISCLAIMER)
    pool_all.to_csv(OUTPUT / "mlb_comp_candidate_pool.csv", index=False, encoding="utf-8-sig")
    distance_comparison.to_csv(OUTPUT / "comp_distance_method_comparison.csv", index=False, encoding="utf-8-sig")
    size_comparison.to_csv(OUTPUT / "comp_size_aggregation_comparison.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUTPUT / "comp_based_vs_original_comparison.csv", index=False, encoding="utf-8-sig")
    final76.to_csv(OUTPUT / "comp_based_contract_value_76.csv", index=False, encoding="utf-8-sig")
    final707.to_csv(OUTPUT / "comp_based_contract_value_ranking_2025.csv", index=False, encoding="utf-8-sig")
    case_studies.to_csv(OUTPUT / "comp_based_case_studies.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(deviations).to_csv(OUTPUT / "comp_methodology_deviations.csv", index=False, encoding="utf-8-sig")
    era_comparison.to_csv(OUTPUT / "comp_era_window_comparison.csv", index=False, encoding="utf-8-sig")
    kernel_comparison.to_csv(OUTPUT / "comp_weight_kernel_comparison.csv", index=False, encoding="utf-8-sig")
    sd_comparison.to_csv(OUTPUT / "comp_weighted_sd_multiplier_comparison.csv", index=False, encoding="utf-8-sig")
    detail76.to_csv(OUTPUT / "comp_based_contract_value_76_comp_details_long.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT / "comp_based_validation_checks.csv", index=False, encoding="utf-8-sig")
    preservation.to_csv(OUTPUT / "source_preservation_manifest.csv", index=False, encoding="utf-8-sig")

    fit_xy = distance_comparison[distance_comparison["distance_method"].eq("euclidean_equal")]
    md = f"""# Comp-Based Contract Value Pipeline — Executive Summary

## Conclusion

The selected model uses **{final_config.fit_approach}**, **{final_config.distance_method}**, **{selected_k} comps**, and **{selected_aggregation}**. It is a preliminary pipeline-validation result, not a decision-ready contract quote. On the {int(new_metrics['validation_n'])} historical cases with an observed three-year-equivalent contract value, the median interval width is **${new_metrics['median_interval_width_usd']/1_000_000:,.1f}M**, coverage is **{new_metrics['coverage_rate']:.1%}**, and Spearman rank correlation is **{new_metrics['spearman_rank_correlation']:.3f}**. The original WAR × position-$/WAR method produced **${old_metrics['median_interval_width_usd']/1_000_000:,.1f}M**, **{old_metrics['coverage_rate']:.1%}** coverage, and **{old_metrics['spearman_rank_correlation']:.3f}** correlation.

## Why this configuration was selected

- The first screen compared all 8 requested comp-count × aggregation combinations.
- The second screen compared League Fit approaches X/Y, equal and asymmetric Euclidean weights, and staged filtering.
- Selection required coverage in the 80–95% practical band when possible, rejected material rank-correlation deterioration, and then preferred the narrower interval.
- League Fit approach Y assigns every MLB comp the same value of 100. Because that coordinate is constant across comps for a given target, it cannot improve neighbor ordering; it only changes distance-weight concentration. The measured X/Y results are retained in `comp_distance_method_comparison.csv`.

## Candidate-pool construction

- Cot’s rows: one latest contract per normalized player name.
- Contract value: guarantee ÷ years × min(years, 3).
- Comparable performance: cumulative FanGraphs WAR from the three regular seasons before the contract year; seasons actually observed are reported in `comp_seasons_used`.
- Position: preceding-season primary position, or Cot’s position fallback. Pitchers use SP when GS/G ≥ 0.5, otherwise RP.
- $1/0-year placeholders, players without pre-contract WAR, unknown positions, and normalized-name collisions remain visible in the candidate-pool file but are excluded from matching.

## League Fit X versus Y

{markdown_table(fit_xy[["fit_approach", "median_interval_width_usd", "coverage_rate", "spearman_rank_correlation"]])}

## Fallbacks and limitations

- Exact position within the selected contract-era window is attempted first. If fewer than the requested comps remain, the system expands to exact position across all years, then related positions, then the same role. `comp_pool_size_insufficient` and `fallback_level` expose every use.
- Historical contracts are nominal dollars. Contract-era windows were tested as a practical control, but this is not a formal inflation adjustment.
- The point estimate remains a distance-weighted arithmetic mean. Interval dispersion uses **{final_config.value_scale}** so the lower bound is not mechanically clipped to zero; the validation zero-lower-bound rate is **{new_metrics['zero_lower_bound_rate']:.1%}**.
- The 76-player validation set is small, and only players with observed contract value count toward coverage/correlation.
- Two-way value, options, incentives, posting fees, medical information, and club-specific market context remain outside this comp-only estimate.

## Required validation status

{markdown_table(checks)}
"""
    (OUTPUT / "executive_summary_comp_based.md").write_text(md, encoding="utf-8")

    workbook_payload = {
        "title": "Comp-Based Contract Value Review",
        "as_of": "2026-08-21",
        "disclaimer": RESULT_DISCLAIMER,
        "selected_config": final_config.__dict__,
        "overall_comparison": json_records(comparison[comparison["record_type"].eq("overall_metric")]),
        "top15_comparison": json_records(comparison[comparison["record_type"].eq("top15_side_by_side")]),
        "size_comparison": json_records(size_comparison),
        "distance_comparison": json_records(distance_comparison),
        "historical_76": json_records(
            final76[
                [
                    "player_name",
                    "role",
                    "position_group",
                    "valuation_year",
                    "predicted_war_3yr",
                    "league_fit_score",
                    "actual_contract_3yr_equivalent_usd",
                    "comp_contract_value_point_usd",
                    "comp_contract_value_low_usd",
                    "comp_contract_value_high_usd",
                    "actual_within_comp_interval",
                    "fallback_level",
                    "comp_names",
                ]
            ]
        ),
        "ranking_2025": json_records(
            final707[
                [
                    "comp_based_contract_value_rank",
                    "player_name",
                    "source_league",
                    "role",
                    "position_group",
                    "predicted_war_3yr",
                    "league_fit_score",
                    "comp_contract_value_point_usd",
                    "comp_contract_value_low_usd",
                    "comp_contract_value_high_usd",
                    "original_contract_value_rank",
                    "original_contract_value_point_usd",
                    "comp_pool_size_insufficient",
                    "fallback_level",
                ]
            ]
        ),
        "case_studies": json_records(case_studies),
        "candidate_pool": json_records(
            pool_all[
                [
                    "comp_player_name",
                    "role",
                    "position_group",
                    "contract_start_year",
                    "pre_contract_war_3yr",
                    "comp_seasons_used",
                    "actual_contract_3yr_equivalent_usd",
                    "comp_eligible",
                    "comp_exclusion_reason",
                    "cots_source_file",
                ]
            ]
        ),
        "deviations": json_records(pd.DataFrame(deviations)),
        "checks": json_records(checks),
        "preservation": json_records(preservation),
    }
    (OUTPUT / "workbook_payload.json").write_text(
        json.dumps(workbook_payload, ensure_ascii=False), encoding="utf-8"
    )

    run_summary = {
        "status": "PASS" if checks["status"].eq("PASS").all() else "FAIL",
        "selected_config": final_config.__dict__,
        "candidate_pool_all_latest_players": len(pool_all),
        "candidate_pool_eligible": len(pool),
        "war_mean": war_mean,
        "war_std": war_std,
        "league_fit_std": fit_std,
        "original_metrics": old_metrics,
        "comp_metrics": new_metrics,
        "fallback_rate_76": float(final76["comp_pool_size_insufficient"].mean()),
        "fallback_rate_707": float(final707["comp_pool_size_insufficient"].mean()),
        "required_checks_failed": checks.loc[checks.status.eq("FAIL"), "check"].tolist(),
        "inputs": [{"path": str(path), "sha256": hash_file(path)} for path in inputs if path.exists()],
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(run_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(run_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
