#!/usr/bin/env python3
"""Add age + professional-service filters to the comp contract-value engine.

The existing career-aware League Fit outputs are preserved.  This script
enriches the MLB free-agent comp pool with Cot's contract-year age and the
acquired MLB service-time record, evaluates filter alternatives on the 76
historical transitions, then writes a new model directory for the adopted
configuration and the deployed scouting site.
"""

from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import hashlib
import importlib.util
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT=_config.ROOT
SOURCE = ROOT / "outputs" / "Model_2(contract_value_comp_based_career_fit)"
OUTPUT = ROOT / "outputs" / "Model_2(contract_value_comp_age_service)"
SERVICE_TIME = ROOT / "Data_cleaning_2(with_fee)" / "_reference" / "service_time_normalized.csv"
CONFIRMED = ROOT / "outputs" / "npb_kbo_to_mlb_mapping_20260805" / "npb_kbo_to_mlb_confirmed.csv"
COTS_DIR = Path(
    "external_input /Stats/2026 summer/project/"
    "Baseball _Data/claude/dataset/MLB/mlb_contract_fee"
)

K = 5
ERA_WINDOW = 10
AGE_WINDOWS = (3, 5)
SERVICE_WINDOWS = (3, 5)
ORDERS = ("age_first", "service_first")
DISCLAIMER = (
    "Comp-based decision support using age, professional career stage, position, and projected WAR. "
    "Ranges are not recommended offers; medical, option, posting-fee, and market-timing effects remain outside the model."
)


@dataclass(frozen=True)
class FilterConfig:
    method: str
    age_window: int | None
    service_window: int | None
    filter_order: str


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def normalized_spaces(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bool_series(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values.fillna(False)
    return values.astype("string").str.lower().eq("true")


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def markdown_table(frame: pd.DataFrame) -> str:
    columns = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        rendered = []
        for value in row:
            if value is None or pd.isna(value):
                rendered.append("")
            elif isinstance(value, (float, np.floating)):
                rendered.append(f"{float(value):.6g}")
            else:
                rendered.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def load_original_comp_module():
    module_path = ROOT / "workbook_work" / "build_comp_based_contract_value.py"
    spec = importlib.util.spec_from_file_location("original_comp_engine", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def cots_contract_ages(pool: pd.DataFrame) -> dict[tuple[str, int], float]:
    ages: dict[tuple[str, int], float] = {}
    for file_name in sorted(pool["cots_source_file"].dropna().astype(str).unique()):
        path = COTS_DIR / file_name
        if not path.exists():
            continue
        raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False, low_memory=False)
        header_row = next(
            (int(index) for index, value in raw.iloc[:, 0].items() if normalized_spaces(value) == "Player"),
            None,
        )
        if header_row is None:
            continue
        frame = pd.read_csv(path, skiprows=header_row, dtype=str, keep_default_na=False, low_memory=False)
        frame.columns = [normalized_spaces(column) for column in frame.columns]
        age_column = next((column for column in frame.columns if column.lower().startswith("age")), None)
        if age_column is None:
            continue
        for source_index, value in frame[age_column].items():
            source_line = int(source_index) + header_row + 2
            match = re.search(r"[0-9]+(?:[.][0-9]+)?", str(value))
            ages[(file_name, source_line)] = float(match.group()) if match else np.nan
    return ages


def service_full_years(value: object) -> float:
    if value is None or pd.isna(value):
        return np.nan
    # MLS is stored as Y.DDD (credited years and days), not a base-10 fraction.
    text = str(value).strip()
    match = re.match(r"^([0-9]+)", text)
    return float(match.group(1)) if match else np.nan


def enrich_comp_pool() -> pd.DataFrame:
    pool = read_csv(SOURCE / "mlb_comp_candidate_pool.csv")
    ages = cots_contract_ages(pool)
    pool["comp_contract_age"] = [
        ages.get((str(row.cots_source_file), int(row.cots_source_row)), np.nan)
        if pd.notna(row.cots_source_file) and pd.notna(row.cots_source_row)
        else np.nan
        for row in pool.itertuples()
    ]
    pool["comp_contract_age_source"] = np.where(
        pool["comp_contract_age"].notna(), "cots_contract_year_age", "missing"
    )

    service = read_csv(SERVICE_TIME)
    service["role"] = service["role_class"].map({"batting": "batter", "pitching": "pitcher"})
    service["service_time_mls"] = numeric(service["service_time_mls"])
    service = (
        service.sort_values("service_time_mls", na_position="first")
        .drop_duplicates(["norm_name", "season", "role"], keep="last")
    )
    lookup = {
        (str(row.norm_name), int(row.season), str(row.role)): row.service_time_mls
        for row in service.itertuples()
        if pd.notna(row.season)
    }
    service_values = []
    for row in pool.itertuples():
        key = (
            str(row.normalized_name),
            int(row.contract_start_year) if pd.notna(row.contract_start_year) else -1,
            str(row.role),
        )
        service_values.append(lookup.get(key, np.nan))
    pool["comp_contract_service_time_mls"] = service_values
    pool["comp_contract_service_years"] = pool["comp_contract_service_time_mls"].map(service_full_years)
    contract_year = numeric(pool["contract_start_year"])
    pool["comp_service_time_status"] = np.select(
        [
            pool["comp_contract_service_time_mls"].notna(),
            contract_year.lt(2007),
        ],
        [
            "observed_service_time",
            "age_only_fallback_pre_2007",
        ],
        default="age_only_fallback_missing_service_record",
    )
    return pool


def first_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    for column in columns:
        if column in frame.columns:
            candidate = numeric(frame[column])
            fill_mask = result.isna() & candidate.notna()
            result.loc[fill_mask] = candidate.loc[fill_mask]
    return result


def prepare_targets(path: Path, population: str) -> pd.DataFrame:
    targets = read_csv(path)
    targets["normalized_name"] = targets["normalized_name"].fillna(
        targets["player_name"].map(load_original_comp_module().norm_name)
    )
    targets["target_age"] = first_numeric(targets, ["source_age_actual", "source_age_v3", "source_age"])
    targets["target_first_pro_year"] = first_numeric(targets, ["career_start_season"])
    targets["target_pro_seasons_played"] = first_numeric(targets, ["career_seasons_used"])

    if population == "historical_76":
        confirmed = read_csv(CONFIRMED)
        name_to_first = {}
        for row in confirmed.itertuples():
            value = getattr(row, "first_npb_kbo_year", np.nan)
            if pd.isna(value):
                continue
            for key in (getattr(row, "normalized_name", ""), getattr(row, "mlb_normalized_name", "")):
                if key:
                    name_to_first[str(key)] = float(value)
        mapped = targets["normalized_name"].map(name_to_first)
        targets["target_first_pro_year"] = mapped.combine_first(targets["target_first_pro_year"])

    valuation = first_numeric(targets, ["valuation_year", "source_season"])
    targets["target_calendar_experience_years"] = valuation - targets["target_first_pro_year"]
    # MLB MLS measures credited seasons, not calendar time since debut.  Use actual
    # Asian seasons played when available, while preserving the prompt's calendar
    # calculation as a separate auditable field.
    targets["target_service_years_for_matching"] = targets["target_pro_seasons_played"].combine_first(
        targets["target_calendar_experience_years"]
    )
    targets["target_service_years_source"] = np.where(
        targets["target_pro_seasons_played"].notna(),
        "observed_asian_seasons_played",
        "calendar_year_difference_fallback",
    )
    targets["population"] = population
    return targets


def related_positions(position: str, role: str) -> set[str]:
    if role == "pitcher":
        return {"SP", "RP"}
    mapping = {
        "C": {"C", "1B"}, "1B": {"1B", "DH", "OF"}, "DH": {"DH", "1B", "OF"},
        "OF": {"OF", "1B", "DH"}, "2B": {"2B", "SS", "3B", "IF"},
        "SS": {"2B", "SS", "3B", "IF"}, "3B": {"2B", "SS", "3B", "IF"},
        "IF": {"2B", "SS", "3B", "IF"},
    }
    return mapping.get(position, {position})


def scope_pools(pool: pd.DataFrame, target: pd.Series) -> dict[str, pd.DataFrame]:
    role = str(target["role"])
    position = str(target["position_group"])
    role_pool = pool[
        pool["role"].eq(role) & pool["normalized_name"].ne(str(target["normalized_name"]))
    ].copy()
    valuation_year = pd.to_numeric(pd.Series([target.get("valuation_year")]), errors="coerce").iloc[0]
    if pd.notna(valuation_year):
        era = numeric(role_pool["contract_start_year"]).sub(float(valuation_year)).abs().le(ERA_WINDOW)
    else:
        era = pd.Series(True, index=role_pool.index)
    return {
        "exact_position_selected_era": role_pool[era & role_pool["position_group"].eq(position)].copy(),
        "exact_position_full_history": role_pool[role_pool["position_group"].eq(position)].copy(),
        "related_position_full_history": role_pool[
            role_pool["position_group"].isin(related_positions(position, role))
        ].copy(),
        "same_role_full_history": role_pool,
    }


def demographic_mask(frame: pd.DataFrame, target: pd.Series, config: FilterConfig, mode: str) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    if mode in {"dual", "age_only"}:
        target_age = target.get("target_age", np.nan)
        if config.age_window is None or pd.isna(target_age):
            return pd.Series(False, index=frame.index)
        mask &= numeric(frame["comp_contract_age"]).sub(float(target_age)).abs().le(config.age_window)
    if mode in {"dual", "service_only"}:
        target_service = target.get("target_service_years_for_matching", np.nan)
        if config.service_window is None or pd.isna(target_service):
            return pd.Series(False, index=frame.index)
        mask &= numeric(frame["comp_contract_service_years"]).sub(float(target_service)).abs().le(
            config.service_window
        )
    return mask


def attempt_sequence(config: FilterConfig) -> list[tuple[str, str]]:
    if config.method == "none":
        return [("none", "exact_position_selected_era"), ("none", "exact_position_full_history")]
    if config.method == "age_only":
        modes = ["age_only", "none"]
    elif config.filter_order == "service_first":
        modes = ["dual", "service_only", "none"]
    else:
        modes = ["dual", "age_only", "none"]
    attempts = [(mode, scope) for mode in modes for scope in (
        "exact_position_selected_era", "exact_position_full_history"
    )]
    attempts.extend([
        (modes[0], "related_position_full_history"),
        (modes[-1], "related_position_full_history"),
        ("none", "same_role_full_history"),
    ])
    return attempts


def select_filtered_pool(
    pool: pd.DataFrame, target: pd.Series, config: FilterConfig
) -> tuple[pd.DataFrame, dict[str, object]]:
    scopes = scope_pools(pool, target)
    exact_era = scopes["exact_position_selected_era"]
    age_mask = demographic_mask(exact_era, target, config, "age_only") if config.age_window else pd.Series(False, index=exact_era.index)
    service_mask = demographic_mask(exact_era, target, config, "service_only") if config.service_window else pd.Series(False, index=exact_era.index)
    dual_mask = age_mask & service_mask
    selected = pd.DataFrame()
    selected_mode = "none"
    selected_scope = "same_role_full_history"
    selected_attempt = len(attempt_sequence(config))
    for attempt_number, (mode, scope) in enumerate(attempt_sequence(config)):
        candidate = scopes[scope]
        masked = candidate[demographic_mask(candidate, target, config, mode)] if mode != "none" else candidate
        if len(masked) >= K:
            selected = masked.copy()
            selected_mode = mode
            selected_scope = scope
            selected_attempt = attempt_number
            break
    if selected.empty:
        selected = scopes["same_role_full_history"].copy()
    target_service_available = pd.notna(target.get("target_service_years_for_matching", np.nan))
    return selected, {
        "initial_exact_position_pool_size": len(exact_era),
        "age_filtered_pool_size": int(age_mask.sum()),
        "service_filtered_pool_size": int(service_mask.sum()),
        "strict_age_service_pool_size": int(dual_mask.sum()),
        "final_candidate_pool_size": len(selected),
        "comp_pool_size_insufficient": selected_attempt > 0,
        "fallback_level": f"{selected_scope}__{selected_mode}",
        "filter_fallback_level": f"L{selected_attempt}_{selected_scope}__{selected_mode}",
        "filter_mode_used": selected_mode,
        "position_scope_used": selected_scope,
        "target_service_filter_available": bool(target_service_available),
        "age_only_fallback_used": selected_mode == "age_only" or not target_service_available,
    }


def aggregate_comps(comps: pd.DataFrame, original_comp) -> dict[str, float]:
    return original_comp.aggregate_comps(
        comps,
        aggregation="distance_weighted",
        weight_kernel="inverse",
        sd_multiplier=2.0,
        value_scale="log_usd_interval",
    )


def run_config(
    targets: pd.DataFrame,
    eligible_pool: pd.DataFrame,
    config: FilterConfig,
    original_comp,
    keep_details: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    war_std = float(numeric(eligible_pool["pre_contract_war_3yr"]).std(ddof=0))
    rows: list[dict[str, object]] = []
    detail_rows: list[dict[str, object]] = []
    for _, target in targets.iterrows():
        candidates, fallback = select_filtered_pool(eligible_pool, target, config)
        candidates = candidates.copy()
        candidates["distance"] = numeric(candidates["pre_contract_war_3yr"]).sub(
            float(target["predicted_war_3yr"])
        ).abs() / war_std
        comps = candidates.sort_values(["distance", "pre_contract_war_3yr"]).head(K).copy()
        values = aggregate_comps(comps, original_comp) if len(comps) else {
            "comp_contract_value_point_usd": np.nan,
            "comp_contract_value_low_usd": np.nan,
            "comp_contract_value_high_usd": np.nan,
            "comp_contract_value_range_midpoint_usd": np.nan,
            "comp_contract_value_interval_width_usd": np.nan,
        }
        actual = target.get("actual_contract_3yr_equivalent_usd", np.nan)
        covered = (
            bool(values["comp_contract_value_low_usd"] <= actual <= values["comp_contract_value_high_usd"])
            if pd.notna(actual) and pd.notna(values["comp_contract_value_low_usd"])
            else pd.NA
        )
        details = []
        for rank, item in enumerate(comps.itertuples(index=False), start=1):
            details.append({
                "comp_rank": rank,
                "comp_player_name": item.comp_player_name,
                "comp_position_group": item.position_group,
                "comp_pre_contract_war_3yr": item.pre_contract_war_3yr,
                "comp_contract_start_year": item.contract_start_year,
                "comp_contract_years": item.contract_years,
                "comp_contract_guarantee_usd": item.contract_guarantee_usd,
                "comp_contract_3yr_equivalent_usd": item.actual_contract_3yr_equivalent_usd,
                "comp_contract_age": item.comp_contract_age,
                "comp_contract_service_time_mls": item.comp_contract_service_time_mls,
                "comp_contract_service_years": item.comp_contract_service_years,
                "comp_service_time_status": item.comp_service_time_status,
                "age_difference": (
                    float(item.comp_contract_age) - float(target["target_age"])
                    if pd.notna(item.comp_contract_age) and pd.notna(target["target_age"]) else None
                ),
                "service_year_difference": (
                    float(item.comp_contract_service_years) - float(target["target_service_years_for_matching"])
                    if pd.notna(item.comp_contract_service_years) and pd.notna(target["target_service_years_for_matching"]) else None
                ),
                "distance": item.distance,
            })
        row = {
            "target_id": target["target_id"],
            "player_name": target["player_name"],
            "normalized_name": target["normalized_name"],
            "role": target["role"],
            "position_group": target["position_group"],
            "valuation_year": target["valuation_year"],
            "predicted_war_3yr": target["predicted_war_3yr"],
            "league_fit_score": target.get("league_fit_score", np.nan),
            "target_age": target["target_age"],
            "target_first_pro_year": target["target_first_pro_year"],
            "target_pro_seasons_played": target["target_pro_seasons_played"],
            "target_calendar_experience_years": target["target_calendar_experience_years"],
            "target_service_years_for_matching": target["target_service_years_for_matching"],
            "target_service_years_source": target["target_service_years_source"],
            "actual_contract_3yr_equivalent_usd": actual,
            **values,
            "actual_within_comp_interval": covered,
            "comp_count_used": len(comps),
            **fallback,
            "age_filter_window_years": config.age_window,
            "service_filter_window_years": config.service_window,
            "filter_order": config.filter_order,
            "comp_count_requested": K,
            "aggregation_method": "distance_weighted",
            "distance_method": "war_z_after_demographic_filters",
            "era_mode": f"plusminus_{ERA_WINDOW}",
            "weight_kernel": "inverse",
            "weighted_sd_multiplier": 2.0,
            "interval_value_scale": "log_usd_interval",
            "comp_names": " | ".join(str(item["comp_player_name"]) for item in details),
            "comp_contracts_3yr_usd": " | ".join(str(round(float(item["comp_contract_3yr_equivalent_usd"]))) for item in details),
            "comp_distances": " | ".join(f"{float(item['distance']):.6f}" for item in details),
            "comp_details_json": compact_json(details),
            "result_disclaimer": DISCLAIMER,
        }
        rows.append(row)
        if keep_details:
            for item in details:
                detail_rows.append({
                    "target_id": row["target_id"], "player_name": row["player_name"],
                    "role": row["role"], "position_group": row["position_group"],
                    "target_age": row["target_age"],
                    "target_service_years_for_matching": row["target_service_years_for_matching"],
                    "filter_fallback_level": row["filter_fallback_level"], **item,
                })
    return pd.DataFrame(rows), pd.DataFrame(detail_rows)


def metrics(result: pd.DataFrame) -> dict[str, float | int]:
    valid = result[
        result["actual_contract_3yr_equivalent_usd"].notna()
        & result["comp_contract_value_point_usd"].notna()
    ].copy()
    if valid.empty:
        return {"validation_n": 0}
    actual = numeric(valid["actual_contract_3yr_equivalent_usd"])
    point = numeric(valid["comp_contract_value_point_usd"])
    return {
        "validation_n": len(valid),
        "median_interval_width_usd": float(numeric(valid["comp_contract_value_interval_width_usd"]).median()),
        "coverage_rate": float(valid["actual_within_comp_interval"].astype(float).mean()),
        "spearman_rank_correlation": float(point.rank().corr(actual.rank())),
        "mae_usd": float((point - actual).abs().mean()),
        "strict_dual_filter_rate": float(valid["filter_mode_used"].eq("dual").mean()),
        "single_filter_fallback_rate": float(valid["filter_mode_used"].isin(["age_only", "service_only"]).mean()),
        "position_only_fallback_rate": float(valid["filter_mode_used"].eq("none").mean()),
        "full_history_or_broader_scope_rate": float(
            (~valid["position_scope_used"].eq("exact_position_selected_era")).mean()
        ),
    }


def metric_row(config: FilterConfig, result: pd.DataFrame) -> dict[str, object]:
    return {
        "filter_method": config.method,
        "age_window_years": config.age_window,
        "service_window_years": config.service_window,
        "filter_order": config.filter_order,
        **metrics(result),
    }


def choose_final(comparison: pd.DataFrame, prior_correlation: float) -> pd.Series:
    candidates = comparison[comparison["filter_method"].eq("age_and_service")].copy()
    candidates["coverage_in_target_band"] = candidates["coverage_rate"].between(0.80, 0.95)
    candidates["correlation_floor_met"] = candidates["spearman_rank_correlation"].ge(prior_correlation - 0.05)
    candidates["coverage_distance_from_90pct"] = (candidates["coverage_rate"] - 0.90).abs()
    candidates = candidates.sort_values(
        [
            "coverage_in_target_band", "correlation_floor_met", "position_only_fallback_rate",
            "strict_dual_filter_rate", "median_interval_width_usd", "spearman_rank_correlation",
            "coverage_distance_from_90pct", "age_window_years", "service_window_years",
        ],
        ascending=[False, False, True, False, True, False, True, True, True],
    )
    return candidates.iloc[0]


def merge_result(original: pd.DataFrame, result: pd.DataFrame) -> pd.DataFrame:
    output = original.copy().set_index("target_id", drop=False)
    result = result.set_index("target_id", drop=False)
    for column in result.columns:
        if column != "target_id":
            if column not in output.columns:
                output[column] = result[column].reindex(output.index)
            else:
                values = result[column]
                if values.isna().all():
                    continue
                if pd.api.types.is_object_dtype(values.dtype) and not pd.api.types.is_object_dtype(output[column].dtype):
                    output[column] = output[column].astype(object)
                output.loc[result.index, column] = values
    return output.reset_index(drop=True)


def parse_details(value: object) -> list[dict]:
    try:
        return json.loads(str(value)) if pd.notna(value) else []
    except (json.JSONDecodeError, TypeError):
        return []


def enrich_old_details(details: list[dict], pool: pd.DataFrame) -> list[dict]:
    lookup = pool.set_index(["comp_player_name", "contract_start_year"], drop=False)
    output = []
    for item in details:
        key = (item.get("comp_player_name"), item.get("comp_contract_start_year"))
        row = None
        if key in lookup.index:
            row = lookup.loc[key]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
        enriched = dict(item)
        if row is not None:
            enriched.update({
                "comp_contract_age": row.get("comp_contract_age"),
                "comp_contract_service_time_mls": row.get("comp_contract_service_time_mls"),
                "comp_contract_service_years": row.get("comp_contract_service_years"),
                "comp_service_time_status": row.get("comp_service_time_status"),
            })
        output.append(enriched)
    return output


def change_driver(old_details: list[dict], target_age: float, target_service: float, age_window: int, service_window: int) -> tuple[str, str]:
    age_fail = 0
    service_fail = 0
    both_fail = 0
    missing_service = 0
    for item in old_details:
        age = item.get("comp_contract_age")
        service = item.get("comp_contract_service_years")
        bad_age = pd.notna(age) and pd.notna(target_age) and abs(float(age) - float(target_age)) > age_window
        bad_service = pd.notna(service) and pd.notna(target_service) and abs(float(service) - float(target_service)) > service_window
        if pd.isna(service):
            missing_service += 1
        if bad_age and bad_service:
            both_fail += 1
        elif bad_age:
            age_fail += 1
        elif bad_service:
            service_fail += 1
    if both_fail or (age_fail and service_fail):
        driver = "both_age_and_service"
    elif age_fail:
        driver = "age"
    elif service_fail or missing_service:
        driver = "service_time"
    else:
        driver = "other_war_or_fallback_interaction"
    note = f"old comps failing age={age_fail}; service={service_fail}; both={both_fail}; service missing={missing_service}"
    return driver, note


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_files = [
        SOURCE / "mlb_comp_candidate_pool.csv",
        SOURCE / "comp_based_contract_value_76.csv",
        SOURCE / "comp_based_contract_value_ranking_2025.csv",
        SERVICE_TIME,
    ]
    before_hashes = {str(path): hash_file(path) for path in source_files}
    original_comp = load_original_comp_module()
    pool_all = enrich_comp_pool()
    eligible_pool = pool_all[bool_series(pool_all["comp_eligible"])].copy()
    target76 = prepare_targets(SOURCE / "comp_based_contract_value_76.csv", "historical_76")
    target707 = prepare_targets(SOURCE / "comp_based_contract_value_ranking_2025.csv", "current_707")
    previous76 = read_csv(SOURCE / "comp_based_contract_value_76.csv")
    previous707 = read_csv(SOURCE / "comp_based_contract_value_ranking_2025.csv")
    prior_metrics = metrics(previous76.assign(
        filter_mode_used="none",
        position_scope_used="existing_engine",
    ))

    comparison_rows: list[dict[str, object]] = [{
        "filter_method": "previous_no_demographic_filter",
        "age_window_years": np.nan,
        "service_window_years": np.nan,
        "filter_order": "not_applicable",
        **prior_metrics,
    }]
    results76: dict[FilterConfig, pd.DataFrame] = {}
    for age_window in AGE_WINDOWS:
        config = FilterConfig("age_only", age_window, None, "age_first")
        result, _ = run_config(target76, eligible_pool, config, original_comp)
        results76[config] = result
        comparison_rows.append(metric_row(config, result))
    for age_window in AGE_WINDOWS:
        for service_window in SERVICE_WINDOWS:
            for order in ORDERS:
                config = FilterConfig("age_and_service", age_window, service_window, order)
                result, _ = run_config(target76, eligible_pool, config, original_comp)
                results76[config] = result
                comparison_rows.append(metric_row(config, result))
    comparison = pd.DataFrame(comparison_rows)
    final_choice = choose_final(comparison, float(prior_metrics["spearman_rank_correlation"]))
    final_config = FilterConfig(
        "age_and_service",
        int(final_choice["age_window_years"]),
        int(final_choice["service_window_years"]),
        str(final_choice["filter_order"]),
    )
    result76, detail76 = run_config(target76, eligible_pool, final_config, original_comp, keep_details=True)
    result707, detail707 = run_config(target707, eligible_pool, final_config, original_comp, keep_details=True)
    final76 = merge_result(previous76, result76)
    final707 = merge_result(previous707, result707)
    final707["comp_based_contract_value_rank"] = numeric(final707["comp_contract_value_point_usd"]).rank(
        method="min", ascending=False
    ).astype("Int64")
    final707 = final707.sort_values("comp_based_contract_value_rank").reset_index(drop=True)

    outlier = previous707[[
        "target_id", "player_name", "source_league", "role", "position_group",
        "comp_contract_value_point_usd", "comp_details_json",
    ]].rename(columns={
        "comp_contract_value_point_usd": "before_contract_point_usd",
        "comp_details_json": "before_comp_details_json",
    }).merge(
        final707[[
            "target_id", "target_age", "target_first_pro_year", "target_pro_seasons_played",
            "target_calendar_experience_years", "target_service_years_for_matching",
            "comp_contract_value_point_usd", "comp_contract_value_low_usd", "comp_contract_value_high_usd",
            "comp_details_json", "filter_fallback_level", "filter_mode_used",
        ]].rename(columns={
            "comp_contract_value_point_usd": "after_contract_point_usd",
            "comp_contract_value_low_usd": "after_contract_low_usd",
            "comp_contract_value_high_usd": "after_contract_high_usd",
            "comp_details_json": "after_comp_details_json",
        }),
        on="target_id", how="left", validate="one_to_one",
    )
    outlier["price_change_pct"] = (
        (outlier["after_contract_point_usd"] - outlier["before_contract_point_usd"])
        / outlier["before_contract_point_usd"] * 100.0
    )
    drivers = []
    notes = []
    enriched_old_json = []
    for row in outlier.itertuples(index=False):
        old = enrich_old_details(parse_details(row.before_comp_details_json), pool_all)
        driver, note = change_driver(
            old, row.target_age, row.target_service_years_for_matching,
            final_config.age_window or 0, final_config.service_window or 0,
        )
        drivers.append(driver)
        notes.append(note)
        enriched_old_json.append(compact_json(old))
    outlier["change_driver"] = drivers
    outlier["change_driver_detail"] = notes
    outlier["before_comp_details_json"] = enriched_old_json
    outlier = outlier.reindex(columns=[
        "player_name", "source_league", "role", "position_group", "target_age",
        "target_first_pro_year", "target_pro_seasons_played", "target_calendar_experience_years",
        "target_service_years_for_matching", "before_contract_point_usd", "after_contract_point_usd",
        "after_contract_low_usd", "after_contract_high_usd", "price_change_pct", "change_driver",
        "change_driver_detail", "filter_fallback_level", "filter_mode_used",
        "before_comp_details_json", "after_comp_details_json", "target_id",
    ])
    outlier_top30 = outlier.assign(_abs=outlier["price_change_pct"].abs()).sort_values(
        "_abs", ascending=False
    ).head(30).drop(columns="_abs")

    age_only_rows = comparison[comparison["filter_method"].eq("age_only")].copy()
    age_only_rows["coverage_in_target_band"] = age_only_rows["coverage_rate"].between(0.80, 0.95)
    age_only_choice = age_only_rows.sort_values(
        ["coverage_in_target_band", "spearman_rank_correlation", "median_interval_width_usd"],
        ascending=[False, False, True],
    ).iloc[0]
    age_baseline_config = FilterConfig(
        "age_only", int(age_only_choice["age_window_years"]), None, "age_first"
    )
    age_baseline76 = results76[age_baseline_config]

    names = ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]
    regression_rows = []
    for name in names:
        old = previous76[previous76["player_name"].map(original_comp.norm_name).eq(original_comp.norm_name(name))]
        age_only = age_baseline76[
            age_baseline76["player_name"].map(original_comp.norm_name).eq(original_comp.norm_name(name))
        ]
        new = final76[final76["player_name"].map(original_comp.norm_name).eq(original_comp.norm_name(name))]
        if old.empty or age_only.empty or new.empty:
            regression_rows.append({"player_name": name, "status": "FAIL", "reason": "player_missing"})
            continue
        old_row, age_row, new_row = old.iloc[0], age_only.iloc[0], new.iloc[0]
        change = (
            (float(new_row["comp_contract_value_point_usd"]) - float(age_row["comp_contract_value_point_usd"]))
            / float(age_row["comp_contract_value_point_usd"]) * 100.0
        )
        regression_rows.append({
            "player_name": name,
            "age": new_row.get("target_age"),
            "service_years_for_matching": new_row.get("target_service_years_for_matching"),
            "original_no_demographic_filter_point_usd": old_row["comp_contract_value_point_usd"],
            "age_only_contract_point_usd": age_row["comp_contract_value_point_usd"],
            "after_contract_point_usd": new_row["comp_contract_value_point_usd"],
            "age_only_to_dual_price_change_pct": change,
            "original_comp_names": old_row["comp_names"],
            "age_only_comp_names": age_row["comp_names"],
            "after_comp_names": new_row["comp_names"],
            "filter_fallback_level": new_row["filter_fallback_level"],
            "status": "PASS" if abs(change) <= 25.0 else "REVIEW",
            "reason": "Dual filter changed the reconstructed age-only baseline by at most 25%." if abs(change) <= 25.0 else "Material service-stage effect versus the reconstructed age-only baseline; comp list retained for review.",
        })
    regression = pd.DataFrame(regression_rows)

    noh_old = previous707[previous707["player_name"].map(original_comp.norm_name).eq(original_comp.norm_name("Kyung-eun Noh"))].iloc[0]
    noh_new = final707[final707["player_name"].map(original_comp.norm_name).eq(original_comp.norm_name("Kyung-eun Noh"))].iloc[0]
    noh_old_details = enrich_old_details(parse_details(noh_old["comp_details_json"]), pool_all)
    noh_new_details = parse_details(noh_new["comp_details_json"])
    def mean_abs(items: list[dict], field: str) -> float:
        values = [abs(float(item[field])) for item in items if item.get(field) is not None and pd.notna(item.get(field))]
        return float(np.mean(values)) if values else np.nan
    old_age_diffs = []
    old_service_diffs = []
    for item in noh_old_details:
        if pd.notna(item.get("comp_contract_age")):
            old_age_diffs.append(abs(float(item["comp_contract_age"]) - float(noh_new["target_age"])))
        if pd.notna(item.get("comp_contract_service_years")):
            old_service_diffs.append(abs(float(item["comp_contract_service_years"]) - float(noh_new["target_service_years_for_matching"])))
    noh_summary = {
        "target_age": float(noh_new["target_age"]),
        "target_pro_seasons_played": float(noh_new["target_pro_seasons_played"]),
        "target_calendar_experience_years": float(noh_new["target_calendar_experience_years"]),
        "before_point_usd": float(noh_old["comp_contract_value_point_usd"]),
        "after_point_usd": float(noh_new["comp_contract_value_point_usd"]),
        "before_mean_absolute_age_gap": float(np.mean(old_age_diffs)) if old_age_diffs else np.nan,
        "after_mean_absolute_age_gap": mean_abs(noh_new_details, "age_difference"),
        "before_mean_absolute_service_gap": float(np.mean(old_service_diffs)) if old_service_diffs else np.nan,
        "after_mean_absolute_service_gap": mean_abs(noh_new_details, "service_year_difference"),
        "filter_fallback_level": noh_new["filter_fallback_level"],
    }

    final_metrics = metrics(final76)
    fallback_distribution = final707["filter_fallback_level"].value_counts(dropna=False).rename_axis(
        "filter_fallback_level"
    ).reset_index(name="players")
    fallback_distribution["rate"] = fallback_distribution["players"] / len(final707)
    cause_counts = outlier_top30["change_driver"].value_counts().to_dict()
    checks = pd.DataFrame([
        {"check": "historical_rows", "status": "PASS" if len(final76) == 76 else "FAIL", "detail": f"rows={len(final76)}"},
        {"check": "ranking_rows", "status": "PASS" if len(final707) == 707 else "FAIL", "detail": f"rows={len(final707)}"},
        {"check": "comp_age_coverage", "status": "PASS" if eligible_pool["comp_contract_age"].notna().all() else "FAIL", "detail": f"observed={eligible_pool['comp_contract_age'].notna().sum()}/{len(eligible_pool)}"},
        {"check": "pre_2007_age_only_fallback_labeled", "status": "PASS" if eligible_pool.loc[numeric(eligible_pool['contract_start_year']).lt(2007), 'comp_service_time_status'].eq('age_only_fallback_pre_2007').all() else "FAIL", "detail": f"pre2007={numeric(eligible_pool['contract_start_year']).lt(2007).sum()}"},
        {"check": "coverage_reasonable", "status": "PASS" if 0.80 <= float(final_metrics['coverage_rate']) <= 0.95 else "FAIL", "detail": f"coverage={final_metrics['coverage_rate']:.4f}"},
        {"check": "noh_position_integrity", "status": "PASS" if all(item.get('comp_position_group') == 'RP' for item in noh_new_details) else "FAIL", "detail": f"comps={[item.get('comp_player_name') for item in noh_new_details]}"},
        {"check": "noh_demographic_gap_improved", "status": "PASS" if noh_summary['after_mean_absolute_age_gap'] <= noh_summary['before_mean_absolute_age_gap'] and noh_summary['after_mean_absolute_service_gap'] <= noh_summary['before_mean_absolute_service_gap'] else "FAIL", "detail": compact_json(noh_summary)},
        {"check": "five_player_material_change_review", "status": "PASS" if regression["status"].eq("PASS").all() else "REVIEW", "detail": f"review={(~regression['status'].eq('PASS')).sum()}"},
        {"check": "position_only_fallback_rate", "status": "PASS" if float(final707["filter_mode_used"].eq("none").mean()) <= 0.30 else "REVIEW", "detail": f"rate={final707['filter_mode_used'].eq('none').mean():.4f}; high fallback reflects young Asian players without five same-position MLB market-FA peers at comparable service"},
        {"check": "source_artifacts_preserved", "status": "PASS" if all(hash_file(Path(path)) == digest for path, digest in before_hashes.items()) else "FAIL", "detail": "All source hashes unchanged."},
    ])

    order_comparison = comparison[comparison["filter_method"].isin([
        "previous_no_demographic_filter", "age_only", "age_and_service"
    ])].copy()
    service_comparison = comparison[comparison["filter_method"].eq("age_and_service")].copy()
    service_comparison["selected"] = (
        service_comparison["age_window_years"].eq(final_config.age_window)
        & service_comparison["service_window_years"].eq(final_config.service_window)
        & service_comparison["filter_order"].eq(final_config.filter_order)
    )

    pool_all["result_disclaimer"] = DISCLAIMER
    pool_all.to_csv(OUTPUT / "mlb_comp_candidate_pool.csv", index=False, encoding="utf-8-sig")
    order_comparison.to_csv(OUTPUT / "comp_filter_order_comparison.csv", index=False, encoding="utf-8-sig")
    service_comparison.to_csv(OUTPUT / "comp_service_year_range_comparison.csv", index=False, encoding="utf-8-sig")
    outlier_top30.to_csv(OUTPUT / "outlier_correction_review.csv", index=False, encoding="utf-8-sig")
    final76.to_csv(OUTPUT / "comp_based_contract_value_76.csv", index=False, encoding="utf-8-sig")
    final707.to_csv(OUTPUT / "comp_based_contract_value_ranking_2025.csv", index=False, encoding="utf-8-sig")
    detail76.to_csv(OUTPUT / "comp_based_contract_value_76_comp_details_long.csv", index=False, encoding="utf-8-sig")
    detail707.to_csv(OUTPUT / "comp_based_contract_value_707_comp_details_long.csv", index=False, encoding="utf-8-sig")
    regression.to_csv(OUTPUT / "five_player_regression_check.csv", index=False, encoding="utf-8-sig")
    fallback_distribution.to_csv(OUTPUT / "filter_fallback_level_distribution.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT / "comp_age_service_validation_checks.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([noh_summary]).to_csv(OUTPUT / "noh_kyung_eun_case_study.csv", index=False, encoding="utf-8-sig")

    diagnosis = f"""# Comp Age + Service-Time Filter Diagnosis

## Root finding

The deployed comp engine did **not** contain a working age prefilter. It selected position/role and contract-era pools, then ranked comps only by projected three-year WAR distance. The requested “age-only previous version” was therefore reconstructed as a comparison candidate rather than treated as an already deployed behavior.

The enriched eligible MLB comp pool contains **{len(eligible_pool):,}** contracts. Cot's contract-year age is observed for **{eligible_pool['comp_contract_age'].notna().sum():,}/{len(eligible_pool):,}**. Exact-year MLB service time is observed for **{eligible_pool['comp_contract_service_time_mls'].notna().sum():,}/{len(eligible_pool):,}**. The **{numeric(eligible_pool['contract_start_year']).lt(2007).sum():,}** eligible pre-2007 contracts are explicitly labeled `age_only_fallback_pre_2007`; no service time was inferred.

## Career-stage definition

The prompt's calendar calculation (`valuation year - first pro year`) is retained as `target_calendar_experience_years`. Matching uses `target_pro_seasons_played` when available because MLB MLS is credited service, not calendar time since debut. This is why Kyung-eun Noh is represented as **{noh_summary['target_pro_seasons_played']:.0f} played seasons** rather than a {noh_summary['target_calendar_experience_years']:.0f}-year calendar span.

## Adopted configuration

- Order: **{final_config.filter_order}**
- Age window: **±{final_config.age_window} years**
- Service window: **±{final_config.service_window} years**
- Final 76-case metrics: coverage **{final_metrics['coverage_rate']:.1%}**, median width **${final_metrics['median_interval_width_usd']/1_000_000:,.1f}M**, Spearman **{final_metrics['spearman_rank_correlation']:.3f}**.
- Selection favored the 80–95% coverage band, preserved rank correlation within 0.05 of the previous engine when possible, minimized position-only fallback, then preferred narrower intervals.

## Kyung-eun Noh: before versus after

- Target: age **{noh_summary['target_age']:.0f}**, **{noh_summary['target_pro_seasons_played']:.0f}** played KBO seasons, RP.
- Point estimate: **${noh_summary['before_point_usd']/1_000_000:,.1f}M → ${noh_summary['after_point_usd']/1_000_000:,.1f}M**.
- Mean absolute age gap: **{noh_summary['before_mean_absolute_age_gap']:.1f} → {noh_summary['after_mean_absolute_age_gap']:.1f} years**.
- Mean absolute service gap: **{noh_summary['before_mean_absolute_service_gap']:.1f} → {noh_summary['after_mean_absolute_service_gap']:.1f} years**.
- Fallback: `{noh_summary['filter_fallback_level']}`.

### Previous comps

{markdown_table(pd.DataFrame(noh_old_details)[['comp_player_name','comp_position_group','comp_contract_age','comp_contract_service_years','comp_contract_3yr_equivalent_usd']])}

### Updated comps

{markdown_table(pd.DataFrame(noh_new_details)[['comp_player_name','comp_position_group','comp_contract_age','comp_contract_service_years','age_difference','service_year_difference','comp_contract_3yr_equivalent_usd']])}

## 707-player outlier review

Top-30 change drivers: `{compact_json(cause_counts)}`. Every reviewed row retains before/after comp JSON, target age/service, price change, and the applied fallback level in `outlier_correction_review.csv`.

## Fallback distribution

{markdown_table(fallback_distribution)}

## Validation

{markdown_table(checks)}
"""
    (OUTPUT / "comp_age_service_filter_diagnosis.md").write_text(diagnosis, encoding="utf-8")

    summary = {
        "selected_config": final_config.__dict__,
        "reconstructed_age_only_baseline": age_baseline_config.__dict__,
        "previous_metrics": prior_metrics,
        "final_metrics": final_metrics,
        "noh_case": noh_summary,
        "outlier_top30_change_driver_counts": cause_counts,
        "checks": checks.to_dict("records"),
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    blocking = checks[checks["status"].eq("FAIL")]
    if not blocking.empty:
        raise RuntimeError(f"Validation failed: {blocking.to_dict('records')}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
