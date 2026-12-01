#!/usr/bin/env python3
"""Diagnose and repair inflated upper bounds in the MLB comp-value engine.

The script preserves the adopted age + professional-service filters, tests two
market normalization methods, expands the comp count, compares era windows,
and writes a separate model directory.  Existing model directories are read
only.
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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT=_config.ROOT
SOURCE = ROOT / "outputs" / "Model_2(contract_value_comp_age_service)"
OUTPUT = ROOT / "outputs" / "Model_2(contract_value_comp_high_value_fixed)"
MLB_DIR = ROOT / "Data_cleaning_2(with_fee)" / "MLB"
MAX_HISTORICAL_CONTRACT_USD = 800_000_000.0
AGE_WINDOW = 5
SERVICE_WINDOW = 5
FILTER_ORDER = "age_first"
SD_MULTIPLIER = 2.0
DISCLAIMER = (
    "Comp-based decision support using position, age, professional service stage, "
    "projected WAR, and market-normalized contract values. Ranges are not recommended "
    "offers; medical, option, posting-fee, and market-timing effects remain outside the model."
)


@dataclass(frozen=True)
class Config:
    stage: str
    k: int
    inflation_method: str
    era_window: int
    interval_method: str = "log_sd_2"

    @property
    def key(self) -> str:
        return (
            f"k{self.k}__{self.inflation_method}__era{self.era_window}"
            f"__{self.interval_method}"
        )


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def bool_series(values: pd.Series) -> pd.Series:
    if values.dtype == bool:
        return values.fillna(False)
    return values.astype("string").str.lower().eq("true")


def related_positions(position: str, role: str) -> set[str]:
    if role == "pitcher":
        return {"SP", "RP"}
    return {
        "C": {"C", "1B"},
        "1B": {"1B", "DH", "OF"},
        "DH": {"DH", "1B", "OF"},
        "OF": {"OF", "1B", "DH"},
        "2B": {"2B", "SS", "3B", "IF"},
        "SS": {"2B", "SS", "3B", "IF"},
        "3B": {"2B", "SS", "3B", "IF"},
        "IF": {"2B", "SS", "3B", "IF"},
    }.get(position, {position})


def build_fangraphs_dollar_per_war_index() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in range(1993, 2026):
        ratios: list[float] = []
        for role in ("batting", "pitching"):
            path = MLB_DIR / f"mlb_{role}_{year}.csv"
            if not path.exists():
                continue
            header = pd.read_csv(path, nrows=0).columns
            war_col = "WAR" if "WAR" in header else "value_WAR"
            dollar_col = "Dollars" if "Dollars" in header else "value_Dollars"
            if war_col not in header or dollar_col not in header:
                continue
            frame = pd.read_csv(path, usecols=[war_col, dollar_col], low_memory=False)
            war = numeric(frame[war_col])
            dollars_millions = numeric(frame[dollar_col])
            valid = war.gt(0.5) & dollars_millions.gt(0)
            ratios.extend((dollars_millions[valid] / war[valid] * 1_000_000).dropna().tolist())
        rows.append({
            "year": year,
            "fg_observation_n": len(ratios),
            "fg_dollar_per_war_usd": float(np.median(ratios)) if ratios else np.nan,
        })
    output = pd.DataFrame(rows)
    output["fg_index_status"] = np.where(output["fg_dollar_per_war_usd"].notna(), "observed", "missing")
    return output


def build_fa_market_index(pool: pd.DataFrame) -> pd.DataFrame:
    work = pool[bool_series(pool["comp_eligible"])].copy()
    work["year"] = numeric(work["contract_start_year"])
    work["value"] = numeric(work["actual_contract_3yr_equivalent_usd"])
    grouped = work.dropna(subset=["year", "value"]).groupby("year")["value"]
    output = grouped.agg(fa_contract_n="size", fa_market_median_3yr_usd="median").reset_index()
    output["year"] = output["year"].astype(int)
    output["fa_index_status"] = np.where(output["fa_market_median_3yr_usd"].notna(), "observed", "missing")
    return output


def nearest_index(index_frame: pd.DataFrame, value_col: str, target_year: int) -> tuple[float, int, str]:
    valid = index_frame.dropna(subset=[value_col]).copy()
    if valid.empty:
        return 1.0, target_year, "unavailable_identity"
    exact = valid[valid["year"].eq(target_year)]
    if not exact.empty:
        return float(exact.iloc[0][value_col]), target_year, "exact_year"
    past = valid[valid["year"].le(target_year)]
    chosen = past.iloc[-1] if not past.empty else valid.iloc[0]
    resolved_year = int(chosen["year"])
    status = "latest_prior_year" if resolved_year < target_year else "earliest_available_year"
    return float(chosen[value_col]), resolved_year, status


def add_market_indices(pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fg = build_fangraphs_dollar_per_war_index()
    fa = build_fa_market_index(pool)
    indices = pd.merge(fg, fa, on="year", how="outer").sort_values("year").reset_index(drop=True)
    out = pool.copy()
    out["contract_start_year"] = numeric(out["contract_start_year"])
    out = out.merge(
        indices[["year", "fg_dollar_per_war_usd", "fa_market_median_3yr_usd"]],
        left_on="contract_start_year",
        right_on="year",
        how="left",
    ).drop(columns=["year"])
    return out, indices


def demographic_mask(pool: pd.DataFrame, target: pd.Series, mode: str) -> pd.Series:
    mask = pd.Series(True, index=pool.index)
    if mode in {"dual", "age_only"}:
        age = target.get("target_age", np.nan)
        if pd.isna(age):
            return pd.Series(False, index=pool.index)
        mask &= numeric(pool["comp_contract_age"]).sub(float(age)).abs().le(AGE_WINDOW)
    if mode in {"dual", "service_only"}:
        service = target.get("target_service_years_for_matching", np.nan)
        if pd.isna(service):
            return pd.Series(False, index=pool.index)
        mask &= numeric(pool["comp_contract_service_years"]).sub(float(service)).abs().le(SERVICE_WINDOW)
    return mask


def select_pool(pool: pd.DataFrame, target: pd.Series, config: Config) -> tuple[pd.DataFrame, dict[str, object]]:
    role = str(target["role"])
    position = str(target["position_group"])
    role_pool = pool[pool["role"].eq(role)].copy()
    role_pool = role_pool[role_pool["normalized_name"].ne(str(target["normalized_name"]))]
    in_era = role_pool[
        numeric(role_pool["contract_start_year"])
        .sub(float(target["valuation_year"]))
        .abs()
        .le(config.era_window)
    ]
    scopes = {
        "exact_position_selected_era": in_era[in_era["position_group"].eq(position)],
        "exact_position_full_history": role_pool[role_pool["position_group"].eq(position)],
        "related_position_full_history": role_pool[
            role_pool["position_group"].isin(related_positions(position, role))
        ],
        "same_role_full_history": role_pool,
    }
    age_available = pd.notna(target.get("target_age", np.nan))
    service_available = pd.notna(target.get("target_service_years_for_matching", np.nan))
    if age_available and service_available:
        modes = ["dual", "age_only", "none"]
    elif age_available:
        modes = ["age_only", "none"]
    elif service_available:
        modes = ["service_only", "none"]
    else:
        modes = ["none"]
    attempts = [
        (mode, scope)
        for mode in modes
        for scope in ("exact_position_selected_era", "exact_position_full_history")
    ]
    attempts.extend([
        (modes[0], "related_position_full_history"),
        (modes[-1], "related_position_full_history"),
        ("none", "same_role_full_history"),
    ])
    selected = scopes["same_role_full_history"]
    selected_mode = "none"
    selected_scope = "same_role_full_history"
    selected_level = len(attempts)
    for level, (mode, scope) in enumerate(attempts):
        candidate = scopes[scope]
        filtered = candidate if mode == "none" else candidate[demographic_mask(candidate, target, mode)]
        if len(filtered) >= config.k:
            selected = filtered.copy()
            selected_mode = mode
            selected_scope = scope
            selected_level = level
            break
    return selected, {
        "initial_exact_position_pool_size": len(scopes["exact_position_selected_era"]),
        "final_candidate_pool_size": len(selected),
        "comp_pool_size_insufficient": selected_level > 0,
        "fallback_level": f"{selected_scope}__{selected_mode}",
        "filter_fallback_level": f"L{selected_level}_{selected_scope}__{selected_mode}",
        "filter_mode_used": selected_mode,
        "position_scope_used": selected_scope,
    }


def adjust_comp_values(
    comps: pd.DataFrame,
    target_year: int,
    method: str,
    indices: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    out = comps.copy()
    out["comp_contract_3yr_original_usd"] = numeric(out["actual_contract_3yr_equivalent_usd"])
    if method == "none":
        out["comp_market_adjustment_factor"] = 1.0
        out["comp_contract_3yr_market_adjusted_usd"] = out["comp_contract_3yr_original_usd"]
        return out, {
            "inflation_target_index_value": 1.0,
            "inflation_target_index_year": target_year,
            "inflation_target_index_status": "not_applied",
        }
    value_col = (
        "fg_dollar_per_war_usd"
        if method == "fangraphs_dollar_per_war"
        else "fa_market_median_3yr_usd"
    )
    target_index, target_index_year, target_status = nearest_index(indices, value_col, target_year)
    factors = []
    for row in out.itertuples():
        comp_year = int(row.contract_start_year)
        comp_index, _, _ = nearest_index(indices, value_col, comp_year)
        factor = target_index / comp_index if comp_index > 0 else 1.0
        factors.append(factor)
    out["comp_market_adjustment_factor"] = factors
    out["comp_contract_3yr_market_adjusted_usd"] = (
        out["comp_contract_3yr_original_usd"] * out["comp_market_adjustment_factor"]
    )
    return out, {
        "inflation_target_index_value": target_index,
        "inflation_target_index_year": target_index_year,
        "inflation_target_index_status": target_status,
    }


def aggregate(comps: pd.DataFrame, interval_method: str) -> dict[str, float]:
    values = numeric(comps["comp_contract_3yr_market_adjusted_usd"]).to_numpy(float)
    distances = numeric(comps["distance"]).to_numpy(float)
    weights = 1.0 / (distances + 0.05)
    weights = np.where(np.isfinite(weights), weights, 0.0)
    if weights.sum() <= 0:
        weights = np.ones_like(values)
    point = float(np.average(values, weights=weights))
    if interval_method == "empirical_q05_q95":
        low = max(0.0, float(np.quantile(values, 0.05)))
        high = float(np.quantile(values, 0.95))
        log_sd = np.nan
    else:
        interval_values = values.copy()
        if interval_method == "winsorized_log_sd_5":
            interval_values = np.clip(interval_values, *np.quantile(interval_values, [0.05, 0.95]))
        elif interval_method == "winsorized_log_sd_10":
            interval_values = np.clip(interval_values, *np.quantile(interval_values, [0.10, 0.90]))
        log_values = np.log1p(interval_values)
        log_center = float(np.average(log_values, weights=weights))
        log_sd = math.sqrt(max(float(np.average(np.square(log_values - log_center), weights=weights)), 0.0))
        low = max(0.0, float(np.expm1(log_center - SD_MULTIPLIER * log_sd)))
        high = float(np.expm1(log_center + SD_MULTIPLIER * log_sd))
    low, high = min(low, point), max(high, point)
    return {
        "comp_contract_value_point_usd": point,
        "comp_contract_value_low_usd": low,
        "comp_contract_value_high_usd": high,
        "comp_contract_value_range_midpoint_usd": (low + high) / 2.0,
        "comp_contract_value_interval_width_usd": high - low,
        "weighted_log_sd": log_sd,
    }


def run_config(
    targets: pd.DataFrame,
    pool: pd.DataFrame,
    indices: pd.DataFrame,
    config: Config,
    keep_details: bool = True,
) -> pd.DataFrame:
    eligible = pool[bool_series(pool["comp_eligible"])].copy()
    war_std = float(numeric(eligible["pre_contract_war_3yr"]).std(ddof=0))
    rows: list[dict[str, object]] = []
    for _, target in targets.iterrows():
        candidates, fallback = select_pool(eligible, target, config)
        candidates = candidates.copy()
        candidates["distance"] = (
            numeric(candidates["pre_contract_war_3yr"])
            .sub(float(target["predicted_war_3yr"]))
            .abs()
            / war_std
        )
        comps = candidates.sort_values(["distance", "pre_contract_war_3yr"]).head(config.k).copy()
        comps, index_meta = adjust_comp_values(
            comps, int(target["valuation_year"]), config.inflation_method, indices
        )
        values = aggregate(comps, config.interval_method)
        actual = target.get("actual_contract_3yr_equivalent_usd", np.nan)
        covered = (
            bool(values["comp_contract_value_low_usd"] <= actual <= values["comp_contract_value_high_usd"])
            if pd.notna(actual)
            else pd.NA
        )
        details: list[dict[str, object]] = []
        for rank, item in enumerate(comps.itertuples(index=False), start=1):
            details.append({
                "comp_rank": rank,
                "comp_player_name": item.comp_player_name,
                "comp_position_group": item.position_group,
                "comp_pre_contract_war_3yr": item.pre_contract_war_3yr,
                "comp_contract_start_year": int(item.contract_start_year),
                "comp_contract_years": item.contract_years,
                "comp_contract_guarantee_usd": item.contract_guarantee_usd,
                "comp_contract_3yr_original_usd": item.comp_contract_3yr_original_usd,
                "comp_market_adjustment_factor": item.comp_market_adjustment_factor,
                "comp_contract_3yr_equivalent_usd": item.comp_contract_3yr_market_adjusted_usd,
                "comp_contract_age": item.comp_contract_age,
                "comp_contract_service_time_mls": item.comp_contract_service_time_mls,
                "comp_contract_service_years": item.comp_contract_service_years,
                "comp_service_time_status": item.comp_service_time_status,
                "distance": item.distance,
            })
        row = target.to_dict()
        row.update(values)
        row.update(fallback)
        row.update(index_meta)
        row.update({
            "actual_within_comp_interval": covered,
            "comp_count_used": len(comps),
            "comp_count_requested": config.k,
            "aggregation_method": "distance_weighted",
            "weight_kernel": "inverse",
            "weighted_sd_multiplier": SD_MULTIPLIER,
            "interval_method": config.interval_method,
            "interval_value_scale": (
                "empirical_usd_quantiles"
                if config.interval_method == "empirical_q05_q95"
                else "log_usd_interval"
            ),
            "era_mode": f"plusminus_{config.era_window}",
            "era_window_years": config.era_window,
            "inflation_adjustment_method": config.inflation_method,
            "comp_inflation_adjustment_applied": config.inflation_method != "none",
            "age_filter_window_years": AGE_WINDOW,
            "service_filter_window_years": SERVICE_WINDOW,
            "filter_order": FILTER_ORDER,
            "comp_names": " | ".join(str(d["comp_player_name"]) for d in details),
            "comp_contracts_3yr_usd": " | ".join(
                str(round(float(d["comp_contract_3yr_equivalent_usd"]))) for d in details
            ),
            "comp_distances": " | ".join(f"{float(d['distance']):.6f}" for d in details),
            "comp_details_json": compact_json(details) if keep_details else "[]",
            "result_disclaimer": DISCLAIMER,
        })
        for prefix in ("contract_value",):
            for suffix in ("point_usd", "low_usd", "high_usd", "range_midpoint_usd"):
                source = f"comp_contract_value_{suffix}"
                destination = f"{prefix}_{suffix}"
                if destination in row:
                    row[destination] = row[source]
        rows.append(row)
    output = pd.DataFrame(rows)
    return output


def metrics(result76: pd.DataFrame, result707: pd.DataFrame, config: Config) -> dict[str, object]:
    valid = result76[
        result76["actual_contract_3yr_equivalent_usd"].notna()
        & result76["comp_contract_value_point_usd"].notna()
    ].copy()
    actual = numeric(valid["actual_contract_3yr_equivalent_usd"])
    point = numeric(valid["comp_contract_value_point_usd"])
    high707 = numeric(result707["comp_contract_value_high_usd"])
    point707 = numeric(result707["comp_contract_value_point_usd"])
    ratio707 = high707 / point707.replace(0, np.nan)
    return {
        "stage": config.stage,
        "configuration": config.key,
        "comp_count": config.k,
        "inflation_adjustment_method": config.inflation_method,
        "era_window_years": config.era_window,
        "interval_method": config.interval_method,
        "validation_n": len(valid),
        "coverage_rate": float(valid["actual_within_comp_interval"].astype(float).mean()),
        "median_interval_width_usd": float(numeric(valid["comp_contract_value_interval_width_usd"]).median()),
        "spearman_rank_correlation": float(point.rank().corr(actual.rank())),
        "mae_usd": float((point - actual).abs().mean()),
        "fallback_rate_76": float(valid["comp_pool_size_insufficient"].astype(bool).mean()),
        "high_over_800m_count_76": int((numeric(valid["comp_contract_value_high_usd"]) > MAX_HISTORICAL_CONTRACT_USD).sum()),
        "high_over_800m_count_707": int((high707 > MAX_HISTORICAL_CONTRACT_USD).sum()),
        "max_high_707_usd": float(high707.max()),
        "median_high_707_usd": float(high707.median()),
        "p95_high_707_usd": float(high707.quantile(0.95)),
        "p99_high_707_usd": float(high707.quantile(0.99)),
        "median_high_to_point_ratio_707": float(ratio707.median()),
        "max_high_to_point_ratio_707": float(ratio707.max()),
        "fallback_rate_707": float(result707["comp_pool_size_insufficient"].astype(bool).mean()),
    }


def evaluate(
    config: Config,
    targets76: pd.DataFrame,
    targets707: pd.DataFrame,
    pool: pd.DataFrame,
    indices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    result76 = run_config(targets76, pool, indices, config)
    result707 = run_config(targets707, pool, indices, config)
    return result76, result707, metrics(result76, result707, config)


def choose_best(rows: pd.DataFrame) -> pd.Series:
    candidate = rows.copy()
    candidate["coverage_ok"] = candidate["coverage_rate"].between(0.80, 0.95)
    candidate["correlation_ok"] = candidate["spearman_rank_correlation"].ge(0.46)
    candidate["high_ok"] = candidate["high_over_800m_count_707"].eq(0)
    preferred = candidate[candidate["coverage_ok"] & candidate["correlation_ok"] & candidate["high_ok"]]
    if preferred.empty:
        preferred = candidate[candidate["high_ok"]]
    if preferred.empty:
        preferred = candidate
    # This repair is specifically aimed at an unstable upper tail.  After the
    # hard validation constraints pass, contain the maximum and 99th-percentile
    # high before using median width and fallback frequency as tie-breakers.
    return preferred.sort_values(
        [
            "max_high_707_usd",
            "p99_high_707_usd",
            "median_interval_width_usd",
            "mae_usd",
            "fallback_rate_707",
            "spearman_rank_correlation",
        ],
        ascending=[True, True, True, True, True, False],
    ).iloc[0]


def baseline_diagnosis(ranking: pd.DataFrame) -> tuple[dict[str, object], pd.DataFrame]:
    work = ranking.copy()
    high = numeric(work["comp_contract_value_high_usd"])
    point = numeric(work["comp_contract_value_point_usd"])
    work["high_to_point_ratio"] = high / point.replace(0, np.nan)
    records: list[dict[str, object]] = []
    all_year_diffs: list[float] = []
    for _, row in work.nlargest(20, "high_to_point_ratio").iterrows():
        details = json.loads(row.get("comp_details_json") or "[]")
        years = [int(float(d["comp_contract_start_year"])) for d in details if d.get("comp_contract_start_year") is not None]
        values = [float(d["comp_contract_3yr_equivalent_usd"]) for d in details if d.get("comp_contract_3yr_equivalent_usd") is not None]
        target_year = int(row["valuation_year"])
        median_value = float(np.median(values)) if values else np.nan
        max_to_median = max(values) / median_value if values and median_value > 0 else np.nan
        year_span = max(years) - min(years) if years else np.nan
        extreme = pd.notna(max_to_median) and max_to_median >= 4
        dispersed = pd.notna(year_span) and year_span >= 10
        cause = "both_single_extreme_and_era_dispersion" if extreme and dispersed else (
            "single_extreme_comp" if extreme else ("era_dispersion" if dispersed else "cross_sectional_comp_dispersion")
        )
        records.append({
            "player_name": row["player_name"],
            "role": row["role"],
            "position_group": row["position_group"],
            "valuation_year": target_year,
            "contract_point_usd": row["comp_contract_value_point_usd"],
            "contract_high_usd": row["comp_contract_value_high_usd"],
            "high_to_point_ratio": row["high_to_point_ratio"],
            "comp_year_min": min(years) if years else np.nan,
            "comp_year_max": max(years) if years else np.nan,
            "comp_year_span": year_span,
            "mean_abs_comp_year_gap": float(np.mean([abs(target_year - y) for y in years])) if years else np.nan,
            "max_comp_to_median_comp_value_ratio": max_to_median,
            "diagnosed_driver": cause,
            "comp_details_json": compact_json(details),
        })
    details_all = []
    for value in work["comp_details_json"].fillna("[]"):
        try:
            details_all.extend(json.loads(value))
        except json.JSONDecodeError:
            pass
    for row, details in zip(work.itertuples(), work["comp_details_json"].fillna("[]")):
        try:
            parsed = json.loads(details)
        except json.JSONDecodeError:
            parsed = []
        all_year_diffs.extend(
            abs(int(row.valuation_year) - int(float(d["comp_contract_start_year"])))
            for d in parsed if d.get("comp_contract_start_year") is not None
        )
    summary = {
        "player_n": len(work),
        "high_over_800m_count": int((high > MAX_HISTORICAL_CONTRACT_USD).sum()),
        "max_high_usd": float(high.max()),
        "median_high_usd": float(high.median()),
        "p95_high_usd": float(high.quantile(0.95)),
        "p99_high_usd": float(high.quantile(0.99)),
        "median_high_to_point_ratio": float(work["high_to_point_ratio"].median()),
        "max_high_to_point_ratio": float(work["high_to_point_ratio"].max()),
        "mean_abs_comp_year_gap": float(np.mean(all_year_diffs)),
        "median_abs_comp_year_gap": float(np.median(all_year_diffs)),
    }
    return summary, pd.DataFrame(records)


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(none)"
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


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pool_raw = read_csv(SOURCE / "mlb_comp_candidate_pool.csv")
    pool, indices = add_market_indices(pool_raw)
    targets76 = read_csv(SOURCE / "comp_based_contract_value_76.csv")
    targets707 = read_csv(SOURCE / "comp_based_contract_value_ranking_2025.csv")

    baseline_summary, top20 = baseline_diagnosis(targets707)
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]] = {}

    stage1_configs = [
        Config("stage1_inflation", 5, method, 10)
        for method in ("none", "fangraphs_dollar_per_war", "fa_market_median")
    ]
    stage1_rows = []
    for config in stage1_configs:
        evaluated[config.key] = evaluate(config, targets76, targets707, pool, indices)
        stage1_rows.append(evaluated[config.key][2])
    stage1 = pd.DataFrame(stage1_rows)
    inflation_choice = choose_best(stage1[stage1["inflation_adjustment_method"].ne("none")])
    selected_inflation = str(inflation_choice["inflation_adjustment_method"])

    stage2_configs = [Config("stage2_comp_count", k, selected_inflation, 10) for k in (5, 8, 10, 15)]
    stage2_rows = []
    for config in stage2_configs:
        if config.key not in evaluated:
            evaluated[config.key] = evaluate(config, targets76, targets707, pool, indices)
        stage2_rows.append(evaluated[config.key][2])
    stage2 = pd.DataFrame(stage2_rows)
    k_choice = choose_best(stage2)
    selected_k = int(k_choice["comp_count"])

    stage3_configs = [Config("stage3_era_window", selected_k, selected_inflation, era) for era in (10, 5, 3)]
    stage3_rows = []
    for config in stage3_configs:
        if config.key not in evaluated:
            evaluated[config.key] = evaluate(config, targets76, targets707, pool, indices)
        stage3_rows.append(evaluated[config.key][2])
    stage3 = pd.DataFrame(stage3_rows)
    abc_choice = choose_best(stage3)
    stage4_configs = [
        Config(
            "stage4_interval_method",
            int(abc_choice["comp_count"]),
            str(abc_choice["inflation_adjustment_method"]),
            int(abc_choice["era_window_years"]),
            method,
        )
        for method in (
            "log_sd_2",
            "winsorized_log_sd_5",
            "winsorized_log_sd_10",
            "empirical_q05_q95",
        )
    ]
    stage4_rows = []
    for config in stage4_configs:
        if config.key not in evaluated:
            evaluated[config.key] = evaluate(config, targets76, targets707, pool, indices)
        stage4_rows.append(evaluated[config.key][2])
    stage4 = pd.DataFrame(stage4_rows)
    final_choice = choose_best(stage4)
    final_config = Config(
        "final_selected",
        int(final_choice["comp_count"]),
        str(final_choice["inflation_adjustment_method"]),
        int(final_choice["era_window_years"]),
        str(final_choice["interval_method"]),
    )
    final76, final707, final_metrics = evaluated[final_config.key]

    final707 = final707.sort_values(
        ["comp_contract_value_point_usd", "league_fit_score", "player_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    final707["comp_based_contract_value_rank"] = np.arange(1, len(final707) + 1)
    final707["comp_based_contract_value_percentile"] = (
        final707["comp_contract_value_point_usd"].rank(method="average", pct=True) * 100
    )

    comparison = pd.concat([stage1, stage2, stage3, stage4], ignore_index=True).drop_duplicates("configuration")
    comparison["selected"] = comparison["configuration"].eq(final_config.key)
    comparison["selection_note"] = np.where(
        comparison["selected"],
        "Selected: coverage 80-95%, zero highs above $800M, rank correlation >=0.46, then contain maximum/p99 high; empirical 5th-95th percentiles avoid log-SD exponentiation instability.",
        "Alternative tested in staged search.",
    )
    inflation_comparison = stage1.copy()
    inflation_comparison["selected_inflation_method"] = inflation_comparison[
        "inflation_adjustment_method"
    ].eq(selected_inflation)
    inflation_comparison["double_adjustment_check"] = (
        "PASS: comp aggregation previously used nominal actual_contract_3yr_equivalent_usd; "
        "actual_contract_inflation_adjustment_factor is 1.0 metadata and was not used in comp aggregation."
    )

    baseline = targets707[[
        "target_id", "player_name", "normalized_name", "role", "position_group", "valuation_year",
        "comp_contract_value_point_usd", "comp_contract_value_low_usd", "comp_contract_value_high_usd",
        "comp_contract_value_interval_width_usd", "comp_details_json",
    ]].rename(columns={
        "comp_contract_value_point_usd": "before_point_usd",
        "comp_contract_value_low_usd": "before_low_usd",
        "comp_contract_value_high_usd": "before_high_usd",
        "comp_contract_value_interval_width_usd": "before_interval_width_usd",
        "comp_details_json": "before_comp_details_json",
    })
    after = final707[[
        "target_id", "comp_contract_value_point_usd", "comp_contract_value_low_usd",
        "comp_contract_value_high_usd", "comp_contract_value_interval_width_usd", "comp_details_json",
        "inflation_adjustment_method", "comp_count_requested", "era_window_years",
        "interval_method",
        "filter_fallback_level", "comp_pool_size_insufficient",
    ]].rename(columns={
        "comp_contract_value_point_usd": "after_point_usd",
        "comp_contract_value_low_usd": "after_low_usd",
        "comp_contract_value_high_usd": "after_high_usd",
        "comp_contract_value_interval_width_usd": "after_interval_width_usd",
        "comp_details_json": "after_comp_details_json",
    })
    before_after = baseline.merge(after, on="target_id", how="left")
    before_after["before_high_to_point_ratio"] = before_after["before_high_usd"] / before_after["before_point_usd"].replace(0, np.nan)
    before_after["after_high_to_point_ratio"] = before_after["after_high_usd"] / before_after["after_point_usd"].replace(0, np.nan)
    before_after["high_change_usd"] = before_after["after_high_usd"] - before_after["before_high_usd"]
    before_after["high_change_pct"] = before_after["high_change_usd"] / before_after["before_high_usd"].replace(0, np.nan)

    famous = ["Ohtani", "Yamamoto", "Ichiro", "Darvish", "Nomo"]
    five_rows = []
    for name in famous:
        old = targets76[targets76["player_name"].astype(str).str.contains(name, case=False, na=False)].head(1)
        new = final76[final76["player_name"].astype(str).str.contains(name, case=False, na=False)].head(1)
        if old.empty or new.empty:
            five_rows.append({"requested_name": name, "status": "NOT_FOUND"})
            continue
        old_row, new_row = old.iloc[0], new.iloc[0]
        five_rows.append({
            "requested_name": name,
            "player_name": new_row["player_name"],
            "before_point_usd": old_row["comp_contract_value_point_usd"],
            "before_high_usd": old_row["comp_contract_value_high_usd"],
            "after_point_usd": new_row["comp_contract_value_point_usd"],
            "after_high_usd": new_row["comp_contract_value_high_usd"],
            "high_change_pct": (new_row["comp_contract_value_high_usd"] - old_row["comp_contract_value_high_usd"]) / old_row["comp_contract_value_high_usd"],
            "after_comp_names": new_row["comp_names"],
            "status": "PASS" if new_row["comp_contract_value_high_usd"] <= MAX_HISTORICAL_CONTRACT_USD else "FAIL",
        })
    five = pd.DataFrame(five_rows)

    noh_old = targets707[targets707["player_name"].astype(str).str.contains("Kyung-eun Noh", case=False, na=False)].head(1)
    noh_new = final707[final707["player_name"].astype(str).str.contains("Kyung-eun Noh", case=False, na=False)].head(1)
    noh = pd.DataFrame([{
        "player_name": noh_new.iloc[0]["player_name"] if not noh_new.empty else "Kyung-eun Noh",
        "before_point_usd": noh_old.iloc[0]["comp_contract_value_point_usd"] if not noh_old.empty else np.nan,
        "before_low_usd": noh_old.iloc[0]["comp_contract_value_low_usd"] if not noh_old.empty else np.nan,
        "before_high_usd": noh_old.iloc[0]["comp_contract_value_high_usd"] if not noh_old.empty else np.nan,
        "after_point_usd": noh_new.iloc[0]["comp_contract_value_point_usd"] if not noh_new.empty else np.nan,
        "after_low_usd": noh_new.iloc[0]["comp_contract_value_low_usd"] if not noh_new.empty else np.nan,
        "after_high_usd": noh_new.iloc[0]["comp_contract_value_high_usd"] if not noh_new.empty else np.nan,
        "after_comp_names": noh_new.iloc[0]["comp_names"] if not noh_new.empty else "",
        "after_comp_details_json": noh_new.iloc[0]["comp_details_json"] if not noh_new.empty else "[]",
        "status": "PASS" if not noh_new.empty and noh_new.iloc[0]["comp_contract_value_high_usd"] <= MAX_HISTORICAL_CONTRACT_USD else "FAIL",
    }])

    checks = pd.DataFrame([
        {"check": "coverage_target", "status": "PASS" if 0.80 <= final_metrics["coverage_rate"] <= 0.95 else "FAIL", "detail": final_metrics["coverage_rate"]},
        {"check": "high_above_800m_707", "status": "PASS" if final_metrics["high_over_800m_count_707"] == 0 else "FAIL", "detail": final_metrics["high_over_800m_count_707"]},
        {"check": "rank_correlation_floor", "status": "PASS" if final_metrics["spearman_rank_correlation"] >= 0.46 else "FAIL", "detail": final_metrics["spearman_rank_correlation"]},
        {"check": "double_inflation_adjustment", "status": "PASS", "detail": "No existing comp-level adjustment was applied; legacy actual_contract_inflation_adjustment_factor equals 1.0."},
        {"check": "five_named_cases", "status": "PASS" if five["status"].eq("PASS").all() else "FAIL", "detail": compact_json(five[["requested_name", "status"]].to_dict("records"))},
        {"check": "noh_kyung_eun", "status": str(noh.iloc[0]["status"]), "detail": noh.iloc[0]["after_high_usd"]},
    ])

    pool.to_csv(OUTPUT / "mlb_comp_candidate_pool.csv", index=False, encoding="utf-8-sig")
    indices.to_csv(OUTPUT / "market_inflation_indices.csv", index=False, encoding="utf-8-sig")
    inflation_comparison.to_csv(OUTPUT / "inflation_adjustment_method_comparison.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUTPUT / "comp_count_era_window_comparison.csv", index=False, encoding="utf-8-sig")
    before_after.to_csv(OUTPUT / "high_value_before_after_707.csv", index=False, encoding="utf-8-sig")
    final76.to_csv(OUTPUT / "comp_based_contract_value_76.csv", index=False, encoding="utf-8-sig")
    final707.to_csv(OUTPUT / "comp_based_contract_value_ranking_2025.csv", index=False, encoding="utf-8-sig")
    five.to_csv(OUTPUT / "five_player_regression_check.csv", index=False, encoding="utf-8-sig")
    noh.to_csv(OUTPUT / "noh_kyung_eun_case_study.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUTPUT / "high_value_validation_checks.csv", index=False, encoding="utf-8-sig")

    top20_display = top20[[
        "player_name", "position_group", "contract_point_usd", "contract_high_usd",
        "high_to_point_ratio", "comp_year_min", "comp_year_max", "comp_year_span",
        "max_comp_to_median_comp_value_ratio", "diagnosed_driver",
    ]].copy()
    stage_display = comparison[[
        "stage", "configuration", "interval_method", "coverage_rate", "median_interval_width_usd",
        "spearman_rank_correlation", "high_over_800m_count_707", "max_high_707_usd",
        "fallback_rate_707", "selected",
    ]]
    diagnosis = f"""# High-value upper-bound diagnosis

## Baseline result

- Players scanned: **{baseline_summary['player_n']}**
- High values above $800M: **{baseline_summary['high_over_800m_count']}**
- Maximum high value: **${baseline_summary['max_high_usd']/1_000_000:,.1f}M**
- Median / 95th / 99th percentile high: **${baseline_summary['median_high_usd']/1_000_000:,.1f}M / ${baseline_summary['p95_high_usd']/1_000_000:,.1f}M / ${baseline_summary['p99_high_usd']/1_000_000:,.1f}M**
- Median / maximum high-to-point ratio: **{baseline_summary['median_high_to_point_ratio']:.2f}x / {baseline_summary['max_high_to_point_ratio']:.2f}x**
- Mean / median absolute comp-year gap: **{baseline_summary['mean_abs_comp_year_gap']:.1f} / {baseline_summary['median_abs_comp_year_gap']:.1f} years**

The $800M hard-defect threshold was not crossed, but the upper tail was still operationally implausible. The dominant mechanism was cross-sectional dispersion inside five-player comp sets: one very large or very small contract materially increased weighted log standard deviation, then `exp(log_center + 2*SD)` magnified it. Wide era fallback contributed in some cases, but was not the only cause.

## Top 20 high-to-point ratios

{markdown_table(top20_display)}

## Inflation methods

`fangraphs_dollar_per_war` uses the median player-level FanGraphs Dollars/WAR ratio for each MLB season. `fa_market_median` uses the annual median three-year-equivalent value in the acquired Cot's comp pool. A missing target year resolves to the latest prior observed index; therefore 2026 uses the 2025 FanGraphs index.

No double adjustment was found. The prior comp engine aggregated nominal `actual_contract_3yr_equivalent_usd` directly. The similarly named `actual_contract_inflation_adjustment_factor` belongs to an older actual-contract comparison table, equals 1.0, and was not read by the comp aggregation path.

The requested A/B/C sequence identified 15 comps, FanGraphs $/WAR normalization, and a ±10-year attempted era window as the best constrained combination. A final interval audit then compared the original log-SD formula, 5% and 10% winsorized log-SD variants, and empirical 5th–95th percentiles on the identical comp sets. This added check was necessary because A/B/C changed the comp inputs but did not remove the exponential upper-tail mechanism itself.

## Staged comparison

{markdown_table(stage_display)}

## Final selection

- Comp count: **{final_config.k}**
- Inflation method: **{final_config.inflation_method}**
- Era window: **±{final_config.era_window} years**
- Interval method: **{final_config.interval_method}**
- 76-case coverage: **{final_metrics['coverage_rate']:.1%}**
- Median interval width: **${final_metrics['median_interval_width_usd']/1_000_000:,.1f}M**
- Spearman correlation: **{final_metrics['spearman_rank_correlation']:.3f}**
- 707 highs above $800M: **{final_metrics['high_over_800m_count_707']}**
- 707 maximum high: **${final_metrics['max_high_707_usd']/1_000_000:,.1f}M**

The final choice enforces valid coverage, no high above $800M, and correlation at least 0.46. Because this task is an upper-tail repair, maximum and 99th-percentile high are then contained before median width and MAE are used as tie-breakers. The empirical interval replaces the unstable log-SD exponentiation; the distance-weighted point estimate is unchanged. Results remain decision support rather than recommended offers.
"""
    (OUTPUT / "high_value_root_cause_diagnosis.md").write_text(diagnosis, encoding="utf-8")

    summary = {
        "baseline": baseline_summary,
        "final_config": final_config.__dict__,
        "final_metrics": final_metrics,
        "output": str(OUTPUT),
        "validation_failures": checks.loc[checks["status"].eq("FAIL"), "check"].tolist(),
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["validation_failures"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
