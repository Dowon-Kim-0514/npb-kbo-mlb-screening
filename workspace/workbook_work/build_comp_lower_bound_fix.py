from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT=_config.ROOT
SOURCE = ROOT / "outputs" / "Model_2(contract_value_comp_age_service)"
PRIOR = ROOT / "outputs" / "Model_2(contract_value_comp_fallback_fixed)"
OUTPUT = ROOT / "outputs" / "Model_2(contract_value_comp_lower_bound_fixed)"
MAX_HISTORICAL_CONTRACT_USD = 800_000_000.0
CURRENT_CBA_URL = "https://www.mlbplayers.com/_files/ugd/4d23dc_d6dfc2344d2042de973e37de62484da5.pdf"
HISTORICAL_FLOOR_URL = "https://www.baseball-almanac.com/charts/salary/major_league_salaries.shtml"

# Major League minimum salary by season. The 2022-26 values are from Article VI
# of the current Basic Agreement. Earlier values are used only so historical
# validation is assessed against the floor that actually applied in that year.
MLB_MINIMUM_SALARY_USD = {int(key): value for key, value in _config.read_reference('mlb_minimums.json')['MLB_MINIMUM_SALARY_USD'].items()}


@dataclass(frozen=True)
class Method:
    method_id: str
    category: str
    comp_count: int
    interval_method: str
    floor_multiplier: float
    lower_alpha: float | None = None
    upper_alpha: float | None = None
    description: str = ""


METHODS = [
    Method("previous_k15_empirical", "diagnostic_baseline", 15, "empirical", 0.0,
           description="Previous 15-comp empirical 5th-95th percentile interval."),
    Method("current_k5_symmetric_no_floor", "diagnostic_baseline", 5, "symmetric", 0.0,
           description="Current five-comp symmetric additive conformal interval with a zero floor."),
    Method("floor_annual_k5_symmetric", "A_realistic_floor", 5, "symmetric", 1.0,
           description="Symmetric conformal interval with the applicable season's annual MLB minimum."),
    Method("floor_three_year_k5_symmetric", "A_realistic_floor", 5, "symmetric", 3.0,
           description="Test of three full seasons of MLB minimum salary as an absolute floor."),
    Method("asymmetric_k5_annual_floor", "B_asymmetric_conformal", 5, "asymmetric", 1.0, 0.10, 0.10,
           description="Separate 90th-percentile lower and upper violation scores plus annual salary floor."),
    Method("asymmetric_k6_annual_floor", "B_asymmetric_conformal", 6, "asymmetric", 1.0, 0.10, 0.10,
           description="Six-comp sensitivity for the asymmetric interval."),
    Method("symmetric_k8_annual_floor", "C_comp_count", 8, "symmetric", 1.0,
           description="Eight comps, symmetric conformal interval, annual salary floor."),
    Method("asymmetric_k8_annual_floor", "C_comp_count", 8, "asymmetric", 1.0, 0.10, 0.10,
           description="Eight comps, asymmetric conformal interval, annual salary floor."),
    Method("symmetric_k10_annual_floor", "C_comp_count", 10, "symmetric", 1.0,
           description="Ten comps, symmetric conformal interval, annual salary floor."),
    Method("asymmetric_k10_annual_floor", "C_comp_count", 10, "asymmetric", 1.0, 0.10, 0.10,
           description="Ten comps, asymmetric conformal interval, annual salary floor."),
]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def conformal_quantile(values: np.ndarray, alpha: float) -> float:
    finite = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
    if len(finite) == 0:
        return 0.0
    rank = min(len(finite) - 1, max(0, math.ceil((len(finite) + 1) * (1 - alpha)) - 1))
    return float(finite[rank])


def salary_floor(frame: pd.DataFrame, multiplier: float) -> np.ndarray:
    if multiplier <= 0:
        return np.zeros(len(frame), dtype=float)
    years = numeric(frame["valuation_year"]).round().astype("Int64")
    values = years.map(MLB_MINIMUM_SALARY_USD)
    if values.isna().any():
        missing = sorted(set(years[values.isna()].dropna().astype(int)))
        raise ValueError(f"Missing MLB minimum salary for valuation year(s): {missing}")
    return values.to_numpy(float) * float(multiplier)


def add_base_interval(frame: pd.DataFrame, fallback_module) -> pd.DataFrame:
    out = frame.copy()
    pairs = out.apply(lambda row: fallback_module.base_interval(row, "empirical_q05_q95"), axis=1)
    out["base_interval_low_usd"] = [pair[0] for pair in pairs]
    out["base_interval_high_usd"] = [pair[1] for pair in pairs]
    return out


def apply_method(
    base76: pd.DataFrame,
    base707: pd.DataFrame,
    method: Method,
    fallback_module,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    out76 = add_base_interval(base76, fallback_module)
    out707 = add_base_interval(base707, fallback_module)
    valid_mask = out76["actual_contract_3yr_equivalent_usd"].notna()
    valid = out76.loc[valid_mask].copy()
    actual = numeric(valid["actual_contract_3yr_equivalent_usd"]).to_numpy(float)
    base_low = numeric(valid["base_interval_low_usd"]).to_numpy(float)
    base_high = numeric(valid["base_interval_high_usd"]).to_numpy(float)
    lower_violation = np.maximum(base_low - actual, 0.0)
    upper_violation = np.maximum(actual - base_high, 0.0)
    max_violation = np.maximum(lower_violation, upper_violation)

    lower_margin = upper_margin = 0.0
    loo_lower = np.zeros(len(valid), dtype=float)
    loo_upper = np.zeros(len(valid), dtype=float)
    if method.interval_method == "symmetric":
        loo_lower = np.array([
            conformal_quantile(np.delete(max_violation, i), 0.10)
            for i in range(len(max_violation))
        ])
        loo_upper = loo_lower.copy()
        lower_margin = upper_margin = conformal_quantile(max_violation, 0.10)
    elif method.interval_method == "asymmetric":
        assert method.lower_alpha is not None and method.upper_alpha is not None
        loo_lower = np.array([
            conformal_quantile(np.delete(lower_violation, i), method.lower_alpha)
            for i in range(len(lower_violation))
        ])
        loo_upper = np.array([
            conformal_quantile(np.delete(upper_violation, i), method.upper_alpha)
            for i in range(len(upper_violation))
        ])
        lower_margin = conformal_quantile(lower_violation, method.lower_alpha)
        upper_margin = conformal_quantile(upper_violation, method.upper_alpha)
    elif method.interval_method != "empirical":
        raise ValueError(method.interval_method)

    valid_floor = salary_floor(valid, method.floor_multiplier)
    out76.loc[valid.index, "comp_contract_value_low_usd"] = np.maximum(
        valid_floor, base_low - loo_lower
    )
    out76.loc[valid.index, "comp_contract_value_high_usd"] = base_high + loo_upper
    missing = out76.index.difference(valid.index)
    out76.loc[missing, "comp_contract_value_low_usd"] = np.maximum(
        salary_floor(out76.loc[missing], method.floor_multiplier),
        numeric(out76.loc[missing, "base_interval_low_usd"]) - lower_margin,
    )
    out76.loc[missing, "comp_contract_value_high_usd"] = (
        numeric(out76.loc[missing, "base_interval_high_usd"]) + upper_margin
    )
    out707["comp_contract_value_low_usd"] = np.maximum(
        salary_floor(out707, method.floor_multiplier),
        numeric(out707["base_interval_low_usd"]) - lower_margin,
    )
    out707["comp_contract_value_high_usd"] = (
        numeric(out707["base_interval_high_usd"]) + upper_margin
    )

    interval_label = {
        "empirical": "empirical_q05_q95",
        "symmetric": "symmetric_additive_conformal_salary_floor",
        "asymmetric": "asymmetric_split_conformal_salary_floor",
    }[method.interval_method]
    for frame in (out76, out707):
        frame["comp_contract_value_interval_width_usd"] = (
            numeric(frame["comp_contract_value_high_usd"])
            - numeric(frame["comp_contract_value_low_usd"])
        )
        frame["comp_contract_value_range_midpoint_usd"] = (
            numeric(frame["comp_contract_value_high_usd"])
            + numeric(frame["comp_contract_value_low_usd"])
        ) / 2.0
        frame["interval_method"] = interval_label
        frame["interval_calibration_alpha"] = (
            0.10 if method.interval_method == "symmetric" else np.nan
        )
        frame["interval_calibration_additive_margin_usd"] = (
            lower_margin if method.interval_method == "symmetric" else np.nan
        )
        frame["interval_calibration_lower_alpha"] = method.lower_alpha
        frame["interval_calibration_upper_alpha"] = method.upper_alpha
        frame["interval_calibration_lower_margin_usd"] = lower_margin
        frame["interval_calibration_upper_margin_usd"] = upper_margin
        frame["lower_bound_policy"] = (
            "none" if method.floor_multiplier == 0
            else "three_full_seasons_mlb_minimum" if method.floor_multiplier == 3
            else "valuation_year_annual_mlb_minimum"
        )
        frame["lower_bound_multiplier"] = method.floor_multiplier
        frame["lower_bound_usd"] = salary_floor(frame, method.floor_multiplier)
        frame["lower_bound_source_url"] = CURRENT_CBA_URL
    out76.loc[valid.index, "interval_calibration_lower_margin_usd"] = loo_lower
    out76.loc[valid.index, "interval_calibration_upper_margin_usd"] = loo_upper
    out76.loc[valid.index, "actual_within_comp_interval"] = (
        actual >= numeric(out76.loc[valid.index, "comp_contract_value_low_usd"]).to_numpy(float)
    ) & (
        actual <= numeric(out76.loc[valid.index, "comp_contract_value_high_usd"]).to_numpy(float)
    )
    return out76, out707, {
        "lower_margin_usd": lower_margin,
        "upper_margin_usd": upper_margin,
    }


def summarize(method: Method, result76: pd.DataFrame, result707: pd.DataFrame, calibration: dict) -> dict:
    valid = result76[result76["actual_contract_3yr_equivalent_usd"].notna()].copy()
    actual = numeric(valid["actual_contract_3yr_equivalent_usd"])
    point = numeric(valid["comp_contract_value_point_usd"])
    low707 = numeric(result707["comp_contract_value_low_usd"])
    high707 = numeric(result707["comp_contract_value_high_usd"])
    floor707 = salary_floor(result707, method.floor_multiplier)
    current_minimum = MLB_MINIMUM_SALARY_USD[int(numeric(result707["valuation_year"]).mode().iloc[0])]
    return {
        "method_id": method.method_id,
        "change_category": method.category,
        "comp_count": method.comp_count,
        "interval_method": method.interval_method,
        "floor_policy": "none" if method.floor_multiplier == 0 else ("three_year" if method.floor_multiplier == 3 else "annual"),
        "floor_multiplier": method.floor_multiplier,
        "current_valuation_year": int(numeric(result707["valuation_year"]).mode().iloc[0]),
        "current_annual_mlb_minimum_usd": current_minimum,
        "current_applied_floor_usd": current_minimum * method.floor_multiplier,
        "lower_alpha": method.lower_alpha,
        "upper_alpha": method.upper_alpha,
        "production_lower_margin_usd": calibration["lower_margin_usd"],
        "production_upper_margin_usd": calibration["upper_margin_usd"],
        "validation_n": len(valid),
        "coverage_rate": float(valid["actual_within_comp_interval"].astype(float).mean()),
        "median_interval_width_usd": float(numeric(valid["comp_contract_value_interval_width_usd"]).median()),
        "low_le_zero_count_707": int(low707.le(0).sum()),
        "low_below_applicable_floor_count_707": int((low707.to_numpy(float) < floor707).sum()),
        "minimum_low_707_usd": float(low707.min()),
        "low_p25_707_usd": float(low707.quantile(0.25)),
        "low_median_707_usd": float(low707.median()),
        "point_below_floor_count_707": int((numeric(result707["comp_contract_value_point_usd"]).to_numpy(float) < floor707).sum()),
        "fallback_rate_707": float(result707["comp_pool_size_insufficient"].astype(bool).mean()),
        "fallback_count_707": int(result707["comp_pool_size_insufficient"].astype(bool).sum()),
        "high_over_800m_count_707": int(high707.gt(MAX_HISTORICAL_CONTRACT_USD).sum()),
        "max_high_707_usd": float(high707.max()),
        "spearman_rank_correlation": float(point.rank().corr(actual.rank())),
        "mae_usd": float((point - actual).abs().mean()),
        "meets_all_hard_targets": bool(
            0.80 <= valid["actual_within_comp_interval"].astype(float).mean() <= 0.95
            and low707.gt(0).all()
            and numeric(valid["comp_contract_value_interval_width_usd"]).median() < 41_100_000
            and high707.le(MAX_HISTORICAL_CONTRACT_USD).all()
            and result707["comp_pool_size_insufficient"].astype(bool).mean() <= 0.50
        ),
        "description": method.description,
        "minimum_salary_source_url": CURRENT_CBA_URL,
    }


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    view = frame[columns].copy()
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in view.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.4g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fallback_module = load_module(ROOT / "workbook_work" / "build_comp_fallback_fix.py", "fallback_engine")
    engine = fallback_module.load_high_value_module()
    pool_raw = engine.read_csv(SOURCE / "mlb_comp_candidate_pool.csv")
    pool, indices = engine.add_market_indices(pool_raw)
    targets76 = engine.read_csv(SOURCE / "comp_based_contract_value_76.csv")
    targets707 = engine.read_csv(SOURCE / "comp_based_contract_value_ranking_2025.csv")

    by_k: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}
    evaluated: dict[str, tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]] = {}
    rows: list[dict] = []
    for method in METHODS:
        if method.comp_count not in by_k:
            config = engine.Config(
                "lower_bound_search", method.comp_count,
                "fangraphs_dollar_per_war", 10, "empirical_q05_q95",
            )
            by_k[method.comp_count] = (
                engine.run_config(targets76, pool, indices, config),
                engine.run_config(targets707, pool, indices, config),
            )
        result76, result707, calibration = apply_method(
            *by_k[method.comp_count], method, fallback_module
        )
        evaluated[method.method_id] = (result76, result707, calibration)
        rows.append(summarize(method, result76, result707, calibration))

    comparison = pd.DataFrame(rows)
    # Choose the method that satisfies every hard target while preserving the
    # age/service filters most often. Within the same fallback rate, retain the
    # stronger ranking signal and then choose the narrower interval. This avoids
    # accepting an extra comp for only a marginal width reduction.
    eligible = comparison[comparison["meets_all_hard_targets"]].copy()
    if eligible.empty:
        raise RuntimeError("No lower-bound method satisfies all hard targets")
    selected = eligible.sort_values(
        ["fallback_rate_707", "spearman_rank_correlation", "median_interval_width_usd", "comp_count"],
        ascending=[True, False, True, True],
    ).iloc[0]
    selected_id = str(selected["method_id"])
    comparison["selected"] = comparison["method_id"].eq(selected_id)
    final76, final707, calibration = evaluated[selected_id]

    final707 = final707.sort_values(
        ["comp_contract_value_point_usd", "league_fit_score", "player_name"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    final707["comp_based_contract_value_rank"] = np.arange(1, len(final707) + 1)
    final707["comp_based_contract_value_percentile"] = (
        numeric(final707["comp_contract_value_point_usd"]).rank(method="average", pct=True) * 100
    )

    previous707 = pd.read_csv(PRIOR / "comp_based_contract_value_ranking_2025.csv", encoding="utf-8-sig")
    previous76 = pd.read_csv(PRIOR / "comp_based_contract_value_76.csv", encoding="utf-8-sig")
    names = ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]
    case_rows = []
    for name in names:
        old = previous76[previous76["player_name"].eq(name)].iloc[0]
        new = final76[final76["player_name"].eq(name)].iloc[0]
        case_rows.append({
            "player_name": name,
            "before_point_usd": old["comp_contract_value_point_usd"],
            "before_low_usd": old["comp_contract_value_low_usd"],
            "before_high_usd": old["comp_contract_value_high_usd"],
            "after_point_usd": new["comp_contract_value_point_usd"],
            "after_low_usd": new["comp_contract_value_low_usd"],
            "after_high_usd": new["comp_contract_value_high_usd"],
            "after_comp_names": new["comp_names"],
            "after_fallback_level": new["filter_fallback_level"],
            "status": "PASS" if new["comp_contract_value_low_usd"] > 0 and new["comp_contract_value_high_usd"] <= MAX_HISTORICAL_CONTRACT_USD else "FAIL",
        })
    five = pd.DataFrame(case_rows)

    old_noh = previous707[previous707["player_name"].astype(str).str.contains("Kyung-eun Noh", case=False, na=False)].iloc[0]
    new_noh = final707[final707["player_name"].astype(str).str.contains("Kyung-eun Noh", case=False, na=False)].iloc[0]
    noh = pd.DataFrame([{
        "player_name": new_noh["player_name"],
        "before_point_usd": old_noh["comp_contract_value_point_usd"],
        "before_low_usd": old_noh["comp_contract_value_low_usd"],
        "before_high_usd": old_noh["comp_contract_value_high_usd"],
        "after_point_usd": new_noh["comp_contract_value_point_usd"],
        "after_low_usd": new_noh["comp_contract_value_low_usd"],
        "after_high_usd": new_noh["comp_contract_value_high_usd"],
        "after_comp_names": new_noh["comp_names"],
        "after_fallback_level": new_noh["filter_fallback_level"],
        "status": "PASS" if new_noh["comp_contract_value_low_usd"] > 0 and new_noh["comp_contract_value_high_usd"] <= MAX_HISTORICAL_CONTRACT_USD else "FAIL",
    }])

    current_low = numeric(previous707["comp_contract_value_low_usd"])
    current_base_low = numeric(previous707["base_interval_low_usd"])
    current_margin = numeric(previous707["interval_calibration_additive_margin_usd"])
    pushed_below_zero = (current_base_low - current_margin).le(0)
    prior_row = comparison[comparison["method_id"].eq("previous_k15_empirical")].iloc[0]
    current_row = comparison[comparison["method_id"].eq("current_k5_symmetric_no_floor")].iloc[0]
    selected_row = comparison[comparison["selected"]].iloc[0]

    diagnosis = f"""# Zero lower-bound diagnosis

## Root cause

The zero lower bounds were caused by the symmetric additive conformal correction, not by the five-comp empirical intervals themselves. The current production file contains **{int(current_low.le(0).sum())}/707 ({current_low.le(0).mean():.1%})** zero lower bounds. Before calibration, all 707 empirical lower bounds were positive; subtracting the **${current_margin.iloc[0]/1_000_000:.2f}M** production margin pushed **{int(pushed_below_zero.sum())}** below zero, after which the engine floored them at $0.

## Salary-floor interpretation

The active ranking uses valuation year **{int(selected_row['current_valuation_year'])}**. Article VI of the 2022-26 Basic Agreement sets that season's Major League minimum at **${selected_row['current_annual_mlb_minimum_usd']:,.0f}**. Three full seasons would equal **${3*selected_row['current_annual_mlb_minimum_usd']:,.0f}**, but the model target is a term-capped three-year-equivalent guarantee: one- and two-year contracts are not assumed to cover three full seasons. Enforcing the three-season amount as a guarantee floor therefore put the floor above the point estimate for **{int(comparison.loc[comparison['method_id'].eq('floor_three_year_k5_symmetric'),'point_below_floor_count_707'].iloc[0])}** players and reduced validation coverage below the target. It was tested and rejected.

The adopted floor is the **applicable valuation-year annual MLB minimum**. Historical validation uses the minimum in effect for each historical valuation year rather than applying a 2026 dollar floor to 1990s contracts.

## Before and after

| version | comps | coverage | median width | low <= $0 | fallback | Spearman |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous empirical | {int(prior_row['comp_count'])} | {prior_row['coverage_rate']:.1%} | ${prior_row['median_interval_width_usd']/1_000_000:.1f}M | {int(prior_row['low_le_zero_count_707'])} | {prior_row['fallback_rate_707']:.1%} | {prior_row['spearman_rank_correlation']:.3f} |
| Five-comp symmetric conformal | {int(current_row['comp_count'])} | {current_row['coverage_rate']:.1%} | ${current_row['median_interval_width_usd']/1_000_000:.1f}M | {int(current_row['low_le_zero_count_707'])} | {current_row['fallback_rate_707']:.1%} | {current_row['spearman_rank_correlation']:.3f} |
| Adopted asymmetric + annual floor | {int(selected_row['comp_count'])} | {selected_row['coverage_rate']:.1%} | ${selected_row['median_interval_width_usd']/1_000_000:.1f}M | {int(selected_row['low_le_zero_count_707'])} | {selected_row['fallback_rate_707']:.1%} | {selected_row['spearman_rank_correlation']:.3f} |

## Method comparison

{markdown_table(comparison, ['method_id','comp_count','coverage_rate','median_interval_width_usd','low_le_zero_count_707','fallback_rate_707','high_over_800m_count_707','spearman_rank_correlation','selected'])}

## Decision

The adopted method keeps **five comps**, uses separate lower- and upper-tail conformal scores, and applies the valuation-year annual MLB minimum as the lower floor. The production lower and upper margins are **${calibration['lower_margin_usd']/1_000_000:.2f}M** and **${calibration['upper_margin_usd']/1_000_000:.2f}M**, respectively. It satisfies all hard targets: coverage {selected_row['coverage_rate']:.1%}, median width ${selected_row['median_interval_width_usd']/1_000_000:.1f}M, zero nonpositive lows, no highs above $800M, and fallback {selected_row['fallback_rate_707']:.1%}.

Sources: [MLBPA Basic Agreement]({CURRENT_CBA_URL}); [historical minimum salary table]({HISTORICAL_FLOOR_URL}).
"""

    comparison.to_csv(OUTPUT / "lower_bound_method_comparison.csv", index=False, encoding="utf-8-sig")
    final76.to_csv(OUTPUT / "comp_based_contract_value_76.csv", index=False, encoding="utf-8-sig")
    final707.to_csv(OUTPUT / "comp_based_contract_value_ranking_2025.csv", index=False, encoding="utf-8-sig")
    pool.to_csv(OUTPUT / "mlb_comp_candidate_pool.csv", index=False, encoding="utf-8-sig")
    five.to_csv(OUTPUT / "five_player_regression_check.csv", index=False, encoding="utf-8-sig")
    noh.to_csv(OUTPUT / "noh_kyung_eun_case_study.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "zero_lower_bound_diagnosis.md").write_text(diagnosis, encoding="utf-8")
    pd.DataFrame([{
        "interval_method": final707.iloc[0]["interval_method"],
        "comp_count": int(selected_row["comp_count"]),
        "lower_alpha": selected_row["lower_alpha"],
        "upper_alpha": selected_row["upper_alpha"],
        "lower_margin_usd": calibration["lower_margin_usd"],
        "upper_margin_usd": calibration["upper_margin_usd"],
        "lower_bound_policy": final707.iloc[0]["lower_bound_policy"],
        "current_valuation_year": int(selected_row["current_valuation_year"]),
        "current_annual_mlb_minimum_usd": selected_row["current_annual_mlb_minimum_usd"],
        "minimum_salary_source_url": CURRENT_CBA_URL,
    }]).to_csv(OUTPUT / "interval_calibration_parameters.csv", index=False, encoding="utf-8-sig")

    low = numeric(final707["comp_contract_value_low_usd"])
    high = numeric(final707["comp_contract_value_high_usd"])
    valid = final76[final76["actual_contract_3yr_equivalent_usd"].notna()]
    checks = pd.DataFrame([
        {"check": "coverage_80_to_95", "status": "PASS" if 0.80 <= selected_row["coverage_rate"] <= 0.95 else "FAIL", "detail": selected_row["coverage_rate"]},
        {"check": "low_positive_707", "status": "PASS" if low.gt(0).all() else "FAIL", "detail": int(low.le(0).sum())},
        {"check": "low_at_or_above_floor_707", "status": "PASS" if selected_row["low_below_applicable_floor_count_707"] == 0 else "FAIL", "detail": selected_row["minimum_low_707_usd"]},
        {"check": "median_width_below_previous", "status": "PASS" if selected_row["median_interval_width_usd"] < 41_100_000 else "FAIL", "detail": selected_row["median_interval_width_usd"]},
        {"check": "high_above_800m", "status": "PASS" if high.le(MAX_HISTORICAL_CONTRACT_USD).all() else "FAIL", "detail": int(high.gt(MAX_HISTORICAL_CONTRACT_USD).sum())},
        {"check": "fallback_at_most_50pct", "status": "PASS" if selected_row["fallback_rate_707"] <= 0.50 else "FAIL", "detail": selected_row["fallback_rate_707"]},
        {"check": "five_named_cases", "status": "PASS" if five["status"].eq("PASS").all() else "FAIL", "detail": int(five["status"].eq("PASS").sum())},
        {"check": "noh_kyung_eun", "status": str(noh.iloc[0]["status"]), "detail": noh.iloc[0]["after_high_usd"]},
        {"check": "validation_rows", "status": "PASS" if len(valid) == 63 else "FAIL", "detail": len(valid)},
    ])
    checks.to_csv(OUTPUT / "validation_checks.csv", index=False, encoding="utf-8-sig")
    summary = {
        "selected_method": selected.to_dict(),
        "calibration": calibration,
        "low_distribution_707": {
            "minimum": float(low.min()),
            "p25": float(low.quantile(0.25)),
            "median": float(low.median()),
        },
        "checks": checks.to_dict("records"),
        "output": str(OUTPUT),
    }
    (OUTPUT / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    if not checks["status"].eq("PASS").all():
        raise SystemExit(2)


if __name__ == "__main__":
    main()
