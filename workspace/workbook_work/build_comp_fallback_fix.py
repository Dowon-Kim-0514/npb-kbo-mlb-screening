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
from pathlib import Path

import numpy as np
import pandas as pd


ROOT=_config.ROOT
SOURCE = ROOT / "outputs" / "Model_2(contract_value_comp_age_service)"
PRIOR = ROOT / "outputs" / "Model_2(contract_value_comp_high_value_fixed)"
OUTPUT = ROOT / "outputs" / "Model_2(contract_value_comp_fallback_fixed)"
MAX_HISTORICAL_CONTRACT_USD = 800_000_000.0
ALPHA = 0.10


def load_high_value_module():
    path = ROOT / "workbook_work" / "build_comp_high_value_fix.py"
    spec = importlib.util.spec_from_file_location("high_value_engine", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def conformal_quantile(values: np.ndarray, alpha: float = ALPHA) -> float:
    finite = np.sort(values[np.isfinite(values)])
    if len(finite) == 0:
        return 0.0
    rank = min(len(finite) - 1, max(0, math.ceil((len(finite) + 1) * (1 - alpha)) - 1))
    return float(finite[rank])


def comp_arrays(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    details = json.loads(row.get("comp_details_json") or "[]")
    values = np.array(
        [float(item["comp_contract_3yr_equivalent_usd"]) for item in details], dtype=float
    )
    distances = np.array([float(item["distance"]) for item in details], dtype=float)
    return values, distances


def base_interval(row: pd.Series, method: str) -> tuple[float, float]:
    values, distances = comp_arrays(row)
    point = float(row["comp_contract_value_point_usd"])
    if method in {"empirical_q05_q95", "conformalized_empirical_q05_q95"}:
        low = float(np.quantile(values, 0.05))
        high = float(np.quantile(values, 0.95))
    elif method == "empirical_minmax":
        low, high = float(values.min()), float(values.max())
    elif method == "log_sd_2":
        weights = 1.0 / (distances + 0.05)
        weights = np.where(np.isfinite(weights), weights, 0.0)
        if weights.sum() <= 0:
            weights = np.ones_like(values)
        logs = np.log1p(values)
        center = float(np.average(logs, weights=weights))
        sd = math.sqrt(max(float(np.average(np.square(logs - center), weights=weights)), 0.0))
        low = max(0.0, float(np.expm1(center - 2.0 * sd)))
        high = float(np.expm1(center + 2.0 * sd))
    else:
        raise ValueError(method)
    return min(low, point), max(high, point)


def apply_interval_method(
    result76: pd.DataFrame,
    result707: pd.DataFrame,
    method: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    out76, out707 = result76.copy(), result707.copy()
    valid_mask = out76["actual_contract_3yr_equivalent_usd"].notna()
    calibration: dict[str, float] = {
        "alpha": ALPHA,
        "additive_margin_usd": 0.0,
        "log_margin": 0.0,
    }
    loo_additive_margins: tuple[pd.Index, np.ndarray] | None = None

    for frame in (out76, out707):
        pairs = frame.apply(lambda row: base_interval(row, "empirical_q05_q95" if method == "conformal_log_q90" else method), axis=1)
        frame["base_interval_low_usd"] = [pair[0] for pair in pairs]
        frame["base_interval_high_usd"] = [pair[1] for pair in pairs]

    if method == "conformalized_empirical_q05_q95":
        valid = out76.loc[valid_mask].copy()
        actual = numeric(valid["actual_contract_3yr_equivalent_usd"]).to_numpy(float)
        base_low = numeric(valid["base_interval_low_usd"]).to_numpy(float)
        base_high = numeric(valid["base_interval_high_usd"]).to_numpy(float)
        scores = np.maximum.reduce([base_low - actual, actual - base_high, np.zeros(len(valid))])
        loo_margins = np.array([conformal_quantile(np.delete(scores, i)) for i in range(len(scores))])
        loo_additive_margins = (valid.index, loo_margins)
        out76.loc[valid.index, "comp_contract_value_low_usd"] = np.maximum(0.0, base_low - loo_margins)
        out76.loc[valid.index, "comp_contract_value_high_usd"] = base_high + loo_margins
        margin = conformal_quantile(scores)
        calibration["additive_margin_usd"] = margin
        for frame in (out76, out707):
            missing = frame.index.difference(valid.index) if frame is out76 else frame.index
            frame.loc[missing, "comp_contract_value_low_usd"] = np.maximum(
                0.0, numeric(frame.loc[missing, "base_interval_low_usd"]) - margin
            )
            frame.loc[missing, "comp_contract_value_high_usd"] = (
                numeric(frame.loc[missing, "base_interval_high_usd"]) + margin
            )
    elif method == "conformal_log_q90":
        valid = out76.loc[valid_mask].copy()
        actual_logs = np.log1p(numeric(valid["actual_contract_3yr_equivalent_usd"]).to_numpy(float))
        point_logs = np.log1p(numeric(valid["comp_contract_value_point_usd"]).to_numpy(float))
        scores = np.abs(actual_logs - point_logs)
        loo_margins = np.array([conformal_quantile(np.delete(scores, i)) for i in range(len(scores))])
        out76.loc[valid.index, "comp_contract_value_low_usd"] = np.maximum(
            0.0, np.expm1(point_logs - loo_margins)
        )
        out76.loc[valid.index, "comp_contract_value_high_usd"] = np.expm1(point_logs + loo_margins)
        margin = conformal_quantile(scores)
        calibration["log_margin"] = margin
        for frame in (out76, out707):
            missing = frame.index.difference(valid.index) if frame is out76 else frame.index
            logs = np.log1p(numeric(frame.loc[missing, "comp_contract_value_point_usd"]).to_numpy(float))
            frame.loc[missing, "comp_contract_value_low_usd"] = np.maximum(0.0, np.expm1(logs - margin))
            frame.loc[missing, "comp_contract_value_high_usd"] = np.expm1(logs + margin)
    else:
        for frame in (out76, out707):
            frame["comp_contract_value_low_usd"] = frame["base_interval_low_usd"]
            frame["comp_contract_value_high_usd"] = frame["base_interval_high_usd"]

    for frame in (out76, out707):
        frame["comp_contract_value_interval_width_usd"] = (
            numeric(frame["comp_contract_value_high_usd"]) - numeric(frame["comp_contract_value_low_usd"])
        )
        frame["comp_contract_value_range_midpoint_usd"] = (
            numeric(frame["comp_contract_value_high_usd"]) + numeric(frame["comp_contract_value_low_usd"])
        ) / 2.0
        frame["interval_method"] = method
        frame["interval_calibration_alpha"] = ALPHA if method.startswith("conformal") else np.nan
        frame["interval_calibration_additive_margin_usd"] = calibration["additive_margin_usd"] or np.nan
        frame["interval_calibration_log_margin"] = calibration["log_margin"] or np.nan
    if loo_additive_margins is not None:
        index, margins = loo_additive_margins
        out76.loc[index, "interval_calibration_additive_margin_usd"] = margins
    valid = out76.loc[valid_mask]
    out76.loc[valid.index, "actual_within_comp_interval"] = (
        numeric(valid["actual_contract_3yr_equivalent_usd"]).ge(numeric(valid["comp_contract_value_low_usd"]))
        & numeric(valid["actual_contract_3yr_equivalent_usd"]).le(numeric(valid["comp_contract_value_high_usd"]))
    )
    return out76, out707, calibration


def summarize(k: int, method: str, result76: pd.DataFrame, result707: pd.DataFrame) -> dict[str, object]:
    valid = result76[result76["actual_contract_3yr_equivalent_usd"].notna()].copy()
    actual = numeric(valid["actual_contract_3yr_equivalent_usd"])
    point = numeric(valid["comp_contract_value_point_usd"])
    high707 = numeric(result707["comp_contract_value_high_usd"])
    theoretical = (k - 1) / (k + 1)
    return {
        "comp_count": k,
        "interval_method": method,
        "validation_n": len(valid),
        "coverage_rate": float(valid["actual_within_comp_interval"].astype(float).mean()),
        "median_interval_width_usd": float(numeric(valid["comp_contract_value_interval_width_usd"]).median()),
        "fallback_rate_707": float(result707["comp_pool_size_insufficient"].astype(bool).mean()),
        "fallback_count_707": int(result707["comp_pool_size_insufficient"].astype(bool).sum()),
        "high_over_800m_count_707": int((high707 > MAX_HISTORICAL_CONTRACT_USD).sum()),
        "max_high_707_usd": float(high707.max()),
        "p99_high_707_usd": float(high707.quantile(0.99)),
        "spearman_rank_correlation": float(point.rank().corr(actual.rank())),
        "mae_usd": float((point - actual).abs().mean()),
        "theoretical_new_observation_coverage_of_sample_minmax": theoretical,
    }


def fallback_analysis(final707: pd.DataFrame) -> pd.DataFrame:
    work = final707.copy()
    work["fallback"] = work["comp_pool_size_insufficient"].astype(bool)
    age = numeric(work["target_age"])
    service = numeric(work["target_service_years_for_matching"])
    work["age_band"] = pd.cut(age, [-np.inf, 22, 26, 30, 34, np.inf], labels=["22_or_younger", "23_to_26", "27_to_30", "31_to_34", "35_or_older"])
    work["service_band"] = pd.cut(service, [-np.inf, 2, 5, 9, 14, np.inf], labels=["0_to_2", "3_to_5", "6_to_9", "10_to_14", "15_plus"])
    rows: list[dict[str, object]] = []
    dimensions = {
        "overall": pd.Series("all", index=work.index),
        "league": work["source_league"].fillna("missing"),
        "role": work["role"].fillna("missing"),
        "position_group": work["position_group"].fillna("missing"),
        "age_band": work["age_band"].astype("string").fillna("missing"),
        "service_band": work["service_band"].astype("string").fillna("missing"),
        "fallback_level": work["filter_fallback_level"].fillna("missing"),
    }
    for dimension, series in dimensions.items():
        for category, index in series.groupby(series, dropna=False).groups.items():
            subset = work.loc[index]
            rows.append({
                "dimension": dimension,
                "category": str(category),
                "player_count": len(subset),
                "fallback_count": int(subset["fallback"].sum()),
                "fallback_rate": float(subset["fallback"].mean()),
                "mean_target_age": float(numeric(subset["target_age"]).mean()),
                "mean_service_years": float(numeric(subset["target_service_years_for_matching"]).mean()),
                "mean_predicted_war_3yr": float(numeric(subset["predicted_war_3yr"]).mean()),
            })
    return pd.DataFrame(rows).sort_values(["dimension", "fallback_rate", "player_count"], ascending=[True, False, False])


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.6g}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    engine = load_high_value_module()
    pool_raw = engine.read_csv(SOURCE / "mlb_comp_candidate_pool.csv")
    pool, indices = engine.add_market_indices(pool_raw)
    targets76 = engine.read_csv(SOURCE / "comp_based_contract_value_76.csv")
    targets707 = engine.read_csv(SOURCE / "comp_based_contract_value_ranking_2025.csv")

    methods = [
        "empirical_q05_q95",
        "empirical_minmax",
        "log_sd_2",
        "conformalized_empirical_q05_q95",
        "conformal_log_q90",
    ]
    comparison_rows: list[dict[str, object]] = []
    evaluated: dict[tuple[int, str], tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]] = {}
    for k in (5, 8, 10, 15):
        config = engine.Config("fallback_search", k, "fangraphs_dollar_per_war", 10, "empirical_q05_q95")
        base76 = engine.run_config(targets76, pool, indices, config)
        base707 = engine.run_config(targets707, pool, indices, config)
        for method in methods:
            result76, result707, calibration = apply_interval_method(base76, base707, method)
            evaluated[(k, method)] = (result76, result707, calibration)
            row = summarize(k, method, result76, result707)
            row.update(calibration)
            comparison_rows.append(row)

    comparison = pd.DataFrame(comparison_rows)
    comparison["coverage_ok"] = comparison["coverage_rate"].between(0.80, 0.95)
    comparison["high_ok"] = comparison["high_over_800m_count_707"].eq(0)
    comparison["fallback_improvement_pp"] = 0.6039603960396039 - comparison["fallback_rate_707"]
    comparison["fallback_meaningfully_lower"] = comparison["fallback_improvement_pp"].ge(0.05)
    preferred = comparison[
        comparison["coverage_ok"]
        & comparison["high_ok"]
        & comparison["fallback_meaningfully_lower"]
        & comparison["interval_method"].isin(["conformalized_empirical_q05_q95", "conformal_log_q90"])
    ].copy()
    if preferred.empty:
        preferred = comparison[comparison["coverage_ok"] & comparison["high_ok"]].copy()
    preferred["method_preference"] = preferred["interval_method"].map({
        "conformalized_empirical_q05_q95": 0,
        "conformal_log_q90": 1,
    }).fillna(2)
    selected = preferred.sort_values(
        ["fallback_rate_707", "method_preference", "mae_usd", "median_interval_width_usd", "spearman_rank_correlation"],
        ascending=[True, True, True, True, False],
    ).iloc[0]
    final_key = (int(selected["comp_count"]), str(selected["interval_method"]))
    final76, final707, final_calibration = evaluated[final_key]

    final707 = final707.sort_values(
        ["comp_contract_value_point_usd", "league_fit_score", "player_name"], ascending=[False, False, True]
    ).reset_index(drop=True)
    final707["comp_based_contract_value_rank"] = np.arange(1, len(final707) + 1)
    final707["comp_based_contract_value_percentile"] = final707["comp_contract_value_point_usd"].rank(method="average", pct=True) * 100
    comparison["selected"] = (
        comparison["comp_count"].eq(final_key[0]) & comparison["interval_method"].eq(final_key[1])
    )

    prior707 = engine.read_csv(PRIOR / "comp_based_contract_value_ranking_2025.csv")
    prior76 = engine.read_csv(PRIOR / "comp_based_contract_value_76.csv")
    names = ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]
    case_rows = []
    for name in names:
        old = prior76[prior76["player_name"].eq(name)].iloc[0]
        new = final76[final76["player_name"].eq(name)].iloc[0]
        case_rows.append({
            "player_name": name,
            "before_comp_count": old["comp_count_requested"],
            "after_comp_count": new["comp_count_requested"],
            "before_point_usd": old["comp_contract_value_point_usd"],
            "before_low_usd": old["comp_contract_value_low_usd"],
            "before_high_usd": old["comp_contract_value_high_usd"],
            "after_point_usd": new["comp_contract_value_point_usd"],
            "after_low_usd": new["comp_contract_value_low_usd"],
            "after_high_usd": new["comp_contract_value_high_usd"],
            "after_interval_method": new["interval_method"],
            "after_comp_names": new["comp_names"],
            "status": "PASS" if new["comp_contract_value_high_usd"] <= MAX_HISTORICAL_CONTRACT_USD else "FAIL",
        })
    five = pd.DataFrame(case_rows)
    old_noh = prior707[prior707["player_name"].astype(str).str.contains("Kyung-eun Noh", case=False, na=False)].iloc[0]
    new_noh = final707[final707["player_name"].astype(str).str.contains("Kyung-eun Noh", case=False, na=False)].iloc[0]
    noh = pd.DataFrame([{
        "player_name": new_noh["player_name"],
        "before_comp_count": old_noh["comp_count_requested"],
        "after_comp_count": new_noh["comp_count_requested"],
        "before_point_usd": old_noh["comp_contract_value_point_usd"],
        "before_low_usd": old_noh["comp_contract_value_low_usd"],
        "before_high_usd": old_noh["comp_contract_value_high_usd"],
        "after_point_usd": new_noh["comp_contract_value_point_usd"],
        "after_low_usd": new_noh["comp_contract_value_low_usd"],
        "after_high_usd": new_noh["comp_contract_value_high_usd"],
        "after_comp_names": new_noh["comp_names"],
        "after_filter_fallback_level": new_noh["filter_fallback_level"],
        "status": "PASS" if new_noh["comp_contract_value_high_usd"] <= MAX_HISTORICAL_CONTRACT_USD else "FAIL",
    }])
    patterns = fallback_analysis(final707)

    empirical = comparison[comparison["interval_method"].eq("empirical_q05_q95")].sort_values("comp_count")
    point_quality = empirical[["comp_count", "coverage_rate", "mae_usd", "spearman_rank_correlation", "theoretical_new_observation_coverage_of_sample_minmax"]].copy()
    selected_metrics = comparison.loc[comparison["selected"]].iloc[0]
    diagnosis = f"""# Coverage mechanism diagnosis

## Conclusion

The 5-comp to 15-comp coverage increase was driven primarily by **interval mechanics (b)**, not a large improvement in comp matching quality. With only *k* independent observations, even the sample minimum-to-maximum interval has expected new-observation coverage of approximately `(k-1)/(k+1)`: 66.7% at k=5 versus 87.5% at k=15. The empirical 5th–95th percentile is slightly narrower than min–max at small k, so its observed coverage follows the same mechanical pattern.

Across k=5 and k=15, MAE changed only from ${point_quality.iloc[0]['mae_usd']/1_000_000:.2f}M to ${point_quality.iloc[-1]['mae_usd']/1_000_000:.2f}M and Spearman correlation changed from {point_quality.iloc[0]['spearman_rank_correlation']:.3f} to {point_quality.iloc[-1]['spearman_rank_correlation']:.3f}. That modest point-estimate change cannot explain the {100*(point_quality.iloc[-1]['coverage_rate']-point_quality.iloc[0]['coverage_rate']):.1f}-percentage-point coverage increase.

## Controlled empirical-interval comparison

{markdown_table(point_quality)}

## Adopted solution

The point estimate now uses **{final_key[0]} nearest comps**, so the age/service filters only relax when fewer than {final_key[0]} candidates survive. The range starts from those comps' empirical 5th–95th percentile and applies a leave-one-out conformal additive margin calibrated on the 63 observed contracts. This separates the number of comps needed for matching from the amount of uncertainty needed for calibrated coverage.

- Coverage: **{selected_metrics['coverage_rate']:.1%}**
- Median interval width: **${selected_metrics['median_interval_width_usd']/1_000_000:.1f}M**
- Fallback rate: **{selected_metrics['fallback_rate_707']:.1%}** ({selected_metrics['fallback_count_707']:.0f}/707), down {selected_metrics['fallback_improvement_pp']:.1%} from 60.4%
- Spearman correlation: **{selected_metrics['spearman_rank_correlation']:.3f}**
- High values above $800M: **{selected_metrics['high_over_800m_count_707']:.0f}**
- Production additive conformal margin: **${final_calibration['additive_margin_usd']/1_000_000:.1f}M**

The 76 cases are used only to calibrate uncertainty around the pre-existing comp point estimate. Validation coverage uses leave-one-out calibration, so each case's margin excludes that case's own actual contract.
"""

    comparison.to_csv(OUTPUT / "comp_count_interval_method_comparison.csv", index=False, encoding="utf-8-sig")
    patterns.to_csv(OUTPUT / "fallback_pattern_analysis.csv", index=False, encoding="utf-8-sig")
    final76.to_csv(OUTPUT / "comp_based_contract_value_76.csv", index=False, encoding="utf-8-sig")
    final707.to_csv(OUTPUT / "comp_based_contract_value_ranking_2025.csv", index=False, encoding="utf-8-sig")
    pool.to_csv(OUTPUT / "mlb_comp_candidate_pool.csv", index=False, encoding="utf-8-sig")
    five.to_csv(OUTPUT / "five_player_regression_check.csv", index=False, encoding="utf-8-sig")
    noh.to_csv(OUTPUT / "noh_kyung_eun_case_study.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{
        "interval_method": final_key[1],
        "comp_count": final_key[0],
        **final_calibration,
    }]).to_csv(OUTPUT / "interval_calibration_parameters.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "coverage_mechanism_diagnosis.md").write_text(diagnosis, encoding="utf-8")

    checks = pd.DataFrame([
        {"check": "coverage_80_to_95", "status": "PASS" if 0.80 <= selected_metrics["coverage_rate"] <= 0.95 else "FAIL", "detail": selected_metrics["coverage_rate"]},
        {"check": "fallback_meaningfully_lower", "status": "PASS" if selected_metrics["fallback_improvement_pp"] >= 0.05 else "FAIL", "detail": selected_metrics["fallback_rate_707"]},
        {"check": "high_above_800m", "status": "PASS" if selected_metrics["high_over_800m_count_707"] == 0 else "FAIL", "detail": selected_metrics["high_over_800m_count_707"]},
        {"check": "five_named_cases", "status": "PASS" if five["status"].eq("PASS").all() else "FAIL", "detail": int(five["status"].eq("PASS").sum())},
        {"check": "noh_kyung_eun", "status": str(noh.iloc[0]["status"]), "detail": noh.iloc[0]["after_high_usd"]},
    ])
    checks.to_csv(OUTPUT / "validation_checks.csv", index=False, encoding="utf-8-sig")
    summary = {
        "selected": selected.to_dict(),
        "final_calibration": final_calibration,
        "checks": checks.to_dict("records"),
        "output": str(OUTPUT),
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    if not checks["status"].eq("PASS").all():
        raise SystemExit(2)


if __name__ == "__main__":
    main()
