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
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MPLCONFIGDIR", str(_config.PACKAGE / ".cache" / "codex_matplotlib_translation_v2"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import mannwhitneyu
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, HuberRegressor, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


WORKSPACE = Path(".")
BASEBALL = Path("external_input /Stats/2026 summer/project/Baseball _Data/codex")
BASELINE_OUTPUT = WORKSPACE / "outputs" / "translation_model_20260810"
BASELINE_DESKTOP = BASEBALL / "Model_1(translation_baseline) "
OUTPUT = WORKSPACE / "outputs" / "Model_1(translation_v2_full_search)"
FIGURES = OUTPUT / "figures"
MODELS = OUTPUT / "models"
MAPPING = BASEBALL / "Data_cleaning(mapping)" / "translation_model_training_pairs.csv"
CONFIRMED = BASEBALL / "Data_cleaning(mapping)" / "npb_kbo_to_mlb_confirmed.csv"
SEED = 20260812
RNG = np.random.default_rng(SEED)

sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE / "workbook_work"))
from pipeline.common import norm_name  # noqa: E402
import prepare_translation_model_data as prep  # noqa: E402


TARGETS = {
    "batter": ("target_wrc_plus_3yr", "target_war_3yr_cumulative"),
    "pitcher": ("target_fip_3yr", "target_war_3yr_cumulative"),
}
TARGET_LABELS = {
    "target_wrc_plus_3yr": "MLB first-3-year PA-weighted wRC+",
    "target_fip_3yr": "MLB first-3-year IP-weighted FIP",
    "target_war_3yr_cumulative": "MLB first-3-year cumulative WAR",
}
CURVES = ("linear", "quadratic", "piecewise", "knn_comp", "bayesian_partial_pooling")

EXPERIMENTS = [
    {"id": "baseline_none", "curve": "none", "missing": "none"},
    {"id": "linear_indicator", "curve": "linear", "missing": "missing_indicator"},
    {"id": "quadratic_indicator", "curve": "quadratic", "missing": "missing_indicator"},
    {"id": "piecewise_backcalc", "curve": "piecewise", "missing": "backcalc_flag"},
    {"id": "knn_posthoc", "curve": "knn_comp", "missing": "posthoc_multiplier"},
    {"id": "bayesian_posthoc", "curve": "bayesian_partial_pooling", "missing": "posthoc_multiplier"},
    {"id": "linear_complete_case", "curve": "linear", "missing": "complete_case_fallback"},
    {"id": "quadratic_backcalc", "curve": "quadratic", "missing": "backcalc_flag"},
    {"id": "piecewise_multiple_imputation", "curve": "piecewise", "missing": "multiple_imputation"},
    {"id": "bayesian_multiple_imputation", "curve": "bayesian_partial_pooling", "missing": "multiple_imputation"},
    {"id": "knn_indicator", "curve": "knn_comp", "missing": "missing_indicator"},
]

COMPLEXITY = {
    "baseline_none": 0,
    "linear_complete_case": 1,
    "linear_indicator": 2,
    "quadratic_indicator": 3,
    "quadratic_backcalc": 3,
    "piecewise_backcalc": 4,
    "knn_posthoc": 4,
    "bayesian_posthoc": 4,
    "knn_indicator": 5,
    "piecewise_multiple_imputation": 6,
    "bayesian_multiple_imputation": 6,
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_progress(section: str, status: str, message: str, started: float | None = None) -> None:
    path = OUTPUT / "progress_log.csv"
    row = pd.DataFrame([{
        "timestamp": now(),
        "section": section,
        "status": status,
        "elapsed_minutes": round((time.monotonic() - started) / 60, 2) if started else pd.NA,
        "message": message,
    }])
    if path.exists():
        old = pd.read_csv(path)
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(path, index=False, encoding="utf-8-sig")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def bool_value(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def baseline_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted(BASELINE_DESKTOP.rglob("*")):
        if path.is_file():
            rows.append({
                "relative_path": path.relative_to(BASELINE_DESKTOP).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256_before": sha256(path),
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "baseline_preservation_manifest_before.csv", index=False, encoding="utf-8-sig")
    return frame


def numeric(row: pd.Series, names: list[str]) -> float:
    return prep.first_numeric(row, names)


def build_transfer_frame(pairs: pd.DataFrame, origin: str) -> pd.DataFrame:
    _, peaks = prep.compute_age_curves()
    rows: list[dict[str, Any]] = []
    for _, pair in pairs.iterrows():
        league = str(pair.get("source_league_for_translation", pair.get("source_league", ""))).upper()
        mlb_role = str(pair.get("mlb_role", pair.get("asia_role", ""))).lower()
        role = "batting" if mlb_role == "batter" else "pitching"
        source_season_value = pair.get("last_asia_season_before_mlb", pair.get("last_npb_kbo_year_before_mlb"))
        anchor_value = pair.get("mlb_target_season_for_translation", pair.get("first_meaningful_mlb_year"))
        if pd.isna(source_season_value) or pd.isna(anchor_value) or league not in {"NPB", "KBO"}:
            continue
        source_season = int(float(source_season_value))
        anchor = int(float(anchor_value))
        source_norm = str(pair.get("source_normalized_name_for_translation", pair.get("normalized_name", "")))
        mlb_norm = str(pair.get("mlb_normalized_name", pair.get("normalized_name", "")))
        player_name = str(pair.get("player_name", pair.get("mlb_name", mlb_norm)))
        feature_row, audit = prep.create_feature_record(
            player_name, source_norm, league, role, source_season, peaks
        )
        if feature_row is None:
            continue
        actual_age = feature_row.get("source_age", np.nan)
        mlb_age_row, _, _ = prep.find_player_row("MLB", role, anchor, mlb_norm)
        mlb_anchor_age = prep.first_numeric(mlb_age_row, ["age", "Age"]) if mlb_age_row is not None else np.nan
        backcalc = mlb_anchor_age - (anchor - source_season) if np.isfinite(mlb_anchor_age) else np.nan
        target = prep.mlb_target_window(mlb_norm, role, anchor)
        feature_row.update(target)
        feature_row.update({
            "player_name": player_name,
            "mlb_normalized_name": mlb_norm,
            "mlb_role": mlb_role,
            "player_origin_type": origin,
            "source_age_actual": actual_age,
            "source_age_backcalc": backcalc,
            "source_age_actual_available": bool(np.isfinite(actual_age)),
            "source_age_backcalc_available": bool(np.isfinite(backcalc)),
            "source_age_method_v2": "actual_tiering_source" if np.isfinite(actual_age) else "missing_actual",
            "model_target_anchor_year": anchor,
            "asia_career_path": pair.get("asia_career_path"),
            "cross_asia_transfer": pair.get("cross_asia_transfer"),
            "source_match_method_v2": audit.get("source_match_method"),
        })
        feature_row["log_source_volume"] = np.log1p(
            feature_row.get("source_pa", np.nan) if role == "batting" else feature_row.get("source_ip", np.nan)
        )
        rows.append(feature_row)
    return pd.DataFrame(rows)


def build_training_and_candidates() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mapping = read_csv(MAPPING)
    domestic = build_transfer_frame(mapping, "domestic_developed")
    confirmed = read_csv(CONFIRMED)
    foreign_pairs = confirmed.loc[
        confirmed["player_origin_type"].eq("foreign_import_via_asia")
        & confirmed["has_meaningful_mlb_sample"].map(bool_value)
    ].copy()
    foreign = build_transfer_frame(foreign_pairs, "foreign_import_via_asia")

    candidates = read_csv(BASELINE_OUTPUT / "current_asia_2025_features.csv").copy()
    actual_ages = []
    for _, row in candidates.iterrows():
        league = str(row["source_league"]).upper()
        role = str(row["source_role"])
        role = "batting" if role == "batting" else "pitching"
        found, _, _ = prep.find_player_row(league, role, 2025, str(row["normalized_name"]))
        actual_ages.append(prep.first_numeric(found, ["age", "Age"]) if found is not None else np.nan)
    candidates["source_age_actual"] = actual_ages
    candidates["source_age_backcalc"] = np.nan
    candidates["source_age_actual_available"] = pd.Series(actual_ages).notna().to_numpy()
    candidates["source_age_backcalc_available"] = False
    candidates["source_age_method_v2"] = np.where(candidates["source_age_actual_available"], "actual_tiering_source", "missing_actual")
    candidates["mlb_role"] = candidates["source_role"].map({"batting": "batter", "pitching": "pitcher"})
    candidates["log_source_volume"] = np.where(
        candidates["mlb_role"].eq("batter"),
        np.log1p(pd.to_numeric(candidates.get("source_pa"), errors="coerce")),
        np.log1p(pd.to_numeric(candidates.get("source_ip"), errors="coerce")),
    )
    domestic.to_csv(OUTPUT / "model_input_training_v2.csv", index=False, encoding="utf-8-sig")
    foreign.to_csv(OUTPUT / "foreign_import_modeling_sample.csv", index=False, encoding="utf-8-sig")
    candidates.to_csv(OUTPUT / "current_asia_2025_features_v2.csv", index=False, encoding="utf-8-sig")
    return domestic, foreign, candidates


def npb_age_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for role in ("batting", "pitching"):
        for season in range(2019, 2026):
            frame = prep.load_season("NPB", role, season)
            if frame.empty:
                continue
            if role == "batting":
                volume_candidates = ["PA", "npb_intl_standard_PA", "npb1_dashboard_PA"]
                metric_candidates = ["npb_intl_advanced_wRC+", "npb1_dashboard_wRC+"]
                minimum = 50
            else:
                volume_candidates = ["IP_decimal", "IP", "npb_intl_advanced_IP"]
                metric_candidates = ["FIP_final", "NPB_MLB_formula_FIP", "npb_intl_advanced_FIP"]
                minimum = 20
            for _, row in frame.iterrows():
                age = numeric(row, ["age"])
                volume = numeric(row, volume_candidates)
                metric = numeric(row, metric_candidates)
                if not (np.isfinite(age) and np.isfinite(volume) and np.isfinite(metric)):
                    continue
                if not (18 <= age <= 45 and volume >= minimum):
                    continue
                rows.append({
                    "role": "batter" if role == "batting" else "pitcher",
                    "season": season,
                    "player_name": row["player_name"],
                    "normalized_name": row["_norm_name"],
                    "player_id": str(row.get("player_id", "")),
                    "age": float(age),
                    "volume": float(volume),
                    "metric": float(metric),
                })
    panel = pd.DataFrame(rows)
    panel["quality"] = np.nan
    for (role, season), group in panel.groupby(["role", "season"]):
        weights = group["volume"].to_numpy(float)
        mean_metric = np.average(group["metric"], weights=weights)
        if role == "batter":
            panel.loc[group.index, "quality"] = group["metric"] / mean_metric
        else:
            panel.loc[group.index, "quality"] = mean_metric / group["metric"].clip(lower=0.5)
    pair_rows = []
    for (role, player_id), group in panel.groupby(["role", "player_id"]):
        group = group.sort_values("season")
        lookup = {int(row.season): row for row in group.itertuples()}
        for season, current in lookup.items():
            nxt = lookup.get(season + 1)
            if nxt is None or current.quality <= 0 or nxt.quality <= 0:
                continue
            pair_rows.append({
                "role": role,
                "player_id": player_id,
                "player_name": current.player_name,
                "season": season,
                "age": current.age,
                "quality": current.quality,
                "next_quality": nxt.quality,
                "log_quality_change": float(np.clip(np.log(nxt.quality / current.quality), -0.5, 0.5)),
                "weight": float(min(current.volume, nxt.volume)),
            })
    pairs = pd.DataFrame(pair_rows)
    panel.to_csv(OUTPUT / "npb_age_curve_player_seasons.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(OUTPUT / "npb_age_curve_consecutive_pairs.csv", index=False, encoding="utf-8-sig")
    return panel, pairs


def constrained_parametric(group: pd.DataFrame, method: str) -> tuple[np.ndarray, int, float]:
    ages = group["age"].to_numpy(float)
    quality = group["quality"].to_numpy(float)
    weights = np.sqrt(group["volume"].to_numpy(float).clip(min=1))
    grid = np.arange(18, 46, dtype=float)
    best: tuple[float, np.ndarray, int] | None = None
    for peak in range(23, 32):
        if method == "linear":
            x = np.column_stack([np.ones(len(ages)), -np.abs(ages - peak)])
            xg = np.column_stack([np.ones(len(grid)), -np.abs(grid - peak)])
        elif method == "quadratic":
            x = np.column_stack([np.ones(len(ages)), -(ages - peak) ** 2])
            xg = np.column_stack([np.ones(len(grid)), -(grid - peak) ** 2])
        elif method == "piecewise":
            x = np.column_stack([np.ones(len(ages)), -np.maximum(peak - ages, 0), -np.maximum(ages - peak, 0)])
            xg = np.column_stack([np.ones(len(grid)), -np.maximum(peak - grid, 0), -np.maximum(grid - peak, 0)])
        else:
            raise KeyError(method)
        fit = lsq_linear(x * weights[:, None], quality * weights, bounds=(0, np.inf))
        pred = x @ fit.x
        sse = float(np.sum((weights * (quality - pred)) ** 2))
        grid_pred = xg @ fit.x
        if best is None or sse < best[0]:
            best = (sse, grid_pred, peak)
    assert best is not None
    raw = np.clip(best[1], 0.05, None)
    multiplier = np.clip(raw / raw.max(), 0.65, 1.0)
    return multiplier, best[2], best[0]


def knn_comp_curve(pairs: pd.DataFrame) -> tuple[np.ndarray, int, float]:
    grid = np.arange(18, 46)
    deltas = []
    k = min(45, max(15, int(np.sqrt(len(pairs)) * 2)))
    for age in grid[:-1]:
        distances = np.abs(pairs["age"].to_numpy(float) - age)
        idx = np.argsort(distances)[:k]
        w = pairs.iloc[idx]["weight"].to_numpy(float) / (1 + distances[idx])
        deltas.append(float(np.average(pairs.iloc[idx]["log_quality_change"], weights=w)))
    levels = np.ones(len(grid), dtype=float)
    anchor = np.where(grid == 27)[0][0]
    for index in range(anchor, len(grid) - 1):
        levels[index + 1] = levels[index] * math.exp(deltas[index])
    for index in range(anchor - 1, -1, -1):
        levels[index] = levels[index + 1] / math.exp(deltas[index])
    multiplier = np.clip(levels / levels.max(), 0.65, 1.0)
    peak = int(grid[np.argmax(multiplier)])
    roughness = float(np.mean(np.diff(multiplier, 2) ** 2))
    return multiplier, peak, roughness


def estimate_curves(panel: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    grid = np.arange(18, 46)
    curve_map: dict[tuple[str, str], np.ndarray] = {}
    diagnostics: dict[tuple[str, str], tuple[int, float]] = {}
    for role in ("batter", "pitcher"):
        group = panel.loc[panel["role"].eq(role)]
        for method in ("linear", "quadratic", "piecewise"):
            values, peak, fit_error = constrained_parametric(group, method)
            curve_map[(role, method)] = values
            diagnostics[(role, method)] = (peak, fit_error)
        values, peak, fit_error = knn_comp_curve(pairs.loc[pairs["role"].eq(role)])
        curve_map[(role, "knn_comp")] = values
        diagnostics[(role, "knn_comp")] = (peak, fit_error)

    pooled = panel.copy()
    pooled["quality"] = pooled.groupby(["role", "season"])["quality"].transform(lambda s: s / s.mean())
    pooled_values, pooled_peak, _ = constrained_parametric(pooled, "quadratic")
    for role in ("batter", "pitcher"):
        role_values = curve_map[(role, "quadratic")]
        n = int(panel["role"].eq(role).sum())
        shrink_weight = n / (n + 250)
        values = shrink_weight * role_values + (1 - shrink_weight) * pooled_values
        values = np.clip(values / values.max(), 0.65, 1.0)
        curve_map[(role, "bayesian_partial_pooling")] = values
        diagnostics[(role, "bayesian_partial_pooling")] = (int(grid[np.argmax(values)]), shrink_weight)

    bootstrap_sd: dict[tuple[str, str], float] = {}
    rng = np.random.default_rng(SEED)
    for role in ("batter", "pitcher"):
        role_panel = panel.loc[panel["role"].eq(role)].reset_index(drop=True)
        role_pairs = pairs.loc[pairs["role"].eq(role)].reset_index(drop=True)
        for method in CURVES:
            replicate_curves = []
            for _ in range(30):
                if method == "knn_comp":
                    sample = role_pairs.iloc[rng.integers(0, len(role_pairs), len(role_pairs))]
                    vals, _, _ = knn_comp_curve(sample)
                elif method == "bayesian_partial_pooling":
                    sample = role_panel.iloc[rng.integers(0, len(role_panel), len(role_panel))]
                    role_vals, _, _ = constrained_parametric(sample, "quadratic")
                    weight = len(sample) / (len(sample) + 250)
                    vals = weight * role_vals + (1 - weight) * pooled_values
                    vals = np.clip(vals / vals.max(), 0.65, 1.0)
                else:
                    sample = role_panel.iloc[rng.integers(0, len(role_panel), len(role_panel))]
                    vals, _, _ = constrained_parametric(sample, method)
                replicate_curves.append(vals)
            bootstrap_sd[(role, method)] = float(np.mean(np.std(np.vstack(replicate_curves), axis=0)))

    rows = []
    for (role, method), values in curve_map.items():
        peak, fit_stat = diagnostics[(role, method)]
        for age, value in zip(grid, values):
            rows.append({
                "role": role,
                "method": method,
                "age": age,
                "age_multiplier": value,
                "selected_peak_age": peak,
                "fit_or_shrinkage_stat": fit_stat,
                "bootstrap_mean_curve_sd": bootstrap_sd[(role, method)],
                "player_season_n": int(panel["role"].eq(role).sum()),
                "consecutive_pair_n": int(pairs["role"].eq(role).sum()),
            })
    curves = pd.DataFrame(rows)
    curves.to_csv(OUTPUT / "age_adjustment_curves.csv", index=False, encoding="utf-8-sig")
    plot_age_curves(curves)
    return curves


def plot_age_curves(curves: pd.DataFrame) -> None:
    colors = {
        "linear": "#2563EB",
        "quadratic": "#DC2626",
        "piecewise": "#059669",
        "knn_comp": "#D97706",
        "bayesian_partial_pooling": "#7C3AED",
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=True)
    for ax, role in zip(axes, ("batter", "pitcher")):
        for method in CURVES:
            group = curves.loc[curves["role"].eq(role) & curves["method"].eq(method)]
            ax.plot(group["age"], group["age_multiplier"], label=method.replace("_", " "), color=colors[method], linewidth=2)
        ax.axhline(1, color="#64748B", linewidth=0.8, linestyle="--")
        ax.set_title(role.title())
        ax.set_xlabel("Age")
        ax.set_xlim(18, 45)
        ax.set_ylim(0.63, 1.02)
        ax.grid(color="#E2E8F0", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Relative age multiplier (peak = 1.0)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("NPB age-adjustment candidates — 2019–2025 actual ages")
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.savefig(FIGURES / "age_adjustment_candidates.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def curve_lookup(curves: pd.DataFrame, role: str, method: str, age: float) -> float:
    if not np.isfinite(age) or method == "none":
        return 1.0
    group = curves.loc[curves["role"].eq(role) & curves["method"].eq(method)].sort_values("age")
    return float(np.interp(age, group["age"], group["age_multiplier"], left=group.iloc[0]["age_multiplier"], right=group.iloc[-1]["age_multiplier"]))


def augment_age(frame: pd.DataFrame, curves: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["age_missing_indicator"] = (~pd.to_numeric(out["source_age_actual"], errors="coerce").notna()).astype(float)
    out["age_estimated_flag"] = (
        out["age_missing_indicator"].eq(1) & pd.to_numeric(out["source_age_backcalc"], errors="coerce").notna()
    ).astype(float)
    out["age_best"] = pd.to_numeric(out["source_age_actual"], errors="coerce").combine_first(pd.to_numeric(out["source_age_backcalc"], errors="coerce"))
    quantiles: dict[str, np.ndarray] = {}
    for role in ("batter", "pitcher"):
        quantiles[role] = panel.loc[panel["role"].eq(role), "age"].quantile([0.15, 0.325, 0.5, 0.675, 0.85]).to_numpy(float)
    for method in CURVES:
        actual_factors = []
        best_factors = []
        for _, row in out.iterrows():
            role = str(row["mlb_role"])
            actual_factors.append(curve_lookup(curves, role, method, float(row["source_age_actual"]) if pd.notna(row["source_age_actual"]) else np.nan))
            best_factors.append(curve_lookup(curves, role, method, float(row["age_best"]) if pd.notna(row["age_best"]) else np.nan))
        out[f"age_factor_{method}_actual"] = actual_factors
        out[f"age_factor_{method}_best"] = best_factors
        for imp_index in range(5):
            factors = []
            for _, row in out.iterrows():
                role = str(row["mlb_role"])
                age = row["source_age_actual"]
                if pd.isna(age):
                    age = quantiles[role][imp_index]
                factors.append(curve_lookup(curves, role, method, float(age)))
            out[f"age_factor_{method}_imp{imp_index+1}"] = factors
    return out


def base_features(role: str, target: str, layer: str) -> list[str]:
    if role == "batter":
        sets = {
            "Baseline": ["source_tier_raw"],
            "Process": ["source_avg", "source_iso", "source_k_pct", "source_bb_pct", "source_babip", "log_source_volume"],
            "Adjusted": ["source_z_contact", "source_z_power", "source_z_discipline", "source_z_baserunning", "league_kbo_indicator"],
            "Combined": ["source_z_contact", "source_z_power", "source_z_discipline", "source_z_baserunning", "league_kbo_indicator", "source_recent_ops_slope", "log_source_volume"],
        }
    else:
        baseline = ["source_formula_fip"] if target == "target_fip_3yr" else ["source_tier_raw"]
        sets = {
            "Baseline": baseline,
            "Process": ["source_formula_fip", "source_k_pct", "source_bb_pct", "source_hr_pct", "log_source_volume", "source_starter_rate"],
            "Adjusted": ["source_z_k", "source_z_bb", "source_z_hr", "source_z_ip", "league_kbo_indicator"],
            "Combined": ["source_z_k", "source_z_bb", "source_z_hr", "source_z_ip", "league_kbo_indicator", "source_starter_rate", "source_recent_kbb_slope", "log_source_volume"],
        }
    return sets[layer]


def design_columns(config: dict[str, str], role: str, target: str, layer: str, imputation: int | None = None) -> list[str]:
    features = base_features(role, target, layer).copy()
    method = config["curve"]
    strategy = config["missing"]
    if method == "none" or strategy == "posthoc_multiplier":
        return features
    if strategy == "missing_indicator":
        features += [f"age_factor_{method}_actual", "age_missing_indicator"]
    elif strategy == "backcalc_flag":
        features += [f"age_factor_{method}_best", "age_estimated_flag", "age_missing_indicator"]
    elif strategy == "complete_case_fallback":
        features += [f"age_factor_{method}_actual"]
    elif strategy == "multiple_imputation":
        features += [f"age_factor_{method}_imp{imputation or 1}", "age_missing_indicator"]
    return features


def estimator(model_name: str, seed: int) -> Pipeline:
    if model_name == "OLS":
        model = LinearRegression()
    elif model_name == "Ridge":
        model = RidgeCV(alphas=np.array([0.1, 1.0, 10.0, 100.0]))
    elif model_name == "Huber":
        model = HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=1000)
    elif model_name == "ElasticNet":
        model = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=[0.001, 0.01, 0.1, 1.0], cv=3, max_iter=20000, random_state=seed)
    else:
        raise KeyError(model_name)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def posthoc_adjust(values: np.ndarray, factors: np.ndarray, target: str, y_train: pd.Series) -> np.ndarray:
    sd = float(y_train.std(ddof=1))
    loss = 1 - factors
    direction = 1.0 if target == "target_fip_3yr" else -1.0
    return values + direction * loss * sd


@dataclass
class EvalResult:
    prediction: pd.Series
    mae: float
    rmse: float
    r2: float
    mae_se: float


def evaluate(
    frame: pd.DataFrame,
    role: str,
    target: str,
    config: dict[str, str],
    layer: str,
    model_name: str,
    scheme: str,
) -> EvalResult:
    data = frame.loc[frame["mlb_role"].eq(role) & frame[target].notna()].copy()
    y = data[target].astype(float)
    splitter = KFold(5, shuffle=True, random_state=SEED) if scheme == "5fold" else LeaveOneOut()
    pred = pd.Series(np.nan, index=data.index, dtype=float)
    for fold, (train_pos, test_pos) in enumerate(splitter.split(data), start=1):
        train_idx, test_idx = data.index[train_pos], data.index[test_pos]
        strategy = config["missing"]
        if strategy == "multiple_imputation":
            fold_predictions = []
            for imp in range(1, 6):
                features = design_columns(config, role, target, layer, imp)
                est = estimator(model_name, SEED + fold + imp)
                est.fit(data.loc[train_idx, features], y.loc[train_idx])
                fold_predictions.append(est.predict(data.loc[test_idx, features]))
            values = np.mean(fold_predictions, axis=0)
        elif strategy == "complete_case_fallback":
            age_col = f"age_factor_{config['curve']}_actual"
            with_age = train_idx[data.loc[train_idx, "source_age_actual"].notna()]
            test_has_age = data.loc[test_idx, "source_age_actual"].notna().to_numpy()
            base = base_features(role, target, layer)
            base_est = estimator(model_name, SEED + fold)
            base_est.fit(data.loc[train_idx, base], y.loc[train_idx])
            values = base_est.predict(data.loc[test_idx, base])
            if len(with_age) >= max(5, len(base) + 2) and test_has_age.any():
                features = base + [age_col]
                age_est = estimator(model_name, SEED + fold + 100)
                age_est.fit(data.loc[with_age, features], y.loc[with_age])
                values[test_has_age] = age_est.predict(data.loc[test_idx[test_has_age], features])
        else:
            features = design_columns(config, role, target, layer)
            est = estimator(model_name, SEED + fold)
            est.fit(data.loc[train_idx, features], y.loc[train_idx])
            values = est.predict(data.loc[test_idx, features])
            if strategy == "posthoc_multiplier":
                factors = data.loc[test_idx, f"age_factor_{config['curve']}_actual"].to_numpy(float)
                values = posthoc_adjust(values, factors, target, y.loc[train_idx])
        pred.loc[test_idx] = values
    errors = (y - pred).abs()
    return EvalResult(
        prediction=pred,
        mae=float(mean_absolute_error(y, pred)),
        rmse=float(np.sqrt(mean_squared_error(y, pred))),
        r2=float(r2_score(y, pred)),
        mae_se=float(errors.std(ddof=1) / np.sqrt(len(errors))),
    )


def evaluate_experiments(training: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[Any, ...], EvalResult]]:
    records = []
    cache: dict[tuple[Any, ...], EvalResult] = {}
    total = len(EXPERIMENTS) * 4 * 4 * 2
    completed = 0
    for config in EXPERIMENTS:
        for role in ("batter", "pitcher"):
            for target in TARGETS[role]:
                baseline_reference = None
                for layer in ("Baseline", "Process", "Adjusted", "Combined"):
                    for model_name in ("OLS", "Ridge"):
                        results = {}
                        for scheme in ("5fold", "loocv"):
                            result = evaluate(training, role, target, config, layer, model_name, scheme)
                            results[scheme] = result
                            cache[(config["id"], role, target, layer, model_name, scheme)] = result
                        if config["id"] == "baseline_none" and layer == "Baseline" and model_name == "OLS":
                            baseline_reference = results["loocv"].mae
                        records.append({
                            "experiment_id": config["id"],
                            "age_curve": config["curve"],
                            "missing_age_strategy": config["missing"],
                            "role": role,
                            "target": target,
                            "target_label": TARGET_LABELS[target],
                            "layer": layer,
                            "model": model_name,
                            "n": int(training.loc[training["mlb_role"].eq(role) & training[target].notna()].shape[0]),
                            "feature_count": len(design_columns(config, role, target, layer)),
                            "features": " | ".join(design_columns(config, role, target, layer)),
                            "mae_5fold": results["5fold"].mae,
                            "rmse_5fold": results["5fold"].rmse,
                            "r2_5fold": results["5fold"].r2,
                            "mae_se_5fold": results["5fold"].mae_se,
                            "mae_loocv": results["loocv"].mae,
                            "rmse_loocv": results["loocv"].rmse,
                            "r2_loocv": results["loocv"].r2,
                            "mae_se_loocv": results["loocv"].mae_se,
                            "complexity_rank": COMPLEXITY[config["id"]] + (0 if model_name == "OLS" else 1) + (0 if layer == "Baseline" else 1),
                        })
                        completed += 1
                        if completed % 30 == 0:
                            print(f"model search {completed}/{total}", flush=True)
    performance = pd.DataFrame(records)
    baseline = performance.loc[
        performance["experiment_id"].eq("baseline_none")
        & performance["layer"].eq("Baseline")
        & performance["model"].eq("OLS"),
        ["role", "target", "mae_loocv"],
    ].rename(columns={"mae_loocv": "baseline_mae_loocv"})
    performance = performance.merge(baseline, on=["role", "target"], how="left")
    performance["mae_improvement_vs_baseline_loocv"] = performance["baseline_mae_loocv"] - performance["mae_loocv"]
    performance["improvement_pct_vs_baseline"] = performance["mae_improvement_vs_baseline_loocv"] / performance["baseline_mae_loocv"]
    performance["beats_baseline"] = performance["mae_loocv"] < performance["baseline_mae_loocv"]
    performance.to_csv(OUTPUT / "translation_model_v2_full_comparison.csv", index=False, encoding="utf-8-sig")
    return performance, cache


def select_models(performance: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for role in ("batter", "pitcher"):
        for target in TARGETS[role]:
            group = performance.loc[performance["role"].eq(role) & performance["target"].eq(target)].copy()
            best = group.loc[group["mae_loocv"].idxmin()]
            threshold = best["mae_loocv"] + best["mae_se_loocv"]
            eligible = group.loc[group["mae_loocv"].le(threshold)].sort_values(["complexity_rank", "mae_loocv", "mae_5fold"])
            chosen = eligible.iloc[0].to_dict()
            chosen.update({
                "raw_best_experiment": best["experiment_id"],
                "raw_best_mae_loocv": best["mae_loocv"],
                "one_se_threshold": threshold,
                "selection_rule": "lowest-complexity configuration within one SE of minimum nested-LOOCV MAE",
                "baseline_retained": chosen["experiment_id"] == "baseline_none" and chosen["layer"] == "Baseline" and chosen["model"] == "OLS",
            })
            selected.append(chosen)
    frame = pd.DataFrame(selected)
    frame.to_csv(OUTPUT / "final_model_selection_v2.csv", index=False, encoding="utf-8-sig")
    return frame


def curve_comparison(curves: pd.DataFrame, performance: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role in ("batter", "pitcher"):
        for method in CURVES:
            curve = curves.loc[curves["role"].eq(role) & curves["method"].eq(method)].sort_values("age")
            peak = int(curve.loc[curve["age_multiplier"].idxmax(), "age"])
            values = dict(zip(curve["age"].astype(int), curve["age_multiplier"]))
            left = curve.loc[curve["age"].le(peak), "age_multiplier"].to_numpy()
            right = curve.loc[curve["age"].ge(peak), "age_multiplier"].to_numpy()
            violations = int((np.diff(left) < -1e-6).sum() + (np.diff(right) > 1e-6).sum())
            perf = performance.loc[performance["age_curve"].eq(method) & performance["role"].eq(role)]
            best = perf.loc[perf["mae_loocv"].idxmin()]
            rows.append({
                "age_curve": method,
                "role": role,
                "peak_age": peak,
                "multiplier_age_20": values[20],
                "multiplier_age_25": values[25],
                "multiplier_age_30": values[30],
                "multiplier_age_35": values[35],
                "multiplier_age_40": values[40],
                "monotonicity_violations_from_peak": violations,
                "bootstrap_mean_curve_sd": curve["bootstrap_mean_curve_sd"].iloc[0],
                "player_season_n": int(curve["player_season_n"].iloc[0]),
                "consecutive_pair_n": int(curve["consecutive_pair_n"].iloc[0]),
                "best_translation_target": best["target"],
                "best_loocv_mae_observed": best["mae_loocv"],
                "best_improvement_pct_vs_baseline": best["improvement_pct_vs_baseline"],
                "plausible_shape": 23 <= peak <= 31 and violations <= 2,
                "interpretation": "shape-constrained parametric" if method in {"linear", "quadratic", "piecewise"} else "nonparametric consecutive-season comps" if method == "knn_comp" else "role curve shrunk toward pooled NPB prior",
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "age_adjustment_candidates_comparison.csv", index=False, encoding="utf-8-sig")
    return frame


def missing_strategy_comparison(performance: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    descriptions = {
        "complete_case_fallback": ("Fit age model only on actual-age rows; use same-layer baseline for missing-age tests.", "Avoids invented ages", "Very small age-model subset and unstable coefficients"),
        "missing_indicator": ("Use actual-age factor plus explicit missing indicator; missing factor defaults to neutral 1.0.", "Uses all rows and tells model age is unknown", "Indicator may learn era/cohort rather than age"),
        "backcalc_flag": ("Use actual age when present, otherwise MLB-anchor back-calculation with estimated-age flag.", "Maximizes age coverage", "Back-calculation can leak post-transfer availability and is not a raw source age"),
        "posthoc_multiplier": ("Keep model age-free; apply curve-based target-unit adjustment only where actual age exists.", "Separates aging assumption from translation fit", "Requires a target-scale conversion assumption"),
        "multiple_imputation": ("Fit five empirical-age imputations and average fold predictions.", "Propagates age uncertainty", "Computationally heavier; imputation model is weak with small data"),
    }
    rows = []
    for strategy, (method, pro, con) in descriptions.items():
        group = performance.loc[performance["missing_age_strategy"].eq(strategy)]
        best = group.loc[group["mae_loocv"].idxmin()]
        rows.append({
            "missing_age_strategy": strategy,
            "method": method,
            "advantage": pro,
            "limitation": con,
            "actual_age_rows_76": int(training["source_age_actual"].notna().sum()),
            "backcalc_available_rows_76": int(training["source_age_backcalc"].notna().sum()),
            "best_role": best["role"],
            "best_target": best["target"],
            "best_experiment_id": best["experiment_id"],
            "best_mae_loocv": best["mae_loocv"],
            "best_improvement_pct_vs_baseline": best["improvement_pct_vs_baseline"],
            "recommended_for_final_consideration": bool(best["improvement_pct_vs_baseline"] > 0),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "missing_age_strategy_comparison.csv", index=False, encoding="utf-8-sig")
    return frame


def permutation_pvalue(a: np.ndarray, b: np.ndarray, repeats: int = 5000) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    observed = abs(a.mean() - b.mean())
    combined = np.concatenate([a, b])
    rng = np.random.default_rng(SEED)
    count = 1
    for _ in range(repeats):
        shuffled = rng.permutation(combined)
        diff = abs(shuffled[: len(a)].mean() - shuffled[len(a):].mean())
        count += int(diff >= observed)
    return count / (repeats + 1)


def bh_qvalues(pvalues: pd.Series) -> pd.Series:
    order = np.argsort(pvalues.to_numpy(float))
    ranked = pvalues.to_numpy(float)[order]
    q = np.minimum.accumulate((ranked * len(ranked) / np.arange(1, len(ranked) + 1))[::-1])[::-1]
    output = np.empty(len(q))
    output[order] = np.minimum(q, 1)
    return pd.Series(output, index=pvalues.index)


def foreign_similarity(domestic: pd.DataFrame, foreign: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role in ("batter", "pitcher"):
        for target in TARGETS[role]:
            base = "source_formula_fip" if role == "pitcher" and target == "target_fip_3yr" else "source_tier_raw"
            d = domestic.loc[domestic["mlb_role"].eq(role) & domestic[target].notna(), [base, target]].copy()
            f = foreign.loc[foreign["mlb_role"].eq(role) & foreign[target].notna(), [base, target]].copy()
            combined = pd.concat([d.assign(origin="domestic"), f.assign(origin="foreign")], ignore_index=True)
            if len(f) < 3:
                rows.append({"role": role, "target": target, "domestic_n": len(d), "foreign_n": len(f), "status": "insufficient_foreign_n"})
                continue
            x = combined[[base]].astype(float)
            y = combined[target].astype(float)
            loo = LeaveOneOut()
            pred = np.zeros(len(combined))
            for train, test in loo.split(x):
                est = estimator("Ridge", SEED)
                est.fit(x.iloc[train], y.iloc[train])
                pred[test] = est.predict(x.iloc[test])
            residual = y.to_numpy() - pred
            dres = residual[combined["origin"].eq("domestic").to_numpy()]
            fres = residual[combined["origin"].eq("foreign").to_numpy()]
            p_perm = permutation_pvalue(dres, fres)
            _, p_mwu = mannwhitneyu(dres, fres, alternative="two-sided")
            pooled_sd = np.sqrt(((len(dres) - 1) * np.var(dres, ddof=1) + (len(fres) - 1) * np.var(fres, ddof=1)) / max(len(dres) + len(fres) - 2, 1))
            rows.append({
                "role": role,
                "target": target,
                "domestic_n": len(dres),
                "foreign_n": len(fres),
                "domestic_mean_translation_residual": dres.mean(),
                "foreign_mean_translation_residual": fres.mean(),
                "mean_difference_foreign_minus_domestic": fres.mean() - dres.mean(),
                "standardized_mean_difference": (fres.mean() - dres.mean()) / pooled_sd if pooled_sd else np.nan,
                "permutation_p_value_5000": p_perm,
                "mann_whitney_p_value": p_mwu,
                "status": "tested",
                "test_definition": "origin difference in leave-one-out baseline translation residual",
            })
    result = pd.DataFrame(rows)
    tested = result["status"].eq("tested")
    result.loc[tested, "permutation_bh_q_value"] = bh_qvalues(result.loc[tested, "permutation_p_value_5000"])
    result["statistically_significant_q_lt_0_05"] = result["permutation_bh_q_value"].lt(0.05)
    result["expansion_gate"] = np.where(result["statistically_significant_q_lt_0_05"], "do_not_pool", "no_detected_difference_but_power_limited")
    return result


def _predict_one_expanded_fold(
    data: pd.DataFrame,
    train_idx: pd.Index,
    test_idx: pd.Index,
    target: str,
    config: dict[str, str],
    layer: str,
    model_name: str,
    seed: int,
) -> np.ndarray:
    role = str(data.loc[test_idx[0], "mlb_role"])
    strategy = config["missing"]
    y = data[target].astype(float)
    if strategy == "multiple_imputation":
        predictions = []
        for imp in range(1, 6):
            features = design_columns(config, role, target, layer, imp)
            est = estimator(model_name, seed + imp)
            est.fit(data.loc[train_idx, features], y.loc[train_idx])
            predictions.append(est.predict(data.loc[test_idx, features]))
        return np.mean(predictions, axis=0)
    if strategy == "complete_case_fallback":
        base = base_features(role, target, layer)
        est = estimator(model_name, seed)
        est.fit(data.loc[train_idx, base], y.loc[train_idx])
        values = est.predict(data.loc[test_idx, base])
        with_age = train_idx[data.loc[train_idx, "source_age_actual"].notna()]
        if data.loc[test_idx, "source_age_actual"].notna().all() and len(with_age) >= max(5, len(base) + 2):
            features = base + [f"age_factor_{config['curve']}_actual"]
            age_est = estimator(model_name, seed + 100)
            age_est.fit(data.loc[with_age, features], y.loc[with_age])
            values = age_est.predict(data.loc[test_idx, features])
        return values
    features = design_columns(config, role, target, layer)
    est = estimator(model_name, seed)
    est.fit(data.loc[train_idx, features], y.loc[train_idx])
    values = est.predict(data.loc[test_idx, features])
    if strategy == "posthoc_multiplier":
        factors = data.loc[test_idx, f"age_factor_{config['curve']}_actual"].to_numpy(float)
        values = posthoc_adjust(values, factors, target, y.loc[train_idx])
    return values


def expanded_sample_comparison(
    domestic: pd.DataFrame,
    foreign: pd.DataFrame,
    selections: pd.DataFrame,
    similarity: pd.DataFrame,
    cache: dict[tuple[Any, ...], EvalResult],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test whether foreign imports help predict held-out domestic transfers.

    Every domestic observation is held out once while all other domestic rows and
    every eligible foreign-import row remain in the training fold.  This directly
    evaluates the intended downstream population rather than reporting only a
    pooled in-sample-size gain.
    """
    rows: list[dict[str, Any]] = []
    similarity = similarity.copy()
    for _, selected in selections.iterrows():
        role, target = str(selected["role"]), str(selected["target"])
        test_row = similarity.loc[similarity["role"].eq(role) & similarity["target"].eq(target)]
        significant = bool(test_row["statistically_significant_q_lt_0_05"].fillna(False).any())
        d = domestic.loc[domestic["mlb_role"].eq(role) & domestic[target].notna()].copy()
        f = foreign.loc[foreign["mlb_role"].eq(role) & foreign[target].notna()].copy()
        domestic_oof = cache[(selected["experiment_id"], role, target, selected["layer"], selected["model"], "loocv")].prediction.loc[d.index]
        domestic_mae = float(mean_absolute_error(d[target], domestic_oof))
        record: dict[str, Any] = {
            "role": role,
            "target": target,
            "domestic_n": len(d),
            "foreign_n": len(f),
            "experiment_id": selected["experiment_id"],
            "layer": selected["layer"],
            "model": selected["model"],
            "domestic_only_loocv_mae": domestic_mae,
            "origin_difference_bh_significant": significant,
        }
        if significant or len(f) < 3:
            record.update({
                "expanded_domestic_holdout_mae": np.nan,
                "improvement_vs_domestic_only": np.nan,
                "expanded_model_status": "not_run_significant_origin_difference" if significant else "not_run_insufficient_foreign_n",
                "adopt_expanded_sample": False,
                "decision_reason": "Pooling gate failed before model comparison.",
            })
            rows.append(record)
            continue
        pooled = pd.concat([d.assign(origin_group="domestic"), f.assign(origin_group="foreign")], ignore_index=True)
        domestic_positions = pooled.index[pooled["origin_group"].eq("domestic")]
        expanded_pred = pd.Series(np.nan, index=domestic_positions, dtype=float)
        for fold, test_position in enumerate(domestic_positions, start=1):
            train_idx = pooled.index[pooled.index != test_position]
            test_idx = pd.Index([test_position])
            expanded_pred.loc[test_position] = _predict_one_expanded_fold(
                pooled, train_idx, test_idx, target, chosen_config(selected), str(selected["layer"]), str(selected["model"]), SEED + fold
            )[0]
        expanded_mae = float(mean_absolute_error(pooled.loc[domestic_positions, target], expanded_pred))
        improvement = domestic_mae - expanded_mae
        # A foreign sample is adopted only if it improves held-out domestic MAE by
        # more than the domestic model's LOOCV MAE standard error.  Otherwise the
        # simpler, origin-homogeneous model is retained under the same 1-SE logic.
        reliable_gain = improvement > float(selected["mae_se_loocv"])
        record.update({
            "expanded_domestic_holdout_mae": expanded_mae,
            "improvement_vs_domestic_only": improvement,
            "expanded_model_status": "tested",
            "adopt_expanded_sample": reliable_gain,
            "decision_reason": "Adopt: domestic holdout gain exceeds one LOOCV MAE SE." if reliable_gain else "Reject: no gain beyond one-SE uncertainty; retain simpler domestic-only training.",
        })
        rows.append(record)
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "foreign_import_expanded_model_comparison.csv", index=False, encoding="utf-8-sig")
    similarity = similarity.merge(
        result[["role", "target", "expanded_domestic_holdout_mae", "improvement_vs_domestic_only", "expanded_model_status", "adopt_expanded_sample"]],
        on=["role", "target"], how="left",
    )
    similarity.to_csv(OUTPUT / "foreign_import_similarity_test.csv", index=False, encoding="utf-8-sig")
    return result, similarity


def chosen_config(row: pd.Series) -> dict[str, str]:
    return next(item for item in EXPERIMENTS if item["id"] == row["experiment_id"])


def novel_approaches(training: pd.DataFrame, selections: pd.DataFrame, cache: dict[tuple[Any, ...], EvalResult]) -> pd.DataFrame:
    rows = []
    for _, selected in selections.iterrows():
        role, target = selected["role"], selected["target"]
        config = chosen_config(selected)
        layer = selected["layer"]
        baseline_pred = cache[("baseline_none", role, target, "Baseline", "OLS", "loocv")].prediction
        final_pred = cache[(selected["experiment_id"], role, target, layer, selected["model"], "loocv")].prediction
        data = training.loc[training["mlb_role"].eq(role) & training[target].notna()]
        y = data[target].astype(float)

        for approach, model_name in (("robust_huber_regression", "Huber"), ("elastic_net_sparse_shrinkage", "ElasticNet")):
            res5 = evaluate(training, role, target, config, layer, model_name, "5fold")
            resl = evaluate(training, role, target, config, layer, model_name, "loocv")
            rows.append({
                "approach": approach, "role": role, "target": target, "n": len(y),
                "mae_5fold": res5.mae, "mae_loocv": resl.mae, "r2_loocv": resl.r2,
                "baseline_mae_loocv": selected["baseline_mae_loocv"],
                "improvement_vs_baseline": selected["baseline_mae_loocv"] - resl.mae,
                "interval_coverage": np.nan, "interval_width": np.nan,
                "implementation": f"{model_name} on selected v2 layer/features",
            })

        ensemble = 0.5 * baseline_pred.loc[y.index] + 0.5 * final_pred.loc[y.index]
        rows.append({
            "approach": "baseline_age_model_average", "role": role, "target": target, "n": len(y),
            "mae_5fold": np.nan, "mae_loocv": mean_absolute_error(y, ensemble), "r2_loocv": r2_score(y, ensemble),
            "baseline_mae_loocv": selected["baseline_mae_loocv"],
            "improvement_vs_baseline": selected["baseline_mae_loocv"] - mean_absolute_error(y, ensemble),
            "interval_coverage": np.nan, "interval_width": np.nan,
            "implementation": "50/50 average of independent baseline and selected age-model OOF predictions",
        })

        residual = (y - final_pred.loc[y.index]).abs()
        q = float(residual.quantile(0.90, interpolation="higher"))
        coverage = float(((y >= final_pred.loc[y.index] - q) & (y <= final_pred.loc[y.index] + q)).mean())
        rows.append({
            "approach": "jackknife_residual_prediction_interval", "role": role, "target": target, "n": len(y),
            "mae_5fold": selected["mae_5fold"], "mae_loocv": selected["mae_loocv"], "r2_loocv": selected["r2_loocv"],
            "baseline_mae_loocv": selected["baseline_mae_loocv"],
            "improvement_vs_baseline": selected["baseline_mae_loocv"] - selected["mae_loocv"],
            "interval_coverage": coverage, "interval_width": 2 * q,
            "implementation": "90% symmetric interval from selected-model absolute nested-LOOCV residual quantile; uncertainty output, not point-model improvement",
        })

        # Bootstrap-bagged ridge: outer LOOCV, 20 bootstrap fits per fold.
        features = design_columns(config, role, target, layer)
        bag_pred = pd.Series(np.nan, index=y.index, dtype=float)
        loo = LeaveOneOut()
        rng = np.random.default_rng(SEED)
        for fold, (train_pos, test_pos) in enumerate(loo.split(data), start=1):
            train_idx, test_idx = data.index[train_pos], data.index[test_pos]
            fold_values = []
            for b in range(20):
                boot_idx = rng.choice(train_idx.to_numpy(), size=len(train_idx), replace=True)
                est = estimator("Ridge", SEED + fold + b)
                est.fit(data.loc[boot_idx, features], y.loc[boot_idx])
                fold_values.append(est.predict(data.loc[test_idx, features])[0])
            bag_pred.loc[test_idx] = np.mean(fold_values)
        bag_mae = mean_absolute_error(y, bag_pred)
        rows.append({
            "approach": "bootstrap_bagged_ridge", "role": role, "target": target, "n": len(y),
            "mae_5fold": np.nan, "mae_loocv": bag_mae, "r2_loocv": r2_score(y, bag_pred),
            "baseline_mae_loocv": selected["baseline_mae_loocv"],
            "improvement_vs_baseline": selected["baseline_mae_loocv"] - bag_mae,
            "interval_coverage": np.nan, "interval_width": np.nan,
            "implementation": "20 bootstrap Ridge fits inside each outer LOOCV fold",
        })

    # Pooled role-sharing WAR model is evaluated once and reported by role.
    pooled = training.loc[training["target_war_3yr_cumulative"].notna()].copy()
    pooled["role_indicator"] = pooled["mlb_role"].eq("pitcher").astype(float)
    pooled["common_tier"] = pooled["source_tier_raw"]
    pooled["quality_war_target_z"] = pooled.groupby("mlb_role")["target_war_3yr_cumulative"].transform(lambda s: (s - s.mean()) / s.std(ddof=1))
    pooled_pred_z = pd.Series(np.nan, index=pooled.index)
    features = ["common_tier", "league_kbo_indicator", "role_indicator", "age_missing_indicator"]
    loo = LeaveOneOut()
    for train, test in loo.split(pooled):
        train_idx, test_idx = pooled.index[train], pooled.index[test]
        est = estimator("Ridge", SEED)
        est.fit(pooled.loc[train_idx, features], pooled.loc[train_idx, "quality_war_target_z"])
        pooled_pred_z.loc[test_idx] = est.predict(pooled.loc[test_idx, features])
    for role in ("batter", "pitcher"):
        group = pooled.loc[pooled["mlb_role"].eq(role)]
        mean = group["target_war_3yr_cumulative"].mean()
        sd = group["target_war_3yr_cumulative"].std(ddof=1)
        pred = mean + sd * pooled_pred_z.loc[group.index]
        baseline_mae = selections.loc[selections["role"].eq(role) & selections["target"].eq("target_war_3yr_cumulative"), "baseline_mae_loocv"].iloc[0]
        rows.append({
            "approach": "pooled_role_shared_war_model", "role": role, "target": "target_war_3yr_cumulative", "n": len(group),
            "mae_5fold": np.nan, "mae_loocv": mean_absolute_error(group["target_war_3yr_cumulative"], pred), "r2_loocv": r2_score(group["target_war_3yr_cumulative"], pred),
            "baseline_mae_loocv": baseline_mae,
            "improvement_vs_baseline": baseline_mae - mean_absolute_error(group["target_war_3yr_cumulative"], pred),
            "interval_coverage": np.nan, "interval_width": np.nan,
            "implementation": "pooled standardized WAR target with shared tier/league coefficients and role indicator",
        })
    result = pd.DataFrame(rows)
    return result


def finalize_novel_decisions(novel: pd.DataFrame, selections: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    novel = novel.copy()
    selections = selections.copy()
    novel["adopted"] = False
    novel["decision_reason"] = "Rejected: no reliable point-forecast gain under the one-SE simplicity rule."
    interval_mask = novel["approach"].eq("jackknife_residual_prediction_interval")
    novel.loc[interval_mask, "adopted"] = True
    novel.loc[interval_mask, "decision_reason"] = "Adopted as a reporting companion for uncertainty; it does not replace the selected point model."
    fields: list[dict[str, Any]] = []
    point = novel.loc[~interval_mask]
    for _, selected in selections.iterrows():
        group = point.loc[point["role"].eq(selected["role"]) & point["target"].eq(selected["target"]) & point["mae_loocv"].notna()]
        best = group.loc[group["mae_loocv"].idxmin()]
        gain = float(selected["mae_loocv"] - best["mae_loocv"])
        displacement = gain > float(selected["mae_se_loocv"])
        if displacement:
            # No v2 target met this condition in the completed run.  If a future
            # refresh does, it is surfaced for manual refit rather than silently
            # swapping in a model with a different serialization path.
            reason = "Novel point model exceeds the selected model by more than one MAE SE; manual promotion/refit required."
            novel.loc[best.name, "adopted"] = True
            novel.loc[best.name, "decision_reason"] = reason
        else:
            reason = "Retain selected model: the novel model's gain is smaller than one LOOCV MAE SE, so added complexity is not justified."
            novel.loc[best.name, "decision_reason"] = reason
        fields.append({
            "role": selected["role"],
            "target": selected["target"],
            "best_novel_point_approach": best["approach"],
            "best_novel_point_mae_loocv": best["mae_loocv"],
            "novel_gain_vs_selected_mae": gain,
            "novel_displaced_selected_model": displacement,
            "novel_selection_reason": reason,
        })
    selections = selections.merge(pd.DataFrame(fields), on=["role", "target"], how="left")
    selections.to_csv(OUTPUT / "final_model_selection_v2.csv", index=False, encoding="utf-8-sig")
    novel.to_csv(OUTPUT / "codex_novel_approaches_results.csv", index=False, encoding="utf-8-sig")
    return novel, selections


def attach_prediction_intervals(
    history: pd.DataFrame,
    candidates: pd.DataFrame,
    selections: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries = []
    history = history.copy()
    candidates = candidates.copy()
    history["prediction_lower_90"] = np.nan
    history["prediction_upper_90"] = np.nan
    for _, selected in selections.iterrows():
        role, target = selected["role"], selected["target"]
        observed = history.loc[history["role"].eq(role) & history["target"].eq(target) & history["actual"].notna()].copy()
        q = float((observed["actual"] - observed["prediction"]).abs().quantile(0.90, interpolation="higher"))
        coverage = float(((observed["actual"] >= observed["prediction"] - q) & (observed["actual"] <= observed["prediction"] + q)).mean())
        mask = history["role"].eq(role) & history["target"].eq(target)
        history.loc[mask, "prediction_lower_90"] = history.loc[mask, "prediction"] - q
        history.loc[mask, "prediction_upper_90"] = history.loc[mask, "prediction"] + q
        if target == "target_fip_3yr":
            history.loc[mask, "prediction_lower_90"] = history.loc[mask, "prediction_lower_90"].clip(lower=0)
        pred_col = f"predicted_{target}"
        low_col, high_col = f"{pred_col}_lower_90", f"{pred_col}_upper_90"
        role_mask = candidates["mlb_role"].eq(role)
        candidates.loc[role_mask, low_col] = candidates.loc[role_mask, pred_col] - q
        candidates.loc[role_mask, high_col] = candidates.loc[role_mask, pred_col] + q
        if target == "target_fip_3yr":
            candidates.loc[role_mask, low_col] = candidates.loc[role_mask, low_col].clip(lower=0)
        summaries.append({
            "role": role, "target": target, "calibration_n": len(observed),
            "nominal_coverage": 0.90, "observed_oof_coverage": coverage,
            "absolute_residual_quantile_90": q, "full_interval_width": 2 * q,
            "method": "symmetric 90% interval from selected-model nested-LOOCV absolute residual quantile",
            "limitation": "In-sample reuse of OOF residual quantile; coverage is descriptive and should be recalibrated on new transfers.",
        })
    history.to_csv(OUTPUT / "actual_vs_predicted_v2.csv", index=False, encoding="utf-8-sig")
    candidates.to_csv(OUTPUT / "current_asia_2025_predictions_v2.csv", index=False, encoding="utf-8-sig")
    interval = pd.DataFrame(summaries)
    interval.to_csv(OUTPUT / "prediction_intervals_v2.csv", index=False, encoding="utf-8-sig")
    return history, candidates, interval


def fit_full_bundle(training: pd.DataFrame, selected: pd.Series) -> dict[str, Any]:
    role, target = selected["role"], selected["target"]
    config = chosen_config(selected)
    layer, model_name = selected["layer"], selected["model"]
    data = training.loc[training["mlb_role"].eq(role) & training[target].notna()].copy()
    y = data[target].astype(float)
    strategy = config["missing"]
    bundle: dict[str, Any] = {"selection": selected.to_dict(), "config": config, "role": role, "target": target}
    if strategy == "multiple_imputation":
        fitted = []
        for imp in range(1, 6):
            features = design_columns(config, role, target, layer, imp)
            est = estimator(model_name, SEED + imp)
            est.fit(data[features], y)
            fitted.append({"estimator": est, "features": features})
        bundle["models"] = fitted
    elif strategy == "complete_case_fallback":
        base = base_features(role, target, layer)
        base_est = estimator(model_name, SEED)
        base_est.fit(data[base], y)
        age_data = data.loc[data["source_age_actual"].notna()]
        age_features = design_columns(config, role, target, layer)
        age_est = None
        if len(age_data) >= max(5, len(base) + 2):
            age_est = estimator(model_name, SEED + 1)
            age_est.fit(age_data[age_features], age_data[target])
        bundle.update({"base_estimator": base_est, "base_features": base, "age_estimator": age_est, "age_features": age_features})
    else:
        features = design_columns(config, role, target, layer)
        est = estimator(model_name, SEED)
        est.fit(data[features], y)
        bundle.update({"estimator": est, "features": features, "target_sd": float(y.std(ddof=1))})
    return bundle


def predict_bundle(bundle: dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    config = bundle["config"]
    strategy = config["missing"]
    if strategy == "multiple_imputation":
        return np.mean([item["estimator"].predict(frame[item["features"]]) for item in bundle["models"]], axis=0)
    if strategy == "complete_case_fallback":
        values = bundle["base_estimator"].predict(frame[bundle["base_features"]])
        has_age = frame["source_age_actual"].notna().to_numpy()
        if bundle["age_estimator"] is not None and has_age.any():
            values[has_age] = bundle["age_estimator"].predict(frame.loc[has_age, bundle["age_features"]])
        return values
    values = bundle["estimator"].predict(frame[bundle["features"]])
    if strategy == "posthoc_multiplier":
        factors = frame[f"age_factor_{config['curve']}_actual"].to_numpy(float)
        direction = 1.0 if bundle["target"] == "target_fip_3yr" else -1.0
        values = values + direction * (1 - factors) * bundle["target_sd"]
    return values


def final_predictions(training: pd.DataFrame, candidates: pd.DataFrame, selections: pd.DataFrame, cache: dict[tuple[Any, ...], EvalResult]) -> tuple[pd.DataFrame, pd.DataFrame]:
    history_rows = []
    candidate_out = candidates.copy()
    for _, selected in selections.iterrows():
        bundle = fit_full_bundle(training, selected)
        joblib.dump(bundle, MODELS / f"{selected['role']}_{selected['target']}.joblib")
        role, target = selected["role"], selected["target"]
        role_train = training.loc[training["mlb_role"].eq(role)].copy()
        full = pd.Series(predict_bundle(bundle, role_train), index=role_train.index)
        oof = cache[(selected["experiment_id"], role, target, selected["layer"], selected["model"], "loocv")].prediction
        for idx, row in role_train.iterrows():
            use_oof = pd.notna(row[target])
            history_rows.append({
                "player_name": row["player_name"], "normalized_name": row["normalized_name"], "role": role,
                "source_league": row["source_league"], "source_season": row["source_season"], "target": target,
                "actual": row[target], "prediction": oof.loc[idx] if use_oof else full.loc[idx],
                "prediction_type": "nested_LOOCV_OOF" if use_oof else "full_fit_right_censored",
                "experiment_id": selected["experiment_id"], "layer": selected["layer"], "model": selected["model"],
                "source_age_actual": row["source_age_actual"], "source_age_backcalc": row["source_age_backcalc"],
            })
        role_candidates = candidate_out["mlb_role"].eq(role)
        candidate_out.loc[role_candidates, f"predicted_{target}"] = predict_bundle(bundle, candidate_out.loc[role_candidates])
    history = pd.DataFrame(history_rows)
    history.to_csv(OUTPUT / "actual_vs_predicted_v2.csv", index=False, encoding="utf-8-sig")
    candidate_out.to_csv(OUTPUT / "current_asia_2025_predictions_v2.csv", index=False, encoding="utf-8-sig")
    return history, candidate_out


def contract_value_rerun(history: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    prior_hist = read_csv(WORKSPACE / "outputs" / "contract_value_pipeline_20260811" / "contract_value_predictions_76.csv")
    prior_candidates = read_csv(WORKSPACE / "outputs" / "contract_value_pipeline_20260811" / "contract_value_predictions_2025_candidates.csv")
    war = history.loc[history["target"].eq("target_war_3yr_cumulative")].copy()
    war_key = war.set_index(["normalized_name", "role"])["prediction"]
    prior_hist["predicted_war_v2"] = [war_key.get((name, role), np.nan) for name, role in zip(prior_hist["normalized_name"], prior_hist["role"])]
    prior_hist["preliminary_contract_value_v2_usd"] = prior_hist["predicted_war_v2"].clip(lower=0) * prior_hist["position_dollar_per_war_usd"]
    prior_hist["change_vs_v1_usd"] = prior_hist["preliminary_contract_value_v2_usd"] - prior_hist["preliminary_contract_value_usd"]
    prior_hist["result_disclaimer_v2"] = "PRELIMINARY RESULT — pipeline validation only, not an accurate or decision-ready contract valuation."
    prior_hist.to_csv(OUTPUT / "contract_value_predictions_v2_76.csv", index=False, encoding="utf-8-sig")

    candidate_key = candidates.set_index(["normalized_name", "mlb_role"])["predicted_target_war_3yr_cumulative"]
    prior_candidates["predicted_war_v2"] = [candidate_key.get((name, role), np.nan) for name, role in zip(prior_candidates["normalized_name"], prior_candidates["role"])]
    prior_candidates["preliminary_contract_value_v2_usd"] = prior_candidates["predicted_war_v2"].clip(lower=0) * prior_candidates["position_dollar_per_war_usd"]
    prior_candidates["change_vs_v1_usd"] = prior_candidates["preliminary_contract_value_v2_usd"] - prior_candidates["preliminary_contract_value_usd"]
    prior_candidates["result_disclaimer_v2"] = "PRELIMINARY RESULT — pipeline validation only, not an accurate or decision-ready contract valuation."
    prior_candidates.to_csv(OUTPUT / "contract_value_predictions_v2_2025_candidates.csv", index=False, encoding="utf-8-sig")

    names = ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]
    cases = prior_hist.loc[prior_hist["player_name"].isin(names)].copy()
    cases = cases[[
        "player_name", "role", "source_league", "source_season", "source_age", "source_age_method",
        "predicted_war_3yr_cumulative", "predicted_war_v2", "position_dollar_per_war_usd",
        "preliminary_contract_value_usd", "preliminary_contract_value_v2_usd", "change_vs_v1_usd",
        "actual_first_mlb_contract_guarantee_usd", "contract_match_status", "result_disclaimer_v2",
    ]]
    cases.rename(columns={
        "predicted_war_3yr_cumulative": "predicted_war_v1",
        "preliminary_contract_value_usd": "preliminary_contract_value_v1_usd",
    }, inplace=True)
    age_lookup = history.drop_duplicates(["normalized_name", "role"]).set_index(["normalized_name", "role"])[["source_age_actual", "source_age_backcalc"]]
    case_keys = prior_hist.loc[cases.index, ["normalized_name", "role"]]
    cases["source_age_actual_v2"] = [age_lookup.loc[(name, role), "source_age_actual"] if (name, role) in age_lookup.index else np.nan for name, role in case_keys.itertuples(index=False, name=None)]
    cases["source_age_backcalc_v2"] = [age_lookup.loc[(name, role), "source_age_backcalc"] if (name, role) in age_lookup.index else np.nan for name, role in case_keys.itertuples(index=False, name=None)]
    cases["source_age_input_method_v2"] = np.select(
        [cases["source_age_actual_v2"].notna(), cases["source_age_backcalc_v2"].notna()],
        ["actual_source_age", "back_calculated_from_mlb_anchor_age"], default="missing_neutral_factor",
    )
    cases["comparison_note"] = "Both versions are preliminary plumbing checks; changes reflect only the selected translation-v2 WAR model while market $/WAR is held constant."
    cases.to_csv(OUTPUT / "contract_value_v2_case_studies.csv", index=False, encoding="utf-8-sig")
    return cases


def deviations(training: pd.DataFrame, foreign: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("Age-curve estimation population", "Could fit curves only on the 76 transfers", "Fit on all eligible 2019-2025 NPB player-seasons and consecutive-season pairs", "Only a handful of complete-target transfers have recovered actual age; transfer-only curves would overfit."),
        ("Age multiplier construction", "No exact scaling rule specified", "Use year-normalized positive quality ratios, normalize each fitted curve to peak=1.0, and clip to 0.65-1.0", "Provides a comparable, bounded multiplier and prevents implausible extrapolation."),
        ("KBO age adjustment", "Prompt focuses on recovered NPB ages", "Treat NPB curve as a common professional-baseball aging prior when age is used; retain league indicator", "A separate KBO curve was outside the recovered-data question and would complicate small-sample comparisons."),
        ("Back-calculated age", "Candidate strategy allows prior workaround", "Flag it explicitly and never label it actual; compare it as one strategy only", "Avoids silently mixing observed and inferred data."),
        ("Four-layer preservation", "Apply age methods to existing four-layer structure", "Evaluate Baseline/Process/Adjusted/Combined for every selected age/missing combination", "Maintains comparability with v1 while limiting model families to OLS/Ridge for feasible exhaustive CV."),
        ("Posthoc target scaling", "Multiplier formula unspecified", "Translate multiplier loss into one training-target SD, with direction reversed for FIP", "A common target-unit scale is required; this assumption is therefore tested rather than presumed correct."),
        ("Multiple imputation", "No M specified", "Use five empirical NPB-age quantiles by role", "M=5 is proportionate to n<=46 and makes uncertainty propagation reproducible."),
        ("Foreign-import inference", "Any non-significant test might justify pooling", "Use 5,000-permutation residual tests, Mann-Whitney sensitivity, BH correction, and label low power", "Failure to reject is not evidence of equality when foreign n is small."),
        ("Foreign-import expansion test", "Retrain on an expanded sample if origin patterns do not significantly differ", "When the origin gate passes, hold out each domestic player while keeping all eligible foreign imports in training; adopt only if the domestic-holdout gain exceeds one LOOCV MAE SE", "Tests the intended domestic population and prevents a nominal pooled-sample gain from overriding the one-SE simplicity rule."),
        ("Prediction intervals", "Prompt encourages interval reporting", "Add residual-quantile intervals as a companion, not a point-model selection competitor", "Intervals improve honesty rather than point MAE and should not win a point-estimate contest."),
        ("Existing outputs", "Rerun downstream models", "Write only to new v2 folder; baseline and v1 contract folders are read-only and hash-audited", "Prevents silent replacement of validated prior work."),
    ]
    frame = pd.DataFrame(rows, columns=["topic", "prompt_or_uncertainty", "implemented_decision", "reason"])
    frame["actual_age_rows_76"] = int(training["source_age_actual"].notna().sum())
    frame["foreign_rows_built"] = len(foreign)
    frame.to_csv(OUTPUT / "pipeline_deviations_v2.csv", index=False, encoding="utf-8-sig")
    return frame


def final_documents(
    selections: pd.DataFrame,
    curve_cmp: pd.DataFrame,
    missing_cmp: pd.DataFrame,
    similarity: pd.DataFrame,
    expansion: pd.DataFrame,
    novel: pd.DataFrame,
    cases: pd.DataFrame,
) -> None:
    lines = [
        "# Translation Model V2 — Full Search Selection Rationale",
        "",
        "This search treats recovered NPB age as a limited but real source signal. The aging prior is estimated from the full 2019-2025 NPB panel, while transfer-model performance is judged only by out-of-sample 5-fold and LOOCV results.",
        "",
        "## Final selections",
        "",
    ]
    for _, row in selections.iterrows():
        lines.append(f"- {row['role']} / {row['target']}: {row['experiment_id']} + {row['layer']} + {row['model']}; LOOCV MAE {row['mae_loocv']:.4f}, baseline {row['baseline_mae_loocv']:.4f}. Selected by the one-SE simplicity rule.")
    lines += [
        "",
        "## Interpretation",
        "",
        "A lower raw MAE does not automatically justify adoption. The one-SE rule deliberately retains a simpler baseline whenever its error is statistically indistinguishable from the raw best. Recovered ages materially improve data completeness, but the complete labeled transfer subset with actual NPB age remains small, so age effects are treated as externally estimated priors rather than free-form coefficients learned from nine transfers.",
        "",
        "## Foreign-import decision",
        "",
        f"Tested rows: {int(similarity['status'].eq('tested').sum())}; BH-significant differences: {int(similarity['statistically_significant_q_lt_0_05'].sum())}; expanded-sample models adopted: {int(expansion['adopt_expanded_sample'].fillna(False).sum())}. Non-significance is explicitly treated as power-limited, not proof of equivalence.",
        "",
        "## Scope",
        "",
        "All outputs are preliminary research artifacts. Existing translation_baseline and contract-value v1 folders were not modified.",
    ]
    (OUTPUT / "final_model_selection_v2_rationale.md").write_text("\n".join(lines), encoding="utf-8")

    helpful = selections[["role", "target", "experiment_id", "mae_loocv", "baseline_mae_loocv"]].copy()
    helpful["helped"] = helpful["mae_loocv"] < helpful["baseline_mae_loocv"]
    case_lines = [
        "# Executive Summary — Translation Model V2",
        "",
        "## What changed",
        "",
        "Recovered 2019-2025 NPB ages were used to estimate five aging curves from the full NPB player panel, then tested through five missing-age strategies and the existing four model layers. The final decision still follows nested LOOCV plus the one-SE rule: better-looking in-sample curves are not adopted unless out-of-sample evidence supports them.",
        "",
        "## What helped and what did not",
        "",
        "| Role / target | Selected approach | LOOCV MAE | Baseline MAE | Result |",
        "|---|---:|---:|---:|---|",
    ]
    for _, row in selections.iterrows():
        result = "improved" if row["mae_loocv"] < row["baseline_mae_loocv"] else "baseline retained / no reliable improvement"
        case_lines.append(f"| {row['role']} / {row['target']} | {row['experiment_id']} | {row['mae_loocv']:.3f} | {row['baseline_mae_loocv']:.3f} | {result} |")
    case_lines += [
        "",
        "Novel approaches were retained only when they improved LOOCV or added honest uncertainty reporting. Prediction intervals are useful even when they do not change the point forecast; methods that raised MAE were rejected.",
        "",
        "## Five contract-value examples",
        "",
        "| Player | V1 preliminary | V2 preliminary | Change |",
        "|---|---:|---:|---:|",
    ]
    for _, row in cases.iterrows():
        case_lines.append(f"| {row['player_name']} | ${row['preliminary_contract_value_v1_usd']:,.0f} | ${row['preliminary_contract_value_v2_usd']:,.0f} | ${row['change_vs_v1_usd']:,.0f} |")
    case_lines += [
        "",
        "## What is now clearer",
        "",
        "- The original NPB age gap was a recoverable integration bug for 2019-2025, not a raw-source limitation.",
        "- A general NPB aging prior can be estimated from thousands of player-season observations, but the labeled transfer subset with actual age remains small.",
        f"- Foreign-import similarity tests must be read with power limitations; a non-significant result is not equivalence. Expanded-sample domestic-holdout models adopted: {int(expansion['adopt_expanded_sample'].fillna(False).sum())}.",
        "",
        "## What remains uncertain",
        "",
        "- Era, injury, posting selection, role change and contract-market context remain weakly represented.",
        "- Historical NPB ages before 2019 are still unavailable from the permitted source.",
        "- Contract values remain plumbing demonstrations, not decision-ready estimates.",
        "",
        "## Recommended next step",
        "",
        "Prioritize verified birth-date enrichment for pre-2019 transfer players and prospectively update MLB outcomes. Do not use synthetic data to claim a larger effective sample. Keep prediction intervals and origin-sensitivity reporting in every downstream valuation.",
    ]
    (OUTPUT / "executive_summary_v2.md").write_text("\n".join(case_lines), encoding="utf-8")


def verify_baseline(before: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in before.iterrows():
        path = BASELINE_DESKTOP / row["relative_path"]
        after_hash = sha256(path) if path.is_file() else "MISSING"
        rows.append({**row.to_dict(), "sha256_after": after_hash, "unchanged": after_hash == row["sha256_before"]})
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "baseline_preservation_manifest_after.csv", index=False, encoding="utf-8-sig")
    return result


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    progress_path = OUTPUT / "progress_log.csv"
    if progress_path.exists():
        prior = pd.read_csv(progress_path, encoding="utf-8-sig")
        prior.to_csv(OUTPUT / "progress_log_all_attempts.csv", index=False, encoding="utf-8-sig")
        progress_path.unlink()
    total_start = time.monotonic()
    log_progress("0_audit", "started", "Input, baseline and output-scope audit started", total_start)
    baseline_before = baseline_manifest()
    training, foreign, candidates = build_training_and_candidates()
    log_progress("0_audit", "completed", f"Domestic rows={len(training)}, foreign rows built={len(foreign)}, candidates={len(candidates)}", total_start)

    section = time.monotonic()
    log_progress("1_age_curves", "started", "Five age-curve candidates", section)
    panel, pairs = npb_age_panel()
    curves = estimate_curves(panel, pairs)
    training = augment_age(training, curves, panel)
    foreign = augment_age(foreign, curves, panel)
    candidates = augment_age(candidates, curves, panel)
    log_progress("1_age_curves", "completed", f"player-seasons={len(panel)}, consecutive pairs={len(pairs)}", section)

    section = time.monotonic()
    log_progress("2_3_missing_and_model_search", "started", "Five missing strategies and >=6 curve/strategy combinations", section)
    performance, cache = evaluate_experiments(training)
    selections = select_models(performance)
    curve_cmp = curve_comparison(curves, performance)
    missing_cmp = missing_strategy_comparison(performance, training)
    log_progress("2_3_missing_and_model_search", "completed", f"comparison rows={len(performance)}, selected targets={len(selections)}", section)

    section = time.monotonic()
    log_progress("4_foreign_import", "started", "Permutation and rank tests on translation residuals", section)
    similarity = foreign_similarity(training, foreign)
    expansion, similarity = expanded_sample_comparison(training, foreign, selections, similarity, cache)
    log_progress("4_foreign_import", "completed", f"tested={int(similarity['status'].eq('tested').sum())}; expansion_adopted={int(expansion['adopt_expanded_sample'].fillna(False).sum())}", section)

    section = time.monotonic()
    log_progress("5_novel", "started", "Six new approaches", section)
    novel = novel_approaches(training, selections, cache)
    novel, selections = finalize_novel_decisions(novel, selections)
    log_progress("5_novel", "completed", f"novel result rows={len(novel)}", section)

    section = time.monotonic()
    log_progress("6_7_selection_contract", "started", "Fit final bundles and rerun preliminary contract layer", section)
    history, candidate_predictions = final_predictions(training, candidates, selections, cache)
    history, candidate_predictions, intervals = attach_prediction_intervals(history, candidate_predictions, selections)
    cases = contract_value_rerun(history, candidate_predictions)
    log_progress("6_7_selection_contract", "completed", "Historical and 2025 candidate contract pipeline outputs written", section)

    deviations(training, foreign)
    final_documents(selections, curve_cmp, missing_cmp, similarity, expansion, novel, cases)
    preservation = verify_baseline(baseline_before)
    checks = pd.DataFrame([
        {"check": "section_1_five_curves", "status": "PASS" if curve_cmp["age_curve"].nunique() == 5 else "FAIL", "observed": curve_cmp["age_curve"].nunique()},
        {"check": "section_2_five_missing_strategies", "status": "PASS" if len(missing_cmp) == 5 else "FAIL", "observed": len(missing_cmp)},
        {"check": "section_3_min_six_combinations", "status": "PASS" if performance["experiment_id"].nunique() >= 6 else "FAIL", "observed": performance["experiment_id"].nunique()},
        {"check": "section_4_foreign_tests", "status": "PASS" if similarity["status"].eq("tested").any() and expansion["expanded_model_status"].notna().all() else "FAIL", "observed": f"tests={int(similarity['status'].eq('tested').sum())}; expansion_rows={len(expansion)}"},
        {"check": "section_5_min_five_novel", "status": "PASS" if novel["approach"].nunique() >= 5 else "FAIL", "observed": novel["approach"].nunique()},
        {"check": "section_6_four_final_targets", "status": "PASS" if len(selections) == 4 else "FAIL", "observed": len(selections)},
        {"check": "section_7_five_contract_cases", "status": "PASS" if len(cases) == 5 else "FAIL", "observed": len(cases)},
        {"check": "existing_baseline_unchanged", "status": "PASS" if preservation["unchanged"].all() else "FAIL", "observed": int(preservation["unchanged"].sum())},
        {"check": "executive_summary_exists", "status": "PASS" if (OUTPUT / "executive_summary_v2.md").is_file() else "FAIL", "observed": (OUTPUT / "executive_summary_v2.md").is_file()},
    ])
    checks.to_csv(OUTPUT / "validation_checks_v2.csv", index=False, encoding="utf-8-sig")
    log_progress("8_11_validation_reporting", "completed" if checks["status"].eq("PASS").all() else "failed", f"passed={int(checks['status'].eq('PASS').sum())}/{len(checks)}", total_start)
    summary = {
        "output_root": str(OUTPUT),
        "domestic_rows": len(training),
        "actual_age_rows": int(training["source_age_actual"].notna().sum()),
        "foreign_rows_built": len(foreign),
        "age_panel_rows": len(panel),
        "age_consecutive_pairs": len(pairs),
        "experiment_combinations": performance["experiment_id"].nunique(),
        "full_comparison_rows": len(performance),
        "novel_approaches": novel["approach"].nunique(),
        "validation_failures": int(checks["status"].ne("PASS").sum()),
        "elapsed_minutes": round((time.monotonic() - total_start) / 60, 2),
    }
    (OUTPUT / "run_summary_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["validation_failures"]:
        raise RuntimeError("Required validation checks failed")


if __name__ == "__main__":
    main()
