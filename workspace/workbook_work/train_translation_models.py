from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import argparse
import json
import math
import os
import shutil
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(_config.PACKAGE / ".cache" / "codex_matplotlib_translation_model"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "translation_model_20260810"
INPUT_PATH = OUTPUT_DIR / "model_input_training.csv"
CANDIDATE_PATH = OUTPUT_DIR / "current_asia_2025_features.csv"
MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
SEED = 20260810


DIRECT_TARGETS = {
    "batter": ["target_wrc_plus_3yr", "target_war_3yr_cumulative"],
    "pitcher": ["target_fip_3yr", "target_war_3yr_cumulative"],
}

TARGET_LABELS = {
    "target_wrc_plus_3yr": "MLB first-3-year PA-weighted wRC+",
    "target_fip_3yr": "MLB first-3-year IP-weighted FIP",
    "target_war_3yr_cumulative": "MLB first-3-year cumulative WAR",
    "target_war_3yr_annual": "MLB first-3-year WAR per calendar year",
}

COMPLEXITY_RANK = {
    "BaselineLinear": 0,
    "OLS": 1,
    "Ridge": 2,
    "Lasso": 2,
    "DecisionTree": 3,
    "RandomForest": 4,
    "GradientBoosting": 4,
    "NeuralNetwork": 5,
}


FEATURE_SETS: dict[str, dict[str, dict[str, list[str]]]] = {
    "batter": {
        "Hitter": {
            "Baseline": ["source_tier_raw"],
            "Process": [
                "source_avg",
                "source_iso",
                "source_k_pct",
                "source_bb_pct",
                "source_babip",
                "log_source_volume",
            ],
            "Adjusted": [
                "source_z_contact",
                "source_z_power",
                "source_z_discipline",
                "source_z_baserunning",
                "league_kbo_indicator",
            ],
            "Combined": [
                "source_z_contact",
                "source_z_power",
                "source_z_discipline",
                "source_z_baserunning",
                "league_kbo_indicator",
                "age_peak_delta",
                "source_recent_ops_slope",
                "log_source_volume",
            ],
        }
    },
    "pitcher": {
        "A_FIP_centered": {
            "Baseline": ["source_formula_fip"],
            "Process": ["source_formula_fip", "log_source_volume"],
            "Adjusted": ["source_formula_fip", "league_kbo_indicator"],
            "Combined": [
                "source_formula_fip",
                "league_kbo_indicator",
                "log_source_volume",
                "source_starter_rate",
                "age_peak_delta",
                "source_recent_fip_slope",
            ],
        },
        "B_component_centered": {
            "Baseline": ["source_tier_raw"],
            "Process": [
                "source_k_pct",
                "source_bb_pct",
                "source_hr_pct",
                "log_source_volume",
            ],
            "Adjusted": [
                "source_z_k",
                "source_z_bb",
                "source_z_hr",
                "source_z_ip",
                "league_kbo_indicator",
            ],
            "Combined": [
                "source_z_k",
                "source_z_bb",
                "source_z_hr",
                "source_z_ip",
                "league_kbo_indicator",
                "source_starter_rate",
                "age_peak_delta",
                "source_recent_kbb_slope",
            ],
        },
    },
}


MODEL_NAMES = [
    "OLS",
    "Ridge",
    "Lasso",
    "DecisionTree",
    "RandomForest",
    "GradientBoosting",
    "NeuralNetwork",
]


@dataclass
class CVResult:
    predictions: pd.Series
    fold_ids: pd.Series
    chosen_params: list[dict[str, Any]]
    mae: float
    rmse: float
    r2: float
    mae_se: float
    fold_mae_mean: float
    fold_mae_sd: float


def prepare_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    training = pd.read_csv(INPUT_PATH)
    candidates = pd.read_csv(CANDIDATE_PATH)
    for frame in (training, candidates):
        frame["log_source_volume"] = np.where(
            frame["source_role"].eq("batting"),
            np.log1p(pd.to_numeric(frame.get("source_pa"), errors="coerce")),
            np.log1p(pd.to_numeric(frame.get("source_ip"), errors="coerce")),
        )
    return training, candidates


def model_pipeline(model_name: str, seed: int) -> tuple[Pipeline, dict[str, list[Any]] | None]:
    if model_name in {"BaselineLinear", "OLS"}:
        model = LinearRegression()
        grid = None
    elif model_name == "Ridge":
        model = Ridge()
        grid = {"model__alpha": [0.1, 1.0, 10.0, 100.0]}
    elif model_name == "Lasso":
        model = Lasso(max_iter=20000, tol=1e-7)
        grid = {"model__alpha": [0.001, 0.01, 0.1, 1.0]}
    elif model_name == "DecisionTree":
        model = DecisionTreeRegressor(
            max_depth=3, min_samples_leaf=3, random_state=seed
        )
        grid = None
    elif model_name == "RandomForest":
        model = RandomForestRegressor(
            n_estimators=250,
            max_depth=3,
            min_samples_leaf=3,
            max_features=0.7,
            random_state=seed,
            n_jobs=1,
        )
        grid = None
    elif model_name == "GradientBoosting":
        model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.03,
            max_depth=2,
            min_samples_leaf=3,
            loss="huber",
            random_state=seed,
        )
        grid = None
    elif model_name == "NeuralNetwork":
        model = MLPRegressor(
            hidden_layer_sizes=(3,),
            activation="tanh",
            solver="lbfgs",
            alpha=1.0,
            max_iter=3000,
            random_state=seed,
        )
        grid = None
    else:
        raise KeyError(model_name)
    pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median", add_indicator=False, keep_empty_features=True
                ),
            ),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )
    return pipeline, grid


def fit_nested(
    model_name: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
) -> tuple[Pipeline, dict[str, Any]]:
    pipeline, grid = model_pipeline(model_name, seed)
    if not grid:
        pipeline.fit(x_train, y_train)
        return pipeline, {}
    inner_splits = min(5, max(3, len(x_train) // 4))
    inner = KFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="neg_mean_absolute_error",
        cv=inner,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(x_train, y_train)
    return search.best_estimator_, search.best_params_


def evaluate_cv(
    x: pd.DataFrame,
    y: pd.Series,
    model_name: str,
    scheme: str,
) -> CVResult:
    if scheme == "5fold":
        splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
    elif scheme == "loocv":
        splitter = LeaveOneOut()
    else:
        raise KeyError(scheme)
    predictions = pd.Series(np.nan, index=y.index, dtype=float)
    fold_ids = pd.Series(-1, index=y.index, dtype=int)
    chosen_params: list[dict[str, Any]] = []
    fold_maes: list[float] = []
    for fold_number, (train_pos, test_pos) in enumerate(splitter.split(x), start=1):
        train_index = x.index[train_pos]
        test_index = x.index[test_pos]
        estimator, params = fit_nested(
            model_name,
            x.loc[train_index],
            y.loc[train_index],
            SEED + fold_number,
        )
        prediction = estimator.predict(x.loc[test_index])
        predictions.loc[test_index] = prediction
        fold_ids.loc[test_index] = fold_number
        chosen_params.append(params)
        fold_maes.append(mean_absolute_error(y.loc[test_index], prediction))
    absolute_errors = (y - predictions).abs()
    return CVResult(
        predictions=predictions,
        fold_ids=fold_ids,
        chosen_params=chosen_params,
        mae=float(mean_absolute_error(y, predictions)),
        rmse=float(np.sqrt(mean_squared_error(y, predictions))),
        r2=float(r2_score(y, predictions)),
        mae_se=float(absolute_errors.std(ddof=1) / np.sqrt(len(absolute_errors))),
        fold_mae_mean=float(np.mean(fold_maes)),
        fold_mae_sd=float(np.std(fold_maes, ddof=1)) if len(fold_maes) > 1 else 0.0,
    )


def stable_param_summary(param_list: list[dict[str, Any]]) -> str:
    if not any(param_list):
        return "fixed_or_no_hyperparameters"
    normalized = [json.dumps(item, sort_keys=True) for item in param_list]
    counts = pd.Series(normalized).value_counts()
    return "; ".join(f"{key} (n={value})" for key, value in counts.items())


def add_annual_war_rows(performance: pd.DataFrame) -> pd.DataFrame:
    war = performance.loc[performance["target"].eq("target_war_3yr_cumulative")].copy()
    if war.empty:
        return performance
    war["target"] = "target_war_3yr_annual"
    war["target_label"] = TARGET_LABELS["target_war_3yr_annual"]
    for column in [
        "mae_5fold",
        "rmse_5fold",
        "mae_se_5fold",
        "fold_mae_mean_5fold",
        "fold_mae_sd_5fold",
        "mae_loocv",
        "rmse_loocv",
        "mae_se_loocv",
        "fold_mae_mean_loocv",
        "fold_mae_sd_loocv",
        "baseline_mae_5fold",
        "baseline_mae_loocv",
        "mae_improvement_vs_baseline_5fold",
        "mae_improvement_vs_baseline_loocv",
    ]:
        if column in war.columns:
            war[column] = war[column] / 3.0
    war["target_derivation_note"] = (
        "Derived by dividing cumulative-WAR actuals and predictions by 3; R2 and rankings are identical."
    )
    performance["target_derivation_note"] = performance.get(
        "target_derivation_note", pd.Series(index=performance.index, dtype=object)
    )
    return pd.concat([performance, war], ignore_index=True, sort=False)


def select_configuration(
    performance_direct: pd.DataFrame, role: str, target: str
) -> pd.Series:
    subset = performance_direct.loc[
        performance_direct["role"].eq(role) & performance_direct["target"].eq(target)
    ].copy()
    best = subset.loc[subset["mae_loocv"].idxmin()]
    threshold = best["mae_loocv"] + best["mae_se_loocv"]
    eligible = subset.loc[subset["mae_loocv"].le(threshold)].copy()
    eligible["complexity_rank"] = eligible["model"].map(COMPLEXITY_RANK)
    eligible = eligible.sort_values(
        ["complexity_rank", "mae_loocv", "cv_mae_gap_pct"], kind="stable"
    )
    chosen = eligible.iloc[0].copy()
    chosen["raw_best_loocv_model"] = best["model"]
    chosen["raw_best_loocv_layer"] = best["layer"]
    chosen["raw_best_loocv_family"] = best["family"]
    chosen["one_se_mae_threshold"] = threshold
    chosen["selection_rule"] = (
        "simplest configuration within one SE of the lowest nested-LOOCV MAE"
    )
    return chosen


def fit_full_model(
    frame: pd.DataFrame,
    target: str,
    features: list[str],
    model_name: str,
) -> tuple[Pipeline, dict[str, Any]]:
    subset = frame.loc[frame[target].notna()].copy()
    return fit_nested(model_name, subset[features], subset[target], SEED + 999)


def monte_carlo_shap(
    estimator: Pipeline,
    x: pd.DataFrame,
    background: pd.DataFrame,
    permutations: int = 40,
) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    values = np.zeros((len(x), x.shape[1]), dtype=float)
    x_values = x.to_numpy(dtype=float)
    background_values = background.to_numpy(dtype=float)
    for row_index, row in enumerate(x_values):
        contributions = np.zeros(x.shape[1], dtype=float)
        for _ in range(permutations):
            base = background_values[int(rng.integers(0, len(background_values)))].copy()
            order = rng.permutation(x.shape[1])
            current = base.copy()
            previous_prediction = float(
                estimator.predict(pd.DataFrame([current], columns=x.columns))[0]
            )
            for feature_index in order:
                current[feature_index] = row[feature_index]
                new_prediction = float(
                    estimator.predict(pd.DataFrame([current], columns=x.columns))[0]
                )
                contributions[feature_index] += new_prediction - previous_prediction
                previous_prediction = new_prediction
        values[row_index, :] = contributions / permutations
    return values


def plot_shap(
    shap_values: np.ndarray,
    x: pd.DataFrame,
    importance: pd.DataFrame,
    role: str,
    target: str,
    path: Path,
) -> None:
    top = importance.head(10)["feature"].tolist()
    indices = [x.columns.get_loc(feature) for feature in top]
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.55 * len(top) + 1.8)))
    cmap = plt.get_cmap("coolwarm")
    rng = np.random.default_rng(SEED)
    for display_index, (feature, feature_index) in enumerate(zip(top[::-1], indices[::-1])):
        feature_values = x[feature].to_numpy(float)
        finite = np.isfinite(feature_values)
        if finite.any() and np.nanmax(feature_values) > np.nanmin(feature_values):
            normalized = (feature_values - np.nanmin(feature_values)) / (
                np.nanmax(feature_values) - np.nanmin(feature_values)
            )
        else:
            normalized = np.full(len(feature_values), 0.5)
        normalized = np.where(np.isfinite(normalized), normalized, 0.5)
        jitter = rng.normal(0, 0.08, size=len(feature_values))
        ax.scatter(
            shap_values[:, feature_index],
            np.full(len(feature_values), display_index) + jitter,
            c=cmap(normalized),
            s=28,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.3,
        )
    ax.axvline(0, color="#64748B", linewidth=1)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top[::-1])
    ax.set_xlabel("Approximate SHAP contribution to prediction")
    ax.set_title(f"{role.title()} final model — {TARGET_LABELS[target]}")
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.text(
        0.99,
        0.01,
        "Color: low feature value (blue) → high feature value (red). Monte Carlo interventional SHAP.",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#475569",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def reason_for_outlier(row: pd.Series, sample_q25: float) -> str:
    reasons: list[str] = []
    if row.get("target_observed_sample", np.inf) < sample_q25:
        reasons.append("lower-quartile MLB playing-time sample")
    if pd.isna(row.get("source_age")):
        reasons.append("source age unavailable and median-imputed")
    elif abs(row.get("age_peak_delta", 0)) >= 5:
        reasons.append("source age far from estimated peak")
    if str(row.get("cross_asia_transfer", "False")) == "True":
        reasons.append("cross-Asia career path")
    if not reasons:
        reasons.append("injury/role/team-context effects not captured by season-level inputs")
    return "; ".join(reasons)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    training, candidates = prepare_frames()

    performance_records: list[dict[str, Any]] = []
    cv_cache: dict[tuple[str, str, str, str, str], dict[str, CVResult]] = {}
    total_configs = 0
    for role in ("batter", "pitcher"):
        for target in DIRECT_TARGETS[role]:
            for family, layers in FEATURE_SETS[role].items():
                for layer in layers:
                    total_configs += 1 if layer == "Baseline" else len(MODEL_NAMES)
    completed_configs = 0

    for role in ("batter", "pitcher"):
        role_frame = training.loc[training["mlb_role"].eq(role)].copy()
        for target in DIRECT_TARGETS[role]:
            model_frame = role_frame.loc[role_frame[target].notna()].copy()
            y = model_frame[target].astype(float)
            for family, layers in FEATURE_SETS[role].items():
                baseline_metrics: dict[str, float] | None = None
                family_rows: list[dict[str, Any]] = []
                for layer, features in layers.items():
                    models = ["BaselineLinear"] if layer == "Baseline" else MODEL_NAMES
                    for model_name in models:
                        x = model_frame[features].astype(float)
                        results: dict[str, CVResult] = {}
                        for scheme in ("5fold", "loocv"):
                            results[scheme] = evaluate_cv(x, y, model_name, scheme)
                        key = (role, target, family, layer, model_name)
                        cv_cache[key] = results
                        record = {
                            "role": role,
                            "target": target,
                            "target_label": TARGET_LABELS[target],
                            "family": family,
                            "layer": layer,
                            "model": model_name,
                            "n": len(model_frame),
                            "feature_count": len(features),
                            "features": " | ".join(features),
                            "mae_5fold": results["5fold"].mae,
                            "rmse_5fold": results["5fold"].rmse,
                            "r2_5fold": results["5fold"].r2,
                            "mae_se_5fold": results["5fold"].mae_se,
                            "fold_mae_mean_5fold": results["5fold"].fold_mae_mean,
                            "fold_mae_sd_5fold": results["5fold"].fold_mae_sd,
                            "mae_loocv": results["loocv"].mae,
                            "rmse_loocv": results["loocv"].rmse,
                            "r2_loocv": results["loocv"].r2,
                            "mae_se_loocv": results["loocv"].mae_se,
                            "fold_mae_mean_loocv": results["loocv"].fold_mae_mean,
                            "fold_mae_sd_loocv": results["loocv"].fold_mae_sd,
                            "cv_mae_gap_pct": abs(results["5fold"].mae - results["loocv"].mae)
                            / max(results["loocv"].mae, 1e-12),
                            "nested_tuning_5fold": stable_param_summary(
                                results["5fold"].chosen_params
                            ),
                            "nested_tuning_loocv": stable_param_summary(
                                results["loocv"].chosen_params
                            ),
                        }
                        if layer == "Baseline":
                            baseline_metrics = {
                                "5fold": results["5fold"].mae,
                                "loocv": results["loocv"].mae,
                            }
                        family_rows.append(record)
                        completed_configs += 1
                        print(
                            f"completed={completed_configs}/{total_configs} role={role} target={target} "
                            f"family={family} layer={layer} model={model_name} "
                            f"LOOCV_MAE={record['mae_loocv']:.4f}",
                            flush=True,
                        )
                assert baseline_metrics is not None
                for record in family_rows:
                    record["baseline_mae_5fold"] = baseline_metrics["5fold"]
                    record["baseline_mae_loocv"] = baseline_metrics["loocv"]
                    record["mae_improvement_vs_baseline_5fold"] = (
                        baseline_metrics["5fold"] - record["mae_5fold"]
                    )
                    record["mae_improvement_vs_baseline_loocv"] = (
                        baseline_metrics["loocv"] - record["mae_loocv"]
                    )
                    record["mae_improvement_pct_vs_baseline_loocv"] = (
                        baseline_metrics["loocv"] - record["mae_loocv"]
                    ) / max(baseline_metrics["loocv"], 1e-12)
                    record["beats_baseline_loocv"] = record["mae_loocv"] < baseline_metrics["loocv"]
                    performance_records.append(record)

    performance_direct = pd.DataFrame(performance_records)
    performance = add_annual_war_rows(performance_direct.copy())
    performance.to_csv(
        OUTPUT_DIR / "model_performance_comparison.csv", index=False, encoding="utf-8-sig"
    )

    selected_rows: list[pd.Series] = []
    for role in ("batter", "pitcher"):
        for target in DIRECT_TARGETS[role]:
            selected_rows.append(select_configuration(performance_direct, role, target))
    selections = pd.DataFrame(selected_rows).reset_index(drop=True)
    selections["normalized_loocv_mae"] = selections.apply(
        lambda row: row["mae_loocv"]
        / training.loc[
            training["mlb_role"].eq(row["role"]) & training[row["target"]].notna(),
            row["target"],
        ].std(ddof=1),
        axis=1,
    )
    selections["is_primary_role_target"] = False
    for role in ("batter", "pitcher"):
        role_indices = selections.index[selections["role"].eq(role)]
        best_index = selections.loc[role_indices, "normalized_loocv_mae"].idxmin()
        selections.loc[best_index, "is_primary_role_target"] = True
    selections.to_csv(
        OUTPUT_DIR / "final_model_selection.csv", index=False, encoding="utf-8-sig"
    )

    all_actual_predictions: list[dict[str, Any]] = []
    all_shap_values: list[dict[str, Any]] = []
    importance_tables: list[pd.DataFrame] = []
    deployment_models: dict[tuple[str, str], dict[str, Any]] = {}
    for _, selected in selections.iterrows():
        role = selected["role"]
        target = selected["target"]
        features = [item.strip() for item in selected["features"].split("|")]
        model_name = selected["model"]
        role_frame = training.loc[training["mlb_role"].eq(role)].copy()
        scored = role_frame.loc[role_frame[target].notna()].copy()
        estimator, full_params = fit_full_model(role_frame, target, features, model_name)
        key = (role, target, selected["family"], selected["layer"], model_name)
        loo = cv_cache[key]["loocv"]
        bundle = {
            "estimator": estimator,
            "role": role,
            "target": target,
            "target_label": TARGET_LABELS[target],
            "features": features,
            "family": selected["family"],
            "layer": selected["layer"],
            "model_name": model_name,
            "full_fit_hyperparameters": full_params,
            "training_n": len(scored),
            "training_feature_min": scored[features].min(numeric_only=True).to_dict(),
            "training_feature_max": scored[features].max(numeric_only=True).to_dict(),
            "training_feature_median": scored[features].median(numeric_only=True).to_dict(),
            "target_window_definition": "complete three-calendar-season window through 2025",
            "random_seed": SEED,
        }
        model_path = MODEL_DIR / f"{role}_{target}.joblib"
        joblib.dump(bundle, model_path)
        deployment_models[(role, target)] = bundle

        full_predictions = estimator.predict(role_frame[features])
        full_prediction_series = pd.Series(full_predictions, index=role_frame.index)
        for row_index, player in role_frame.iterrows():
            has_actual = not pd.isna(player[target])
            oof_prediction = loo.predictions.get(row_index, np.nan)
            prediction = oof_prediction if has_actual else full_prediction_series.loc[row_index]
            if target == "target_war_3yr_cumulative":
                partial_actual = player.get("partial_war_sum")
            else:
                partial_actual = player.get("partial_rate_weighted")
            all_actual_predictions.append(
                {
                    "player_name": player["player_name"],
                    "role": role,
                    "source_league": player["source_league"],
                    "source_season": player["source_season"],
                    "target": target,
                    "target_label": TARGET_LABELS[target],
                    "target_window_start": player["target_window_start"],
                    "target_window_end": player["target_window_end"],
                    "target_window_complete": player["target_window_complete"],
                    "actual": player[target] if has_actual else np.nan,
                    "partial_actual_through_2025": partial_actual,
                    "prediction": prediction,
                    "prediction_type": "nested_LOOCV_OOF" if has_actual else "full_fit_right_censored",
                    "error": player[target] - prediction if has_actual else np.nan,
                    "absolute_error": abs(player[target] - prediction) if has_actual else np.nan,
                    "selected_family": selected["family"],
                    "selected_layer": selected["layer"],
                    "selected_model": model_name,
                    "target_observed_sample": player["target_observed_sample"],
                    "source_age": player["source_age"],
                    "age_peak_delta": player["age_peak_delta"],
                    "cross_asia_transfer": player["cross_asia_transfer"],
                    "asia_career_path": player["asia_career_path"],
                }
            )

        if bool(selected["is_primary_role_target"]):
            shap_values = monte_carlo_shap(
                estimator, scored[features], scored[features], permutations=40
            )
            importance_rows: list[dict[str, Any]] = []
            for feature_index, feature in enumerate(features):
                feature_values = scored[feature].to_numpy(float)
                finite = np.isfinite(feature_values)
                if finite.sum() >= 3 and len(np.unique(feature_values[finite])) > 1:
                    direction, _ = spearmanr(
                        feature_values[finite], shap_values[finite, feature_index]
                    )
                else:
                    direction = 0.0
                importance_rows.append(
                    {
                        "role": role,
                        "target": target,
                        "feature": feature,
                        "mean_abs_shap": float(np.mean(np.abs(shap_values[:, feature_index]))),
                        "mean_shap": float(np.mean(shap_values[:, feature_index])),
                        "feature_value_shap_spearman": float(direction) if np.isfinite(direction) else 0.0,
                        "direction_interpretation": (
                            "higher feature values tend to raise prediction"
                            if direction > 0.15
                            else "higher feature values tend to lower prediction"
                            if direction < -0.15
                            else "no stable monotonic direction"
                        ),
                        "shap_method": "Monte Carlo interventional Shapley approximation (40 permutations/player)",
                    }
                )
                for position, (player_index, player) in enumerate(scored.iterrows()):
                    all_shap_values.append(
                        {
                            "player_name": player["player_name"],
                            "role": role,
                            "target": target,
                            "feature": feature,
                            "feature_value": player[feature],
                            "shap_value": shap_values[position, feature_index],
                        }
                    )
            importance = pd.DataFrame(importance_rows).sort_values(
                "mean_abs_shap", ascending=False
            )
            importance["importance_rank"] = range(1, len(importance) + 1)
            importance_tables.append(importance)
            plot_shap(
                shap_values,
                scored[features],
                importance,
                role,
                target,
                FIGURE_DIR / f"shap_{role}_final.png",
            )
            primary_path = MODEL_DIR / f"{role}_final.joblib"
            joblib.dump(bundle, primary_path)

    actual_predictions = pd.DataFrame(all_actual_predictions)
    annual = actual_predictions.loc[
        actual_predictions["target"].eq("target_war_3yr_cumulative")
    ].copy()
    annual["target"] = "target_war_3yr_annual"
    annual["target_label"] = TARGET_LABELS["target_war_3yr_annual"]
    for column in ["actual", "partial_actual_through_2025", "prediction", "error", "absolute_error"]:
        annual[column] = annual[column] / 3.0
    actual_predictions = pd.concat([actual_predictions, annual], ignore_index=True, sort=False)
    actual_predictions.to_csv(
        OUTPUT_DIR / "actual_vs_predicted_final_models.csv",
        index=False,
        encoding="utf-8-sig",
    )

    importance_all = pd.concat(importance_tables, ignore_index=True, sort=False)
    importance_all.to_csv(
        OUTPUT_DIR / "shap_feature_importance.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(all_shap_values).to_csv(
        OUTPUT_DIR / "shap_values_by_player.csv", index=False, encoding="utf-8-sig"
    )

    outlier_rows: list[pd.DataFrame] = []
    for role in ("batter", "pitcher"):
        primary_target = selections.loc[
            selections["role"].eq(role) & selections["is_primary_role_target"], "target"
        ].iloc[0]
        subset = actual_predictions.loc[
            actual_predictions["role"].eq(role)
            & actual_predictions["target"].eq(primary_target)
            & actual_predictions["actual"].notna()
        ].copy()
        sample_q25 = subset["target_observed_sample"].quantile(0.25)
        subset = subset.nlargest(5, "absolute_error")
        subset["possible_reason"] = subset.apply(
            lambda row: reason_for_outlier(row, sample_q25), axis=1
        )
        outlier_rows.append(subset)
    outliers = pd.concat(outlier_rows, ignore_index=True, sort=False)
    outliers.to_csv(OUTPUT_DIR / "outlier_players.csv", index=False, encoding="utf-8-sig")

    case_names = [
        "Shohei Ohtani",
        "Yoshinobu Yamamoto",
        "Ichiro Suzuki",
        "Yu Darvish",
        "Hideo Nomo",
    ]
    case_rows: list[dict[str, Any]] = []
    for role in ("batter", "pitcher"):
        primary_target = selections.loc[
            selections["role"].eq(role) & selections["is_primary_role_target"], "target"
        ].iloc[0]
        reference = actual_predictions.loc[
            actual_predictions["role"].eq(role)
            & actual_predictions["target"].eq(primary_target)
            & actual_predictions["actual"].notna()
        ]
        median_actual = float(reference["actual"].median())
        higher_is_better = primary_target != "target_fip_3yr"
        for player_name in case_names:
            match = actual_predictions.loc[
                actual_predictions["player_name"].eq(player_name)
                & actual_predictions["role"].eq(role)
                & actual_predictions["target"].eq(primary_target)
            ]
            if match.empty:
                continue
            row = match.iloc[0]
            comparison_actual = (
                row["actual"] if not pd.isna(row["actual"]) else row["partial_actual_through_2025"]
            )
            predicted_good = row["prediction"] >= median_actual if higher_is_better else row["prediction"] <= median_actual
            actual_good = comparison_actual >= median_actual if higher_is_better else comparison_actual <= median_actual
            case_rows.append(
                {
                    "player_name": player_name,
                    "role": role,
                    "target": primary_target,
                    "actual_or_partial": comparison_actual,
                    "prediction": row["prediction"],
                    "training_actual_median": median_actual,
                    "predicted_success_direction": predicted_good,
                    "actual_success_direction": actual_good,
                    "direction_match": predicted_good == actual_good,
                    "validation_status": (
                        "complete_window_OOF" if not pd.isna(row["actual"]) else "right_censored_partial_actual"
                    ),
                    "notes": (
                        "Partial actual is not used for scored accuracy."
                        if pd.isna(row["actual"])
                        else "Direction compares prediction and actual with the training median."
                    ),
                }
            )
    case_studies = pd.DataFrame(case_rows)
    case_studies.to_csv(
        OUTPUT_DIR / "validation_case_studies.csv", index=False, encoding="utf-8-sig"
    )

    candidate_predictions = candidates[
        [
            "player_name",
            "normalized_name",
            "source_league",
            "source_role",
            "source_season",
            "source_age",
            "source_age_method",
            "candidate_screen",
            "origin_scope_warning",
        ]
    ].copy()
    for (role, target), bundle in deployment_models.items():
        mask = candidate_predictions["source_role"].eq("batting" if role == "batter" else "pitching")
        features = bundle["features"]
        predictions = bundle["estimator"].predict(candidates.loc[mask, features])
        column = f"predicted_{target.replace('target_', '')}"
        candidate_predictions.loc[mask, column] = predictions
        candidate_predictions.loc[mask, f"model_for_{column}"] = (
            f"{bundle['family']}|{bundle['layer']}|{bundle['model_name']}"
        )
    if "predicted_war_3yr_cumulative" in candidate_predictions.columns:
        candidate_predictions["predicted_war_3yr_annual"] = (
            candidate_predictions["predicted_war_3yr_cumulative"] / 3.0
        )
    candidate_predictions["prediction_scope_note"] = (
        "Research screening only; 2025 player origin is not available, and foreign imports may be included."
    )
    candidate_predictions.to_csv(
        OUTPUT_DIR / "current_asia_2025_predictions.csv", index=False, encoding="utf-8-sig"
    )

    deviations = pd.DataFrame(
        [
            {
                "topic": "Right-censored MLB windows",
                "prompt_default": "Use all 76 players as first-3-year targets",
                "implemented": "Exclude 8 windows ending after 2025 from scored CV; retain full-fit predictions and partial actuals.",
                "reason": "Future seasons are unobserved; treating them as zero would bias recent players downward.",
            },
            {
                "topic": "XGBoost",
                "prompt_default": "Conservative XGBoost candidate",
                "implemented": "Conservative sklearn GradientBoostingRegressor used as the boosting candidate.",
                "reason": "The reusable Python environment has no xgboost package; no dependency was downloaded. Candidate list was explicitly optional.",
            },
            {
                "topic": "Neural network",
                "prompt_default": "Try, then justify exclusion or inclusion",
                "implemented": "Small 3-unit tanh MLP with L2 alpha=1 and LBFGS evaluated under both nested schemes.",
                "reason": "Meets the requested empirical test while sharply limiting capacity for n=22/46.",
            },
            {
                "topic": "NPB age curve",
                "prompt_default": "League-specific OPS/ERA peak age",
                "implemented": "Source age back-calculated from MLB age when available; NPB transfer-sample quadratic curve with boundary fallback age 27.",
                "reason": "NPB tiering age is entirely missing, so a true leaguewide NPB age curve cannot be computed from allowed inputs.",
            },
            {
                "topic": "Annual WAR target",
                "prompt_default": "Try cumulative and annual-average WAR",
                "implemented": "Annual WAR metrics/predictions derived as cumulative WAR divided by 3 rather than refitting.",
                "reason": "With a fixed complete 3-year window this is an exact linear rescaling and cannot change R2 or model ranking.",
            },
            {
                "topic": "SHAP implementation",
                "prompt_default": "SHAP feature importance",
                "implemented": "Model-agnostic Monte Carlo interventional Shapley approximation, 40 permutations/player.",
                "reason": "The deployment Python environment has no shap package; the approximation works for every candidate model without changing the saved model runtime.",
            },
            {
                "topic": "SHAP top-10 count",
                "prompt_default": "Report the top 10 features",
                "implemented": "Report every selected feature; each final baseline model has one selected feature.",
                "reason": "A top-10 list cannot contain ten distinct features when the validated final model intentionally contains only one input.",
            },
        ]
    )
    deviations.to_csv(
        OUTPUT_DIR / "methodological_deviations.csv", index=False, encoding="utf-8-sig"
    )

    pair_comparison_rows: list[dict[str, Any]] = []
    pitcher_perf = performance_direct.loc[performance_direct["role"].eq("pitcher")]
    for target in DIRECT_TARGETS["pitcher"]:
        for family in ("A_FIP_centered", "B_component_centered"):
            subset = pitcher_perf.loc[
                pitcher_perf["target"].eq(target) & pitcher_perf["family"].eq(family)
            ]
            best = subset.loc[subset["mae_loocv"].idxmin()]
            pair_comparison_rows.append(
                {
                    "target": target,
                    "family": family,
                    "best_layer": best["layer"],
                    "best_model": best["model"],
                    "best_mae_loocv": best["mae_loocv"],
                    "best_rmse_loocv": best["rmse_loocv"],
                    "best_r2_loocv": best["r2_loocv"],
                    "beats_family_baseline": best["beats_baseline_loocv"],
                }
            )
    family_comparison = pd.DataFrame(pair_comparison_rows)
    family_comparison.to_csv(
        OUTPUT_DIR / "pitcher_fip_vs_components_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    layer_summary = (
        performance_direct.sort_values("mae_loocv")
        .groupby(["role", "target", "family", "layer"], as_index=False)
        .first()[
            [
                "role",
                "target",
                "family",
                "layer",
                "model",
                "mae_5fold",
                "mae_loocv",
                "rmse_loocv",
                "r2_loocv",
                "mae_improvement_pct_vs_baseline_loocv",
            ]
        ]
    )
    layer_summary.to_csv(
        OUTPUT_DIR / "layer_performance_summary.csv", index=False, encoding="utf-8-sig"
    )

    validation_checks = pd.DataFrame(
        [
            {
                "check": "all_76_source_pairs_created",
                "pass": len(training) == 76,
                "observed": len(training),
                "expected": 76,
            },
            {
                "check": "fivefold_and_loocv_for_every_direct_configuration",
                "pass": len(performance_direct) == total_configs
                and performance_direct[["mae_5fold", "mae_loocv"]].notna().all().all(),
                "observed": len(performance_direct),
                "expected": total_configs,
            },
            {
                "check": "baseline_comparison_present",
                "pass": performance_direct["baseline_mae_loocv"].notna().all(),
                "observed": int(performance_direct["baseline_mae_loocv"].notna().sum()),
                "expected": len(performance_direct),
            },
            {
                "check": "pitcher_fip_vs_components_present",
                "pass": len(family_comparison) == 4,
                "observed": len(family_comparison),
                "expected": 4,
            },
            {
                "check": "all_four_layers_present",
                "pass": set(layer_summary["layer"]) == {"Baseline", "Process", "Adjusted", "Combined"},
                "observed": ",".join(sorted(set(layer_summary["layer"]))),
                "expected": "Adjusted,Baseline,Combined,Process",
            },
            {
                "check": "neural_network_empirically_tested",
                "pass": "NeuralNetwork" in set(performance_direct["model"]),
                "observed": int(performance_direct["model"].eq("NeuralNetwork").sum()),
                "expected": ">0",
            },
            {
                "check": "shap_all_selected_features_available_for_primary_models",
                "pass": importance_all.groupby("role").size().ge(1).all(),
                "observed": int(importance_all["role"].nunique()),
                "expected": 2,
            },
            {
                "check": "outliers_identified_for_batter_and_pitcher",
                "pass": outliers["role"].nunique() == 2,
                "observed": int(outliers["role"].nunique()),
                "expected": 2,
            },
            {
                "check": "at_least_three_named_case_studies",
                "pass": case_studies["player_name"].nunique() >= 3,
                "observed": int(case_studies["player_name"].nunique()),
                "expected": ">=3",
            },
            {
                "check": "reusable_primary_models_saved",
                "pass": (MODEL_DIR / "batter_final.joblib").exists()
                and (MODEL_DIR / "pitcher_final.joblib").exists(),
                "observed": int((MODEL_DIR / "batter_final.joblib").exists())
                + int((MODEL_DIR / "pitcher_final.joblib").exists()),
                "expected": 2,
            },
            {
                "check": "methodological_deviations_documented",
                "pass": len(deviations) >= 1,
                "observed": len(deviations),
                "expected": ">=1",
            },
        ]
    )
    validation_checks.to_csv(
        OUTPUT_DIR / "model_validation_checks.csv", index=False, encoding="utf-8-sig"
    )

    primary_summary = selections.loc[selections["is_primary_role_target"]].copy()
    summary = {
        "status": "complete" if validation_checks["pass"].all() else "validation_failed",
        "training_pairs": len(training),
        "complete_windows": int(training["target_window_complete"].sum()),
        "right_censored_windows": int((~training["target_window_complete"]).sum()),
        "direct_model_configurations": len(performance_direct),
        "validation_checks_passed": int(validation_checks["pass"].sum()),
        "validation_checks_total": len(validation_checks),
        "failed_checks": validation_checks.loc[~validation_checks["pass"], "check"].tolist(),
        "primary_models": primary_summary[
            [
                "role",
                "target",
                "family",
                "layer",
                "model",
                "n",
                "mae_5fold",
                "mae_loocv",
                "rmse_loocv",
                "r2_loocv",
                "normalized_loocv_mae",
            ]
        ].to_dict("records"),
        "case_study_direction_matches": int(case_studies["direction_match"].sum()),
        "case_study_rows": len(case_studies),
        "current_2025_predictions": len(candidate_predictions),
    }
    (OUTPUT_DIR / "modeling_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if not validation_checks["pass"].all():
        raise RuntimeError("Model validation failed; see model_validation_checks.csv")


if __name__ == "__main__":
    main()
