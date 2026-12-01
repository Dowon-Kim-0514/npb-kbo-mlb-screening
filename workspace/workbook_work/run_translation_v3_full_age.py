#!/usr/bin/env python3
"""Run translation-model v3 with the completed 76-player actual-age patch.

This script intentionally imports and reuses the v2 implementation so that the
model grid, folds, one-standard-error selection rule, and contract-value logic
remain methodologically identical.  Only the NPB tiering input is rerouted to
the v2 age patch, and all outputs are written to a new v3 directory.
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
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(".")
SCRIPT_DIR = WORKSPACE / "workbook_work"
V2_SCRIPT = SCRIPT_DIR / "run_translation_v2_search.py"
V2_OUTPUT = WORKSPACE / "outputs" / "Model_1(translation_v2_full_search)"
V3_OUTPUT = WORKSPACE / "outputs" / "Model_1(translation_v3_full_age)"
PATCH_NPB = (
    WORKSPACE
    / "outputs"
    / "npb_age_patch_v2_20260812"
    / "Data_cleaning(tiering)"
    / "NPB"
)
DESKTOP_TIERING = Path(
    "external_input /Stats/2026 summer/project/Baseball _Data/codex/"
    "Data_cleaning(tiering)"
)


def load_v2_module():
    spec = importlib.util.spec_from_file_location("translation_v2_reused", V2_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import v2 script: {V2_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def directory_manifest(root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rows.append(
            {
                "relative_path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return pd.DataFrame(rows)


def same_manifest(before: pd.DataFrame, after: pd.DataFrame) -> tuple[bool, pd.DataFrame]:
    merged = before.merge(
        after,
        on="relative_path",
        how="outer",
        suffixes=("_before", "_after"),
        indicator=True,
    )
    merged["unchanged"] = (
        (merged["_merge"] == "both")
        & (merged["size_bytes_before"] == merged["size_bytes_after"])
        & (merged["sha256_before"] == merged["sha256_after"])
    )
    return bool(merged["unchanged"].all()), merged


def write_alias(source: Path, destination: Path) -> None:
    if source.exists():
        shutil.copyfile(source, destination)


def format_number(value, digits=3):
    if pd.isna(value):
        return "NA"
    return f"{float(value):.{digits}f}"


def enrich_actual_age(v2, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    source_tags = []
    lookup_ages = []
    for row in out.itertuples(index=False):
        tier_row, _, _ = v2.prep.find_player_row(
            str(row.source_league),
            str(row.source_role),
            int(row.source_season),
            str(row.normalized_name),
        )
        if tier_row is None:
            source_tags.append("not_found")
            lookup_ages.append(np.nan)
            continue
        age = pd.to_numeric(pd.Series([tier_row.get("age")]), errors="coerce").iloc[0]
        tag = tier_row.get("age_source")
        if pd.isna(tag) or not str(tag).strip():
            tag = "actual_kbo_age" if str(row.source_league).upper() == "KBO" else "unknown"
        source_tags.append(str(tag))
        lookup_ages.append(age)
    out["source_age_v3"] = lookup_ages
    out["source_age_method_v3"] = source_tags
    out["source_age_actual_available_v3"] = pd.to_numeric(
        out["source_age_v3"], errors="coerce"
    ).notna()
    # The v2 builder already read the rerouted tiering row; verify, then use the
    # explicit lookup as the canonical v3 field.
    out["source_age_builder_matches_lookup"] = np.isclose(
        pd.to_numeric(out["source_age_actual"], errors="coerce"),
        pd.to_numeric(out["source_age_v3"], errors="coerce"),
        equal_nan=True,
    )
    out["source_age_actual"] = pd.to_numeric(out["source_age_v3"], errors="coerce")
    out["source_age_method_v2"] = out["source_age_method_v3"]
    out["source_age_actual_available"] = out["source_age_actual"].notna()
    return out


def selections_with_baseline(performance: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    out = selections.copy()
    baseline = performance.loc[
        performance["experiment_id"].eq("baseline_none")
        & performance["layer"].eq("Baseline")
        & performance["model"].eq("OLS"),
        ["role", "target", "mae_loocv", "r2_loocv", "n"],
    ].rename(
        columns={"mae_loocv": "baseline_mae_check", "r2_loocv": "baseline_r2_loocv", "n": "baseline_n"}
    )
    out = out.merge(baseline, on=["role", "target"], how="left")
    out["baseline_mae_consistent"] = np.isclose(
        out["baseline_mae_loocv"], out["baseline_mae_check"], equal_nan=True
    )
    out["selected_beats_baseline"] = out["mae_loocv"] < out["baseline_mae_loocv"] - 1e-12
    return out


def build_v2_v3_comparison(v2_selection_path: Path, v3_selection: pd.DataFrame) -> pd.DataFrame:
    v2_sel = pd.read_csv(v2_selection_path)
    v2_sel = v2_sel.copy()
    wanted = [
        "role",
        "target",
        "n",
        "baseline_mae_loocv",
        "mae_loocv",
        "r2_loocv",
        "age_curve",
        "missing_age_strategy",
        "experiment_id",
        "baseline_retained",
    ]
    for col in wanted:
        if col not in v2_sel.columns:
            v2_sel[col] = np.nan
    v2_part = v2_sel[wanted].rename(columns={c: f"v2_{c}" for c in wanted if c not in {"role", "target"}})
    v3_part = v3_selection[wanted + ["selected_beats_baseline"]].rename(
        columns={c: f"v3_{c}" for c in wanted + ["selected_beats_baseline"] if c not in {"role", "target"}}
    )
    comp = v2_part.merge(v3_part, on=["role", "target"], how="outer")
    comp["baseline_mae_absolute_difference_v3_vs_v2"] = (
        pd.to_numeric(comp["v3_baseline_mae_loocv"], errors="coerce")
        - pd.to_numeric(comp["v2_baseline_mae_loocv"], errors="coerce")
    ).abs()
    comp["selected_mae_change_v3_minus_v2"] = (
        pd.to_numeric(comp["v3_mae_loocv"], errors="coerce")
        - pd.to_numeric(comp["v2_mae_loocv"], errors="coerce")
    )
    comp["selected_mae_improvement_v3_vs_v2"] = -comp["selected_mae_change_v3_minus_v2"]
    comp["newly_beats_baseline_in_v3"] = (
        comp["v3_selected_beats_baseline"].fillna(False)
        & comp["v2_baseline_retained"].fillna(False)
    )
    comp["v3_conclusion"] = np.where(
        comp["v3_baseline_retained"].fillna(False),
        "baseline_remains_selected_by_1se",
        "age_adjusted_model_selected_by_1se",
    )
    return comp.sort_values(["role", "target"]).reset_index(drop=True)


def build_contract_v3(
    v3_history: pd.DataFrame,
    v3_candidates: pd.DataFrame,
    training: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    v2_hist = pd.read_csv(V2_OUTPUT / "contract_value_predictions_v2_76.csv")
    v2_cand = pd.read_csv(V2_OUTPUT / "contract_value_predictions_v2_2025_candidates.csv")

    war_hist = v3_history[v3_history["target"].eq("target_war_3yr_cumulative")][
        ["normalized_name", "role", "prediction"]
    ].rename(columns={"prediction": "predicted_war_v3"})
    hist = v2_hist.merge(war_hist, on=["normalized_name", "role"], how="left", validate="one_to_one")
    age_lookup = training[
        ["normalized_name", "mlb_role", "source_age_actual", "source_age_method_v3"]
    ].drop_duplicates(["normalized_name", "mlb_role"]).rename(
        columns={
            "mlb_role": "role",
            "source_age_actual": "source_age_actual_v3",
        }
    )
    hist = hist.merge(age_lookup, on=["normalized_name", "role"], how="left", validate="one_to_one")
    hist["preliminary_contract_value_v3_usd"] = (
        hist["predicted_war_v3"].clip(lower=0) * hist["position_dollar_per_war_usd"]
    )
    hist["predicted_war_change_v3_minus_v2"] = (
        hist["predicted_war_v3"] - hist["predicted_war_v2"]
    )
    hist["contract_value_change_v3_minus_v2_usd"] = (
        hist["preliminary_contract_value_v3_usd"] - hist["preliminary_contract_value_v2_usd"]
    )
    hist["valuation_disclaimer_ko"] = "예비 결과 — 정확도 예측이 아니라 파이프라인 검증 목적."
    hist["valuation_disclaimer_en"] = (
        "PRELIMINARY RESULT — pipeline validation only, not an accurate or decision-ready contract valuation."
    )

    war_cand = v3_candidates[
        ["normalized_name", "mlb_role", "predicted_target_war_3yr_cumulative"]
    ].rename(columns={"mlb_role": "role", "predicted_target_war_3yr_cumulative": "predicted_war_v3"})
    cand = v2_cand.merge(war_cand, on=["normalized_name", "role"], how="left", validate="one_to_one")
    cand["preliminary_contract_value_v3_usd"] = (
        cand["predicted_war_v3"].clip(lower=0) * cand["position_dollar_per_war_usd"]
    )
    cand["predicted_war_change_v3_minus_v2"] = (
        cand["predicted_war_v3"] - cand["predicted_war_v2"]
    )
    cand["contract_value_change_v3_minus_v2_usd"] = (
        cand["preliminary_contract_value_v3_usd"] - cand["preliminary_contract_value_v2_usd"]
    )
    cand["valuation_disclaimer_ko"] = "예비 결과 — 정확도 예측이 아니라 파이프라인 검증 목적."
    cand["valuation_disclaimer_en"] = (
        "PRELIMINARY RESULT — pipeline validation only, not an accurate or decision-ready contract valuation."
    )

    case_names = ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]
    cases = hist[hist["player_name"].isin(case_names)].copy()
    order = {name: idx for idx, name in enumerate(case_names)}
    cases["case_order"] = cases["player_name"].map(order)
    cases = cases.sort_values("case_order").drop(columns="case_order")
    return hist, cand, cases


def make_summary(comparison: pd.DataFrame, age_audit: pd.DataFrame, cases: pd.DataFrame, validation: pd.DataFrame) -> str:
    new_targets = comparison.loc[comparison["newly_beats_baseline_in_v3"], "target"].tolist()
    retained = comparison.loc[comparison["v3_baseline_retained"].fillna(False), "target"].tolist()
    age_min = age_audit["source_age_actual"].min()
    age_max = age_audit["source_age_actual"].max()
    age_median = age_audit["source_age_actual"].median()
    lines = [
        "# Translation Model v3 — Full Actual-Age Rerun",
        "",
        "## Executive conclusion",
        "",
        (
            "The v3 rerun preserves the v2 model grid, 5-fold/LOOCV evaluation, and "
            "one-standard-error selection rule while replacing the partial-age input with "
            f"actual ages for {int(age_audit['source_age_actual'].notna().sum())} of "
            f"{len(age_audit)} training players."
        ),
        "",
    ]
    if new_targets:
        lines.append("Targets newly selecting a non-baseline model: " + ", ".join(new_targets) + ".")
    else:
        lines.append("No previously baseline-retained target newly selected an age-adjusted model under the 1-SE rule.")
    lines.append("Targets still selecting baseline: " + (", ".join(retained) if retained else "none") + ".")
    lines += [
        "",
        "## v2 versus v3",
        "",
        "| Role | Target | v2 baseline MAE | v2 selected MAE | v3 baseline MAE | v3 selected MAE | v3 R² | v3 curve | v3 decision |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.role} | {row.target} | {format_number(row.v2_baseline_mae_loocv)} | "
            f"{format_number(row.v2_mae_loocv)} | {format_number(row.v3_baseline_mae_loocv)} | "
            f"{format_number(row.v3_mae_loocv)} | {format_number(row.v3_r2_loocv)} | "
            f"{row.v3_age_curve} | {row.v3_conclusion} |"
        )
    lines += [
        "",
        "## Age-data validation",
        "",
        f"All {len(age_audit)} players have an actual source-season age. The observed range is "
        f"{age_min:.0f}–{age_max:.0f} years (median {age_median:.1f}); all values pass the "
        "predeclared plausibility band of 18–40 years.",
        "",
        "## Preliminary contract-value case studies",
        "",
        "> **예비 결과 — 정확도 예측이 아니라 파이프라인 검증 목적.** These values are not decision-ready contract valuations.",
        "",
        "| Player | Role | v2 predicted WAR | v3 predicted WAR | v2 value | v3 value | Change |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in cases.itertuples(index=False):
        lines.append(
            f"| {row.player_name} | {row.role} | {row.predicted_war_v2:.3f} | "
            f"{row.predicted_war_v3:.3f} | ${row.preliminary_contract_value_v2_usd:,.0f} | "
            f"${row.preliminary_contract_value_v3_usd:,.0f} | ${row.contract_value_change_v3_minus_v2_usd:,.0f} |"
        )
    lines += [
        "",
        "## Validation status",
        "",
    ]
    for row in validation.itertuples(index=False):
        lines.append(f"- **{row.status}** — {row.check}: {row.details}")
    lines += [
        "",
        "## Interpretation",
        "",
        "A larger actual-age sample does not automatically guarantee lower out-of-sample error. "
        "The 1-SE rule intentionally favors the simpler baseline when its error is statistically "
        "indistinguishable from a more complex age-adjusted alternative. Therefore, any target that "
        "remains at baseline is evidence against the hypothesis that missing age alone explained v2, "
        "not a failed rerun.",
        "",
        "All contract-value figures remain preliminary pipeline checks, not accuracy claims or recommendations.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    if not V2_OUTPUT.exists():
        raise FileNotFoundError(f"Missing v2 output: {V2_OUTPUT}")
    if not PATCH_NPB.exists():
        raise FileNotFoundError(f"Missing NPB age patch: {PATCH_NPB}")
    if V3_OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing v3 output: {V3_OUTPUT}")
    V3_OUTPUT.mkdir(parents=True)

    v2_before = directory_manifest(V2_OUTPUT)
    v2_before.to_csv(V3_OUTPUT / "v2_preservation_manifest_before.csv", index=False)

    v2 = load_v2_module()
    v2.OUTPUT = V3_OUTPUT
    v2.FIGURES = V3_OUTPUT / "figures"
    v2.MODELS = V3_OUTPUT / "models"
    v2.FIGURES.mkdir()
    v2.MODELS.mkdir()

    def v3_file_path(league: str, role: str, season: int) -> Path:
        league_upper = str(league).upper()
        if league_upper == "NPB":
            return PATCH_NPB / f"npb_{role}_{int(season)}.csv"
        return DESKTOP_TIERING / league_upper / f"{league_upper.lower()}_{role}_{int(season)}.csv"

    v2.prep.file_path = v3_file_path
    v2.prep.load_season.cache_clear()

    v2.log_progress("v3", "start", "Full-age rerun; v2 methodology reused unchanged")
    domestic, foreign, candidates = v2.build_training_and_candidates()
    domestic = enrich_actual_age(v2, domestic)
    foreign = enrich_actual_age(v2, foreign)
    candidates = enrich_actual_age(v2, candidates)
    domestic.to_csv(V3_OUTPUT / "model_input_training_v3.csv", index=False)
    foreign.to_csv(V3_OUTPUT / "model_input_foreign_import_v3.csv", index=False)
    candidates.to_csv(V3_OUTPUT / "model_input_2025_candidates_v3.csv", index=False)

    age_audit = domestic[
        [
            "player_name",
            "normalized_name",
            "source_league",
            "source_role",
            "source_season",
            "source_age_actual",
            "source_age_method_v3",
            "source_age_builder_matches_lookup",
        ]
    ].copy()
    age_audit["plausible_18_to_40"] = age_audit["source_age_actual"].between(18, 40, inclusive="both")
    age_audit.to_csv(V3_OUTPUT / "age_coverage_validation_v3.csv", index=False)

    panel, pairs = v2.npb_age_panel()
    curves = v2.estimate_curves(panel, pairs)
    domestic = v2.augment_age(domestic, curves, panel)
    foreign = v2.augment_age(foreign, curves, panel)
    candidates = v2.augment_age(candidates, curves, panel)
    v2.plot_age_curves(curves)

    perf, cache = v2.evaluate_experiments(domestic)
    selected = v2.select_models(perf)
    curve_summary = v2.curve_comparison(curves, perf)
    missing_comparison = v2.missing_strategy_comparison(perf, domestic)
    perf.to_csv(V3_OUTPUT / "translation_model_v3_full_comparison.csv", index=False)
    selected.to_csv(V3_OUTPUT / "final_model_selection_v3_pre_novel.csv", index=False)
    curve_summary.to_csv(V3_OUTPUT / "age_adjustment_candidates_comparison_v3.csv", index=False)
    curves.to_csv(V3_OUTPUT / "age_adjustment_curve_grid_v3.csv", index=False)
    missing_comparison.to_csv(V3_OUTPUT / "missing_age_strategy_comparison_v3.csv", index=False)

    foreign_tests = v2.foreign_similarity(domestic, foreign)
    extended_perf, foreign_tests = v2.expanded_sample_comparison(
        domestic, foreign, selected, foreign_tests, cache
    )
    foreign_tests.to_csv(V3_OUTPUT / "foreign_import_similarity_test_v3.csv", index=False)
    extended_perf.to_csv(V3_OUTPUT / "foreign_extension_performance_v3.csv", index=False)

    novel = v2.novel_approaches(domestic, selected, cache)
    novel, selected_after_novel = v2.finalize_novel_decisions(novel, selected)
    selected_after_novel = selections_with_baseline(perf, selected_after_novel)
    novel.to_csv(V3_OUTPUT / "codex_novel_approaches_results_v3.csv", index=False)
    selected_after_novel.to_csv(V3_OUTPUT / "final_model_selection_v3.csv", index=False)

    history_pred, candidate_pred = v2.final_predictions(
        domestic, candidates, selected_after_novel, cache
    )
    history_pred, candidate_pred, intervals = v2.attach_prediction_intervals(
        history_pred, candidate_pred, selected_after_novel
    )
    history_pred.to_csv(V3_OUTPUT / "final_predictions_training_v3.csv", index=False)
    candidate_pred.to_csv(V3_OUTPUT / "final_predictions_2025_candidates_v3.csv", index=False)
    intervals.to_csv(V3_OUTPUT / "prediction_intervals_v3.csv", index=False)

    v2_selection_path = V2_OUTPUT / "final_model_selection_v2.csv"
    if not v2_selection_path.exists():
        v2_selection_path = V2_OUTPUT / "final_model_selection_v2_after_novel.csv"
    comparison = build_v2_v3_comparison(v2_selection_path, selected_after_novel)
    comparison.to_csv(V3_OUTPUT / "v2_vs_v3_comparison.csv", index=False)

    contract_hist, contract_candidates, cases = build_contract_v3(history_pred, candidate_pred, domestic)
    contract_hist.to_csv(V3_OUTPUT / "contract_value_predictions_v3_76.csv", index=False)
    contract_candidates.to_csv(V3_OUTPUT / "contract_value_predictions_v3_candidates.csv", index=False)
    cases.to_csv(V3_OUTPUT / "contract_value_v3_case_studies.csv", index=False)

    v2_after = directory_manifest(V2_OUTPUT)
    v2_unchanged, v2_diff = same_manifest(v2_before, v2_after)
    v2_after.to_csv(V3_OUTPUT / "v2_preservation_manifest_after.csv", index=False)
    v2_diff.to_csv(V3_OUTPUT / "v2_preservation_diff.csv", index=False)

    baseline_identical = bool(
        comparison["baseline_mae_absolute_difference_v3_vs_v2"].fillna(np.inf).le(1e-12).all()
    )
    checks = [
        {
            "check": "four_target_comparison_present",
            "status": "PASS" if len(comparison) == 4 else "FAIL",
            "details": f"rows={len(comparison)}; expected=4",
        },
        {
            "check": "all_76_training_players_have_actual_age",
            "status": "PASS" if age_audit["source_age_actual"].notna().sum() == 76 else "FAIL",
            "details": f"actual_age={age_audit['source_age_actual'].notna().sum()}/76",
        },
        {
            "check": "all_actual_ages_plausible_18_to_40",
            "status": "PASS" if age_audit["plausible_18_to_40"].all() else "FAIL",
            "details": (
                f"range={age_audit['source_age_actual'].min():.0f}-"
                f"{age_audit['source_age_actual'].max():.0f}; "
                f"outside={int((~age_audit['plausible_18_to_40']).sum())}"
            ),
        },
        {
            "check": "patched_age_matches_model_builder",
            "status": "PASS" if age_audit["source_age_builder_matches_lookup"].all() else "FAIL",
            "details": f"matched={int(age_audit['source_age_builder_matches_lookup'].sum())}/76",
        },
        {
            "check": "baseline_predictions_methodologically_identical",
            "status": "PASS" if baseline_identical else "FAIL",
            "details": (
                "max absolute MAE difference="
                f"{comparison['baseline_mae_absolute_difference_v3_vs_v2'].max():.12g}"
            ),
        },
        {
            "check": "five_contract_case_studies_present",
            "status": "PASS" if len(cases) == 5 else "FAIL",
            "details": f"rows={len(cases)}; expected=5",
        },
        {
            "check": "v2_output_preserved_byte_for_byte",
            "status": "PASS" if v2_unchanged else "FAIL",
            "details": f"files_before={len(v2_before)}; files_after={len(v2_after)}; unchanged={v2_unchanged}",
        },
    ]
    validation = pd.DataFrame(checks)
    validation.to_csv(V3_OUTPUT / "validation_checks_v3.csv", index=False)

    deviations = pd.DataFrame(
        [
            {
                "section": "input_routing",
                "requested": "Use npb_age_patch_v2_20260812 actual ages",
                "implemented": "NPB tiering reads rerouted to patch; KBO/MLB remain on unchanged tiering sources",
                "deviation": "none",
                "reason": "Narrow input substitution preserves v2 methodology and non-NPB inputs.",
            },
            {
                "section": "missing_age_strategies",
                "requested": "Retain five strategies even if missingness is nearly absent",
                "implemented": "All five v2 strategies and the identical 11-experiment grid were rerun",
                "deviation": "none",
                "reason": "With 76/76 actual ages, strategy differences legitimately collapse where designed.",
            },
            {
                "section": "contract_value",
                "requested": "Rerun pipeline and compare five cases",
                "implemented": "Reused v2 position $/WAR inputs and replaced only translated WAR predictions",
                "deviation": "none",
                "reason": "Isolates the effect of the v3 translation model.",
            },
        ]
    )
    deviations.to_csv(V3_OUTPUT / "pipeline_deviations_v3.csv", index=False)

    summary = make_summary(comparison, age_audit, cases, validation)
    (V3_OUTPUT / "executive_summary_v3.md").write_text(summary, encoding="utf-8")
    run_summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "methodology_source": str(V2_SCRIPT),
        "v2_output": str(V2_OUTPUT),
        "v3_output": str(V3_OUTPUT),
        "npb_age_input": str(PATCH_NPB),
        "training_players": int(len(domestic)),
        "actual_age_players": int(age_audit["source_age_actual"].notna().sum()),
        "age_range": [float(age_audit["source_age_actual"].min()), float(age_audit["source_age_actual"].max())],
        "all_validation_checks_pass": bool(validation["status"].eq("PASS").all()),
    }
    (V3_OUTPUT / "run_summary_v3.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
    v2.log_progress("v3", "complete", json.dumps(run_summary))

    if not validation["status"].eq("PASS").all():
        failed = validation.loc[validation["status"].ne("PASS"), "check"].tolist()
        raise RuntimeError("Validation failed: " + ", ".join(failed))

    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
