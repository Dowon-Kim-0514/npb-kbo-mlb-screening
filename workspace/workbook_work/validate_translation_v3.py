
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
#!/usr/bin/env python3
"""Independent final validation for the translation-model v3 deliverables."""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd


ROOT = _config.ROOT
V2 = ROOT / "outputs" / "Model_1(translation_v2_full_search)"
V3 = ROOT / "outputs" / "Model_1(translation_v3_full_age)"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add(rows, check, passed, details):
    rows.append({"check": check, "status": "PASS" if passed else "FAIL", "details": details})


def main() -> None:
    comparison = pd.read_csv(V3 / "v2_vs_v3_comparison.csv")
    age = pd.read_csv(V3 / "age_coverage_validation_v3.csv")
    perf = pd.read_csv(V3 / "translation_model_v3_full_comparison.csv")
    selection = pd.read_csv(V3 / "final_model_selection_v3.csv")
    cases = pd.read_csv(V3 / "contract_value_v3_case_studies.csv")
    before = pd.read_csv(V3 / "v2_preservation_manifest_before.csv")

    current = []
    for path in sorted(p for p in V2.rglob("*") if p.is_file()):
        current.append(
            {
                "relative_path": str(path.relative_to(V2)),
                "size_bytes_current": path.stat().st_size,
                "sha256_current": sha256(path),
            }
        )
    preserve = before.merge(pd.DataFrame(current), on="relative_path", how="outer", indicator=True)
    preserve["unchanged_current"] = (
        preserve["_merge"].eq("both")
        & preserve["size_bytes"].eq(preserve["size_bytes_current"])
        & preserve["sha256"].eq(preserve["sha256_current"])
    )
    preserve.to_csv(V3 / "v2_preservation_independent_final_check.csv", index=False)

    nonbaseline_curves = set(perf.loc[perf["age_curve"].ne("none"), "age_curve"].dropna())
    nonbaseline_missing = set(
        perf.loc[perf["missing_age_strategy"].ne("none"), "missing_age_strategy"].dropna()
    )
    grid_pass = (
        len(perf) == 352
        and perf["experiment_id"].nunique() == 11
        and len(nonbaseline_curves) == 5
        and len(nonbaseline_missing) == 5
        and set(perf["layer"]) == {"Baseline", "Process", "Adjusted", "Combined"}
        and set(perf["model"]) == {"OLS", "Ridge"}
        and {"mae_5fold", "mae_loocv", "mae_se_loocv"}.issubset(perf.columns)
    )
    baseline_diff = comparison["baseline_mae_absolute_difference_v3_vs_v2"].abs().max()
    disclaimer_ok = cases["valuation_disclaimer_ko"].str.contains(
        "예비 결과", regex=False, na=False
    ).all()

    rows = []
    add(rows, "full_v2_methodology_grid_reexecuted", grid_pass,
        f"rows={len(perf)}; experiments={perf['experiment_id'].nunique()}; curves={len(nonbaseline_curves)}; missing_strategies={len(nonbaseline_missing)}; layers={perf['layer'].nunique()}; models={perf['model'].nunique()}")
    add(rows, "four_target_comparison_present", len(comparison) == 4 and len(selection) == 4,
        f"comparison_rows={len(comparison)}; selection_rows={len(selection)}")
    add(rows, "all_76_training_players_have_actual_age", len(age) == 76 and age["source_age_actual"].notna().all(),
        f"actual_age={age['source_age_actual'].notna().sum()}/{len(age)}")
    add(rows, "all_actual_ages_plausible_18_to_40", age["source_age_actual"].between(18, 40).all(),
        f"range={age['source_age_actual'].min():.0f}-{age['source_age_actual'].max():.0f}; outside={int((~age['source_age_actual'].between(18, 40)).sum())}")
    add(rows, "patched_age_matches_model_builder", age["source_age_builder_matches_lookup"].all(),
        f"matched={int(age['source_age_builder_matches_lookup'].sum())}/{len(age)}")
    add(rows, "baseline_predictions_methodologically_identical", baseline_diff <= 1e-12,
        f"max absolute MAE difference={baseline_diff:.12g}")
    add(rows, "final_selection_conclusion_explicit_for_all_targets",
        comparison["v3_conclusion"].notna().all() and comparison["v3_baseline_retained"].all(),
        f"baseline_retained={int(comparison['v3_baseline_retained'].sum())}/4; newly_beats_baseline={int(comparison['newly_beats_baseline_in_v3'].sum())}")
    add(rows, "five_contract_case_studies_present_and_labeled_preliminary",
        len(cases) == 5 and cases["predicted_war_v3"].notna().all() and cases["source_age_actual_v3"].notna().all() and disclaimer_ok,
        f"rows={len(cases)}; predictions={cases['predicted_war_v3'].notna().sum()}; v3_ages={cases['source_age_actual_v3'].notna().sum()}; disclaimer={disclaimer_ok}")
    add(rows, "v2_output_preserved_byte_for_byte", preserve["unchanged_current"].all(),
        f"files_before={len(before)}; files_current={len(current)}; unchanged={bool(preserve['unchanged_current'].all())}")

    result = pd.DataFrame(rows)
    result.to_csv(V3 / "validation_checks_v3.csv", index=False, encoding="utf-8-sig")
    failed = result.loc[result["status"].ne("PASS"), "check"].tolist()
    print(result.to_string(index=False))
    if failed:
        raise SystemExit("Validation failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
