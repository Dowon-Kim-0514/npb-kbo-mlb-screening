#!/usr/bin/env python3
"""Finalize v3 presentation fields after the successful model run."""

from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = _config.ROOT
V2 = ROOT / "outputs" / "Model_1(translation_v2_full_search)"
V3 = ROOT / "outputs" / "Model_1(translation_v3_full_age)"

LABELS = {
    ("batter", "target_wrc_plus_3yr"): "타자 wRC+",
    ("batter", "target_war_3yr_cumulative"): "타자 WAR",
    ("pitcher", "target_fip_3yr"): "투수 FIP",
    ("pitcher", "target_war_3yr_cumulative"): "투수 WAR",
}


def money(value) -> str:
    return "NA" if pd.isna(value) else f"${float(value):,.0f}"


def main() -> None:
    comp_path = V3 / "v2_vs_v3_comparison.csv"
    comp = pd.read_csv(comp_path)
    comp = comp.drop(
        columns=[
            "target_display",
            "v2_actual_age_players_total",
            "v3_actual_age_players_total",
            "v3_raw_best_experiment",
            "v3_raw_best_curve",
            "v3_raw_best_missing_strategy",
            "v3_raw_best_mae_loocv",
            "v3_raw_best_mae_se_loocv",
            "v3_raw_best_gain_vs_baseline",
        ],
        errors="ignore",
    )
    comp.insert(0, "target_display", [LABELS[(r, t)] for r, t in zip(comp["role"], comp["target"])])
    v2_actual = int(pd.read_csv(V2 / "model_input_training_v2.csv")["source_age_actual"].notna().sum())
    v3_age = pd.read_csv(V3 / "age_coverage_validation_v3.csv")
    v3_actual = int(v3_age["source_age_actual"].notna().sum())
    comp["v2_actual_age_players_total"] = v2_actual
    comp["v3_actual_age_players_total"] = v3_actual

    perf = pd.read_csv(V3 / "translation_model_v3_full_comparison.csv")
    raw_rows = []
    for (role, target), group in perf.groupby(["role", "target"], sort=False):
        best = group.loc[group["mae_loocv"].idxmin()]
        raw_rows.append(
            {
                "role": role,
                "target": target,
                "v3_raw_best_experiment": best["experiment_id"],
                "v3_raw_best_curve": best["age_curve"],
                "v3_raw_best_missing_strategy": best["missing_age_strategy"],
                "v3_raw_best_mae_loocv": best["mae_loocv"],
                "v3_raw_best_mae_se_loocv": best["mae_se_loocv"],
                "v3_raw_best_gain_vs_baseline": best["baseline_mae_loocv"] - best["mae_loocv"],
            }
        )
    comp = comp.merge(pd.DataFrame(raw_rows), on=["role", "target"], how="left", validate="one_to_one")
    comp.to_csv(comp_path, index=False, encoding="utf-8-sig")

    training = pd.read_csv(V3 / "model_input_training_v3.csv")
    age_lookup = training[
        ["normalized_name", "mlb_role", "source_age_actual", "source_age_method_v3"]
    ].drop_duplicates(["normalized_name", "mlb_role"]).rename(
        columns={"mlb_role": "role", "source_age_actual": "source_age_actual_v3"}
    )
    for filename in ["contract_value_predictions_v3_76.csv", "contract_value_v3_case_studies.csv"]:
        path = V3 / filename
        frame = pd.read_csv(path)
        frame = frame.drop(columns=["source_age_actual_v3", "source_age_method_v3"], errors="ignore")
        frame = frame.merge(age_lookup, on=["normalized_name", "role"], how="left", validate="one_to_one")
        frame.to_csv(path, index=False, encoding="utf-8-sig")

    cases = pd.read_csv(V3 / "contract_value_v3_case_studies.csv")
    validation = pd.read_csv(V3 / "validation_checks_v3.csv")
    raw = comp.set_index("target_display")
    selected_new = comp.loc[comp["newly_beats_baseline_in_v3"].fillna(False), "target_display"].tolist()
    baseline_targets = comp.loc[comp["v3_baseline_retained"].fillna(False), "target_display"].tolist()
    age_counts = v3_age.groupby(["source_league", "source_age_method_v3"]).size().to_dict()

    lines = [
        "# 번역모델 v3 — 76명 전원 실제 나이 재실행 요약",
        "",
        "## 1. 결론",
        "",
        (
            "v2와 동일한 5개 나이함수, 5개 결측전략, 11개 실험조합, 4계층 구조, "
            "5-fold·LOOCV 및 1-SE 선택 규칙을 유지하고 실제 나이 입력만 23명에서 76명으로 교체했다. "
            "그 결과 새로 baseline을 넘어 최종 채택된 타겟은 없었다. 타자 wRC+, 투수 FIP, 투수 WAR는 "
            "계속 baseline이 최선이었고, v2에서 개선됐던 타자 WAR도 v3에서는 baseline으로 복귀했다. "
            "따라서 ‘v2의 3개 baseline 잔류가 나이 표본 23명 때문’이라는 가설은 이번 결과로 지지되지 않는다."
        ),
        "",
        "## 2. v2와 v3 성능 비교",
        "",
        "| 타겟 | v2 baseline MAE | v2 최종 MAE | v3 baseline MAE | v3 최종 MAE | v3 R² | v3 최종 선택 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    order = ["타자 wRC+", "타자 WAR", "투수 FIP", "투수 WAR"]
    for label in order:
        row = raw.loc[label]
        lines.append(
            f"| {label} | {row['v2_baseline_mae_loocv']:.3f} | {row['v2_mae_loocv']:.3f} | "
            f"{row['v3_baseline_mae_loocv']:.3f} | {row['v3_mae_loocv']:.3f} | "
            f"{row['v3_r2_loocv']:.3f} | {row['v3_conclusion']} |"
        )
    lines += [
        "",
        "원시 최저 MAE만 보면 타자 wRC+, 타자 WAR, 투수 WAR에서 각각 소폭 개선 후보가 있었지만, "
        "개선 폭이 LOOCV 오차의 1 표준오차보다 작아 복잡한 나이모델을 채택할 근거가 부족했다. "
        "투수 FIP는 원시 최저치도 baseline이었다.",
        "",
        "- 새로 baseline을 넘어선 타겟: " + (", ".join(selected_new) if selected_new else "없음"),
        "- v3에서 baseline 유지: " + ", ".join(baseline_targets),
        "- 타자 WAR: v2 2.424 → v3 3.059 MAE로 악화되어, v2의 나이보정 개선은 완전한 나이 표본에서 재현되지 않음",
        "",
        "## 3. 실제 나이 검증",
        "",
        (
            f"76명 전원의 source-season 실제 나이가 확인됐다. 범위는 {v3_age['source_age_actual'].min():.0f}–"
            f"{v3_age['source_age_actual'].max():.0f}세, 중앙값은 {v3_age['source_age_actual'].median():.1f}세이며, "
            "사전 검증 범위 18–40세 밖의 값은 0건이다."
        ),
        "",
        f"- KBO 기존 실제 나이: {age_counts.get(('KBO', 'actual_kbo_age'), 0)}명",
        f"- NPB 2019–2025 실제 나이: {age_counts.get(('NPB', 'actual_npb_age'), 0)}명",
        f"- NPB 개별 조사 생년월일 기반 나이: {age_counts.get(('NPB', 'researched_individual'), 0)}명",
        "",
        "## 4. 계약가치 파이프라인 사례",
        "",
        "> **예비 결과 — 정확도 예측이 아니라 파이프라인 검증 목적.** 아래 금액은 의사결정용 계약가치가 아니다.",
        "",
        "| 선수 | 역할 | 실제 source age | v2 예측 WAR | v3 예측 WAR | v2 예비가치 | v3 예비가치 | 변화 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    case_order = ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]
    cases = cases.set_index("player_name")
    for name in case_order:
        row = cases.loc[name]
        lines.append(
            f"| {name} | {row['role']} | {row['source_age_actual_v3']:.0f} | {row['predicted_war_v2']:.3f} | "
            f"{row['predicted_war_v3']:.3f} | {money(row['preliminary_contract_value_v2_usd'])} | "
            f"{money(row['preliminary_contract_value_v3_usd'])} | {money(row['contract_value_change_v3_minus_v2_usd'])} |"
        )
    lines += [
        "",
        "v3가 네 타겟 모두 baseline을 선택했기 때문에 투수 4명의 WAR·예비가치는 v2와 동일하다. "
        "타자 WAR 모델이 v2의 quadratic age model에서 baseline으로 바뀌어 이치로만 약 $11.0M 낮아졌다.",
        "",
        "## 5. 검증 및 보존",
        "",
    ]
    for row in validation.itertuples(index=False):
        lines.append(f"- **{row.status}** — `{row.check}`: {row.details}")
    lines += [
        "",
        "v2 폴더 34개 파일은 실행 전후 크기와 SHA-256이 전부 동일했다. v3는 별도 폴더에 저장됐다.",
        "",
        "## 6. 해석상 주의",
        "",
        "완전한 나이 데이터가 유용하지 않다는 뜻은 아니다. 이번 결과는 현재 작은 번역표본(n=22 또는 46)과 "
        "현재 feature/curve 구조에서 나이 효과가 안정적인 LOOCV 개선으로 재현되지 않았다는 뜻이다. "
        "향후 표본이 늘어나면 같은 사전등록된 절차로 다시 평가해야 한다.",
        "",
        "계약가치 결과는 모두 예비 파이프라인 점검값이며 정확도 주장이나 계약 의사결정 권고가 아니다.",
    ]
    (V3 / "executive_summary_v3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
