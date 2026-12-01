from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import json
from pathlib import Path

import pandas as pd


ROOT=_config.ROOT
OUT = ROOT / "outputs/npb_kbo_to_mlb_mapping_20260805"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, low_memory=False)


def truth(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.fillna(False).astype(str).str.lower().eq("true")


def fmt_year(value: object) -> str:
    return "—" if pd.isna(value) else str(int(float(value)))


def main() -> None:
    confirmed = load("npb_kbo_to_mlb_confirmed.csv")
    reverse = load("reverse_or_dual_career.csv")
    homonym = load("homonym_excluded.csv")
    manual = load("needs_manual_review.csv")
    mapping = load("npb_kbo_to_mlb_season_mapping.csv")
    comparison = load("external_source_comparison.csv")
    spot = load("spot_check_10_players.csv")
    origin_validation = load("origin_validation_checks.csv")
    insufficient = load("insufficient_mlb_sample.csv")
    training = load("translation_model_training_pairs.csv")
    cross = load("cross_asia_transfer_players.csv")
    pattern_validation = load("pattern_validation_checks.csv")
    selection = load("training_selection_summary.csv")
    summary = json.loads((OUT / "summary_metrics.json").read_text(encoding="utf-8"))

    checks: list[dict[str, object]] = []

    def check(name: str, condition: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(condition), "detail": detail})

    required = {
        "player_name", "player_origin_type", "cross_asia_transfer",
        "last_asia_season_before_mlb", "source_league_for_translation",
        "source_season_in_integrated_data", "first_mlb_year",
        "first_meaningful_mlb_year", "has_meaningful_mlb_sample",
        "translation_model_eligible", "mlb_sample_metric", "mlb_sample_by_season",
    }
    check("confirmed required pattern columns", required.issubset(confirmed.columns), str(sorted(required - set(confirmed.columns))))
    check("one confirmed row per player", confirmed["mlb_normalized_name"].is_unique, f"duplicates={confirmed['mlb_normalized_name'].duplicated().sum()}")
    with_mlb = confirmed[confirmed["first_mlb_year"].notna()]
    check("MLB chronology positive after combined Asia history", with_mlb["gap_years"].gt(0).all(), f"min_gap={with_mlb['gap_years'].min()}")
    without_mlb = confirmed[confirmed["first_mlb_year"].isna()]
    check("blank first MLB year only for verified no-appearance transfers", without_mlb["transfer_class"].eq("signed_no_mlb_appearance").all(), f"rows={len(without_mlb)}")
    check("manual review is confirmed subset", set(manual.mlb_normalized_name).issubset(set(confirmed.mlb_normalized_name)), f"manual={len(manual)}")
    check("reverse chronology nonpositive", (reverse["first_mlb_year"] <= reverse["first_npb_kbo_year"]).all(), f"violations={(reverse['first_mlb_year'] > reverse['first_npb_kbo_year']).sum()}")
    check("homonym reason populated", homonym["homonym_exclusion_reason"].fillna("").str.len().gt(0).all(), f"rows={len(homonym)}")
    mapped_first = mapping.groupby("mlb_normalized_name", dropna=False)["mlb_season"].min() if "mlb_normalized_name" in mapping else pd.Series(dtype=float)
    check("season map populated", len(mapping) > 0, f"rows={len(mapping)}")
    check("spot checks all found", truth(spot["found"]).all(), f"found={int(truth(spot['found']).sum())}/10")
    check("origin validation players passed", truth(origin_validation["validation_passed"]).all(), f"passed={int(truth(origin_validation['validation_passed']).sum())}/{len(origin_validation)}")

    meaningful = truth(confirmed["has_meaningful_mlb_sample"])
    eligible = truth(confirmed["translation_model_eligible"])
    expected_eligible = confirmed["player_origin_type"].eq("domestic_developed") & meaningful
    check("meaningful sample threshold respected", (confirmed.loc[meaningful, "first_meaningful_mlb_sample_value"] >= confirmed.loc[meaningful, "meaningful_mlb_sample_threshold"]).all(), f"meaningful={meaningful.sum()}")
    check("insufficient output exactly matches false flags", set(insufficient.mlb_normalized_name) == set(confirmed.loc[~meaningful, "mlb_normalized_name"]), f"insufficient={len(insufficient)}")
    check("training eligibility formula exact", eligible.equals(expected_eligible), f"eligible={eligible.sum()}")
    check("training output exactly matches eligible", set(training.mlb_normalized_name) == set(confirmed.loc[eligible, "mlb_normalized_name"]), f"training={len(training)}")
    check("training players unique", training["mlb_normalized_name"].is_unique, f"duplicates={training['mlb_normalized_name'].duplicated().sum()}")
    check("all training players domestic", training["player_origin_type"].eq("domestic_developed").all(), f"rows={len(training)}")
    check("all training players meaningful", truth(training["has_meaningful_mlb_sample"]).all(), f"rows={len(training)}")
    check("cross-Asia output exactly matches flag", set(cross.mlb_normalized_name) == set(confirmed.loc[truth(confirmed['cross_asia_transfer']), 'mlb_normalized_name']), f"cross={len(cross)}")
    check("required named-pattern validations passed", truth(pattern_validation["passed"]).all(), f"passed={int(truth(pattern_validation['passed']).sum())}/{len(pattern_validation)}")

    lim = confirmed[confirmed.player_name.eq("Chang-Yong Lim")].iloc[0]
    oh = confirmed[confirmed.player_name.eq("Seunghwan Oh")].iloc[0]
    go = confirmed[confirmed.player_name.eq("Woo-Suk Go")].iloc[0]
    check("Chang-Yong Lim source fixed to NPB 2012", bool(lim.cross_asia_transfer) and lim.source_league_for_translation == "NPB" and int(lim.last_asia_season_before_mlb) == 2012, str(lim[["source_league_for_translation", "last_asia_season_before_mlb"]].to_dict()))
    check("Seunghwan Oh source fixed to NPB 2015", bool(oh.cross_asia_transfer) and oh.source_league_for_translation == "NPB" and int(oh.last_asia_season_before_mlb) == 2015, str(oh[["source_league_for_translation", "last_asia_season_before_mlb"]].to_dict()))
    check("Woo-Suk Go retained with no meaningful sample", not bool(go.has_meaningful_mlb_sample) and pd.isna(go.first_mlb_year), str(go[["first_mlb_year", "has_meaningful_mlb_sample"]].to_dict()))
    check("expected source-data gaps disclosed", set(confirmed.loc[~truth(confirmed['source_season_in_integrated_data']), 'player_name']) == {"Chang-Yong Lim", "Dae-Ho Lee"}, str(confirmed.loc[~truth(confirmed['source_season_in_integrated_data']), 'player_name'].tolist()))
    formula_error = r"#REF!|#DIV/0!|#VALUE!|#NAME\?|#N/A"
    primary = [confirmed, insufficient, training, cross, reverse, homonym, manual, mapping]
    check("no formula-like CSV errors", not any(frame.astype(str).apply(lambda col: col.str.contains(formula_error, regex=True).any()).any() for frame in primary), "scanned eight primary outputs")

    qa = pd.DataFrame(checks)
    qa.to_csv(OUT / "qa_checks.csv", index=False, encoding="utf-8-sig")
    if not qa["passed"].all():
        raise RuntimeError(qa[~qa["passed"]].to_string(index=False))

    origin_counts = confirmed.groupby(["source_league_for_translation", "player_origin_type"]).size().unstack(fill_value=0)
    external_counts = comparison["comparison_category"].value_counts().to_dict()
    cross_lines = [
        f"| {row.player_name} | {row.cross_asia_timing} | {row.source_league_for_translation} | {fmt_year(row.last_asia_season_before_mlb)} | {'Yes' if row.source_season_in_integrated_data else 'No'} | {row.asia_career_path} |"
        for row in cross.itertuples()
    ]
    insufficient_lines = [
        f"| {row.player_name} | {row.player_origin_type} | {row.source_league_for_translation} | {row.mlb_sample_metric} | {row.mlb_sample_by_season if pd.notna(row.mlb_sample_by_season) else 'no MLB row'} |"
        for row in insufficient.itertuples()
    ]
    selection_lines = [
        f"| {row.stage_or_reason} | {int(row.count)} | {row.note} |"
        for row in selection.itertuples()
    ]
    validation_lines = [
        f"| {row.check_id} | {'PASS' if row.passed else 'FAIL'} | {row.observed} |"
        for row in pattern_validation.itertuples()
    ]
    external_only_lines = [
        f"| {row.player_name} | {row.source_league} | {row.cause_or_review_note} |"
        for row in comparison[comparison.comparison_category.eq("EXTERNAL_ONLY")].itertuples()
    ]

    report = f"""# NPB/KBO → MLB 이적 명단 재작업 결과

생성일: 2026-08-07  
입력 범위: NPB·MLB 1993–2025, KBO 2002–2025 (batting + pitching)

## 1. 결론

기존 confirmed 114행에는 같은 선수의 복수 출발리그 행 1건(Cedrick Bowers)이 포함되어 있었다. 이를 선수 단위로 통합해 113명으로 정리하고, 실제 MLB 구단 계약은 확인됐지만 MLB 정규시즌 행이 없는 5명(Hyang-Nam Choi, Suk-Min Yoon, Woo-Suk Go, Shinji Mori, Koyo Aoyagi)을 추가했다. 최종 confirmed는 **118명**이며, 선수 키 중복은 0건이다.

전체 교차 아시아 이동은 **{len(cross)}명**, MLB 유의미 표본 미달은 **{len(insufficient)}명**, 최종 번역 모델 학습쌍은 **{len(training)}명**이다. 요청된 임창용·오승환·고우석 검증을 포함한 필수 패턴 검증은 **{int(truth(pattern_validation['passed']).sum())}/{len(pattern_validation)} PASS**다.

## 2. 적용 규칙

- 이름은 기존 `norm_name`을 재사용하고 전체 성명만 매칭했다. `Oh Seung-hwan ↔ Seunghwan Oh`는 검증된 전체 이름 별칭으로 추가했다.
- `cross_asia_transfer=True`는 NPB와 KBO 양쪽 이력이 확인된 경우다. MLB 전후 위치에 따라 `before_mlb`, `before_and_after_mlb`, `after_mlb_only`로 구분했다.
- `last_asia_season_before_mlb`는 두 아시아 리그를 합친 뒤 MLB보다 앞선 가장 최근 연도로 재계산했다.
- 타자는 한 MLB 시즌 **PA ≥ 50**, 투수는 한 MLB 시즌 **IP ≥ 20**이면 `has_meaningful_mlb_sample=True`다. 첫 출전연도와 첫 유의미 시즌을 별도 컬럼으로 보존했다.
- 번역 학습쌍은 `domestic_developed`이면서 유의미 MLB 표본이 있는 선수만 포함한다.

## 3. 교차 아시아 이동 10명

| 선수 | 교차 시점 | 번역 기준 리그 | 직전 시즌 | 원천 시즌 행 | 경력 경로 |
|---|---|---|---:|---|---|
{chr(10).join(cross_lines)}

임창용은 KBO 2007이 아니라 **NPB 2012**, 오승환은 KBO 2013이 아니라 **NPB 2015**가 MLB 직전 시즌이다. 두 선수 모두 `source_league_for_translation=NPB`다. 오승환의 NPB 행은 통합 데이터에서 확인됐다. 임창용과 이대호의 NPB 시즌은 통합 파일에 없어서 MLB.com 경력 자료로 연도만 보강했고, `source_season_in_integrated_data=False`로 명시했다. 이 값은 raw 스탯을 임의 생성하지 않았다는 뜻이다.

## 4. MLB 최소 표본 미달 28명

| 선수 | origin | 번역 기준 리그 | 기준 지표 | 관측 MLB 시즌 표본 |
|---|---|---|---|---|
{chr(10).join(insufficient_lines)}

고우석은 [Padres 공식 계약 발표](https://www.mlb.com/press-release/press-release-padres-sign-woo-suk-go-to-a-two-year-contract)로 실제 이적은 확인됐지만, 통합 MLB 정규시즌 데이터에는 출전 행이 없다. 따라서 confirmed에는 유지하고 `first_mlb_year`는 비워 두었으며 `has_meaningful_mlb_sample=False`로 처리했다. 같은 원칙으로 MLB 무출전 계약자 5명을 향후 데이터 갱신 때 자동 재평가할 수 있게 했다.

## 5. 번역 학습 데이터 선정

| 단계/제외 사유 | 인원 | 설명 |
|---|---:|---|
{chr(10).join(selection_lines)}

최종 학습쌍 76명은 모두 `domestic_developed`, 모두 유의미 MLB 표본 보유, 선수 키 중복 0건이다. 출발리그별로는 NPB 66명(교차 이동 4명 포함), KBO 10명이다. 이대호는 기준상 학습쌍에 포함되지만 통합 NPB 2015 raw 행이 없어 `source_season_in_integrated_data=False`다. 모델 피처 조인 전 해당 NPB 시즌을 보강해야 한다.

## 6. 지정 검증

| 검증 | 결과 | 관측값 |
|---|---|---|
{chr(10).join(validation_lines)}

## 7. Origin 및 외부 대조

| 번역 기준 리그 | domestic_developed | foreign_import_via_asia |
|---|---:|---:|
| NPB | {origin_counts.loc['NPB'].get('domestic_developed', 0)} | {origin_counts.loc['NPB'].get('foreign_import_via_asia', 0)} |
| KBO | {origin_counts.loc['KBO'].get('domestic_developed', 0)} | {origin_counts.loc['KBO'].get('foreign_import_via_asia', 0)} |

외부 대조는 BOTH {external_counts.get('BOTH', 0)}건, OUR_ONLY {external_counts.get('OUR_ONLY', 0)}건, EXTERNAL_ONLY {external_counts.get('EXTERNAL_ONLY', 0)}건이다. 외부에만 남은 케이스는 다음과 같다.

| 선수 | 리그 | 원인 |
|---|---|---|
{chr(10).join(external_only_lines)}

## 8. 산출물

- `npb_kbo_to_mlb_confirmed.csv`: 118명 전체와 교차 이동·표본·학습 가능 플래그
- `cross_asia_transfer_players.csv`: 교차 아시아 이동 10명
- `insufficient_mlb_sample.csv`: MLB 최소 표본 미달 28명
- `translation_model_training_pairs.csv`: 번역 모델 선수-시즌 매핑 76명
- `training_selection_summary.csv`: 기존 114행에서 학습쌍으로 줄어든 단계별 사유
- `pattern_validation_checks.csv`, `qa_checks.csv`: 지정 검증과 구조 QA

## 9. 한계

마이너리그 체류 자체는 새로 수집하지 않았다. 이 요청의 목적에 맞게 MLB 정규시즌 PA/IP로 학습 가능성을 판별했다. 또한 임창용·이대호의 NPB 연도는 외부 경력 자료로 chronology만 복원했으며 통합 raw 스탯은 보강하지 않았다. 따라서 이대호는 모델 피처 조인 전에 2015 NPB 행을 추가해야 한다. Alejandro Quezada는 실제 포스팅은 확인되지만 통합 NPB 시즌 행도 없으므로 confirmed에 억지로 추가하지 않고 EXTERNAL_ONLY로 유지했다.
"""
    (OUT / "NPB_KBO_to_MLB_mapping_summary_report.md").write_text(report, encoding="utf-8")
    print(qa.to_string(index=False))


if __name__ == "__main__":
    main()
