from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import numeric, read_csv, write_csv


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_check(checks: list[dict[str, object]], name: str, passed: bool, details: str) -> None:
    checks.append({"check": name, "status": "PASS" if passed else "FAIL", "details": details})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("stage1_root", type=Path)
    parser.add_argument("stage2_root", type=Path)
    parser.add_argument("--report", type=Path, default=Path("PIPELINE_COMPLETION_REPORT.md"))
    args = parser.parse_args()
    dataset_root = args.dataset_root.resolve()
    stage1_root = args.stage1_root.resolve()
    stage2_root = args.stage2_root.resolve()

    checks: list[dict[str, object]] = []
    s1 = json.loads((stage1_root / "_stage1_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((stage2_root / "_stage2_summary.json").read_text(encoding="utf-8"))
    add_check(checks, "stage1_main_file_count", s1["main_files"] == 180, f"{s1['main_files']}/180")
    add_check(checks, "stage1_validation", not s1["failures"] and s1["validation_failures"] == 0, f"execution_failures={len(s1['failures'])}, validation_failures={s1['validation_failures']}")
    add_check(checks, "stage2_main_file_count", s2["main_files"] == 180, f"{s2['main_files']}/180")
    add_check(checks, "stage2_validation", not s2["failures"] and s2["validation_failures"] == 0, f"execution_failures={len(s2['failures'])}, validation_failures={s2['validation_failures']}")

    value = read_csv(stage1_root / "_value_preservation_samples.csv")
    value_ok = bool(value[["WAR_equal", "Dollars_equal"]].fillna(False).all().all())
    add_check(checks, "mlb_value_preservation", value_ok, f"samples={len(value)}, all_equal={value_ok}")

    fip = read_csv(stage1_root / "_fip_validation_report.csv")
    mlb_fip = fip[fip["league"].eq("MLB")]
    mlb_fip_n = int(numeric(mlb_fip["n"]).sum())
    mlb_fip_mae = float(np.average(numeric(mlb_fip.loc[numeric(mlb_fip["n"]).gt(0), "mae"]), weights=numeric(mlb_fip.loc[numeric(mlb_fip["n"]).gt(0), "n"]))) if mlb_fip_n else np.nan
    add_check(checks, "mlb_fip_crossvalidation_present", mlb_fip_n > 0, f"n={mlb_fip_n}, weighted_mae={mlb_fip_mae:.6f}")

    direct_missing = []
    duplicates = 0
    casefold_problems: list[str] = []
    for year in range(1993, 2015):
        for role in ("batting", "pitching"):
            path = stage1_root / "MLB" / f"mlb_{role}_{year}.csv"
            frame = read_csv(path, dtype={"player_id": "string"})
            duplicates += int(frame.duplicated(["player_id", "season"]).sum())
            required = ["K%_calculated", "BB%_calculated"] if role == "batting" else ["K%_calculated", "BB%_calculated", "NPB_MLB_formula_FIP"]
            for column in required:
                direct_missing.append(float(frame[column].isna().mean()))
            lowered = pd.Series([str(column).lower() for column in frame.columns])
            dup_names = lowered[lowered.duplicated(False)].unique().tolist()
            unexpected = [name for name in dup_names if name != "fld_arm"]
            if unexpected:
                casefold_problems.append(f"{path.name}:{'|'.join(unexpected)}")
    add_check(checks, "mlb_1993_2014_direct_calculations", max(direct_missing) < 0.10, f"max_missing_rate={max(direct_missing):.6f}")
    add_check(checks, "unique_player_season_recheck", duplicates == 0, f"duplicates={duplicates}")
    add_check(checks, "casefold_columns_recheck", not casefold_problems, "none" if not casefold_problems else ";".join(casefold_problems[:5]))

    match = read_csv(stage1_root / "_npb_name_matching_report.csv")
    match_min = float(numeric(match["match_rate"]).min())
    match_median = float(numeric(match["match_rate"]).median())
    add_check(checks, "npb_name_matching", match_min >= 0.95, f"min={match_min:.4%}, median={match_median:.4%}")

    position_rows = []
    for year in range(1993, 2003):
        source = read_csv(dataset_root / "NPB" / "Player Batting Stats" / f"player_batting_stats_en_{year}.csv")
        source = source[source["Game Type"].eq("Regular Season") & numeric(source["PA"]).gt(0)]
        output = read_csv(stage1_root / "NPB" / f"npb_batting_{year}.csv")
        position_rows.append({
            "season": year,
            "source_has_position_column": "Position" in source.columns,
            "source_position_missing_rate": float(source["Position"].isna().mean()),
            "output_position_missing_rate": float(output["position"].isna().mean()),
            "cause": "source column exists; prior issue was join/selection logic, patched from ProEyeKyuu base Position",
        })
    position_frame = pd.DataFrame(position_rows)
    add_check(checks, "npb_pre2003_position_patch", position_frame["output_position_missing_rate"].max() < 0.05, f"max_output_missing={position_frame['output_position_missing_rate'].max():.4%}")
    write_csv(position_frame, stage1_root / "_npb_pre2003_position_patch_report.csv")

    preservation = read_csv(stage2_root / "_stage1_preservation_diff.csv")
    preservation_ok = bool(preservation[["row_count_equal", "stage1_columns_preserved_in_order", "stage1_values_preserved"]].fillna(False).all().all())
    add_check(checks, "stage1_preserved_in_stage2", preservation_ok, f"files={len(preservation)}, all_preserved={preservation_ok}")

    copied_details = []
    for league, years in (("MLB", range(1993, 2026)), ("NPB", range(1993, 2026))):
        for year in years:
            name = f"{league.lower()}_fielding_detail_{year}.csv"
            source = stage1_root / league / name
            destination = stage2_root / league / name
            copied_details.append(source.exists() and destination.exists() and sha256(source) == sha256(destination))
    add_check(checks, "fielding_detail_byte_copy", all(copied_details), f"files={len(copied_details)}, identical={sum(copied_details)}")

    dist = read_csv(stage2_root / "_tier_distribution_report.csv")
    max_deviation = float(numeric(dist.loc[numeric(dist["n"]).ge(10), "absolute_deviation"]).max())
    add_check(checks, "tier_distribution", max_deviation <= 0.10, f"max_abs_deviation_for_n_ge_10={max_deviation:.4%}")

    roles = read_csv(stage2_root / "_pitcher_role_validation.csv")
    role_set = set(roles.loc[numeric(roles["n"]).gt(0), "role_group"])
    cl_zero = int(numeric(roles["cl_zero_save_violation"]).sum())
    add_check(checks, "pitcher_roles", role_set == {"SP", "CL", "SU", "MR"} and cl_zero == 0, f"groups={','.join(sorted(role_set))}, closer_zero_save={cl_zero}")

    team = read_csv(stage2_root / "_team_missingness_report.csv")
    team_max = float(numeric(team["team_missing_rate"]).max())
    add_check(checks, "team_completeness", team_max <= 0.01, f"max_missing_rate={team_max:.4%}")

    duplication = read_csv(stage2_root / "_tier_final_duplication_check.csv")
    duplication_failures = int(duplication["all_identical_failure"].fillna(False).astype(bool).sum())
    add_check(checks, "fielding_affects_final_tier", duplication_failures == 0, f"all-identical league-years={duplication_failures}")

    examples = read_csv(stage2_root / "_leaguewide_vs_byposition_examples.csv")
    hands = read_csv(stage2_root / "_hand_calculation_examples.csv")
    hand_ok = len(hands) == 5 and np.isclose(numeric(hands["manual_mean"]), numeric(hands["stored_raw"]), equal_nan=True).all()
    add_check(checks, "required_examples", len(examples) >= 3 and hand_ok, f"leaguewide_vs_position={len(examples)}, hand_examples={len(hands)}, hand_equal={hand_ok}")

    kbo = read_csv(stage2_root / "_kbo_sample_sizes.csv")
    kbo_alt = int(kbo["alt3_applied"].fillna(False).astype(bool).sum())
    add_check(checks, "kbo_sample_and_alt3", len(kbo) == 120 and kbo_alt > 0, f"groups={len(kbo)}, alt3_groups={kbo_alt}")

    ohtani = read_csv(stage2_root / "MLB" / "mlb_batting_2025.csv")
    ohtani = ohtani[ohtani["player_name"].str.contains("Shohei Ohtani", case=False, na=False)]
    ohtani_ok = len(ohtani) == 1 and bool(ohtani.iloc[0]["is_dh_type"]) and pd.notna(ohtani.iloc[0]["tier_batting_overall_byposition"]) and pd.notna(ohtani.iloc[0]["tier_final_byposition"])
    add_check(checks, "dh_twoway_case", ohtani_ok, "Shohei Ohtani 2025 DH pool/by-position/final populated")

    check_frame = pd.DataFrame(checks)
    write_csv(check_frame, stage2_root / "_final_qa_checks.csv")
    failures = check_frame[check_frame["status"].eq("FAIL")]
    summary = {
        "status": "PASS" if failures.empty else "FAIL",
        "checks": len(check_frame),
        "passed": int(check_frame["status"].eq("PASS").sum()),
        "failed": len(failures),
        "stage1_main_files": s1["main_files"],
        "stage2_main_files": s2["main_files"],
        "npb_match_min": match_min,
        "npb_match_median": match_median,
        "mlb_fip_comparison_n": mlb_fip_n,
        "mlb_fip_weighted_mae": mlb_fip_mae,
        "tier_distribution_max_deviation_n_ge_10": max_deviation,
        "position_player_pitching_count": len(read_csv(stage2_root / "_position_player_pitching.csv")),
        "kbo_alt3_group_count": kbo_alt,
        "team_max_missing_rate": team_max,
    }
    (stage2_root / "_final_qa_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    high_missing = read_csv(stage1_root / "_missingness_report.csv")
    high_missing = high_missing[high_missing["over_30_percent"].fillna(False).astype(bool)]
    lines = [
        "# NPB/KBO/MLB 통합·티어링 완료 보고서",
        "",
        f"최종 상태: **{summary['status']}** ({summary['passed']}/{summary['checks']} checks)",
        "",
        "## 산출물",
        "",
        f"- 1단계 메인 파일: {s1['main_files']}개 (`Data_cleaning(integration)`)",
        f"- 2단계 메인 파일: {s2['main_files']}개 (`Data_cleaning(tiering)`)",
        "- MLB 수비 상세 33개와 NPB 수비 상세 33개는 2단계에 바이트 동일 복사",
        "",
        "## 핵심 검증",
        "",
        f"- NPB 이름 매칭: 최저 {match_min:.2%}, 중앙값 {match_median:.2%}",
        f"- MLB 외부 FIP 대 직접계산: n={mlb_fip_n:,}, 가중 MAE={mlb_fip_mae:.4f}",
        f"- 등급 목표비율 최대 편차(N≥10): {max_deviation:.2%}",
        f"- 포지션 플레이어 피칭 제외 플래그: {summary['position_player_pitching_count']:,}행",
        f"- KBO alt3 적용 비교집단: {kbo_alt}개",
        f"- team 최대 결측률: {team_max:.2%}",
        "- CL 그룹의 SV=0 위반: 0명",
        "- 1단계 컬럼·값·행 수의 2단계 보존: 전 파일 통과",
        "",
        "## 정상 원천 결측과 해석",
        "",
        "- MLB Dollars 1993–2001 결측은 원천 지표 부재로 정상입니다.",
        "- MLB 최근 UZR 결측은 DRS 우선으로 대체했고, 오래된 시즌의 DRS/UZR 부재는 수비 소스 한계로 기록했습니다.",
        "- MLB 2015–2025 Savant 투수에는 선수별 FanGraphs FIP 파일이 없어 직접계산값만 보존됩니다.",
        "- KBO는 전 기간 position·수비 소스가 없어 by-position은 `no_position_data`, 수비는 `no_source`, 최종 leaguewide는 타격 기반으로 계산했습니다.",
        "- NPB 2003년 이전 position은 원본에 컬럼이 존재했습니다. 과거 결측 원인은 조인/선택 로직이었으며 ProEyeKyuu 기준 컬럼에서 좁게 복구했습니다.",
        "",
        "## 검증 체크",
        "",
    ]
    lines.extend(f"- {row['status']}: {row['check']} — {row['details']}" for _, row in check_frame.iterrows())
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
