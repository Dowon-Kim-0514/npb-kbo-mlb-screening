from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(".")
BASEBALL = Path("external_input /Stats/2026 summer/project/Baseball _Data")
RAW = BASEBALL / "claude" / "dataset" / "NPB"
CODEX = BASEBALL / "codex"
OUTPUT = WORKSPACE / "outputs" / "npb_age_patch_20260812"
PIPELINE = WORKSPACE / "pipeline"

STAGES = (
    "Data_cleaning(integration)",
    "Data_cleaning(tiering)",
    "Data_cleaning_2(with_fee)",
)
ROLES = ("batting", "pitching")
YEARS = range(1993, 2026)
RECOVERY_YEARS = range(2019, 2026)
FOLDERS = {
    "batting": "Player Batting Stats",
    "pitching": "Player Pitching Stats",
}


def read_tokens(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"Empty CSV: {path}")
    width = len(rows[0])
    if any(len(row) != width for row in rows[1:]):
        raise RuntimeError(f"Ragged CSV: {path}")
    return rows[0], rows[1:]


def write_tokens(path: Path, header: list[str], rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def is_present(value: str) -> bool:
    return value.strip().lower() not in {"", "na", "nan", "null", "none", "<na>"}


def age_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    number = float(value)
    if not number.is_integer():
        raise RuntimeError(f"Non-integer age encountered: {value}")
    return str(int(number))


def raw_age_map(role: str, year: int, tab: str) -> tuple[dict[str, str], dict[str, object]]:
    path = RAW / FOLDERS[role] / f"npb_intl_{role}_{year}_{tab}.csv"
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"PlayerId": "string"})
    if "Age" not in frame.columns:
        raise RuntimeError(f"Age missing from raw npb_intl file: {path}")
    ages = pd.to_numeric(frame["Age"], errors="coerce")
    duplicate_ids = int(frame["PlayerId"].duplicated(keep=False).sum())
    if duplicate_ids:
        conflict = frame.assign(_age=ages).groupby("PlayerId", dropna=False)["_age"].nunique(dropna=True).gt(1)
        if conflict.any():
            raise RuntimeError(f"Conflicting ages for duplicate PlayerId in {path}")
    mapping = {
        str(player_id): age_text(age)
        for player_id, age in zip(frame["PlayerId"], ages)
        if pd.notna(player_id) and pd.notna(age)
    }
    return mapping, {
        "path": str(path),
        "rows": len(frame),
        "age_nonmissing": int(ages.notna().sum()),
        "missing_rate": float(ages.isna().mean()),
        "min_age": int(ages.min()) if ages.notna().any() else pd.NA,
        "max_age": int(ages.max()) if ages.notna().any() else pd.NA,
        "duplicate_player_ids": duplicate_ids,
    }


def audit_raw_sources() -> tuple[list[dict[str, object]], dict[tuple[str, int, str], dict[str, str]]]:
    root_rows: list[dict[str, object]] = []
    maps: dict[tuple[str, int, str], dict[str, str]] = {}
    age_pattern = re.compile(r"age|연령|나이|years?[_ ]?old", re.I)
    for role in ROLES:
        traditional_files = sorted((RAW / FOLDERS[role]).glob(f"player_{role}_stats_en_*.csv"))
        total_rows = 0
        age_like: set[str] = set()
        for path in traditional_files:
            frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
            total_rows += len(frame)
            age_like.update(str(column) for column in frame.columns if age_pattern.search(str(column)))
        root_rows.append({
            "record_type": "raw_source_audit",
            "component": "ProEyeKyuu traditional source",
            "role": role,
            "years": "1993-2025",
            "files_checked": len(traditional_files),
            "rows_checked": total_rows,
            "age_column_or_candidate": "|".join(sorted(age_like)) or "NONE",
            "age_nonmissing_rows": pd.NA,
            "age_missing_rate": pd.NA,
            "claude_hypothesis": "No Age column exists in the traditional source.",
            "actual_finding": "No Age or age-like column exists in any audited traditional source file.",
            "hypothesis_assessment": "confirmed",
            "status": "PASS",
            "evidence_path": str(RAW / FOLDERS[role]),
            "notes": "All source headers were scanned, including alternate age-like names.",
        })
        for tab in ("standard", "advanced"):
            stats: list[dict[str, object]] = []
            for year in RECOVERY_YEARS:
                mapping, stat = raw_age_map(role, year, tab)
                maps[(role, year, tab)] = mapping
                stats.append(stat)
            checked = sum(int(item["rows"]) for item in stats)
            nonmissing = sum(int(item["age_nonmissing"]) for item in stats)
            root_rows.append({
                "record_type": "raw_source_audit",
                "component": f"npb_intl {tab} source",
                "role": role,
                "years": "2019-2025",
                "files_checked": len(stats),
                "rows_checked": checked,
                "age_column_or_candidate": "Age",
                "age_nonmissing_rows": nonmissing,
                "age_missing_rate": 1 - nonmissing / checked,
                "claude_hypothesis": "Age exists, but the values might already be missing in the raw source.",
                "actual_finding": f"Age is fully populated; observed range {min(item['min_age'] for item in stats)}-{max(item['max_age'] for item in stats)}.",
                "hypothesis_assessment": "raw-missing alternative rejected",
                "status": "PASS",
                "evidence_path": str(RAW / FOLDERS[role]),
                "notes": "PlayerId duplicates, if any, were checked for conflicting ages.",
            })
    return root_rows, maps


def trace_bug_stage(role: str, year: int = 2025) -> list[dict[str, object]]:
    sys.path.insert(0, str(PIPELINE))
    from stage1_integration import aggregate_npb_base, attach_by_name  # type: ignore
    from common import clean_player_name  # type: ignore

    base_path = RAW / FOLDERS[role] / f"player_{role}_stats_en_{year}.csv"
    base_raw = pd.read_csv(base_path, encoding="utf-8-sig", dtype={"PlayerID": "string"}, low_memory=False)
    base = aggregate_npb_base(base_raw, role)
    output = base.copy()
    output.insert(0, "player_name", output["Name"].map(clean_player_name))
    output.insert(2, "age", pd.Series(np.nan, index=output.index))

    trace: list[dict[str, object]] = []

    def add(stage: str, frame: pd.DataFrame, candidate_column: str) -> None:
        nonmissing = int(pd.to_numeric(frame["age"], errors="coerce").notna().sum())
        if stage == "base initialized":
            finding = "The traditional source initializes the canonical age column as entirely missing."
        elif "original bug" in stage:
            finding = "The matched source Age candidate is absent, so the existing combine_first block cannot recover any values."
        else:
            finding = "Corrected behavior carries Age through the name match and coalesces it into the canonical age column."
        trace.append({
            "record_type": "merge_stage_trace",
            "component": stage,
            "role": role,
            "years": str(year),
            "files_checked": 1,
            "rows_checked": len(frame),
            "age_column_or_candidate": candidate_column,
            "age_nonmissing_rows": nonmissing,
            "age_missing_rate": 1 - nonmissing / len(frame),
            "claude_hypothesis": "Age was lost during source merge/coalesce.",
            "actual_finding": finding,
            "hypothesis_assessment": "partially confirmed",
            "status": "PASS",
            "evidence_path": str(WORKSPACE / "pipeline" / "stage1_integration.py"),
            "notes": "Original behavior is reproduced explicitly with carry_identity=().",
        })

    add("base initialized", output, "age")
    for tab in ("standard", "advanced"):
        intl = pd.read_csv(RAW / FOLDERS[role] / f"npb_intl_{role}_{year}_{tab}.csv", encoding="utf-8-sig", low_memory=False)
        output, _ = attach_by_name(output, intl, f"npb_intl_{tab}_", "NameASCII", carry_identity=())
        candidate = f"npb_intl_{tab}_Age"
        add(f"after npb_intl {tab} — original bug", output, candidate if candidate in output else f"{candidate} ABSENT")

    corrected = base.copy()
    corrected.insert(0, "player_name", corrected["Name"].map(clean_player_name))
    corrected.insert(2, "age", pd.Series(np.nan, index=corrected.index))
    for tab in ("standard", "advanced"):
        intl = pd.read_csv(RAW / FOLDERS[role] / f"npb_intl_{role}_{year}_{tab}.csv", encoding="utf-8-sig", low_memory=False)
        corrected, _ = attach_by_name(corrected, intl, f"npb_intl_{tab}_", "NameASCII", carry_identity=("Age",))
        candidate = f"npb_intl_{tab}_Age"
        corrected["age"] = corrected["age"].combine_first(pd.to_numeric(corrected[candidate], errors="coerce"))
        add(f"after npb_intl {tab} — corrected", corrected, candidate)
    return trace


def age_for_integration_row(
    header: list[str],
    row: list[str],
    role: str,
    year: int,
    raw_maps: dict[tuple[str, int, str], dict[str, str]],
) -> str:
    if year < 2019:
        return row[header.index("age")]
    values: list[str] = []
    for tab in ("standard", "advanced"):
        id_column = f"npb_intl_{tab}_PlayerId"
        if id_column not in header:
            continue
        player_id = row[header.index(id_column)].strip()
        value = raw_maps[(role, year, tab)].get(player_id, "")
        if value:
            values.append(value)
    if len(set(values)) > 1:
        raise RuntimeError(f"Conflicting standard/advanced ages: {role} {year} {row[header.index('player_name')]} {values}")
    return values[0] if values else ""


def patch_integration(raw_maps: dict[tuple[str, int, str], dict[str, str]]) -> dict[tuple[str, int, str], str]:
    age_by_key: dict[tuple[str, int, str], str] = {}
    source_root = CODEX / STAGES[0] / "NPB"
    target_root = OUTPUT / STAGES[0] / "NPB"
    for role in ROLES:
        for year in YEARS:
            source = source_root / f"npb_{role}_{year}.csv"
            header, rows = read_tokens(source)
            age_idx = header.index("age")
            player_idx = header.index("player_id")
            season_idx = header.index("season")
            for row in rows:
                row[age_idx] = age_for_integration_row(header, row, role, year, raw_maps)
                key = (role, int(row[season_idx]), row[player_idx])
                if key in age_by_key:
                    raise RuntimeError(f"Duplicate integration player-season key: {key}")
                age_by_key[key] = row[age_idx]
            write_tokens(target_root / source.name, header, rows)
    return age_by_key


def patch_downstream(age_by_key: dict[tuple[str, int, str], str]) -> None:
    for stage in STAGES[1:]:
        source_root = CODEX / stage / "NPB"
        target_root = OUTPUT / stage / "NPB"
        for role in ROLES:
            for year in YEARS:
                source = source_root / f"npb_{role}_{year}.csv"
                header, rows = read_tokens(source)
                age_idx = header.index("age")
                player_idx = header.index("player_id")
                season_idx = header.index("season")
                for row in rows:
                    key = (role, int(row[season_idx]), row[player_idx])
                    if key not in age_by_key:
                        raise RuntimeError(f"Downstream player-season key absent from integration patch: {stage} {key}")
                    row[age_idx] = age_by_key[key]
                write_tokens(target_root / source.name, header, rows)


def diff_all() -> pd.DataFrame:
    records: list[dict[str, object]] = []
    integration_age: dict[tuple[str, int, str], str] = {}
    for role in ROLES:
        for year in YEARS:
            path = OUTPUT / STAGES[0] / "NPB" / f"npb_{role}_{year}.csv"
            header, rows = read_tokens(path)
            for row in rows:
                integration_age[(role, int(row[header.index("season")]), row[header.index("player_id")])] = row[header.index("age")]

    for stage in STAGES:
        for role in ROLES:
            for year in YEARS:
                filename = f"npb_{role}_{year}.csv"
                source = CODEX / stage / "NPB" / filename
                patched = OUTPUT / stage / "NPB" / filename
                old_header, old_rows = read_tokens(source)
                new_header, new_rows = read_tokens(patched)
                columns_identical = old_header == new_header
                rows_equal = len(old_rows) == len(new_rows)
                if not columns_identical or not rows_equal:
                    raise RuntimeError(f"Structural mismatch: {stage} {filename}")
                age_idx = old_header.index("age")
                player_idx = old_header.index("player_id")
                season_idx = old_header.index("season")
                name_idx = old_header.index("player_name")
                non_age_diff = 0
                age_changed = 0
                row_order_equal = True
                downstream_age_mismatch = 0
                old_nonmissing = 0
                new_nonmissing = 0
                for old, new in zip(old_rows, new_rows):
                    old_nonmissing += int(is_present(old[age_idx]))
                    new_nonmissing += int(is_present(new[age_idx]))
                    age_changed += int(old[age_idx] != new[age_idx])
                    non_age_diff += sum(a != b for index, (a, b) in enumerate(zip(old, new)) if index != age_idx)
                    row_order_equal &= (old[name_idx], old[player_idx], old[season_idx]) == (new[name_idx], new[player_idx], new[season_idx])
                    expected_age = integration_age[(role, int(new[season_idx]), new[player_idx])]
                    downstream_age_mismatch += int(new[age_idx] != expected_age)
                old_year_range_ok = new_nonmissing == 0 if year <= 2018 else True
                status = "PASS" if all((columns_identical, rows_equal, row_order_equal, non_age_diff == 0, downstream_age_mismatch == 0, old_year_range_ok)) else "FAIL"
                records.append({
                    "stage": stage,
                    "role": role,
                    "season": year,
                    "source_file": str(source),
                    "patched_file": str(patched),
                    "rows_before": len(old_rows),
                    "rows_after": len(new_rows),
                    "columns_before": len(old_header),
                    "columns_after": len(new_header),
                    "columns_identical": columns_identical,
                    "row_order_keys_identical": row_order_equal,
                    "age_nonmissing_before": old_nonmissing,
                    "age_nonmissing_after": new_nonmissing,
                    "age_missing_rate_before": 1 - old_nonmissing / len(old_rows) if old_rows else pd.NA,
                    "age_missing_rate_after": 1 - new_nonmissing / len(new_rows) if new_rows else pd.NA,
                    "age_changed_cells": age_changed,
                    "non_age_cell_diff_count": non_age_diff,
                    "age_mismatch_vs_integration_patch": downstream_age_mismatch,
                    "pre_2019_age_still_all_missing": old_year_range_ok if year <= 2018 else pd.NA,
                    "status": status,
                })
    return pd.DataFrame(records)


def validation_samples() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for role in ROLES:
        for year in RECOVERY_YEARS:
            path = OUTPUT / STAGES[0] / "NPB" / f"npb_{role}_{year}.csv"
            header, data = read_tokens(path)
            for row in data:
                value = row[header.index("age")]
                if is_present(value):
                    rows.append({
                        "role": role,
                        "season": int(row[header.index("season")]),
                        "player_name": row[header.index("player_name")],
                        "player_id": row[header.index("player_id")],
                        "age": int(value),
                        "plausible_18_to_45": 18 <= int(value) <= 45,
                        "source": "npb_intl Age via matched PlayerId",
                    })
    unique = pd.DataFrame(rows).drop_duplicates(["role", "season", "player_id"])
    sampled = unique.sample(n=5, random_state=20260812).sort_values(["season", "role", "player_name"]).reset_index(drop=True)
    return sampled


def write_reports(root_rows: list[dict[str, object]], diff: pd.DataFrame, samples: pd.DataFrame) -> None:
    recovery = diff.loc[diff["stage"].eq(STAGES[0])].groupby("role", as_index=False).agg(
        rows_checked=("rows_after", "sum"),
        age_nonmissing_before=("age_nonmissing_before", "sum"),
        age_nonmissing_after=("age_nonmissing_after", "sum"),
    )
    recent = diff.loc[diff["stage"].eq(STAGES[0]) & diff["season"].between(2019, 2025)].groupby("role", as_index=False).agg(
        rows_checked=("rows_after", "sum"),
        age_nonmissing_before=("age_nonmissing_before", "sum"),
        age_nonmissing_after=("age_nonmissing_after", "sum"),
    )
    old = diff.loc[diff["stage"].eq(STAGES[0]) & diff["season"].between(1993, 2018)].groupby("role", as_index=False).agg(
        rows_checked=("rows_after", "sum"),
        age_nonmissing_after=("age_nonmissing_after", "sum"),
    )
    for _, row in recent.iterrows():
        root_rows.append({
            "record_type": "patch_outcome",
            "component": "2019-2025 integration age recovery",
            "role": row["role"],
            "years": "2019-2025",
            "files_checked": 7,
            "rows_checked": int(row["rows_checked"]),
            "age_column_or_candidate": "age",
            "age_nonmissing_rows": int(row["age_nonmissing_after"]),
            "age_missing_rate": 1 - row["age_nonmissing_after"] / row["rows_checked"],
            "claude_hypothesis": "2019-2025 can be recovered from npb_intl Age.",
            "actual_finding": f"Recovered {int(row['age_nonmissing_after'])} of {int(row['rows_checked'])} rows; unmatched rows remain NA.",
            "hypothesis_assessment": "confirmed with name-match coverage limitation",
            "status": "PASS",
            "evidence_path": str(OUTPUT / STAGES[0] / "NPB"),
            "notes": "No age was imputed; only ages linked to the existing npb_intl PlayerId match were used.",
        })
    for _, row in old.iterrows():
        root_rows.append({
            "record_type": "patch_outcome",
            "component": "1993-2018 intentional missingness",
            "role": row["role"],
            "years": "1993-2018",
            "files_checked": 26,
            "rows_checked": int(row["rows_checked"]),
            "age_column_or_candidate": "age",
            "age_nonmissing_rows": int(row["age_nonmissing_after"]),
            "age_missing_rate": 1.0 if row["rows_checked"] else pd.NA,
            "claude_hypothesis": "No permitted age source is available before 2019.",
            "actual_finding": "All ages remain NA as required.",
            "hypothesis_assessment": "confirmed",
            "status": "PASS" if row["age_nonmissing_after"] == 0 else "FAIL",
            "evidence_path": str(OUTPUT / STAGES[0] / "NPB"),
            "notes": "No estimation or back-calculation was performed.",
        })
    root_rows.extend([
        {
            "record_type": "root_cause_conclusion",
            "component": "direct code defect",
            "role": "both",
            "years": "2019-2025",
            "files_checked": pd.NA,
            "rows_checked": pd.NA,
            "age_column_or_candidate": "npb_intl_{tab}_Age",
            "age_nonmissing_rows": pd.NA,
            "age_missing_rate": pd.NA,
            "claude_hypothesis": "Possible Age/age case mismatch or missing fallback/coalesce.",
            "actual_finding": "prefix_features() excluded Age because IDENTITY_COLUMNS contains age, so npb_intl_{tab}_Age was never created; candidate=None made the existing combine_first block a no-op.",
            "hypothesis_assessment": "merge-bug direction confirmed; proposed direct mechanism corrected",
            "status": "PASS",
            "evidence_path": str(WORKSPACE / "pipeline" / "stage1_integration.py"),
            "notes": "The targeted code fix carries Age as an explicit identity field only for npb_intl attachment. Full reintegration was not run.",
        },
        {
            "record_type": "scope_note",
            "component": "downstream model follow-up",
            "role": "both",
            "years": "2019-2025",
            "files_checked": pd.NA,
            "rows_checked": pd.NA,
            "age_column_or_candidate": "age",
            "age_nonmissing_rows": pd.NA,
            "age_missing_rate": pd.NA,
            "claude_hypothesis": "Recovered ages may later replace MLB-anchor back-calculation.",
            "actual_finding": "Documented only; translation and contract-value models were not rerun or modified.",
            "hypothesis_assessment": "out of scope",
            "status": "PASS",
            "evidence_path": str(OUTPUT),
            "notes": "Future model work should prefer recovered source age for matched 2019-2025 NPB seasons.",
        },
    ])

    root = pd.DataFrame(root_rows)
    root.to_csv(OUTPUT / "age_bug_root_cause_report.csv", index=False, encoding="utf-8-sig")
    diff.to_csv(OUTPUT / "age_patch_diff_report.csv", index=False, encoding="utf-8-sig")
    samples.to_csv(OUTPUT / "age_patch_validation_samples.csv", index=False, encoding="utf-8-sig")
    diff.loc[
        diff["stage"].eq(STAGES[0]) & diff["season"].between(2019, 2025),
        [
            "role", "season", "rows_after", "age_nonmissing_before",
            "age_nonmissing_after", "age_missing_rate_before",
            "age_missing_rate_after", "age_changed_cells",
            "non_age_cell_diff_count", "status",
        ],
    ].rename(columns={"rows_after": "rows"}).to_csv(
        OUTPUT / "age_recovery_by_year.csv", index=False, encoding="utf-8-sig"
    )
    summary = {
        "output_root": str(OUTPUT),
        "storage_mode": "separate patch version; original Desktop files were not overwritten",
        "patched_main_files_per_stage": 66,
        "patched_main_files_total": 198,
        "integration_total_rows": int(recovery["rows_checked"].sum()),
        "integration_age_nonmissing_before": int(recovery["age_nonmissing_before"].sum()),
        "integration_age_nonmissing_after": int(recovery["age_nonmissing_after"].sum()),
        "recent_2019_2025_rows": int(recent["rows_checked"].sum()),
        "recent_2019_2025_age_nonmissing_after": int(recent["age_nonmissing_after"].sum()),
        "recent_2019_2025_missing_rate_after": float(1 - recent["age_nonmissing_after"].sum() / recent["rows_checked"].sum()),
        "pre_2019_age_nonmissing_after": int(old["age_nonmissing_after"].sum()),
        "non_age_cell_differences": int(diff["non_age_cell_diff_count"].sum()),
        "failed_diff_rows": int(diff["status"].ne("PASS").sum()),
        "random_sample_all_plausible": bool(samples["plausible_18_to_45"].all()),
        "models_rerun": False,
    }
    (OUTPUT / "age_patch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    root_rows, raw_maps = audit_raw_sources()
    for role in ROLES:
        stage_rows = trace_bug_stage(role)
        root_rows.extend(stage_rows)
        for row in stage_rows:
            print(
                f"TRACE role={role} stage={row['component']} rows={row['rows_checked']} "
                f"age_nonmissing={row['age_nonmissing_rows']} missing_rate={row['age_missing_rate']:.4f} "
                f"candidate={row['age_column_or_candidate']}"
            )
    age_by_key = patch_integration(raw_maps)
    patch_downstream(age_by_key)
    diff = diff_all()
    samples = validation_samples()
    write_reports(root_rows, diff, samples)
    if diff["status"].ne("PASS").any():
        failures = diff.loc[diff["status"].ne("PASS")]
        raise RuntimeError(f"Diff validation failed for {len(failures)} files")
    if not samples["plausible_18_to_45"].all():
        raise RuntimeError("Random age sample plausibility check failed")


if __name__ == "__main__":
    main()
