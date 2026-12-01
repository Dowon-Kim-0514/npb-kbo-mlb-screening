from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd


WORKSPACE = Path(".")
OUTPUT = WORKSPACE / "outputs" / "npb_age_patch_20260812"
TARGET = Path("external_input /Stats/2026 summer/project/Baseball _Data/codex")
REPORT_DIR = TARGET / "npb_age_patch_20260812"
STAGES = (
    "Data_cleaning(integration)",
    "Data_cleaning(tiering)",
    "Data_cleaning_2(with_fee)",
)
ROLES = ("batting", "pitching")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_tokens(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


records: list[dict[str, object]] = []
for stage in STAGES:
    for role in ROLES:
        for year in range(1993, 2026):
            filename = f"npb_{role}_{year}.csv"
            source = OUTPUT / stage / "NPB" / filename
            installed = TARGET / stage / "NPB" / filename
            source_hash = sha256(source)
            installed_hash = sha256(installed)
            header, rows = read_tokens(installed)
            age_index = header.index("age")
            nonmissing = sum(row[age_index].strip().lower() not in {"", "na", "nan", "null", "none", "<na>"} for row in rows)
            records.append({
                "stage": stage,
                "role": role,
                "season": year,
                "installed_file": str(installed),
                "rows": len(rows),
                "columns": len(header),
                "age_nonmissing": nonmissing,
                "age_missing_rate": 1 - nonmissing / len(rows) if rows else pd.NA,
                "sha256_matches_validated_patch": source_hash == installed_hash,
                "pre_2019_age_still_all_missing": nonmissing == 0 if year <= 2018 else pd.NA,
                "status": "PASS" if source_hash == installed_hash and (year >= 2019 or nonmissing == 0) else "FAIL",
            })

report = pd.DataFrame(records)
report.to_csv(OUTPUT / "desktop_codex_install_validation.csv", index=False, encoding="utf-8-sig")
report.to_csv(REPORT_DIR / "desktop_codex_install_validation.csv", index=False, encoding="utf-8-sig")

summary = {
    "desktop_codex_root": str(TARGET),
    "validated_files": len(report),
    "hash_matches": int(report["sha256_matches_validated_patch"].sum()),
    "failed_files": int(report["status"].ne("PASS").sum()),
    "integration_age_nonmissing": int(report.loc[report["stage"].eq(STAGES[0]), "age_nonmissing"].sum()),
    "pre_2019_age_nonmissing": int(report.loc[report["season"].le(2018), "age_nonmissing"].sum()),
    "report_files_present": all((REPORT_DIR / name).is_file() for name in (
        "age_bug_root_cause_report.csv",
        "age_patch_diff_report.csv",
        "age_recovery_by_year.csv",
        "age_patch_validation_samples.csv",
        "npb_age_patch_review.xlsx",
    )),
    "backup_root": str(OUTPUT / "pre_update_backup"),
}
(OUTPUT / "desktop_codex_install_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
(REPORT_DIR / "desktop_codex_install_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
if summary["failed_files"] or not summary["report_files_present"]:
    raise SystemExit(1)
