from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import hashlib
import json
from pathlib import Path

import pandas as pd


ROOT = _config.ROOT
FILES = [
    ROOT / "outputs/Model_1(translation_v3_full_age)/final_predictions_training_v3.csv",
    ROOT / "outputs/Model_1(translation_v3_full_age)/prediction_intervals_v3.csv",
    ROOT / "outputs/Model_1(translation_v3_full_age)/final_predictions_2025_candidates_v3.csv",
    ROOT / "outputs/Model_1(translation_v3_full_age)/model_input_training_v3.csv",
    ROOT / "outputs/Model_1(translation_v3_full_age)/model_input_2025_candidates_v3.csv",
    ROOT / "outputs/Model_1(translation_v3_full_age)/contract_value_predictions_v3_76.csv",
    ROOT / "outputs/Model_1(translation_v3_full_age)/contract_value_predictions_v3_candidates.csv",
    ROOT / "outputs/contract_value_pipeline_20260811/position_war_premium_estimates.csv",
    ROOT / "outputs/contract_value_pipeline_20260811/market_dollar_per_war_by_year.csv",
    ROOT / "outputs/npb_kbo_to_mlb_contracts_cots_20260810/npb_kbo_to_mlb_contracts_formatted.csv",
    ROOT / "outputs/npb_kbo_to_mlb_mapping_20260805/translation_model_training_pairs.csv",
    ROOT / "outputs/league_fit_score_20260812/league_fit_scores.csv",
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    report = []
    for path in FILES:
        if not path.exists():
            report.append({"path": str(path), "exists": False})
            continue
        frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        identity_candidates = [
            column for column in [
                "player_name", "Player", "normalized_name", "league", "source_league",
                "role", "season", "source_year", "target",
            ] if column in frame.columns
        ]
        report.append({
            "path": str(path),
            "exists": True,
            "rows": len(frame),
            "columns": len(frame.columns),
            "column_names": frame.columns.tolist(),
            "identity_columns": identity_candidates,
            "duplicate_rows_on_identity": int(frame.duplicated(identity_candidates).sum()) if identity_candidates else None,
            "nonmissing": {column: int(frame[column].notna().sum()) for column in frame.columns},
            "sample": frame.head(3).where(pd.notna(frame.head(3)), None).to_dict(orient="records"),
            "sha256": digest(path),
        })
    output = ROOT / "workbook_work/contract_value_final_input_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps([
        {
            "file": Path(item["path"]).name,
            "exists": item["exists"],
            "rows": item.get("rows"),
            "columns": item.get("columns"),
            "identity": item.get("identity_columns"),
            "duplicates": item.get("duplicate_rows_on_identity"),
            "column_names": item.get("column_names"),
        }
        for item in report
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
