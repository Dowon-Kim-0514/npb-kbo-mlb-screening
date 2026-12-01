#!/usr/bin/env python3
"""Build the researched NPB birthdate/age patch without touching prior outputs.

The patch uses the completed 2026-08-12 npb_intl age-recovery output as its
immutable input. Existing non-missing ages are never overwritten. Researched
ages are calculated as of July 1 of each NPB season, which matches the age
convention observed in the recovered npb_intl values.
"""

from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import csv
import json
from datetime import date
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal


ROOT=_config.ROOT
MODEL_INPUT = ROOT / "outputs/Model_1(translation_v2_full_search)/model_input_training_v2.csv"
TRAINING_PAIRS = ROOT / "outputs/npb_kbo_to_mlb_mapping_20260805/translation_model_training_pairs.csv"
BASE_PATCH = ROOT / "outputs/npb_age_patch_20260812"
OUTPUT = ROOT / "outputs/npb_age_patch_v2_20260812"
STAGES = [
    "Data_cleaning(integration)",
    "Data_cleaning(tiering)",
    "Data_cleaning_2(with_fee)",
]


BIRTH_DATES = _config.read_reference('npb_age_references.json')['BIRTH_DATES']


SOURCE_URLS = _config.read_reference('npb_age_references.json')['SOURCE_URLS']


CROSSCHECK_URLS = _config.read_reference('npb_age_references.json')['CROSSCHECK_URLS']


SPECIAL_NOTES = _config.read_reference('npb_age_references.json')['SPECIAL_NOTES']


def july1_age(birth_date: str, season: int) -> int:
    born = date.fromisoformat(birth_date)
    return season - born.year - ((7, 1) < (born.month, born.day))


def bool_mask(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().eq("true")


def load_targets() -> pd.DataFrame:
    model = pd.read_csv(MODEL_INPUT)
    pairs = pd.read_csv(TRAINING_PAIRS)
    actual = bool_mask(model["source_age_actual_available"])
    targets = model.loc[~actual, [
        "player_name",
        "source_player_name_in_tiering",
        "source_league",
        "source_role",
        "source_season",
        "target_window_start",
        "source_age_method_v2",
    ]].copy()
    targets = targets.merge(
        pairs[["player_name", "first_mlb_year"]], on="player_name", how="left", validate="one_to_one"
    )
    targets = targets.rename(columns={
        "source_league": "league",
        "source_role": "role",
        "source_season": "last_asia_season",
        "first_mlb_year": "mlb_debut_year",
    })
    targets["selection_reason"] = "source_age_actual_available=False (source_age_method_v2=missing_actual)"
    targets["input_model_file"] = str(MODEL_INPUT)
    targets["league"] = targets["league"].astype(str)
    targets["last_asia_season"] = targets["last_asia_season"].astype(int)
    targets["mlb_debut_year"] = targets["mlb_debut_year"].astype("Int64")
    if len(model) != 76 or int(actual.sum()) != 23 or len(targets) != 53:
        raise AssertionError(
            f"Unexpected target audit: model={len(model)}, actual={actual.sum()}, missing={len(targets)}"
        )
    if set(targets["league"]) != {"NPB"}:
        raise AssertionError(f"Expected all missing-age targets to be NPB, got {targets['league'].value_counts().to_dict()}")
    if set(targets["player_name"]) != set(BIRTH_DATES):
        missing = sorted(set(targets["player_name"]) - set(BIRTH_DATES))
        extra = sorted(set(BIRTH_DATES) - set(targets["player_name"]))
        raise AssertionError(f"Birthdate research keys do not match targets; missing={missing}, extra={extra}")
    if set(SOURCE_URLS) != set(BIRTH_DATES):
        raise AssertionError("Source URL coverage does not match birthdate coverage")
    return targets.sort_values(["last_asia_season", "player_name"]).reset_index(drop=True)


def build_research_table(targets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in targets.itertuples(index=False):
        player = row.player_name
        note = SPECIAL_NOTES.get(
            player,
            "Baseball-Reference player identity matches NPB team/role, activity period, and MLB career.",
        )
        rows.append({
            "player_name": player,
            "source_player_name_in_tiering": row.source_player_name_in_tiering,
            "league": row.league,
            "role": row.role,
            "last_asia_season": row.last_asia_season,
            "mlb_debut_year": row.mlb_debut_year,
            "birth_date": BIRTH_DATES[player],
            "birth_date_precision": "full_date",
            "birthdate_status": "found",
            "source_url": SOURCE_URLS[player],
            "source_type": "Baseball-Reference player page",
            "confidence": "high",
            "identity_match_status": "confirmed_team_role_era",
            "manual_review_required": False,
            "last_asia_season_age_july1": july1_age(BIRTH_DATES[player], row.last_asia_season),
            "crosscheck_url": CROSSCHECK_URLS.get(player, pd.NA),
            "crosscheck_result": "matched" if player in CROSSCHECK_URLS else pd.NA,
            "notes": note,
            "research_date": "2026-08-12",
        })
    research = pd.DataFrame(rows)
    if research["birth_date"].isna().any() or (research["birthdate_status"] != "found").any():
        raise AssertionError("Research table unexpectedly contains unresolved birthdates")
    return research


def write_manual_review(research: pd.DataFrame) -> None:
    columns = [
        "player_name", "source_player_name_in_tiering", "league", "role",
        "last_asia_season", "mlb_debut_year", "review_reason", "source_url",
        "confidence", "recommended_action", "status",
    ]
    unresolved = research.loc[research["manual_review_required"], :].copy()
    if unresolved.empty:
        pd.DataFrame(columns=columns).to_csv(OUTPUT / "needs_manual_review.csv", index=False)
        return
    unresolved["review_reason"] = unresolved["notes"]
    unresolved["recommended_action"] = "Confirm identity and birth date with league/team records before patching."
    unresolved["status"] = "open"
    unresolved[columns].to_csv(OUTPUT / "needs_manual_review.csv", index=False)


def write_patch_preserving_source_cells(
    src: Path,
    out: Path,
    research_by_source: dict[str, dict],
) -> None:
    """Insert age_source and fill missing ages without reserializing other cells."""
    with src.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    if not rows:
        raise AssertionError(f"Empty CSV: {src}")
    header = rows[0]
    player_idx = header.index("player_name")
    season_idx = header.index("season")
    age_idx = header.index("age")
    new_header = header[: age_idx + 1] + ["age_source"] + header[age_idx + 1 :]
    new_rows = [new_header]
    for row in rows[1:]:
        if len(row) != len(header):
            raise AssertionError(f"Malformed row in {src}: expected {len(header)} fields, got {len(row)}")
        age_text = row[age_idx].strip()
        source_name = row[player_idx]
        age_source = "actual_npb_age" if age_text else ""
        if not age_text and source_name in research_by_source:
            season = int(float(row[season_idx]))
            age_text = str(float(july1_age(research_by_source[source_name]["birth_date"], season)))
            age_source = "researched_individual"
        patched = row.copy()
        patched[age_idx] = age_text
        patched = patched[: age_idx + 1] + [age_source] + patched[age_idx + 1 :]
        new_rows.append(patched)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerows(new_rows)


def patch_files(targets: pd.DataFrame, research: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    research_by_source = research.set_index("source_player_name_in_tiering").to_dict("index")
    diff_rows = []
    source_season_checks = []
    for stage in STAGES:
        src_dir = BASE_PATCH / stage / "NPB"
        out_dir = OUTPUT / stage / "NPB"
        out_dir.mkdir(parents=True, exist_ok=False)
        files = sorted(src_dir.glob("npb_batting_*.csv")) + sorted(src_dir.glob("npb_pitching_*.csv"))
        if len(files) != 66:
            raise AssertionError(f"Expected 66 NPB batting/pitching files in {src_dir}, found {len(files)}")
        for src in files:
            old = pd.read_csv(src)
            if "age" not in old.columns or "age_source" in old.columns:
                raise AssertionError(f"Unexpected age schema in {src}")
            new = old.copy(deep=True)
            insert_at = new.columns.get_loc("age") + 1
            new.insert(insert_at, "age_source", pd.Series(pd.NA, index=new.index, dtype="string"))
            existing_age = old["age"].notna()
            new.loc[existing_age, "age_source"] = "actual_npb_age"

            researched_rows = 0
            existing_age_target_rows = 0
            for source_name, info in research_by_source.items():
                player_mask = new["player_name"].eq(source_name)
                if not player_mask.any():
                    continue
                missing_age = player_mask & old["age"].isna()
                if missing_age.any():
                    calculated = new.loc[missing_age, "season"].astype(int).map(
                        lambda season: july1_age(info["birth_date"], season)
                    )
                    new.loc[missing_age, "age"] = calculated.astype(float)
                    new.loc[missing_age, "age_source"] = "researched_individual"
                    researched_rows += int(missing_age.sum())
                target_with_age = player_mask & existing_age
                if target_with_age.any():
                    expected = new.loc[target_with_age, "season"].astype(int).map(
                        lambda season: july1_age(info["birth_date"], season)
                    ).astype(float)
                    observed = old.loc[target_with_age, "age"].astype(float)
                    if not observed.reset_index(drop=True).equals(expected.reset_index(drop=True)):
                        raise AssertionError(f"Existing actual age disagrees with researched DOB in {src}: {source_name}")
                    existing_age_target_rows += int(target_with_age.sum())

            out = out_dir / src.name
            write_patch_preserving_source_cells(src, out, research_by_source)

            reread = pd.read_csv(out)
            non_age_cols = [c for c in old.columns if c != "age"]
            non_age_equal = True
            non_age_error = ""
            try:
                assert_frame_equal(
                    old[non_age_cols].reset_index(drop=True),
                    reread[non_age_cols].reset_index(drop=True),
                    check_dtype=False,
                    check_exact=True,
                )
            except AssertionError as exc:
                non_age_equal = False
                non_age_error = str(exc).replace("\n", " ")[:500]
            existing_age_unchanged = old.loc[existing_age, "age"].reset_index(drop=True).equals(
                reread.loc[existing_age, "age"].reset_index(drop=True)
            )
            age_added = int(reread["age"].notna().sum() - old["age"].notna().sum())
            status = "PASS" if (
                len(old) == len(reread)
                and list(old.columns) == [c for c in reread.columns if c != "age_source"]
                and non_age_equal
                and existing_age_unchanged
                and age_added == researched_rows
            ) else "FAIL"
            role = "batting" if "_batting_" in src.name else "pitching"
            season = int(src.stem.rsplit("_", 1)[1])
            diff_rows.append({
                "stage": stage,
                "role": role,
                "season": season,
                "source_file": str(src),
                "output_file": str(out),
                "rows_before": len(old),
                "rows_after": len(reread),
                "columns_before": len(old.columns),
                "columns_after": len(reread.columns),
                "row_count_identical": len(old) == len(reread),
                "original_columns_preserved_in_order": list(old.columns) == [c for c in reread.columns if c != "age_source"],
                "age_source_column_added": "age_source" in reread.columns,
                "age_nonmissing_before": int(old["age"].notna().sum()),
                "age_nonmissing_after": int(reread["age"].notna().sum()),
                "age_values_added": age_added,
                "researched_rows_written": researched_rows,
                "target_rows_with_existing_actual_age_preserved": existing_age_target_rows,
                "existing_nonmissing_age_unchanged": existing_age_unchanged,
                "non_age_columns_value_identical": non_age_equal,
                "non_age_diff_detail": non_age_error,
                "status": status,
            })

        for target in targets.itertuples(index=False):
            role = target.role
            source_file = out_dir / f"npb_{role}_{target.last_asia_season}.csv"
            frame = pd.read_csv(source_file)
            hit = frame.loc[frame["player_name"].eq(target.source_player_name_in_tiering)]
            expected_age = july1_age(BIRTH_DATES[target.player_name], int(target.last_asia_season))
            source_season_checks.append({
                "stage": stage,
                "player_name": target.player_name,
                "source_player_name_in_tiering": target.source_player_name_in_tiering,
                "role": role,
                "last_asia_season": int(target.last_asia_season),
                "matched_rows": len(hit),
                "expected_age_july1": expected_age,
                "observed_age": hit["age"].iloc[0] if len(hit) == 1 else pd.NA,
                "observed_age_source": hit["age_source"].iloc[0] if len(hit) == 1 else pd.NA,
                "status": "PASS" if (
                    len(hit) == 1
                    and float(hit["age"].iloc[0]) == float(expected_age)
                    and hit["age_source"].iloc[0] == "researched_individual"
                ) else "FAIL",
                "output_file": str(source_file),
            })

    return pd.DataFrame(diff_rows), pd.DataFrame(source_season_checks)


def write_validation_samples(research: pd.DataFrame, checks: pd.DataFrame) -> None:
    sample_names = ["Hideo Nomo", "Ichiro Suzuki", "Shohei Ohtani", "Yu Darvish", "Daisuke Matsuzaka"]
    samples = research.loc[research["player_name"].isin(sample_names)].copy()
    source_age = checks.loc[checks["stage"].eq("Data_cleaning(integration)"), [
        "player_name", "observed_age", "observed_age_source", "status"
    ]].rename(columns={"status": "patch_check_status"})
    samples = samples.merge(source_age, on="player_name", how="left", validate="one_to_one")
    samples["birthdate_crosscheck_status"] = samples["crosscheck_result"].fillna("not_crosschecked")
    samples["overall_status"] = samples.apply(
        lambda r: "PASS" if r["birthdate_crosscheck_status"] == "matched" and r["patch_check_status"] == "PASS" else "FAIL",
        axis=1,
    )
    samples.sort_values("player_name").to_csv(OUTPUT / "age_patch_v2_validation_samples.csv", index=False)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    targets = load_targets()
    research = build_research_table(targets)
    targets.to_csv(OUTPUT / "target_players_missing_birthdate.csv", index=False)
    research.to_csv(OUTPUT / "researched_birthdates.csv", index=False)
    write_manual_review(research)
    diff, source_checks = patch_files(targets, research)
    diff.to_csv(OUTPUT / "age_patch_v2_diff_report.csv", index=False)
    source_checks.to_csv(OUTPUT / "source_season_age_validation.csv", index=False)
    write_validation_samples(research, source_checks)

    summary = {
        "status": "PASS" if (diff["status"].eq("PASS").all() and source_checks["status"].eq("PASS").all()) else "FAIL",
        "input_training_players": 76,
        "input_actual_age_players": 23,
        "target_missing_age_players": len(targets),
        "target_league_counts": targets["league"].value_counts().to_dict(),
        "birthdates_found": int(research["birthdate_status"].eq("found").sum()),
        "birthdates_not_found": int(research["birthdate_status"].eq("not_found").sum()),
        "confidence_counts": research["confidence"].value_counts().to_dict(),
        "manual_review_players": int(research["manual_review_required"].sum()),
        "patched_file_count": len(diff),
        "patched_file_status_counts": diff["status"].value_counts().to_dict(),
        "source_season_validation_rows": len(source_checks),
        "source_season_validation_status_counts": source_checks["status"].value_counts().to_dict(),
        "researched_age_cells_added_across_three_stages": int(diff["age_values_added"].sum()),
        "existing_actual_age_cells_preserved_across_three_stages": int(diff["target_rows_with_existing_actual_age_preserved"].sum()),
        "age_calculation_reference_date": "July 1 of each season",
        "input_patch_folder": str(BASE_PATCH),
        "output_folder": str(OUTPUT),
    }
    (OUTPUT / "age_patch_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if summary["status"] != "PASS":
        raise AssertionError(f"Validation failed: {summary}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
