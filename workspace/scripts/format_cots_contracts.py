from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT=_config.ROOT
sys.path.insert(0, str(ROOT))

from pipeline.common import norm_name, read_csv  # noqa: E402


MASTER_CSV = (
    ROOT
    / "outputs/npb_kbo_to_mlb_all_players_20260810"
    / "npb_kbo_to_mlb_all_confirmed_players.csv"
)
CONFIRMED_CSV = (
    ROOT
    / "outputs/npb_kbo_to_mlb_mapping_20260805"
    / "npb_kbo_to_mlb_confirmed.csv"
)
DATA_ROOT = ROOT / "Data_cleaning(integration)"
OUTPUT_DIR = ROOT / "outputs/npb_kbo_to_mlb_contracts_cots_20260810"
OUTPUT_CSV = OUTPUT_DIR / "npb_kbo_to_mlb_contracts_formatted.csv"
VALIDATION_JSON = OUTPUT_DIR / "concat_validation.json"
MISSINGNESS_CSV = OUTPUT_DIR / "concat_missingness_by_source.csv"
COTS_SAMPLE = Path(
    "external_input /Stats/2026 summer/project/"
    "Baseball _Data/claude/dataset/MLB/mlb_contract_fee/"
    "MLB-Free Agency  - 2024.csv"
)


COTS_COLUMNS = [
    "Player",
    "Pos'n",
    "Age 7/1/24",
    "Qual Offer",
    "Old Club",
    "New Club",
    "Years",
    "Guarantee",
    "Term",
    "Option",
    "Opt Out",
    "AAV",
    "Player Agent",
    "Club Owner",
    "Baseball Ops head / club GM",
    "Details",
]


METADATA_COLUMNS = [
    "total_value_usd",
    "aav_usd",
    "contract_years_raw",
    "contract_start_year",
    "contract_end_year",
    "old_club_source",
    "position_source",
    "posted_table_player_name",
    "source_record_scope",
    "confirmed_in_mapping",
    "is_domestic_asian_player",
    "player_origin_type",
    "birth_country",
    "last_asia_league",
    "last_asia_season",
    "first_mlb_year",
    "transfer_to_mlb_org_year",
    "cross_asia_transfer",
    "has_meaningful_mlb_sample",
    "translation_model_eligible",
    "transfer_mechanism",
    "successful_posting_table_match",
    "posting_league",
    "posting_date",
    "posting_asia_team",
    "posting_mlb_team",
    "posting_fee_usd",
    "posting_fee_disclosure_status",
    "contract_agreement_date",
    "mlb_contract_terms",
    "contract_source_url",
    "posting_player_url",
    "mapping_source_url",
    "confidence",
    "notes_raw",
]


# The integrated files explicitly omit these two NPB stops; the values are
# already verified in the transition-mapping chronology and are used only to
# fill Cot's Old Club.
OLD_CLUB_OVERRIDES = {
    "Chang-Yong Lim": "Tokyo Yakult Swallows",
    "Dae-Ho Lee": "Fukuoka SoftBank Hawks",
}


def blank_to_na(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.replace({"NA": pd.NA, "": pd.NA})


def normalized_headers(columns: pd.Index) -> list[str]:
    return [re.sub(r"\s+", " ", str(column)).strip() for column in columns]


def numeric(value: object) -> float | None:
    result = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(result) if pd.notna(result) else None


def safe_text(value: object, default: str = "") -> str:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    return text or default


def year_value(value: object) -> int | None:
    result = numeric(value)
    return int(result) if result is not None else None


def currency_text(value: object) -> str | pd.NA:
    amount = numeric(value)
    if amount is None:
        return pd.NA
    return f"${amount:,.0f}"


def first_sentence(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text:
        return ""
    return re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()


def contract_option(notes: object) -> str | pd.NA:
    text = safe_text(notes).lower()
    if "vesting" in text:
        return "vesting"
    if "mutual option" in text:
        return "mutual"
    if "player option" in text:
        return "player"
    if "club option" in text or "team option" in text:
        return "club"
    return pd.NA


def contract_opt_out(notes: object) -> str | pd.NA:
    text = safe_text(notes).lower()
    return "Y" if "opt-out" in text or "opt out" in text else pd.NA


def short_details(row: pd.Series, old_club: object) -> str:
    club = str(old_club) if pd.notna(old_club) else safe_text(row.get("last_asia_league"), "Asia")
    mechanism = safe_text(row.get("transfer_mechanism"), "unknown")
    note = first_sentence(row.get("notes"))
    if mechanism == "posting":
        fee = currency_text(row.get("posting_fee_usd"))
        if pd.notna(fee):
            base = f"Posted from {club}; posting fee {fee}."
        else:
            status = safe_text(row.get("posting_fee_disclosure_status"), "undisclosed")
            base = f"Posted from {club}; posting fee {status}."
    elif mechanism == "domestic_fa":
        base = f"International free agent from {club}; no posting fee."
    elif mechanism == "voluntary_retirement":
        base = f"Voluntary-retirement route from {club}."
    else:
        base = f"Transfer route unclassified from {club}."

    generic_posting_note = "Successful posting entry transcribed from the user-provided NPB/KBO table."
    if note and note != generic_posting_note and note.lower() not in base.lower():
        detail = f"{base} {note}"
    else:
        detail = base
    return detail[:300].rstrip()


def source_year(row: pd.Series) -> int | None:
    for column in ("first_mlb_year", "transfer_to_mlb_org_year"):
        result = year_value(row.get(column))
        if result is not None:
            return result
    agreement = row.get("contract_agreement_date")
    if agreement is not None and pd.notna(agreement):
        match = re.match(r"(19|20)\d{2}", str(agreement))
        if match:
            return int(str(agreement)[:4])
    return None


def term_value(start: int | None, years: int | None) -> tuple[str | pd.NA, int | None]:
    if start is None or years is None or years < 1:
        return pd.NA, None
    end = start + years - 1
    return (str(start) if years == 1 else f"{start}-{str(end)[-2:]}", end)


def read_source_rows(target_keys: set[tuple[str, str]]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for league in ("NPB", "KBO"):
        for role in ("batting", "pitching"):
            for path in sorted((DATA_ROOT / league).glob(f"{league.lower()}_{role}_*.csv")):
                header = read_csv(path, nrows=0)
                wanted = {
                    "player_name", "team", "position", "season", "year",
                    "PA", "pa", "IP", "IP_decimal", "advanced_IP",
                }
                usecols = [column for column in header.columns if column in wanted]
                if "player_name" not in usecols or "team" not in usecols:
                    continue
                frame = read_csv(path, usecols=usecols)
                if "season" not in frame.columns:
                    match = re.search(r"(19|20)\d{2}", path.stem)
                    frame["season"] = frame.get("year", int(match.group()) if match else pd.NA)
                frame["norm_name"] = frame["player_name"].map(norm_name)
                frame["league"] = league
                frame["role"] = role
                key_mask = [
                    (league, key) in target_keys
                    for key in frame["norm_name"].astype(str)
                ]
                frame = frame.loc[key_mask].copy()
                if frame.empty:
                    continue
                frame["season"] = pd.to_numeric(frame["season"], errors="coerce").astype("Int64")
                if role == "batting":
                    volume_columns = [column for column in ("PA", "pa") if column in frame.columns]
                else:
                    volume_columns = [column for column in ("IP_decimal", "advanced_IP", "IP") if column in frame.columns]
                if volume_columns:
                    numeric_volume = [pd.to_numeric(frame[column], errors="coerce") for column in volume_columns]
                    frame["volume"] = pd.concat(numeric_volume, axis=1).max(axis=1).fillna(0)
                else:
                    frame["volume"] = 0.0
                frames.append(frame[["league", "norm_name", "season", "team", "position", "role", "volume"]])
    if not frames:
        return pd.DataFrame(columns=["league", "norm_name", "season", "team", "position", "role", "volume"])
    return pd.concat(frames, ignore_index=True)


def choose_source_record(
    raw: pd.DataFrame,
    league: str,
    key: str,
    season: int | None,
    asia_role: str,
) -> pd.Series | None:
    if not key or season is None:
        return None
    candidates = raw[
        raw["league"].eq(league)
        & raw["norm_name"].eq(key)
        & raw["season"].eq(season)
    ]
    if candidates.empty:
        return None
    desired_role = "pitching" if asia_role == "pitcher" else "batting"
    role_match = candidates[candidates["role"].eq(desired_role)]
    if not role_match.empty:
        candidates = role_match
    candidates = candidates.sort_values(["volume", "team"], ascending=[False, True])
    return candidates.iloc[0]


def position_code(value: object) -> str | pd.NA:
    if value is None or pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", "", str(value)).lower()
    if not text:
        return pd.NA
    return text.replace("/", "-")


def main() -> None:
    master = blank_to_na(read_csv(MASTER_CSV, dtype=str))
    confirmed = blank_to_na(read_csv(CONFIRMED_CSV, dtype=str))
    confirmed_fields = [
        "player_name",
        "mlb_position",
        "asia_position",
        "asia_role",
        "translation_source_player_name",
        "source_normalized_name_for_translation",
    ]
    mapping = confirmed[confirmed_fields].drop_duplicates("player_name")
    merged = master.merge(mapping, on="player_name", how="left", validate="one_to_one")

    target_keys = {
        (str(row["last_asia_league"]), str(row["source_normalized_name_for_translation"]))
        for _, row in merged.iterrows()
        if pd.notna(row.get("last_asia_league"))
        and pd.notna(row.get("source_normalized_name_for_translation"))
    }
    raw = read_source_rows(target_keys)

    output_rows: list[dict[str, object]] = []
    old_club_counts: Counter[str] = Counter()
    for _, row in merged.iterrows():
        player = str(row["player_name"])
        league = safe_text(row.get("last_asia_league"))
        last_season = year_value(row.get("last_asia_season"))
        raw_record = choose_source_record(
            raw,
            league,
            safe_text(row.get("source_normalized_name_for_translation")),
            last_season,
            safe_text(row.get("asia_role")),
        )

        if pd.notna(row.get("posting_asia_team")):
            old_club = row["posting_asia_team"]
            old_club_source = "successful_posting_table"
        elif player in OLD_CLUB_OVERRIDES:
            old_club = OLD_CLUB_OVERRIDES[player]
            old_club_source = "verified_cross_asia_override"
        elif raw_record is not None and pd.notna(raw_record.get("team")):
            old_club = raw_record["team"]
            old_club_source = "integrated_last_asia_season"
        else:
            old_club = pd.NA
            old_club_source = "unresolved"
        old_club_counts[old_club_source] += 1

        if pd.notna(row.get("mlb_position")):
            pos = position_code(row["mlb_position"])
            pos_source = "confirmed_mlb_position"
        elif pd.notna(row.get("asia_position")):
            pos = position_code(row["asia_position"])
            pos_source = "confirmed_asia_position"
        elif raw_record is not None:
            pos = position_code(raw_record.get("position"))
            pos_source = "integrated_last_asia_season"
        else:
            pos = pd.NA
            pos_source = "unresolved"

        years_float = numeric(row.get("contract_years"))
        years = int(years_float) if years_float is not None and years_float.is_integer() else None
        start = source_year(row)
        term, end = term_value(start, years)
        notes = row.get("notes")

        output = {
            "Player": player,
            "Pos'n": pos,
            "Age 7/1/24": pd.NA,
            "Qual Offer": pd.NA,
            "Old Club": old_club,
            "New Club": row.get("first_mlb_team"),
            "Years": years,
            "Guarantee": currency_text(row.get("total_value_usd")),
            "Term": term,
            "Option": contract_option(notes),
            "Opt Out": contract_opt_out(notes),
            "AAV": currency_text(row.get("aav_usd")),
            "Player Agent": pd.NA,
            "Club Owner": pd.NA,
            "Baseball Ops head / club GM": pd.NA,
            "Details": short_details(row, old_club),
            "total_value_usd": numeric(row.get("total_value_usd")),
            "aav_usd": numeric(row.get("aav_usd")),
            "contract_years_raw": years,
            "contract_start_year": start,
            "contract_end_year": end,
            "old_club_source": old_club_source,
            "position_source": pos_source,
            "notes_raw": notes,
        }
        for column in METADATA_COLUMNS:
            if column in output:
                continue
            source_column = "notes" if column == "notes_raw" else column
            output[column] = row.get(source_column)
        output_rows.append(output)

    formatted = pd.DataFrame(output_rows, columns=COTS_COLUMNS + METADATA_COLUMNS)
    if len(formatted) != len(master):
        raise ValueError(f"Row count changed: master={len(master)}, formatted={len(formatted)}")
    if formatted["Player"].duplicated().any():
        raise ValueError("Duplicate player in formatted output")
    if list(formatted.columns[: len(COTS_COLUMNS)]) != COTS_COLUMNS:
        raise ValueError("Cot's core columns are not the leading columns in the required order")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    formatted.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig", na_rep="")

    # Actual concat smoke test requested by the user. Cot's source has 12
    # preamble rows, so row 13 (header=12) is the real table header. Its
    # deliberate visual spacing is collapsed to the canonical names supplied
    # in the request before concatenation.
    cots_raw = pd.read_csv(COTS_SAMPLE, header=12)
    raw_cots_columns = [str(column) for column in cots_raw.columns]
    normalized_cots_columns = normalized_headers(cots_raw.columns)
    whitespace_changed_headers = {
        raw: normalized
        for raw, normalized in zip(raw_cots_columns, normalized_cots_columns)
        if raw != normalized
    }
    if len(set(normalized_cots_columns)) != len(normalized_cots_columns):
        raise ValueError("Cot's header normalization produced duplicate columns")
    cots = cots_raw.copy()
    cots.columns = normalized_cots_columns
    generated = pd.read_csv(OUTPUT_CSV)
    common_columns_before_normalization = [
        column for column in generated.columns if column in raw_cots_columns
    ]
    common_columns = [column for column in COTS_COLUMNS if column in cots.columns and column in generated.columns]
    if common_columns != COTS_COLUMNS:
        raise ValueError(f"Cot's common-column mismatch: {common_columns}")
    cots_tagged = cots.assign(_concat_source="cots_2024")
    generated_tagged = generated.assign(_concat_source="npb_kbo_formatted")
    combined_tagged = pd.concat([cots_tagged, generated_tagged], ignore_index=True, sort=False)
    combined = combined_tagged.drop(columns="_concat_source")

    project_metadata_columns = [
        column for column in generated.columns if column not in COTS_COLUMNS
    ]
    generated_intentionally_blank_cots_fields = [
        "Age 7/1/24",
        "Qual Offer",
        "Player Agent",
        "Club Owner",
        "Baseball Ops head / club GM",
    ]
    strict_cots_only_columns = [column for column in cots.columns if column not in generated.columns]

    missingness_rows: list[dict[str, object]] = []
    source_frames = {
        "cots_2024": cots.reindex(columns=combined.columns),
        "npb_kbo_formatted": generated.reindex(columns=combined.columns),
    }
    for source_name, source_frame in source_frames.items():
        row_count = len(source_frame)
        for column in combined.columns:
            missing_count = int(source_frame[column].isna().sum())
            missing_rate = float(missing_count / row_count) if row_count else 0.0
            column_group = "cots_core" if column in COTS_COLUMNS else "project_metadata"
            expected_all_missing = (
                source_name == "cots_2024" and column in project_metadata_columns
            ) or (
                source_name == "npb_kbo_formatted"
                and column in generated_intentionally_blank_cots_fields
            )
            missingness_rows.append(
                {
                    "source_dataset": source_name,
                    "column": column,
                    "column_group": column_group,
                    "missing_count": missing_count,
                    "row_count": row_count,
                    "missing_rate": missing_rate,
                    "expectation": "expected_all_missing" if expected_all_missing else "no_fixed_expectation",
                    "expectation_pass": (
                        missing_rate == 1.0 if expected_all_missing else pd.NA
                    ),
                }
            )
    missingness = pd.DataFrame(missingness_rows)
    missingness.to_csv(MISSINGNESS_CSV, index=False, encoding="utf-8-sig", na_rep="")

    cots_project_rates = {
        column: float(cots.reindex(columns=combined.columns)[column].isna().mean())
        for column in project_metadata_columns
    }
    generated_blank_field_rates = {
        column: float(generated[column].isna().mean())
        for column in generated_intentionally_blank_cots_fields
    }
    expected_missingness_pass = (
        all(rate == 1.0 for rate in cots_project_rates.values())
        and all(rate == 1.0 for rate in generated_blank_field_rates.values())
    )

    def group_missing_rate(frame: pd.DataFrame, columns: list[str]) -> float:
        if not columns or frame.empty:
            return 0.0
        return float(frame[columns].isna().to_numpy().mean())

    required_players = [
        "Shohei Ohtani",
        "Ichiro Suzuki",
        "Yoshinobu Yamamoto",
        "Hyun Jin Ryu",
        "Woo-Suk Go",
        "Kodai Senga",
    ]
    check_frame = formatted.loc[
        formatted["Player"].isin(required_players),
        ["Player", "Pos'n", "Old Club", "New Club", "Years", "Guarantee", "Term", "AAV"],
    ].copy()
    check_frame = check_frame.astype(object).where(pd.notna(check_frame), None)
    validation = {
        "concat_success": True,
        "cots_sample_file": str(COTS_SAMPLE),
        "cots_header_row_zero_based": 12,
        "cots_rows": int(len(cots)),
        "generated_rows": int(len(generated)),
        "combined_rows": int(len(combined)),
        "cots_columns": int(len(cots.columns)),
        "generated_columns": int(len(generated.columns)),
        "combined_columns": int(len(combined.columns)),
        "raw_common_column_count_before_normalization": len(common_columns_before_normalization),
        "raw_common_columns_before_normalization": common_columns_before_normalization,
        "whitespace_changed_headers": whitespace_changed_headers,
        "common_column_count": len(common_columns),
        "common_columns": common_columns,
        "all_16_core_columns_common_after_normalization": common_columns == COTS_COLUMNS,
        "normalized_cots_headers_unique": len(set(cots.columns)) == len(cots.columns),
        "leading_columns_match_cots": list(generated.columns[: len(COTS_COLUMNS)]) == COTS_COLUMNS,
        "project_metadata_column_count": len(project_metadata_columns),
        "strict_cots_only_columns_after_normalization": strict_cots_only_columns,
        "generated_intentionally_blank_cots_fields": generated_intentionally_blank_cots_fields,
        "missingness_validation": {
            "all_expected_patterns_pass": expected_missingness_pass,
            "cots_rows_project_metadata_all_nan": all(
                rate == 1.0 for rate in cots_project_rates.values()
            ),
            "cots_rows_project_metadata_missing_rate": group_missing_rate(
                cots.reindex(columns=combined.columns), project_metadata_columns
            ),
            "generated_rows_intentionally_blank_cots_fields_all_nan": all(
                rate == 1.0 for rate in generated_blank_field_rates.values()
            ),
            "generated_rows_intentionally_blank_cots_fields_missing_rates": generated_blank_field_rates,
            "cots_rows_core_missing_rate": group_missing_rate(cots, COTS_COLUMNS),
            "generated_rows_core_missing_rate": group_missing_rate(generated, COTS_COLUMNS),
            "generated_rows_project_metadata_missing_rate": group_missing_rate(
                generated, project_metadata_columns
            ),
            "detail_report_csv": str(MISSINGNESS_CSV),
        },
        "old_club_populated": int(formatted["Old Club"].notna().sum()),
        "old_club_unresolved": int(formatted["Old Club"].isna().sum()),
        "old_club_source_counts": dict(sorted(old_club_counts.items())),
        "position_populated": int(formatted["Pos'n"].notna().sum()),
        "term_populated": int(formatted["Term"].notna().sum()),
        "guarantee_populated": int(formatted["Guarantee"].notna().sum()),
        "aav_populated": int(formatted["AAV"].notna().sum()),
        "required_player_checks": check_frame.to_dict(orient="records"),
    }
    VALIDATION_JSON.write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False))
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
