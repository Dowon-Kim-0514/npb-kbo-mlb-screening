from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import hashlib
import json
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from pipeline.common import norm_name  # noqa: E402


INPUT_DIR = PROJECT_DIR / "Data_cleaning(tiering)"
OUTPUT_DIR = PROJECT_DIR / "Data_cleaning_2(with_fee)"
CORE_CONTRACT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "npb_kbo_to_mlb_contracts_cots_20260810"
    / "npb_kbo_to_mlb_contracts_formatted.csv"
)
FEE_DIR = Path(
    "external_input /Stats/2026 summer/project/"
    "Baseball _Data/claude/dataset/MLB/mlb_contract_fee"
)

DATA_FILE_RE = re.compile(
    r"^(mlb|npb|kbo)_(batting|pitching|fielding_detail)_([0-9]{4})[.]csv$",
    re.IGNORECASE,
)

APPENDED_COLUMNS = [
    "contract_type",
    "contract_guarantee_usd",
    "contract_aav_usd",
    "contract_years",
    "contract_term",
    "contract_old_club",
    "contract_new_club",
    "is_market_fa_contract",
    "service_time_mls",
    "posting_fee_usd",
    "transfer_mechanism",
]

MLB_CLUB_CODES = {
    "ANA",
    "ARI",
    "ATH",
    "ATL",
    "BAL",
    "BOS",
    "CAL",
    "CHA",
    "CHN",
    "CIN",
    "CLE",
    "COL",
    "DET",
    "FLA",
    "HOU",
    "KC",
    "KCA",
    "LAA",
    "LAN",
    "MIA",
    "MIL",
    "MIN",
    "MON",
    "NYA",
    "NYN",
    "OAK",
    "PHI",
    "PIT",
    "SDN",
    "SEA",
    "SFN",
    "SLN",
    "STL",
    "TBA",
    "TEX",
    "TOR",
    "WAS",
}

PITCHER_POS_RE = re.compile(
    r"(^|[^a-z])(p|sp|rp|rhp|lhp|rhp-s|lhp-s)([^a-z]|$)", re.IGNORECASE
)


def normalized_spaces(value: object) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def read_csv_strings(path: Path, **kwargs: Any) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            return pd.read_csv(
                path,
                encoding=encoding,
                low_memory=False,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                **kwargs,
            )
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Unable to read {path}: {last_error}")


def as_number(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.upper() in {"NA", "N/A", "NULL", "-", "--"}:
        return None
    text = text.replace("$", "").replace(",", "").replace("%", "")
    text = text.strip()
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def as_int(value: object) -> int | None:
    number = as_number(value)
    if number is None:
        return None
    rounded = int(round(number))
    if not math.isclose(number, rounded, rel_tol=0, abs_tol=1e-8):
        return None
    return rounded


def clean_optional_text(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.upper() in {"NA", "N/A", "NULL"}:
        return None
    return text


def role_class(position: object) -> str:
    text = clean_optional_text(position)
    if text is None:
        return "unknown"
    lowered = text.lower().strip()
    if PITCHER_POS_RE.search(lowered):
        return "pitching"
    return "batting"


def file_role(file_kind: str) -> str:
    return "pitching" if file_kind.lower() == "pitching" else "batting"


def parse_term(
    term: object, fallback_start: int | None, years: int | None
) -> tuple[int | None, int | None, str]:
    text = clean_optional_text(term)
    start: int | None = None
    end: int | None = None
    parse_method = "fallback"
    if text:
        match = re.fullmatch(r"([0-9]{4})(?:-([0-9]{2}|[0-9]{4}))?", text)
        if match:
            start = int(match.group(1))
            end_token = match.group(2)
            if end_token:
                if len(end_token) == 2:
                    end = (start // 100) * 100 + int(end_token)
                    if end < start:
                        end += 100
                else:
                    end = int(end_token)
                parse_method = "term_range"
            else:
                end = start
                parse_method = "term_start"
    if start is None:
        start = fallback_start
    if start is None:
        return None, None, "unparseable"
    if end is None:
        if years and years > 0:
            end = start + years - 1
            parse_method = (
                "term_start_plus_years" if parse_method == "term_start" else "fallback_plus_years"
            )
        else:
            end = start
            parse_method = (
                "term_start_single_season"
                if parse_method == "term_start"
                else "fallback_single_season"
            )
    if end < start:
        return start, start, "invalid_end_reset_to_start"
    return start, end, parse_method


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_header_row(path: Path, first_cell: str = "Player") -> int:
    raw = read_csv_strings(path, header=None)
    for index, value in raw.iloc[:, 0].items():
        if normalized_spaces(value) == first_cell:
            return int(index)
    raise ValueError(f"Header row starting with {first_cell!r} not found in {path}")


def select_column(frame: pd.DataFrame, *prefixes: str) -> str | None:
    normalized = {normalized_spaces(column).lower(): str(column) for column in frame.columns}
    for prefix in prefixes:
        key = normalized_spaces(prefix).lower()
        if key in normalized:
            return normalized[key]
    for column in frame.columns:
        lowered = normalized_spaces(column).lower()
        if any(lowered.startswith(normalized_spaces(prefix).lower()) for prefix in prefixes):
            return str(column)
    return None


def load_cots_free_agency(source_inventory: list[dict[str, Any]]) -> pd.DataFrame:
    files: list[tuple[int, Path]] = []
    for path in sorted(FEE_DIR.glob("MLB-Free Agency*-[ ]*[0-9][0-9][0-9][0-9].csv")):
        match = re.search(r"([0-9]{4})[.]csv$", path.name)
        if not match:
            continue
        year = int(match.group(1))
        if 1996 <= year <= 2026:
            files.append((year, path))

    found_years = {year for year, _ in files}
    for year in range(1996, 2027):
        if year not in found_years:
            source_inventory.append(
                {
                    "source_type": "cots_free_agency",
                    "year": year,
                    "file_name": None,
                    "status": "missing_source_file",
                    "rows_read": 0,
                    "rows_used": 0,
                    "notes": "No allowed MLB-Free Agency season file was present.",
                }
            )

    units: list[dict[str, Any]] = []
    for year, path in files:
        header_row = find_header_row(path)
        frame = read_csv_strings(path, skiprows=header_row)
        frame.columns = [normalized_spaces(column) for column in frame.columns]
        if "Player" not in frame.columns or "New Club" not in frame.columns:
            raise ValueError(f"Required Cot's columns missing in {path}")
        used = frame.loc[frame["New Club"].str.strip().isin(MLB_CLUB_CODES)].copy()
        source_inventory.append(
            {
                "source_type": "cots_free_agency",
                "year": year,
                "file_name": path.name,
                "status": "used",
                "rows_read": len(frame),
                "rows_used": len(used),
                "notes": (
                    "Header whitespace normalized; non-MLB outcomes "
                    "(dnp/retired/NPB/KBO/MEX) excluded."
                ),
            }
        )
        pos_col = select_column(used, "Pos'n", "Pos")
        for source_row, row in used.iterrows():
            units.append(
                {
                    "player_name": clean_optional_text(row.get("Player")),
                    "position": clean_optional_text(row.get(pos_col)) if pos_col else None,
                    "contract_source": "cots_free_agency",
                    "source_year": year,
                    "source_file": path.name,
                    "source_row": int(source_row) + header_row + 2,
                    "contract_years": as_int(row.get("Years")),
                    "contract_guarantee_usd": as_number(row.get("Guarantee")),
                    "contract_aav_usd": as_number(row.get("AAV")),
                    "contract_term": clean_optional_text(row.get("Term")),
                    "contract_old_club": clean_optional_text(row.get("Old Club")),
                    "contract_new_club": clean_optional_text(row.get("New Club")),
                    "posting_fee_usd": None,
                    "transfer_mechanism": None,
                }
            )
    return pd.DataFrame(units)


def load_core_contracts(source_inventory: list[dict[str, Any]]) -> pd.DataFrame:
    frame = read_csv_strings(CORE_CONTRACT_PATH)
    if len(frame) != 91:
        raise ValueError(
            f"Expected 91 rows in core contracts, found {len(frame)} at {CORE_CONTRACT_PATH}"
        )
    pos_col = select_column(frame, "Pos'n", "Pos")
    units: list[dict[str, Any]] = []
    for source_row, row in frame.iterrows():
        fallback_year = (
            as_int(row.get("contract_start_year"))
            or as_int(row.get("first_mlb_year"))
            or as_int(row.get("transfer_to_mlb_org_year"))
            or as_int(row.get("signing_year"))
        )
        units.append(
            {
                "player_name": clean_optional_text(row.get("Player")),
                "position": clean_optional_text(row.get(pos_col)) if pos_col else None,
                "contract_source": "core_91_first_mlb",
                "source_year": fallback_year,
                "source_file": CORE_CONTRACT_PATH.name,
                "source_row": int(source_row) + 2,
                "contract_years": as_int(row.get("Years")),
                "contract_guarantee_usd": as_number(row.get("total_value_usd"))
                or as_number(row.get("Guarantee")),
                "contract_aav_usd": as_number(row.get("aav_usd"))
                or as_number(row.get("AAV")),
                "contract_term": clean_optional_text(row.get("Term")),
                "contract_old_club": clean_optional_text(row.get("Old Club")),
                "contract_new_club": clean_optional_text(row.get("New Club")),
                "posting_fee_usd": as_number(row.get("posting_fee_usd")),
                "transfer_mechanism": clean_optional_text(row.get("transfer_mechanism"))
                or clean_optional_text(row.get("mechanism")),
            }
        )
    source_inventory.append(
        {
            "source_type": "core_91_first_mlb",
            "year": None,
            "file_name": CORE_CONTRACT_PATH.name,
            "status": "used",
            "rows_read": len(frame),
            "rows_used": len(frame),
            "notes": "All 91 confirmed first-MLB-contract rows retained.",
        }
    )
    return pd.DataFrame(units)


def prepare_contract_units(
    cots: pd.DataFrame, core: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    units = pd.concat([core, cots], ignore_index=True, sort=False)
    records: list[dict[str, Any]] = []
    expansion_rows: list[dict[str, Any]] = []
    for unit_number, row in units.iterrows():
        player = clean_optional_text(row.get("player_name"))
        if player is None:
            continue
        years = as_int(row.get("contract_years"))
        fallback_start = as_int(row.get("source_year"))
        start, end, parse_method = parse_term(row.get("contract_term"), fallback_start, years)
        if start is None or end is None:
            continue
        contract_id = f"C{unit_number + 1:05d}"
        observed_span = end - start + 1
        standardized = dict(row)
        standardized.update(
            {
                "contract_id": contract_id,
                "norm_name": norm_name(player),
                "contract_role": role_class(row.get("position")),
                "contract_start_year": start,
                "contract_end_year": end,
                "expansion_season_count": observed_span,
                "term_parse_method": parse_method,
                "years_vs_span_match": (
                    None if years is None else bool(years == observed_span)
                ),
            }
        )
        records.append(standardized)
        for season in range(start, end + 1):
            expanded = dict(standardized)
            expanded["season"] = season
            expansion_rows.append(expanded)

    unit_table = pd.DataFrame(records)
    expanded_all = pd.DataFrame(expansion_rows)
    if expanded_all.empty:
        raise ValueError("No contract rows were expanded")

    expanded_all["source_priority"] = expanded_all["contract_source"].map(
        {"cots_free_agency": 1, "core_91_first_mlb": 2}
    ).fillna(0)
    expanded_all = expanded_all.sort_values(
        [
            "norm_name",
            "season",
            "contract_role",
            "contract_start_year",
            "source_priority",
            "contract_id",
        ],
        ascending=[True, True, True, False, False, False],
        kind="stable",
    )
    overlap = (
        expanded_all.groupby(["norm_name", "season", "contract_role"], dropna=False)
        .size()
        .rename("overlap_candidate_count")
        .reset_index()
    )
    selected = expanded_all.drop_duplicates(
        ["norm_name", "season", "contract_role"], keep="first"
    ).copy()
    selected = selected.merge(
        overlap, on=["norm_name", "season", "contract_role"], how="left", validate="one_to_one"
    )
    selected = selected.drop(columns=["source_priority"])
    expanded_all = expanded_all.drop(columns=["source_priority"])
    return unit_table, expanded_all, selected


def load_service_time(
    source_inventory: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], list[dict[str, Any]]], set[tuple[str, int, str]]]:
    rows: list[dict[str, Any]] = []
    files = sorted(FEE_DIR.glob("MLB_Service_time_*.csv"))
    found_years: set[int] = set()
    for path in files:
        match = re.search(r"([0-9]{4})[.]csv$", path.name)
        if not match:
            continue
        file_year = int(match.group(1))
        if not 2007 <= file_year <= 2026:
            continue
        found_years.add(file_year)
        frame = read_csv_strings(path)
        frame.columns = [normalized_spaces(column) for column in frame.columns]
        pos_col = select_column(frame, "Pos'n", "Pos")
        if "Player" not in frame.columns or "MLS" not in frame.columns:
            raise ValueError(f"Required service-time columns missing in {path}")
        for source_row, row in frame.iterrows():
            season = as_int(row.get("Year")) or file_year
            player = clean_optional_text(row.get("Player"))
            if player is None:
                continue
            mls = as_number(row.get("MLS"))
            rows.append(
                {
                    "season": season,
                    "player_name": player,
                    "norm_name": norm_name(player),
                    "position": clean_optional_text(row.get(pos_col)) if pos_col else None,
                    "role_class": role_class(row.get(pos_col)) if pos_col else "unknown",
                    "service_time_mls": mls,
                    "source_file": path.name,
                    "source_row": int(source_row) + 2,
                }
            )
        source_inventory.append(
            {
                "source_type": "mlb_service_time",
                "year": file_year,
                "file_name": path.name,
                "status": "used",
                "rows_read": len(frame),
                "rows_used": len(frame),
                "notes": "MLS retained as numeric major-league service value.",
            }
        )
    for year in range(2007, 2027):
        if year not in found_years:
            source_inventory.append(
                {
                    "source_type": "mlb_service_time",
                    "year": year,
                    "file_name": None,
                    "status": "missing_source_file",
                    "rows_read": 0,
                    "rows_used": 0,
                    "notes": "Expected service-time source was not present.",
                }
            )

    raw = pd.DataFrame(rows)
    chosen: list[dict[str, Any]] = []
    ambiguities: list[dict[str, Any]] = []
    ambiguous_keys: set[tuple[str, int, str]] = set()
    for (name_key, season, role), group in raw.groupby(
        ["norm_name", "season", "role_class"], dropna=False, sort=True
    ):
        values = sorted(
            {
                float(value)
                for value in group["service_time_mls"].tolist()
                if value is not None and not pd.isna(value)
            }
        )
        if len(values) <= 1:
            base = group.iloc[0].to_dict()
            base["service_time_mls"] = values[0] if values else None
            base["duplicate_source_row_count"] = len(group)
            chosen.append(base)
        else:
            ambiguous_keys.add((str(name_key), int(season), str(role)))
            ambiguities.append(
                {
                    "norm_name": name_key,
                    "season": season,
                    "role_class": role,
                    "player_names": " | ".join(sorted(set(group["player_name"]))),
                    "positions": " | ".join(
                        sorted({str(item) for item in group["position"] if item is not None})
                    ),
                    "conflicting_mls_values": " | ".join(f"{value:.3f}" for value in values),
                    "source_row_count": len(group),
                    "resolution": "left_as_NA_to_avoid_homonym_misassignment",
                }
            )
    selected = pd.DataFrame(chosen)
    lookup: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in selected.to_dict("records"):
        lookup[(record["norm_name"], int(record["season"]))].append(record)
    return raw, pd.DataFrame(ambiguities), lookup, ambiguous_keys


def load_arbitration(
    source_inventory: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[tuple[str, int], list[dict[str, Any]]]]:
    rows: list[dict[str, Any]] = []
    files = sorted(FEE_DIR.glob("MLB-Arbitration*MLB-[0-9][0-9][0-9][0-9] Arb by club.csv"))
    found_years: set[int] = set()
    for path in files:
        match = re.search(r"MLB-([0-9]{4})", path.name)
        if not match:
            continue
        file_year = int(match.group(1))
        if not 2018 <= file_year <= 2026:
            continue
        found_years.add(file_year)
        header_row = find_header_row(path)
        frame = read_csv_strings(path, skiprows=header_row)
        frame.columns = [normalized_spaces(column) for column in frame.columns]
        pos_col = select_column(frame, "Pos'n", "Pos")
        if "Player" not in frame.columns:
            raise ValueError(f"Player column missing in arbitration file {path}")
        used_rows = 0
        for source_row, row in frame.iterrows():
            player = clean_optional_text(row.get("Player"))
            if player is None:
                continue
            used_rows += 1
            rows.append(
                {
                    "season": file_year,
                    "player_name": player,
                    "norm_name": norm_name(player),
                    "position": clean_optional_text(row.get(pos_col)) if pos_col else None,
                    "role_class": role_class(row.get(pos_col)) if pos_col else "unknown",
                    "service_time_mls_in_arb_file": as_number(row.get("MLS")),
                    "source_file": path.name,
                    "source_row": int(source_row) + header_row + 2,
                }
            )
        source_inventory.append(
            {
                "source_type": "mlb_arbitration_by_club",
                "year": file_year,
                "file_name": path.name,
                "status": "used",
                "rows_read": len(frame),
                "rows_used": used_rows,
                "notes": "By-club file selected because it is player-level and contains MLS.",
            }
        )
    for year in range(2018, 2027):
        if year not in found_years:
            source_inventory.append(
                {
                    "source_type": "mlb_arbitration_by_club",
                    "year": year,
                    "file_name": None,
                    "status": "missing_source_file",
                    "rows_read": 0,
                    "rows_used": 0,
                    "notes": "Expected arbitration source was not present.",
                }
            )
    raw = pd.DataFrame(rows)
    if raw.empty:
        raise ValueError("No arbitration player rows were loaded")
    selected = raw.drop_duplicates(["norm_name", "season", "role_class"], keep="first")
    lookup: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in selected.to_dict("records"):
        lookup[(record["norm_name"], int(record["season"]))].append(record)
    return raw, lookup


def records_by_name_season(frame: pd.DataFrame) -> dict[tuple[str, int], list[dict[str, Any]]]:
    lookup: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in frame.to_dict("records"):
        lookup[(record["norm_name"], int(record["season"]))].append(record)
    return lookup


def resolve_role_record(
    candidates: list[dict[str, Any]], data_role: str
) -> tuple[dict[str, Any] | None, str]:
    if not candidates:
        return None, "no_candidate"
    role_matches = [record for record in candidates if record.get("role_class") == data_role]
    if not role_matches:
        role_matches = [record for record in candidates if record.get("contract_role") == data_role]
    if len(role_matches) == 1:
        return role_matches[0], "role_match"
    if len(role_matches) > 1:
        return None, "ambiguous_within_role"
    unknown = [
        record
        for record in candidates
        if record.get("role_class") == "unknown" or record.get("contract_role") == "unknown"
    ]
    if len(candidates) == 1:
        return candidates[0], "single_candidate_cross_role"
    if len(unknown) == 1:
        return unknown[0], "single_unknown_role_candidate"
    return None, "ambiguous_across_roles"


def resolve_contract_record(
    candidates: list[dict[str, Any]], data_role: str
) -> tuple[dict[str, Any] | None, str]:
    return resolve_role_record(candidates, data_role)


def resolve_service_record(
    candidates: list[dict[str, Any]],
    data_role: str,
    name_key: str,
    season: int,
    ambiguous_keys: set[tuple[str, int, str]],
) -> tuple[dict[str, Any] | None, str]:
    if (name_key, season, data_role) in ambiguous_keys:
        return None, "ambiguous_mls_within_role"
    return resolve_role_record(candidates, data_role)


def resolve_arbitration_record(
    candidates: list[dict[str, Any]], data_role: str
) -> tuple[dict[str, Any] | None, str]:
    return resolve_role_record(candidates, data_role)


def contract_type_for(
    market_contract: bool, arbitration_record: bool, mls: float | None
) -> str | None:
    if market_contract:
        return "market_fa_contract"
    if arbitration_record:
        return "arbitration"
    if mls is None or pd.isna(mls):
        return None
    if mls < 3:
        return "pre_arb"
    if mls < 6:
        return "arbitration"
    return "free_agent_eligible"


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", na_rep="NA")


def compare_original_columns(input_path: Path, output_path: Path) -> dict[str, Any]:
    source = read_csv_strings(input_path)
    output = read_csv_strings(output_path)
    source_columns = list(source.columns)
    output_columns = list(output.columns)
    row_count_match = len(source) == len(output)
    column_order_match = output_columns[: len(source_columns)] == source_columns
    values_match = False
    differing_cells = None
    if row_count_match and column_order_match:
        comparison = source.astype(str).eq(output.loc[:, source_columns].astype(str))
        values_match = bool(comparison.to_numpy().all())
        differing_cells = int((~comparison).to_numpy().sum())
    appended_exact = output_columns[len(source_columns) :] == APPENDED_COLUMNS
    return {
        "file": str(input_path.relative_to(INPUT_DIR)),
        "input_rows": len(source),
        "output_rows": len(output),
        "input_columns": len(source_columns),
        "output_columns": len(output_columns),
        "row_count_match": row_count_match,
        "original_column_order_preserved": column_order_match,
        "original_values_match": values_match,
        "differing_original_cells": differing_cells,
        "appended_columns_exact": appended_exact,
        "pass": bool(row_count_match and column_order_match and values_match and appended_exact),
    }


def main() -> None:
    if not INPUT_DIR.exists():
        raise FileNotFoundError(INPUT_DIR)
    if not CORE_CONTRACT_PATH.exists():
        raise FileNotFoundError(CORE_CONTRACT_PATH)
    if not FEE_DIR.exists():
        raise FileNotFoundError(FEE_DIR)
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {OUTPUT_DIR}"
        )

    stage = Path(tempfile.mkdtemp(prefix=".data_cleaning_2_stage_", dir=PROJECT_DIR))
    reference_dir = stage / "_reference"
    reference_dir.mkdir(parents=True, exist_ok=True)
    print(f"stage={stage}", flush=True)

    source_inventory: list[dict[str, Any]] = []
    cots = load_cots_free_agency(source_inventory)
    core = load_core_contracts(source_inventory)
    unit_table, expanded_all, contract_by_season = prepare_contract_units(cots, core)
    service_raw, service_ambiguities, service_lookup, service_ambiguous_keys = load_service_time(
        source_inventory
    )
    arbitration_raw, arbitration_lookup = load_arbitration(source_inventory)
    contract_lookup = records_by_name_season(contract_by_season)

    source_files = sorted(path for path in INPUT_DIR.rglob("*") if path.is_file())
    data_files = [path for path in source_files if DATA_FILE_RE.match(path.name)]
    if len(data_files) != 246:
        raise ValueError(f"Expected 246 tiering data files, found {len(data_files)}")

    tier_identity_roles: set[tuple[str, int, str]] = set()
    tier_identity_any_role: set[tuple[str, int]] = set()
    tier_name_years: dict[str, set[int]] = defaultdict(set)
    player_display: dict[tuple[str, int, str], str] = {}
    input_year_check_rows: list[dict[str, Any]] = []
    for path in data_files:
        match = DATA_FILE_RE.match(path.name)
        assert match is not None
        league = match.group(1).upper()
        kind = match.group(2).lower()
        year = int(match.group(3))
        frame = read_csv_strings(path)
        if "player_name" not in frame.columns:
            raise ValueError(f"player_name missing from {path}")
        collisions = sorted(set(frame.columns).intersection(APPENDED_COLUMNS))
        if collisions:
            raise ValueError(f"Refusing to overwrite columns {collisions} in {path}")
        season_column = pd.to_numeric(frame.get("season", pd.Series(dtype=str)), errors="coerce")
        wrong_year_rows = int(season_column.notna().sum() - season_column.eq(year).sum())
        input_year_check_rows.append(
            {
                "file": str(path.relative_to(INPUT_DIR)),
                "file_year": year,
                "rows": len(frame),
                "nonblank_season_rows": int(season_column.notna().sum()),
                "season_values_not_equal_file_year": wrong_year_rows,
            }
        )
        if league == "MLB":
            data_role = file_role(kind)
            names = frame["player_name"].map(norm_name)
            for display_name, name_key in zip(frame["player_name"], names):
                if not name_key:
                    continue
                tier_identity_roles.add((name_key, year, data_role))
                tier_identity_any_role.add((name_key, year))
                tier_name_years[name_key].add(year)
                player_display.setdefault((name_key, year, data_role), str(display_name))

    assignment_audit: dict[tuple[str, int, str], dict[str, Any]] = {}
    preservation_rows: list[dict[str, Any]] = []
    copied_file_rows: list[dict[str, Any]] = []
    integrated_file_stats: list[dict[str, Any]] = []
    unresolved_contract_rows: list[dict[str, Any]] = []

    for index, source_path in enumerate(source_files, start=1):
        relative = source_path.relative_to(INPUT_DIR)
        destination = stage / relative
        match = DATA_FILE_RE.match(source_path.name)
        if not match:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination)
            source_hash = file_sha256(source_path)
            output_hash = file_sha256(destination)
            copied_file_rows.append(
                {
                    "file": str(relative),
                    "source_sha256": source_hash,
                    "output_sha256": output_hash,
                    "checksum_match": source_hash == output_hash,
                }
            )
            continue

        league = match.group(1).upper()
        kind = match.group(2).lower()
        year = int(match.group(3))
        data_role = file_role(kind)
        frame = read_csv_strings(source_path)
        names = frame["player_name"].map(norm_name)
        unique_names = sorted({name for name in names if name})
        resolved_values: dict[str, dict[str, Any]] = {}
        market_player_count = 0
        service_player_count = 0
        classified_player_count = 0

        for name_key in unique_names:
            if league != "MLB":
                resolved_values[name_key] = {
                    "contract_type": None,
                    "contract_guarantee_usd": None,
                    "contract_aav_usd": None,
                    "contract_years": None,
                    "contract_term": None,
                    "contract_old_club": None,
                    "contract_new_club": None,
                    "is_market_fa_contract": False,
                    "service_time_mls": None,
                    "posting_fee_usd": None,
                    "transfer_mechanism": None,
                }
                continue

            contract_record, contract_resolution = resolve_contract_record(
                contract_lookup.get((name_key, year), []), data_role
            )
            service_record, service_resolution = resolve_service_record(
                service_lookup.get((name_key, year), []),
                data_role,
                name_key,
                year,
                service_ambiguous_keys,
            )
            arbitration_record, arbitration_resolution = resolve_arbitration_record(
                arbitration_lookup.get((name_key, year), []), data_role
            )
            market = contract_record is not None
            mls = (
                as_number(service_record.get("service_time_mls"))
                if service_record is not None
                else None
            )
            contract_type = contract_type_for(market, arbitration_record is not None, mls)
            if market:
                market_player_count += 1
            if mls is not None:
                service_player_count += 1
            if contract_type is not None:
                classified_player_count += 1

            values = {
                "contract_type": contract_type,
                "contract_guarantee_usd": (
                    contract_record.get("contract_guarantee_usd") if market else None
                ),
                "contract_aav_usd": contract_record.get("contract_aav_usd") if market else None,
                "contract_years": contract_record.get("contract_years") if market else None,
                "contract_term": contract_record.get("contract_term") if market else None,
                "contract_old_club": contract_record.get("contract_old_club") if market else None,
                "contract_new_club": contract_record.get("contract_new_club") if market else None,
                "is_market_fa_contract": bool(market),
                "service_time_mls": mls,
                "posting_fee_usd": contract_record.get("posting_fee_usd") if market else None,
                "transfer_mechanism": (
                    contract_record.get("transfer_mechanism") if market else None
                ),
            }
            resolved_values[name_key] = values
            assignment_audit[(name_key, year, data_role)] = {
                "player_name": player_display.get((name_key, year, data_role), name_key),
                "norm_name": name_key,
                "season": year,
                "data_role": data_role,
                "contract_resolution": contract_resolution,
                "service_resolution": service_resolution,
                "arbitration_resolution": arbitration_resolution,
                "is_market_fa_contract": bool(market),
                "service_time_mls": mls,
                "in_arbitration_file": arbitration_record is not None,
                "contract_type": contract_type,
                "contract_id": contract_record.get("contract_id") if market else None,
                "contract_source": contract_record.get("contract_source") if market else None,
            }
            if contract_resolution.startswith("ambiguous"):
                unresolved_contract_rows.append(
                    {
                        "norm_name": name_key,
                        "season": year,
                        "data_role": data_role,
                        "candidate_count": len(contract_lookup.get((name_key, year), [])),
                        "resolution": contract_resolution,
                    }
                )

        additions = pd.DataFrame(index=frame.index)
        for column in APPENDED_COLUMNS:
            if column == "is_market_fa_contract":
                additions[column] = names.map(
                    lambda key: resolved_values.get(key, {}).get(column, False)
                ).astype(bool)
            else:
                additions[column] = names.map(
                    lambda key: resolved_values.get(key, {}).get(column, None)
                )
                additions[column] = additions[column].where(additions[column].notna(), pd.NA)
        output = pd.concat([frame, additions], axis=1)
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(destination, index=False, encoding="utf-8-sig", na_rep="NA")
        integrated_file_stats.append(
            {
                "file": str(relative),
                "league": league,
                "role": kind,
                "season": year,
                "rows": len(frame),
                "unique_normalized_players": len(unique_names),
                "players_with_market_contract": market_player_count,
                "players_with_service_time": service_player_count,
                "players_with_contract_type": classified_player_count,
            }
        )
        preservation_rows.append(compare_original_columns(source_path, destination))
        if index % 40 == 0:
            print(f"processed_files={index}/{len(source_files)}", flush=True)

    contract_match_rows: list[dict[str, Any]] = []
    unmatched_rows: list[dict[str, Any]] = []
    for record in contract_by_season.to_dict("records"):
        key = (record["norm_name"], int(record["season"]))
        matched = key in tier_identity_any_role
        season = int(record["season"])
        if matched:
            reason = "matched"
        elif season < 1993 or season > 2025:
            reason = "outside_tiering_year_coverage"
        elif record["norm_name"] not in tier_name_years:
            reason = "player_absent_or_name_unmatched"
        else:
            reason = "no_mlb_tiering_row_that_season"
        contract_match_rows.append(
            {
                "league": "MLB",
                "season": season,
                "contract_id": record["contract_id"],
                "player_name": record["player_name"],
                "norm_name": record["norm_name"],
                "contract_role": record["contract_role"],
                "contract_source": record["contract_source"],
                "matched_to_tiering_player_season": matched,
                "match_status": reason,
            }
        )
        if not matched:
            unmatched_rows.append(contract_match_rows[-1])

    contract_matches = pd.DataFrame(contract_match_rows)
    match_rates: list[dict[str, Any]] = []
    for league, min_year, max_year in (("MLB", 1993, 2025), ("NPB", 1993, 2025), ("KBO", 2002, 2025)):
        for season in range(min_year, max_year + 1):
            if league == "MLB":
                subset = contract_matches.loc[contract_matches["season"].eq(season)]
                count = len(subset)
                matched_count = int(subset["matched_to_tiering_player_season"].sum())
                rate = matched_count / count if count else None
                note = "contract-source player-season match rate"
            else:
                count = 0
                matched_count = 0
                rate = None
                note = "not applicable: supplied contract/service sources are MLB-only"
            match_rates.append(
                {
                    "league": league,
                    "season": season,
                    "contract_records": count,
                    "matched_contract_records": matched_count,
                    "unmatched_contract_records": count - matched_count,
                    "match_rate": rate,
                    "notes": note,
                }
            )

    preservation = pd.DataFrame(preservation_rows)
    copied_checks = pd.DataFrame(copied_file_rows)
    file_stats = pd.DataFrame(integrated_file_stats)
    assignment = pd.DataFrame(assignment_audit.values())

    type_mismatch_rows: list[dict[str, Any]] = []
    for record in assignment.to_dict("records"):
        expected = contract_type_for(
            bool(record["is_market_fa_contract"]),
            bool(record["in_arbitration_file"]),
            as_number(record["service_time_mls"]),
        )
        if expected != clean_optional_text(record["contract_type"]):
            type_mismatch_rows.append({**record, "expected_contract_type": expected})
    type_mismatches = pd.DataFrame(type_mismatch_rows)

    sampled_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(20260810)
    sample_source = assignment.loc[assignment["contract_type"].notna()].copy()
    for contract_type in [
        "market_fa_contract",
        "pre_arb",
        "arbitration",
        "free_agent_eligible",
    ]:
        candidates = sample_source.loc[sample_source["contract_type"].eq(contract_type)]
        if not candidates.empty:
            sampled_rows.append(candidates.iloc[int(rng.integers(0, len(candidates)))].to_dict())
    remaining = sample_source.loc[
        ~sample_source.set_index(["norm_name", "season", "data_role"]).index.isin(
            pd.DataFrame(sampled_rows)
            .set_index(["norm_name", "season", "data_role"])
            .index
            if sampled_rows
            else []
        )
    ]
    while len(sampled_rows) < 5 and not remaining.empty:
        chosen_index = int(rng.integers(0, len(remaining)))
        sampled_rows.append(remaining.iloc[chosen_index].to_dict())
        remaining = remaining.drop(remaining.index[chosen_index])
    type_spot_checks = pd.DataFrame(sampled_rows)
    if not type_spot_checks.empty:
        type_spot_checks["expected_contract_type"] = type_spot_checks.apply(
            lambda row: contract_type_for(
                bool(row["is_market_fa_contract"]),
                bool(row["in_arbitration_file"]),
                as_number(row["service_time_mls"]),
            ),
            axis=1,
        )
        type_spot_checks["pass"] = type_spot_checks["contract_type"].eq(
            type_spot_checks["expected_contract_type"]
        )

    expansion_checks: list[dict[str, Any]] = []
    for player in [
        "Yoshinobu Yamamoto",
        "Ichiro Suzuki",
        "Shohei Ohtani",
        "Hyun Jin Ryu",
        "Kodai Senga",
    ]:
        target_norm = norm_name(player)
        rows = expanded_all.loc[
            expanded_all["norm_name"].eq(target_norm)
            & expanded_all["contract_source"].eq("core_91_first_mlb")
        ].sort_values("season")
        units_for_player = unit_table.loc[
            unit_table["norm_name"].eq(target_norm)
            & unit_table["contract_source"].eq("core_91_first_mlb")
        ]
        expected_count = (
            int(units_for_player.iloc[0]["expansion_season_count"])
            if len(units_for_player) == 1
            else None
        )
        actual_seasons = [int(value) for value in rows["season"].tolist()]
        matched_seasons = sorted(
            {season for season in actual_seasons if (target_norm, season) in tier_identity_any_role}
        )
        expansion_checks.append(
            {
                "player_name": player,
                "contract_unit_count": len(units_for_player),
                "expected_expanded_season_count": expected_count,
                "actual_expanded_season_count": len(actual_seasons),
                "expanded_seasons": ",".join(str(year) for year in actual_seasons),
                "matched_tiering_seasons": ",".join(str(year) for year in matched_seasons),
                "contract_aav_usd": (
                    units_for_player.iloc[0]["contract_aav_usd"]
                    if len(units_for_player) == 1
                    else None
                ),
                "contract_guarantee_usd": (
                    units_for_player.iloc[0]["contract_guarantee_usd"]
                    if len(units_for_player) == 1
                    else None
                ),
                "pass": bool(
                    len(units_for_player) == 1
                    and expected_count == len(actual_seasons)
                    and len(actual_seasons) > 0
                ),
            }
        )
    expansion_spot_checks = pd.DataFrame(expansion_checks)

    ohtani_norm = norm_name("Shohei Ohtani")
    ohtani_contract_rows = assignment.loc[
        assignment["norm_name"].eq(ohtani_norm) & assignment["season"].eq(2018)
    ]
    ohtani_2018_pass = bool(
        not ohtani_contract_rows.empty
        and ohtani_contract_rows["is_market_fa_contract"].all()
        and ohtani_contract_rows["contract_type"].eq("market_fa_contract").all()
    )
    ohtani_unit = unit_table.loc[
        unit_table["norm_name"].eq(ohtani_norm)
        & unit_table["contract_source"].eq("core_91_first_mlb")
    ]
    if ohtani_unit.empty:
        ohtani_2018_pass = False
    else:
        ohtani_2018_pass = bool(
            ohtani_2018_pass
            and pd.isna(ohtani_unit.iloc[0]["contract_guarantee_usd"])
            and pd.isna(ohtani_unit.iloc[0]["contract_aav_usd"])
        )

    high_mls_prearb = assignment.loc[
        pd.to_numeric(assignment["service_time_mls"], errors="coerce").ge(6)
        & assignment["contract_type"].eq("pre_arb")
    ]
    market_type_mismatch = assignment.loc[
        assignment["is_market_fa_contract"].astype(bool)
        & ~assignment["contract_type"].eq("market_fa_contract")
    ]

    input_relative_files = {str(path.relative_to(INPUT_DIR)) for path in source_files}
    mirrored_files = {
        str(path.relative_to(stage))
        for path in stage.rglob("*")
        if path.is_file() and reference_dir not in path.parents
    }
    mirrored_structure_pass = input_relative_files == mirrored_files

    validation_checks = [
        {
            "check": "source_data_file_count_246",
            "pass": len(data_files) == 246,
            "observed": len(data_files),
            "expected": 246,
        },
        {
            "check": "mirrored_file_structure_and_count",
            "pass": mirrored_structure_pass and len(source_files) == len(mirrored_files),
            "observed": len(mirrored_files),
            "expected": len(source_files),
        },
        {
            "check": "all_original_rows_columns_values_preserved",
            "pass": bool(not preservation.empty and preservation["pass"].all()),
            "observed": int(preservation["pass"].sum()),
            "expected": len(preservation),
        },
        {
            "check": "copied_nondata_files_checksum_preserved",
            "pass": bool(copied_checks.empty or copied_checks["checksum_match"].all()),
            "observed": int(copied_checks["checksum_match"].sum()) if not copied_checks.empty else 0,
            "expected": len(copied_checks),
        },
        {
            "check": "five_contract_expansion_spot_checks",
            "pass": bool(len(expansion_spot_checks) == 5 and expansion_spot_checks["pass"].all()),
            "observed": int(expansion_spot_checks["pass"].sum()),
            "expected": 5,
        },
        {
            "check": "five_contract_type_spot_checks",
            "pass": bool(len(type_spot_checks) == 5 and type_spot_checks["pass"].all()),
            "observed": int(type_spot_checks["pass"].sum()),
            "expected": 5,
        },
        {
            "check": "global_contract_type_rule_consistency",
            "pass": type_mismatches.empty,
            "observed": len(type_mismatches),
            "expected": 0,
        },
        {
            "check": "no_mls_6plus_classified_pre_arb",
            "pass": high_mls_prearb.empty,
            "observed": len(high_mls_prearb),
            "expected": 0,
        },
        {
            "check": "market_contract_always_marked_market_type",
            "pass": market_type_mismatch.empty,
            "observed": len(market_type_mismatch),
            "expected": 0,
        },
        {
            "check": "ohtani_2018_market_contract_amounts_remain_na",
            "pass": ohtani_2018_pass,
            "observed": "market contract with NA guarantee/AAV" if ohtani_2018_pass else "failed",
            "expected": "market contract with NA guarantee/AAV",
        },
        {
            "check": "input_season_column_matches_filename_year",
            "pass": all(
                row["season_values_not_equal_file_year"] == 0 for row in input_year_check_rows
            ),
            "observed": sum(
                row["season_values_not_equal_file_year"] for row in input_year_check_rows
            ),
            "expected": 0,
        },
    ]
    validation_table = pd.DataFrame(validation_checks)
    all_pass = bool(validation_table["pass"].all())

    reference_outputs = {
        "source_inventory.csv": pd.DataFrame(source_inventory),
        "contract_units_original.csv": unit_table,
        "contract_expanded_all_candidates.csv": expanded_all,
        "contract_by_season.csv": contract_by_season,
        "service_time_normalized.csv": service_raw,
        "service_time_ambiguous_homonyms.csv": service_ambiguities,
        "arbitration_players_by_season.csv": arbitration_raw,
        "contract_match_rate_by_league_year.csv": pd.DataFrame(match_rates),
        "unmatched_contract_seasons.csv": pd.DataFrame(unmatched_rows),
        "contract_expansion_spot_checks.csv": expansion_spot_checks,
        "contract_type_spot_checks.csv": type_spot_checks,
        "contract_type_assignment_audit.csv": assignment,
        "contract_type_rule_mismatches.csv": type_mismatches,
        "unresolved_contract_name_role_matches.csv": pd.DataFrame(unresolved_contract_rows),
        "file_preservation_diff.csv": preservation,
        "copied_nondata_file_checksums.csv": copied_checks,
        "integrated_file_stats.csv": file_stats,
        "input_season_vs_filename_check.csv": pd.DataFrame(input_year_check_rows),
        "validation_checks.csv": validation_table,
    }
    for name, frame in reference_outputs.items():
        write_csv(frame, reference_dir / name)

    total_contract_records_in_coverage = int(
        contract_matches["season"].between(1993, 2025).sum()
    )
    matched_contract_records_in_coverage = int(
        (
            contract_matches["season"].between(1993, 2025)
            & contract_matches["matched_to_tiering_player_season"]
        ).sum()
    )
    summary = {
        "status": "complete" if all_pass else "validation_failed",
        "input_directory": str(INPUT_DIR),
        "output_directory": str(OUTPUT_DIR),
        "source_inventory": {
            "core_contract_rows": len(core),
            "cots_free_agency_files_used": sum(
                1
                for row in source_inventory
                if row["source_type"] == "cots_free_agency" and row["status"] == "used"
            ),
            "cots_free_agency_missing_years": [
                int(row["year"])
                for row in source_inventory
                if row["source_type"] == "cots_free_agency"
                and row["status"] == "missing_source_file"
            ],
            "cots_free_agency_contract_rows_used": len(cots),
            "arbitration_files_used": sum(
                1
                for row in source_inventory
                if row["source_type"] == "mlb_arbitration_by_club"
                and row["status"] == "used"
            ),
            "service_time_files_used": sum(
                1
                for row in source_inventory
                if row["source_type"] == "mlb_service_time" and row["status"] == "used"
            ),
        },
        "contract_tables": {
            "contract_unit_rows": len(unit_table),
            "expanded_all_candidate_rows": len(expanded_all),
            "contract_by_season_selected_rows": len(contract_by_season),
            "contract_records_in_1993_2025_coverage": total_contract_records_in_coverage,
            "matched_contract_records_in_coverage": matched_contract_records_in_coverage,
            "match_rate_in_coverage": (
                matched_contract_records_in_coverage / total_contract_records_in_coverage
                if total_contract_records_in_coverage
                else None
            ),
            "unmatched_contract_records_all_years": len(unmatched_rows),
        },
        "tiering_files": {
            "input_total_files": len(source_files),
            "mirrored_total_files_excluding_reference_outputs": len(mirrored_files),
            "data_csv_files": len(data_files),
            "nondata_files_copied": len(copied_checks),
            "preservation_checks_passed": int(preservation["pass"].sum()),
            "preservation_checks_total": len(preservation),
        },
        "service_time": {
            "raw_rows": len(service_raw),
            "ambiguous_same_role_name_season_groups_left_na": len(service_ambiguities),
        },
        "classification": {
            "unique_mlb_player_season_role_assignments": len(assignment),
            "market_fa_contract_assignments": int(
                assignment["is_market_fa_contract"].astype(bool).sum()
            ),
            "classification_counts": {
                str(key): int(value)
                for key, value in assignment["contract_type"].fillna("NA").value_counts().items()
            },
            "mls_6plus_pre_arb_errors": len(high_mls_prearb),
        },
        "validation": {
            "all_checks_pass": all_pass,
            "checks_passed": int(validation_table["pass"].sum()),
            "checks_total": len(validation_table),
            "failed_checks": validation_table.loc[~validation_table["pass"], "check"].tolist(),
        },
        "notes": [
            "Only the explicitly allowed core-91, Cot's Free Agency, Arbitration by club, and Service Time sources were used.",
            "MLB Salaries, Extensions, FA Spending, and FA Trends files were not used.",
            "For same-name service-time collisions, role was used for disambiguation; unresolved within-role conflicts remain NA.",
            "NPB/KBO rows receive NA contract/service values and is_market_fa_contract=False.",
        ],
    }
    (reference_dir / "integration_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not all_pass:
        print(json.dumps(summary["validation"], indent=2), flush=True)
        raise RuntimeError(
            f"Validation failed; staged files retained for diagnosis at {stage}"
        )

    stage.rename(OUTPUT_DIR)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
