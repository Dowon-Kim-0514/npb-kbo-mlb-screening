from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import csv
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime
from pathlib import Path


ROOT=_config.ROOT
INPUT_DIR = ROOT / "outputs/npb_kbo_to_mlb_mapping_20260805"
CONFIRMED_CSV = INPUT_DIR / "npb_kbo_to_mlb_confirmed.csv"
NON_POSTED_CSV = INPUT_DIR / "non_posted_domestic_players_contracts.csv"
OUTPUT_DIR = ROOT / "outputs/npb_kbo_to_mlb_all_players_20260810"
OUTPUT_CSV = OUTPUT_DIR / "npb_kbo_to_mlb_all_confirmed_players.csv"
AUDIT_JSON = OUTPUT_DIR / "npb_kbo_to_mlb_all_confirmed_players_audit.json"

POSTING_SOURCE_URL = "https://en.wikipedia.org/wiki/Posting_system"
ATTACHMENT_SOURCE = (
    "external_input"
    "cc583647-5f93-4d55-ab85-32612be9e87b/pasted-text.txt"
)


def posting(
    canonical_name: str,
    posted_name: str,
    posting_league: str,
    posting_date: str,
    asia_team: str,
    mlb_team: str,
    fee: float | None,
    fee_status: str,
    agreement_date: str | None,
    contract_years: int | None,
    total_value: float | None,
    contract_text: str,
    player_url: str,
) -> dict[str, object]:
    return {
        "canonical_name": canonical_name,
        "posted_name": posted_name,
        "posting_league": posting_league,
        "posting_date": posting_date,
        "posting_asia_team": asia_team,
        "posting_mlb_team": mlb_team,
        "posting_fee_usd": fee,
        "posting_fee_disclosure_status": fee_status,
        "contract_agreement_date": agreement_date,
        "contract_years": contract_years,
        "total_value_usd": total_value,
        "aav_usd": round(total_value / contract_years, 2)
        if total_value is not None and contract_years
        else None,
        "mlb_contract_terms": contract_text,
        "posting_player_url": player_url,
    }


# Transcribed from the user-provided KBO and NPB “Successful postings” tables.
# The canonical_name column deliberately uses the latest confirmed-file spelling.
POSTING_ROWS = _config.read_reference('posting_rows.json')['POSTING_ROWS']


FIELDNAMES = [
    "player_name",
    "posted_table_player_name",
    "source_record_scope",
    "confirmed_in_mapping",
    "is_domestic_asian_player",
    "player_origin_type",
    "birth_country",
    "last_asia_league",
    "last_asia_season",
    "first_mlb_year",
    "first_mlb_team",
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
    "contract_years",
    "total_value_usd",
    "aav_usd",
    "mlb_contract_terms",
    "contract_source_url",
    "posting_player_url",
    "mapping_source_url",
    "confidence",
    "notes",
]


def norm_name(value: str) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def as_int_text(value: str | None) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    return int(float(value))


def clean_csv_value(value: object) -> object:
    if value is None or value == "":
        return "NA"
    return value


def main() -> None:
    with CONFIRMED_CSV.open(encoding="utf-8-sig", newline="") as handle:
        confirmed = list(csv.DictReader(handle))
    with NON_POSTED_CSV.open(encoding="utf-8-sig", newline="") as handle:
        non_posted = list(csv.DictReader(handle))

    confirmed_by_name = {row["player_name"]: row for row in confirmed}
    domestic = [row for row in confirmed if row["player_origin_type"] == "domestic_developed"]
    domestic_by_name = {row["player_name"]: row for row in domestic}
    non_posted_by_name = {row["player_name"]: row for row in non_posted}
    posting_by_name = {row["canonical_name"]: row for row in POSTING_ROWS}

    if len(confirmed_by_name) != len(confirmed):
        raise ValueError("Duplicate player_name in confirmed input")
    if len(posting_by_name) != len(POSTING_ROWS):
        raise ValueError("Duplicate canonical_name in posting table")
    if len(POSTING_ROWS) != 39:
        raise ValueError(f"Expected 39 attachment postings, got {len(POSTING_ROWS)}")

    domestic_posting_matches = sorted(set(domestic_by_name) & set(posting_by_name))
    expected_non_posted = sorted(set(domestic_by_name) - set(posting_by_name))
    available_non_posted = sorted(set(non_posted_by_name) | {"Suk-Min Yoon"})
    if expected_non_posted != available_non_posted:
        missing = sorted(set(expected_non_posted) - set(available_non_posted))
        extra = sorted(set(available_non_posted) - set(expected_non_posted))
        raise ValueError(f"Non-posted reconciliation failed: missing={missing}, extra={extra}")

    union_names = list(domestic_by_name)
    for row in POSTING_ROWS:
        if row["canonical_name"] not in union_names:
            union_names.append(str(row["canonical_name"]))

    output_rows: list[dict[str, object]] = []
    for name in union_names:
        mapping = confirmed_by_name.get(name)
        posted = posting_by_name.get(name)
        is_domestic = name in domestic_by_name
        is_confirmed = mapping is not None

        if is_domestic and posted:
            scope = "confirmed_domestic_and_successful_posting_table"
        elif is_domestic:
            scope = "confirmed_domestic_only"
        elif is_confirmed and posted:
            scope = "confirmed_foreign_import_and_successful_posting_table"
        else:
            scope = "successful_posting_table_only"

        contract: dict[str, object] = {}
        if posted:
            contract = {
                "first_mlb_team": posted["posting_mlb_team"],
                "contract_years": posted["contract_years"],
                "total_value_usd": posted["total_value_usd"],
                "aav_usd": posted["aav_usd"],
                "signing_year": int(str(posted["contract_agreement_date"] or posted["posting_date"])[:4]),
                "mechanism": "posting",
                "source_url": POSTING_SOURCE_URL,
                "confidence": "high",
                "notes": "Successful posting entry transcribed from the user-provided NPB/KBO table.",
            }
        elif name == "Suk-Min Yoon":
            contract = {
                "first_mlb_team": "Baltimore Orioles",
                "contract_years": 3,
                "total_value_usd": 5750000,
                "aav_usd": round(5750000 / 3, 2),
                "signing_year": 2014,
                "mechanism": "domestic_fa",
                "source_url": "https://www.mlb.com/orioles/news/orioles-officially-sign-south-korean-right-hander-suk-min-yoon/c-67868928",
                "confidence": "high",
                "notes": "KBO free-agent route; three-year, $5.75M Orioles contract. No MLB regular-season appearance.",
            }
        else:
            contract = non_posted_by_name[name]

        if mapping:
            mapping_source = (
                mapping.get("transfer_verification_url")
                or mapping.get("external_source_url")
                or mapping.get("origin_source_url")
            )
            last_league = mapping.get("source_league_for_translation") or mapping.get("source_league")
            last_season = as_int_text(mapping.get("last_asia_season_before_mlb"))
            first_mlb_year = as_int_text(mapping.get("first_mlb_year"))
            transfer_year = as_int_text(mapping.get("transfer_to_mlb_org_year"))
            origin_type = mapping.get("player_origin_type") or "unknown"
            birth_country = mapping.get("birth_country") or "NA"
        else:
            mapping_source = "NA"
            last_league = posted["posting_league"] if posted else "NA"
            last_season = None
            first_mlb_year = None
            transfer_year = int(str(posted["contract_agreement_date"] or posted["posting_date"])[:4]) if posted else None
            origin_type = "unknown_external_posting_only"
            birth_country = "NA"

        row = {
            "player_name": name,
            "posted_table_player_name": posted["posted_name"] if posted else None,
            "source_record_scope": scope,
            "confirmed_in_mapping": is_confirmed,
            "is_domestic_asian_player": is_domestic,
            "player_origin_type": origin_type,
            "birth_country": birth_country,
            "last_asia_league": last_league,
            "last_asia_season": last_season,
            "first_mlb_year": first_mlb_year,
            "first_mlb_team": contract.get("first_mlb_team"),
            "transfer_to_mlb_org_year": transfer_year or contract.get("signing_year"),
            "cross_asia_transfer": mapping.get("cross_asia_transfer") if mapping else None,
            "has_meaningful_mlb_sample": mapping.get("has_meaningful_mlb_sample") if mapping else None,
            "translation_model_eligible": mapping.get("translation_model_eligible") if mapping else None,
            "transfer_mechanism": contract.get("mechanism"),
            "successful_posting_table_match": posted is not None,
            "posting_league": posted["posting_league"] if posted else None,
            "posting_date": posted["posting_date"] if posted else None,
            "posting_asia_team": posted["posting_asia_team"] if posted else None,
            "posting_mlb_team": posted["posting_mlb_team"] if posted else None,
            "posting_fee_usd": posted["posting_fee_usd"] if posted else None,
            "posting_fee_disclosure_status": posted["posting_fee_disclosure_status"] if posted else "not_applicable",
            "contract_agreement_date": posted["contract_agreement_date"] if posted else None,
            "contract_years": contract.get("contract_years"),
            "total_value_usd": contract.get("total_value_usd"),
            "aav_usd": contract.get("aav_usd"),
            "mlb_contract_terms": posted["mlb_contract_terms"] if posted else None,
            "contract_source_url": contract.get("source_url"),
            "posting_player_url": posted["posting_player_url"] if posted else None,
            "mapping_source_url": mapping_source,
            "confidence": contract.get("confidence"),
            "notes": contract.get("notes"),
        }
        output_rows.append({key: clean_csv_value(row.get(key)) for key in FIELDNAMES})

    output_rows.sort(
        key=lambda row: (
            0 if row["is_domestic_asian_player"] is True else 1,
            str(row["last_asia_league"]),
            int(row["last_asia_season"]) if isinstance(row["last_asia_season"], int) else 9999,
            str(row["player_name"]),
        )
    )

    if len(output_rows) != 91:
        raise ValueError(f"Expected 91 union rows, got {len(output_rows)}")
    if len({norm_name(str(row["player_name"])) for row in output_rows}) != len(output_rows):
        raise ValueError("Duplicate normalized player name in final output")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)

    audit = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_attachment": ATTACHMENT_SOURCE,
        "confirmed_total": len(confirmed),
        "confirmed_domestic_developed": len(domestic),
        "attachment_successful_postings": len(POSTING_ROWS),
        "domestic_confirmed_posting_matches": len(domestic_posting_matches),
        "domestic_confirmed_not_in_successful_posting_table": len(expected_non_posted),
        "final_union_rows": len(output_rows),
        "scope_counts": dict(Counter(str(row["source_record_scope"]) for row in output_rows)),
        "league_counts_domestic": dict(Counter(str(row["last_asia_league"]) for row in output_rows if row["is_domestic_asian_player"] is True)),
        "mechanism_counts_domestic": dict(Counter(str(row["transfer_mechanism"]) for row in output_rows if row["is_domestic_asian_player"] is True)),
        "attachment_rows_outside_domestic_cohort": [
            {
                "player_name": row["player_name"],
                "scope": row["source_record_scope"],
                "origin_type": row["player_origin_type"],
            }
            for row in output_rows
            if row["successful_posting_table_match"] is True and row["is_domestic_asian_player"] is False
        ],
        "required_name_checks": {
            name: next(
                {
                    "successful_posting_table_match": row["successful_posting_table_match"],
                    "transfer_mechanism": row["transfer_mechanism"],
                    "confirmed_in_mapping": row["confirmed_in_mapping"],
                    "is_domestic_asian_player": row["is_domestic_asian_player"],
                }
                for row in output_rows
                if row["player_name"] == name
            )
            for name in ["Ichiro Suzuki", "Shohei Ohtani", "Yoshinobu Yamamoto", "Hyun Jin Ryu", "Woo-Suk Go", "Suk-Min Yoon", "Kodai Senga", "Ramon Ramirez", "Alejandro Díaz"]
        },
    }
    AUDIT_JSON.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(OUTPUT_CSV)


if __name__ == "__main__":
    main()
