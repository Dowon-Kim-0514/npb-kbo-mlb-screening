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
from pathlib import Path


ROOT=_config.ROOT
INPUT = ROOT / "outputs/npb_kbo_to_mlb_mapping_20260805/npb_kbo_to_mlb_confirmed.csv"
OUTPUT_DIR = ROOT / "outputs/npb_kbo_to_mlb_mapping_20260805"
OUTPUT = OUTPUT_DIR / "non_posted_domestic_players_contracts.csv"
REPORT = OUTPUT_DIR / "non_posted_domestic_players_contracts_report.md"
AUDIT = OUTPUT_DIR / "non_posted_domestic_players_contracts_audit.json"


NPB_POSTED_PLAYERS = _config.read_reference('non_posted_contracts.json')['NPB_POSTED_PLAYERS']

KBO_POSTED_PLAYERS = _config.read_reference('non_posted_contracts.json')['KBO_POSTED_PLAYERS']

NAME_ALIASES = _config.read_reference('non_posted_contracts.json')['NAME_ALIASES']


def norm_name(value: str) -> str:
    text = unicodedata.normalize("NFKD", value or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    text = " ".join(text.split())
    return NAME_ALIASES.get(text, text)


def row(
    player_name: str,
    first_mlb_team: str,
    contract_years: str | int,
    total_value_usd: str | int | float,
    aav_usd: str | int | float,
    signing_year: int,
    mechanism: str,
    source_url: str,
    confidence: str,
    notes: str,
) -> dict[str, object]:
    return {
        "player_name": player_name,
        "first_mlb_team": first_mlb_team,
        "contract_years": contract_years,
        "total_value_usd": total_value_usd,
        "aav_usd": aav_usd,
        "signing_year": signing_year,
        "mechanism": mechanism,
        "posting_fee_usd": "NA",
        "source_url": source_url,
        "confidence": confidence,
        "notes": notes,
    }


# Guaranteed/announced figures only. Conditional roster salaries, incentives,
# options, and disputed historical figures are identified explicitly in notes.
CONTRACT_ROWS = _config.read_reference('non_posted_contracts.json')['CONTRACT_ROWS']


FIELDNAMES = [
    "player_name", "last_asia_league", "last_asia_season", "first_mlb_team",
    "contract_years", "total_value_usd", "aav_usd", "signing_year", "mechanism",
    "posting_fee_usd", "source_url", "confidence", "notes",
]


def main() -> None:
    with INPUT.open(encoding="utf-8-sig", newline="") as handle:
        confirmed = list(csv.DictReader(handle))

    domestic = [r for r in confirmed if r.get("player_origin_type") == "domestic_developed"]
    posted_norms = {norm_name(name) for name in NPB_POSTED_PLAYERS + KBO_POSTED_PLAYERS}
    posted_matches = [r for r in domestic if norm_name(r["player_name"]) in posted_norms]
    targets = [r for r in domestic if norm_name(r["player_name"]) not in posted_norms]
    target_by_name = {r["player_name"]: r for r in targets}

    contract_by_name = {r["player_name"]: r for r in CONTRACT_ROWS}
    if len(contract_by_name) != len(CONTRACT_ROWS):
        raise ValueError("Duplicate player in CONTRACT_ROWS")
    missing_research = sorted(set(target_by_name) - set(contract_by_name))
    extra_research = sorted(set(contract_by_name) - set(target_by_name))
    if missing_research or extra_research:
        raise ValueError(f"Target mismatch: missing={missing_research}; extra={extra_research}")

    output_rows: list[dict[str, object]] = []
    for target in targets:
        contract = contract_by_name[target["player_name"]].copy()
        contract["last_asia_league"] = target["source_league_for_translation"]
        contract["last_asia_season"] = target["last_asia_season_before_mlb"]
        output_rows.append({key: contract[key] for key in FIELDNAMES})

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output_rows)

    confidence_counts = Counter(str(r["confidence"]) for r in output_rows)
    mechanism_counts = Counter(str(r["mechanism"]) for r in output_rows)
    incomplete = [
        r["player_name"] for r in output_rows
        if any(r[key] == "NA" for key in ("contract_years", "total_value_usd", "aav_usd"))
    ]
    special = {
        name: {
            "mechanism": contract_by_name[name]["mechanism"],
            "notes": contract_by_name[name]["notes"],
        }
        for name in ("Kodai Senga", "Chang-Yong Lim", "Seunghwan Oh", "Dae-Ho Lee")
    }
    audit = {
        "confirmed_total": len(confirmed),
        "domestic_developed_total": len(domestic),
        "posting_table_matches": len(posted_matches),
        "research_targets": len(targets),
        "output_rows": len(output_rows),
        "confidence_counts": dict(sorted(confidence_counts.items())),
        "mechanism_counts": dict(sorted(mechanism_counts.items())),
        "low_confidence_or_unknown_mechanism": sum(
            1 for r in output_rows if r["confidence"] == "low" or r["mechanism"] == "unknown"
        ),
        "incomplete_contract_terms_count": len(incomplete),
        "incomplete_contract_terms_players": incomplete,
        "special_cases": special,
        "posting_table_match_names": [r["player_name"] for r in posted_matches],
        "research_target_names": [r["player_name"] for r in targets],
    }
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    special_lines = "\n".join(
        f"- **{name}**: `{data['mechanism']}` — {data['notes']}"
        for name, data in special.items()
    )
    incomplete_lines = ", ".join(incomplete)
    report = f"""# Non-posted domestic players: first MLB contract research

## Scope reconciliation

- Latest confirmed roster: {len(confirmed)} players
- `player_origin_type=domestic_developed`: {len(domestic)} players
- Matched to the supplied NPB/KBO successful-posting tables: {len(posted_matches)} players
- Unmatched and researched individually: {len(targets)} players
- Final CSV rows: {len(output_rows)} players

Flexible matching normalized accents, punctuation, hyphens, whitespace, and the known shortened forms `Kaz Ishii → Kazuhisa Ishii` and `Yoshi Tsutsugo → Yoshitomo Tsutsugo`. Full-name tokens were required; surname-only matching was not used.

## Verification summary

- Confidence: high {confidence_counts.get('high', 0)}, medium {confidence_counts.get('medium', 0)}, low {confidence_counts.get('low', 0)}
- Mechanism: domestic_fa {mechanism_counts.get('domestic_fa', 0)}, voluntary_retirement {mechanism_counts.get('voluntary_retirement', 0)}, posting {mechanism_counts.get('posting', 0)}, unknown {mechanism_counts.get('unknown', 0)}
- Low confidence or unknown mechanism (union): {audit['low_confidence_or_unknown_mechanism']}
- Rows with at least one unresolved contract-length/value/AAV field: {len(incomplete)}

## Required special cases

{special_lines}

## Unresolved contract terms

The following players retain `NA` for at least one of contract years, total value, or AAV because the available source disclosed only a transaction, a signing bonus, a conditional roster salary, or no financial terms:

{incomplete_lines}

No Twitter/X or Spotrac scraping was used. Conditional incentives/options are excluded from `total_value_usd` unless the cited source explicitly described the number as guaranteed; otherwise they are preserved only in `notes`.
"""
    REPORT.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
