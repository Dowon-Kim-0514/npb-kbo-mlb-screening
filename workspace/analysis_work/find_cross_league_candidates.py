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
from collections import defaultdict
from pathlib import Path


ROOT=_config.ROOT / "raw_extract" / "dataset"
OUT = Path(__file__).resolve().parent


def normalize(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    if "," in name:
        last, first = (x.strip() for x in name.split(",", 1))
        name = f"{first} {last}"
    return re.sub(r"[^a-z0-9]", "", name.lower())


def load_seasons(folder: Path, league: str):
    seasons = defaultdict(set)
    labels = defaultdict(set)
    for path in sorted(folder.glob("*.csv")):
        if "advanced" in path.stem or "standard" in path.stem or "statcast" in path.stem:
            continue
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if league == "NPB" and row.get("Game Type") != "Regular Season":
                    continue
                raw = row.get("NameASCII") or row.get("Name") or row.get("last_name, first_name") or ""
                season = row.get("Season") or row.get("year") or re.search(r"\d{4}", path.stem).group()
                key = normalize(raw)
                if key and season:
                    seasons[key].add(int(season))
                    labels[key].add(raw)
    return seasons, labels


npb_bat, npb_bat_labels = load_seasons(ROOT / "NPB" / "Player Batting Stats", "NPB")
npb_pit, npb_pit_labels = load_seasons(ROOT / "NPB" / "Player Pitching Stats", "NPB")
mlb_bat, mlb_bat_labels = load_seasons(ROOT / "MLB" / "mlb_batting", "MLB")
mlb_pit, mlb_pit_labels = load_seasons(ROOT / "MLB" / "mlb_pitching", "MLB")


def transitions(npb, mlb, npb_labels, mlb_labels, role):
    out = []
    for key in sorted(set(npb) & set(mlb)):
        npb_years = sorted(npb[key])
        mlb_years = sorted(mlb[key])
        if min(npb_years) < max(mlb_years):
            first_mlb_after_npb = [y for y in mlb_years if y > min(npb_years)]
            if not first_mlb_after_npb:
                continue
            debut = min(first_mlb_after_npb)
            prior = [y for y in npb_years if y < debut]
            if not prior:
                continue
            out.append(
                {
                    "role": role,
                    "normalized_name": key,
                    "npb_name": sorted(npb_labels[key])[0],
                    "mlb_name": sorted(mlb_labels[key])[0],
                    "npb_year_min": min(npb_years),
                    "npb_year_max": max(npb_years),
                    "mlb_year_min": min(mlb_years),
                    "mlb_year_max": max(mlb_years),
                    "inferred_first_mlb_after_npb": debut,
                    "last_npb_before_mlb": max(prior),
                    "gap_years": debut - max(prior),
                }
            )
    return out


raw_result = transitions(npb_bat, mlb_bat, npb_bat_labels, mlb_bat_labels, "batter")
raw_result += transitions(npb_pit, mlb_pit, npb_pit_labels, mlb_pit_labels, "pitcher")

# The proposal's target is a player's first MLB move after NPB, not foreign
# players returning to MLB. Pitching records take precedence because pitchers
# also appear in NPB batting files.
by_name = {}
for item in raw_result:
    if item["mlb_year_min"] <= item["npb_year_min"]:
        continue
    key = item["normalized_name"]
    if key not in by_name or item["role"] == "pitcher":
        item["inferred_first_mlb_after_npb"] = item["mlb_year_min"]
        prior = [y for y in (npb_pit if item["role"] == "pitcher" else npb_bat)[key] if y < item["mlb_year_min"]]
        item["last_npb_before_mlb"] = max(prior)
        item["gap_years"] = item["mlb_year_min"] - max(prior)
        by_name[key] = item
result = sorted(by_name.values(), key=lambda x: (x["role"], x["mlb_year_min"], x["mlb_name"]))

with (OUT / "cross_league_exact_name_candidates.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(result[0]))
    writer.writeheader()
    writer.writerows(result)

print(json.dumps({"count": len(result), "candidates": result}, ensure_ascii=False, indent=2))
