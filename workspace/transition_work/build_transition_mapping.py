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
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT=_config.ROOT
sys.path.insert(0, str(ROOT))

from pipeline.common import norm_name, read_csv  # noqa: E402


DATA_ROOT = ROOT / "Data_cleaning(integration)"
OUT = ROOT / "outputs/npb_kbo_to_mlb_mapping_20260805"

POSTING_URL = "https://www.baseball-reference.com/bullpen/Posting_System"
JAPAN_BREF_URL = "https://www.baseball-reference.com/bio/Japan_born.shtml"
KOREA_BREF_URL = "https://www.baseball-reference.com/bio/South-Korea_born.shtml"
NPB_POSTING_URL = "https://en.wikipedia.org/wiki/Posting_system"
KBO_POSTING_URL = "https://en.wikipedia.org/wiki/Posting_system_(KBO)"


# These aliases are deliberately narrow and externally auditable.  They cover
# full-name romanization, a documented nickname, or a stable spelling variant;
# no surname-only matching is performed.
ALIASES = {tuple(key): value for key, value in _config.read_reference('transition_references.json')['ALIASES']}


MEANINGFUL_PA_MIN = 50
MEANINGFUL_IP_MIN = 20.0


# Verified MLB-organization transfers that have no MLB regular-season row in
# the integrated data through 2025. They remain in confirmed, but are never
# eligible for translation-model training until a future refresh finds a
# qualifying MLB season. Alejandro Quezada is not included here because the
# integrated NPB data also lacks his Asia season, so no usable mapping pair can
# be constructed; he remains in the external-only comparison table.
NO_MLB_APPEARANCE_TRANSFERS = {tuple(key): value for key, value in _config.read_reference('transition_references.json')['NO_MLB_APPEARANCE_TRANSFERS']}


# The integrated NPB files omit these well-documented NPB stops. The
# supplement affects chronology/source-league mapping only and does not invent
# raw statistics. `source_season_in_integrated_data` exposes the limitation.
CROSS_ASIA_EXTERNAL_YEARS = _config.read_reference('transition_references.json')['CROSS_ASIA_EXTERNAL_YEARS']

CROSS_ASIA_DOMESTIC_KEYS = set(_config.read_reference('transition_references.json')['CROSS_ASIA_DOMESTIC_KEYS'])


NPB_MLB_PLAYERS = _config.read_reference('transition_references.json')['NPB_MLB_PLAYERS']


NPB_POSTED_PLAYERS = _config.read_reference('transition_references.json')['NPB_POSTED_PLAYERS']


KBO_MLB_PLAYERS = _config.read_reference('transition_references.json')['KBO_MLB_PLAYERS']


KBO_POSTED_PLAYERS = _config.read_reference('transition_references.json')['KBO_POSTED_PLAYERS']


# Baseball-Reference individual player pages are used for every candidate who
# is not on the source league's domestic-born MLB roster.  Birthplace, rather
# than an inferred debut age, is the evidence for the origin flag.
FOREIGN_ORIGIN_REFERENCES = _config.read_reference('transition_references.json')['FOREIGN_ORIGIN_REFERENCES']

NPB_DOMESTIC_DEVELOPED_KEYS = {
    norm_name(name) for name in NPB_MLB_PLAYERS if norm_name(name) != "dae sung koo"
}
NPB_DOMESTIC_DEVELOPED_KEYS.update({"shinji mori", "koyo aoyagi"})
NPB_DOMESTIC_DEVELOPED_KEYS.update({
    mlb_key
    for (league, asia_key), mlb_key in ALIASES.items()
    if league == "NPB" and asia_key in NPB_DOMESTIC_DEVELOPED_KEYS
})
KBO_DOMESTIC_DEVELOPED_KEYS = {norm_name(name) for name in KBO_MLB_PLAYERS}
KBO_DOMESTIC_DEVELOPED_KEYS.update({"hyang nam choi", "suk min yoon", "woo suk go"})

ORIGIN_VALIDATION_NAMES = _config.read_reference('transition_references.json')['ORIGIN_VALIDATION_NAMES']


# Dataset first-appearance corrections supported by Baseball-Reference/MLB.
# They only move a row out of the candidate pool when the integrated source
# omitted an earlier MLB cup-of-coffee.
EXTERNAL_FIRST_MLB_OVERRIDES = _config.read_reference('transition_references.json')['EXTERNAL_FIRST_MLB_OVERRIDES']


SPOT_CHECK_NAMES = _config.read_reference('transition_references.json')['SPOT_CHECK_NAMES']


@dataclass
class PlayerSummary:
    league: str
    key: str
    names: Counter[str] = field(default_factory=Counter)
    years: set[int] = field(default_factory=set)
    ages: list[tuple[int, float]] = field(default_factory=list)
    positions: Counter[str] = field(default_factory=Counter)
    teams: Counter[str] = field(default_factory=Counter)
    roles: set[str] = field(default_factory=set)
    role_counts: Counter[str] = field(default_factory=Counter)
    player_ids: set[str] = field(default_factory=set)
    mlbam_ids: set[str] = field(default_factory=set)
    season_pa: dict[int, float] = field(default_factory=dict)
    season_ip: dict[int, float] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        if not self.names:
            return ""
        return self.names.most_common(1)[0][0]

    @property
    def role(self) -> str:
        # Pitchers frequently occur in batting files, while position players
        # can make one-off pitching cameos. Use the balance of season rows so
        # Ichiro/Aoki-type cameos do not turn a hitter into a pitcher.
        pitching = self.role_counts["pitching"]
        batting = self.role_counts["batting"]
        if pitching == 0:
            return "batter"
        if batting == 0:
            return "pitcher"
        if pitching == 1 and batting <= 1:
            non_pitch_positions = [position for position in self.positions if position.upper() not in {"P", "PH"}]
            return "batter" if non_pitch_positions else "pitcher"
        return "pitcher" if pitching >= 2 and pitching >= 0.25 * batting else "batter"

    @property
    def dominant_position(self) -> str:
        values = [(str(k), v) for k, v in self.positions.items() if str(k).strip()]
        return max(values, key=lambda x: x[1])[0] if values else ("P" if self.role == "pitcher" else "")

    @property
    def birth_year_estimate(self) -> float:
        clusters = self.birth_year_candidates
        return clusters[0] if len(clusters) == 1 else np.nan

    @property
    def birth_year_candidates(self) -> list[float]:
        values = sorted(year - age for year, age in self.ages if 14 <= age <= 55)
        if not values:
            return []
        clusters: list[list[float]] = [[values[0]]]
        for value in values[1:]:
            if value - float(np.median(clusters[-1])) <= 2:
                clusters[-1].append(value)
            else:
                clusters.append([value])
        return [float(np.median(cluster)) for cluster in clusters]

    @property
    def first_age(self) -> float:
        if not self.ages:
            return np.nan
        first_year = min(self.years)
        exact = [age for year, age in self.ages if year == first_year]
        if exact:
            return float(np.median(exact))
        birth = self.birth_year_estimate
        return float(first_year - birth) if np.isfinite(birth) else np.nan


def stripped_middle_key(value: str) -> str:
    tokens = norm_name(value).split()
    suffixes = {"jr", "sr", "ii", "iii", "iv"}
    tokens = [token for token in tokens if token not in suffixes and len(token) > 1]
    return " ".join(tokens)


def safe_value(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def first_numeric(row: pd.Series, columns: Iterable[str]) -> float:
    for column in columns:
        if column not in row.index:
            continue
        value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
        if pd.notna(value):
            return float(value)
    return np.nan


def input_files(league: str, role: str) -> list[Path]:
    return sorted((DATA_ROOT / league).glob(f"{league.lower()}_{role}_*.csv"))


def expected_years(league: str) -> set[int]:
    return set(range(1993, 2026)) if league in {"NPB", "MLB"} else set(range(2002, 2026))


def load_league(league: str) -> tuple[dict[str, PlayerSummary], dict[str, object]]:
    players: dict[str, PlayerSummary] = {}
    observed_files: list[str] = []
    observed_years: set[int] = set()
    row_count = 0
    for role in ("batting", "pitching"):
        for path in input_files(league, role):
            match = re.search(r"(19|20)\d{2}", path.stem)
            if not match:
                continue
            file_year = int(match.group())
            observed_files.append(path.name)
            observed_years.add(file_year)
            header = read_csv(path, nrows=0)
            wanted = {
                "player_name", "season", "year", "age", "position", "team",
                "player_id", "PlayerId", "MLBAMID", "pa", "PA", "adv_PA",
                "npb_intl_standard_PA", "npb1_standard_PA", "IP_decimal",
                "p_formatted_ip", "IP", "advanced_IP",
            }
            usecols = [column for column in header.columns if column in wanted]
            frame = read_csv(path, usecols=usecols)
            row_count += len(frame)
            if "season" not in frame:
                frame["season"] = frame.get("year", file_year)
            season = pd.to_numeric(frame["season"], errors="coerce").fillna(file_year).astype(int)
            for index, row in frame.iterrows():
                raw_name = safe_value(row.get("player_name"))
                key = norm_name(raw_name)
                if not key:
                    continue
                item = players.setdefault(key, PlayerSummary(league=league, key=key))
                item.names[raw_name] += 1
                year = int(season.loc[index])
                item.years.add(year)
                item.roles.add(role)
                item.role_counts[role] += 1
                age = pd.to_numeric(pd.Series([row.get("age")]), errors="coerce").iloc[0]
                if pd.notna(age):
                    item.ages.append((year, float(age)))
                position = safe_value(row.get("position"))
                team = safe_value(row.get("team"))
                if position:
                    item.positions[position] += 1
                if team:
                    item.teams[team] += 1
                for column in ("player_id", "PlayerId"):
                    value = safe_value(row.get(column))
                    if value:
                        item.player_ids.add(value)
                value = safe_value(row.get("MLBAMID"))
                if value:
                    item.mlbam_ids.add(value)
                if role == "batting":
                    pa = first_numeric(row, ("pa", "PA", "adv_PA", "npb_intl_standard_PA", "npb1_standard_PA"))
                    if np.isfinite(pa):
                        item.season_pa[year] = max(item.season_pa.get(year, 0.0), pa)
                else:
                    innings = first_numeric(row, ("IP_decimal", "p_formatted_ip", "IP", "advanced_IP"))
                    if np.isfinite(innings):
                        item.season_ip[year] = max(item.season_ip.get(year, 0.0), innings)
    missing = sorted(expected_years(league) - observed_years)
    inventory = {
        "league": league,
        "rows_loaded": row_count,
        "unique_normalized_names": len(players),
        "year_min": min(observed_years) if observed_years else None,
        "year_max": max(observed_years) if observed_years else None,
        "missing_expected_years": ";".join(map(str, missing)),
        "file_count": len(observed_files),
    }
    return players, inventory


def build_external_catalog() -> pd.DataFrame:
    entries: dict[tuple[str, str], dict[str, object]] = {}

    def add(league: str, name: str, source_type: str, url: str, expected_mlb: bool) -> None:
        key = (league, norm_name(name))
        row = entries.setdefault(key, {
            "source_league": league,
            "external_player_name": name,
            "external_key": norm_name(name),
            "external_source_type": [],
            "external_source_url": [],
            "external_expected_mlb_appearance": expected_mlb,
        })
        row["external_source_type"].append(source_type)
        row["external_source_url"].append(url)
        row["external_expected_mlb_appearance"] = bool(row["external_expected_mlb_appearance"] or expected_mlb)

    for name in NPB_MLB_PLAYERS:
        if norm_name(name) == "dae sung koo":
            add("NPB", name, "Baseball-Reference individual career page + internal NPB chronology", "https://www.baseball-reference.com/players/k/kooda01.shtml", True)
        else:
            add("NPB", name, "Baseball-Reference Japan-born MLB roster + internal NPB chronology", JAPAN_BREF_URL, True)
    for name in NPB_POSTED_PLAYERS:
        expected = name not in {"Alejandro Quezada", "Shinji Mori", "Koyo Aoyagi"}
        add("NPB", name, "Posted-player list", POSTING_URL if name in {"Alejandro Quezada", "Timo Perez", "Ichiro Suzuki", "Kazuhisa Ishii", "Ramon Ramirez", "Akinori Otsuka"} else NPB_POSTING_URL, expected)
    for name in KBO_MLB_PLAYERS:
        if norm_name(name) == "jung hoo lee":
            add("KBO", name, "Baseball-Reference Japan-born MLB roster + internal KBO chronology", JAPAN_BREF_URL, True)
        else:
            add("KBO", name, "Baseball-Reference South Korea-born MLB roster + internal KBO chronology", KOREA_BREF_URL, True)
    for name in KBO_POSTED_PLAYERS:
        expected = name not in {"Hyang-Nam Choi", "Woo-Suk Go", "Suk-Min Yoon"}
        add("KBO", name, "KBO posted-player list", KBO_POSTING_URL, expected)

    # Individual authoritative career pages cover non-posted foreign-player
    # paths that a posted-player table is not designed to enumerate.
    individual_sources = [
        ("KBO", "Cedrick Bowers", "Baseball-Reference career page", "https://www.baseball-reference.com/bullpen/Cedrick_Bowers"),
        ("KBO", "Mike Cervenak", "Baseball-Reference career page", "https://www.baseball-reference.com/bullpen/Mike_Cervenak"),
        ("KBO", "Fabio Castillo", "Baseball-Reference career page", "https://www.baseball-reference.com/bullpen/Fabio_Castillo"),
        ("KBO", "Merrill Kelly", "MLB.com career bio", "https://www.mlb.com/player/merrill-kelly-518876"),
        ("KBO", "Jacob Wilson", "Baseball-Reference register page", "https://www.baseball-reference.com/register/player.fcgi?id=wilson010jac"),
        ("NPB", "Tony Barnette", "Baseball-Reference career page", "https://www.baseball-reference.com/bullpen/Tony_Barnette"),
    ]
    for league, name, source_type, url in individual_sources:
        add(league, name, source_type, url, True)

    for (league, _), metadata in NO_MLB_APPEARANCE_TRANSFERS.items():
        add(
            league,
            str(metadata["player_name"]),
            str(metadata["source_type"]),
            str(metadata["source_url"]),
            False,
        )

    rows = []
    for row in entries.values():
        row = dict(row)
        row["external_source_type"] = "; ".join(dict.fromkeys(row["external_source_type"]))
        row["external_source_url"] = "; ".join(dict.fromkeys(row["external_source_url"]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["source_league", "external_player_name"]).reset_index(drop=True)


def external_lookup(catalog: pd.DataFrame) -> dict[tuple[str, str], dict[str, object]]:
    lookup: dict[tuple[str, str], dict[str, object]] = {}
    for row in catalog.to_dict("records"):
        lookup[(str(row["source_league"]), str(row["external_key"]))] = row
    # Map the dataset-side alias key to the canonical external catalog row.
    for (league, asia_key), mlb_key in ALIASES.items():
        candidates = [row for (src, _), row in lookup.items() if src == league and norm_name(row["external_player_name"]) in {mlb_key, norm_name(row["external_player_name"])}]
        for row in candidates:
            if norm_name(row["external_player_name"]) == mlb_key:
                lookup[(league, asia_key)] = row
                break
    return lookup


def join_years(values: Iterable[int]) -> str:
    return ";".join(str(int(value)) for value in sorted(set(values)))


def merge_summaries(items: list[PlayerSummary], key: str) -> PlayerSummary:
    merged = PlayerSummary(league=items[0].league, key=key)
    for item in items:
        merged.names.update(item.names)
        merged.years.update(item.years)
        merged.ages.extend(item.ages)
        merged.positions.update(item.positions)
        merged.teams.update(item.teams)
        merged.roles.update(item.roles)
        merged.role_counts.update(item.role_counts)
        merged.player_ids.update(item.player_ids)
        merged.mlbam_ids.update(item.mlbam_ids)
        for year, value in item.season_pa.items():
            merged.season_pa[year] = max(merged.season_pa.get(year, 0.0), value)
        for year, value in item.season_ip.items():
            merged.season_ip[year] = max(merged.season_ip.get(year, 0.0), value)
    return merged


def bool_text(value: object) -> object:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NA
    return bool(value)


def origin_reference(source_league: str, player_name: str) -> dict[str, object]:
    key = norm_name(player_name)
    if source_league == "NPB" and key in NPB_DOMESTIC_DEVELOPED_KEYS:
        return {
            "birth_country": "Japan",
            "birthplace": "Japan",
            "is_japanese_born": True,
            "is_korean_born": False,
            "player_origin_type": "domestic_developed",
            "is_foreign_import_via_asia": False,
            "origin_verification_method": "Baseball-Reference Japan-born MLB roster",
            "origin_source_url": JAPAN_BREF_URL,
            "origin_verification_note": "Japan-born player developed in NPB before MLB transition.",
        }
    if source_league == "KBO" and key in KBO_DOMESTIC_DEVELOPED_KEYS:
        # Jung Hoo Lee was born in Nagoya, Japan, but is a Korean player whose
        # professional development and pre-MLB career occurred in KBO.
        if key == "jung hoo lee":
            return {
                "birth_country": "Japan",
                "birthplace": "Nagoya, Aichi, Japan",
                "is_japanese_born": True,
                "is_korean_born": False,
                "player_origin_type": "domestic_developed",
                "is_foreign_import_via_asia": False,
                "origin_verification_method": "Baseball-Reference Japan-born MLB roster + KBO chronology",
                "origin_source_url": JAPAN_BREF_URL,
                "origin_verification_note": "Korean player born in Japan; professional development and pre-MLB career were in KBO.",
            }
        return {
            "birth_country": "South Korea",
            "birthplace": "South Korea",
            "is_japanese_born": False,
            "is_korean_born": True,
            "player_origin_type": "domestic_developed",
            "is_foreign_import_via_asia": False,
            "origin_verification_method": "Baseball-Reference South Korea-born MLB roster",
            "origin_source_url": KOREA_BREF_URL,
            "origin_verification_note": "South Korea-born player developed in KBO before MLB transition.",
        }
    foreign = FOREIGN_ORIGIN_REFERENCES.get(key)
    if foreign:
        country, birthplace, url = foreign
        return {
            "birth_country": country,
            "birthplace": birthplace,
            "is_japanese_born": country == "Japan",
            "is_korean_born": country == "South Korea",
            "player_origin_type": "foreign_import_via_asia",
            "is_foreign_import_via_asia": True,
            "origin_verification_method": "Baseball-Reference individual player page Born field",
            "origin_source_url": url,
            "origin_verification_note": f"Born outside the source league's domestic development base; routed through {source_league} before MLB.",
        }
    return {
        "birth_country": "",
        "birthplace": "",
        "is_japanese_born": pd.NA,
        "is_korean_born": pd.NA,
        "player_origin_type": "unknown",
        "is_foreign_import_via_asia": pd.NA,
        "origin_verification_method": "unresolved",
        "origin_source_url": "",
        "origin_verification_note": "Birthplace could not be confirmed; manual review required.",
    }


def attach_origin_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    result = frame.copy()
    origin_rows = [origin_reference(str(row.source_league), str(row.player_name)) for row in result.itertuples()]
    origin = pd.DataFrame(origin_rows, index=result.index)
    # Preserve the legacy column name for downstream compatibility, but its
    # basis is now the verified birthplace/origin classification—not age.
    result["is_likely_foreign_import"] = origin["is_foreign_import_via_asia"]
    origin_order = [
        "player_origin_type", "birth_country", "birthplace", "is_japanese_born",
        "is_korean_born", "is_foreign_import_via_asia", "origin_verification_method",
        "origin_source_url", "origin_verification_note",
    ]
    insert_after = result.columns.get_loc("league") + 1
    for column in reversed(origin_order):
        result.insert(insert_after, column, origin[column])
    return result


def append_manual_reason(existing: object, addition: str) -> str:
    parts = [part.strip() for part in str(existing or "").split(";") if part.strip() and part.strip() != "nan"]
    if addition not in parts:
        parts.append(addition)
    return "; ".join(parts)


def closest_birth_pair(source: PlayerSummary, mlb: PlayerSummary) -> tuple[float, float, float]:
    source_candidates = source.birth_year_candidates
    mlb_candidates = mlb.birth_year_candidates
    if source_candidates and mlb_candidates:
        source_birth, mlb_birth = min(
            ((a, b) for a in source_candidates for b in mlb_candidates),
            key=lambda pair: abs(pair[0] - pair[1]),
        )
        return source_birth, mlb_birth, abs(source_birth - mlb_birth)
    if source_candidates:
        return source_candidates[0] if len(source_candidates) == 1 else np.nan, np.nan, np.nan
    if mlb_candidates:
        return np.nan, mlb_candidates[0] if len(mlb_candidates) == 1 else np.nan, np.nan
    return np.nan, np.nan, np.nan


def years_for_birth(summary: PlayerSummary, chosen_birth: float) -> set[int]:
    if not np.isfinite(chosen_birth) or len(summary.birth_year_candidates) <= 1:
        return set(summary.years)
    observed_by_year: dict[int, list[float]] = defaultdict(list)
    for year, age in summary.ages:
        observed_by_year[year].append(year - age)
    selected = {
        year for year, births in observed_by_year.items()
        if min(abs(value - chosen_birth) for value in births) <= 2
    }
    return selected or set(summary.years)


def candidate_row(
    source: PlayerSummary,
    mlb: PlayerSummary,
    match_method: str,
    ext: dict[str, object] | None,
) -> dict[str, object]:
    birth_asia, birth_mlb, birth_diff = closest_birth_pair(source, mlb)
    source_years = years_for_birth(source, birth_asia)
    mlb_years = years_for_birth(mlb, birth_mlb)
    first_asia = min(source_years)
    last_asia_global = max(source_years)
    first_mlb_dataset = min(mlb_years)
    override = EXTERNAL_FIRST_MLB_OVERRIDES.get(mlb.key)
    first_mlb = override[0] if override else first_mlb_dataset
    mlb_first_source = override[1] if override else "integrated MLB dataset"
    mlb_first_url = override[2] if override else ""
    prior_asia = [year for year in source_years if year < first_mlb]
    last_asia_before_mlb = max(prior_asia) if prior_asia else np.nan
    gap = first_mlb - last_asia_before_mlb if prior_asia else first_mlb - first_asia
    returned = any(year > first_mlb for year in source_years)
    if np.isfinite(birth_asia) and np.isfinite(birth_mlb):
        birth_diff = abs(birth_asia - birth_mlb)
        birth_used = float(np.median([birth_asia, birth_mlb]))
    elif np.isfinite(birth_asia):
        birth_diff = np.nan
        birth_used = birth_asia
    elif np.isfinite(birth_mlb):
        birth_diff = np.nan
        birth_used = birth_mlb
    else:
        birth_diff = np.nan
        birth_used = np.nan
    asia_debut_age = source.first_age
    if not np.isfinite(asia_debut_age) and np.isfinite(birth_used):
        asia_debut_age = first_asia - birth_used
    likely_import = bool_text(asia_debut_age >= 27 if np.isfinite(asia_debut_age) else None)
    shared_mlbam = sorted(source.mlbam_ids & mlb.mlbam_ids)
    shared_ids = sorted(source.player_ids & mlb.player_ids)
    role_consistent = source.role == mlb.role
    age_consistent = not (np.isfinite(birth_diff) and birth_diff > 2)
    plausible_debut_age = not (np.isfinite(asia_debut_age) and (asia_debut_age < 16 or asia_debut_age > 50))
    external_status = "BOTH" if ext else "OUR_ONLY"
    if first_mlb <= first_asia:
        direction = "reverse_or_dual_career"
        gap_value = first_mlb - first_asia
        transfer_class = "reverse_or_dual_career"
    else:
        direction = "asia_to_mlb_candidate"
        gap_value = gap
        transfer_class = "candidate_1_to_3_years" if 0 < gap <= 3 else "candidate_long_gap"
    internal_id_ambiguity = len(source.birth_year_candidates) > 1 or len(mlb.birth_year_candidates) > 1
    reasons: list[str] = []
    if not role_consistent:
        reasons.append(f"role mismatch: {source.role} vs {mlb.role}")
    if not age_consistent:
        reasons.append(f"estimated birth-year difference {birth_diff:.1f}")
    if not plausible_debut_age:
        reasons.append(f"impossible inferred Asia debut age {asia_debut_age:.1f}")
    homonym = bool(reasons)
    review_reasons: list[str] = []
    if transfer_class == "candidate_long_gap":
        review_reasons.append("gap exceeds 3 years")
    if external_status == "OUR_ONLY":
        review_reasons.append("not present in curated external reference list")
    if not np.isfinite(birth_used):
        review_reasons.append("birth year unavailable")
    if match_method != "exact_norm_name":
        review_reasons.append(f"non-exact match method: {match_method}")
    if internal_id_ambiguity:
        review_reasons.append("multiple people share the normalized full name; age cluster selected")
    if override:
        review_reasons.append("integrated MLB first year corrected by external source")
    confidence = "excluded_homonym" if homonym else (
        "external_confirmed" if ext and 0 < gap_value <= 3 and direction == "asia_to_mlb_candidate"
        else "high_internal" if external_status == "OUR_ONLY" and 0 < gap_value <= 3 and direction == "asia_to_mlb_candidate" and np.isfinite(birth_used)
        else "manual_review"
    )
    mlb_after = [year for year in mlb_years if year >= first_mlb]
    return {
        "player_name": mlb.display_name,
        "source_league": source.league,
        "league": source.league,
        "asia_name": source.display_name,
        "mlb_name": mlb.display_name,
        "normalized_name": source.key,
        "mlb_normalized_name": mlb.key,
        "match_method": match_method,
        "first_npb_kbo_year": first_asia,
        "last_npb_kbo_year": last_asia_before_mlb if prior_asia else last_asia_global,
        "last_npb_kbo_year_before_mlb": last_asia_before_mlb,
        "last_npb_kbo_year_global": last_asia_global,
        "first_mlb_year": first_mlb,
        "first_mlb_year_in_integrated_data": first_mlb_dataset,
        "first_mlb_year_source": mlb_first_source,
        "first_mlb_year_source_url": mlb_first_url,
        "gap_years": gap_value,
        "transfer_class": transfer_class,
        "returned_to_asia": returned,
        "asia_years": join_years(source_years),
        "mlb_years": join_years(mlb_years),
        "mlb_years_after_transition": join_years(mlb_after),
        "asia_role": source.role,
        "mlb_role": mlb.role,
        "asia_position": source.dominant_position,
        "mlb_position": mlb.dominant_position,
        "estimated_birth_year_asia": round(birth_asia, 1) if np.isfinite(birth_asia) else pd.NA,
        "estimated_birth_year_mlb": round(birth_mlb, 1) if np.isfinite(birth_mlb) else pd.NA,
        "birth_year_difference": round(birth_diff, 1) if np.isfinite(birth_diff) else pd.NA,
        "inferred_asia_debut_age": round(asia_debut_age, 1) if np.isfinite(asia_debut_age) else pd.NA,
        "is_likely_foreign_import": likely_import,
        "shared_mlbam_ids": ";".join(shared_mlbam),
        "shared_player_ids": ";".join(shared_ids),
        "external_status": external_status,
        "external_player_name": ext.get("external_player_name", "") if ext else "",
        "external_source_type": ext.get("external_source_type", "") if ext else "",
        "external_source_url": ext.get("external_source_url", "") if ext else "",
        "confidence_tier": confidence,
        "homonym_exclusion_reason": "; ".join(reasons),
        "manual_review_reason": "; ".join(review_reasons),
    }


def pair_players(
    asia: dict[str, PlayerSummary],
    mlb: dict[str, PlayerSummary],
    league: str,
    ext_lookup: dict[tuple[str, str], dict[str, object]],
) -> list[dict[str, object]]:
    pairs: dict[tuple[str, str], str] = {}
    for key in sorted(set(asia) & set(mlb)):
        pairs[(key, key)] = "exact_norm_name"

    # Unique middle-initial/suffix-stripped matches only.
    asia_mid: dict[str, list[str]] = defaultdict(list)
    mlb_mid: dict[str, list[str]] = defaultdict(list)
    for key in asia:
        asia_mid[stripped_middle_key(key)].append(key)
    for key in mlb:
        mlb_mid[stripped_middle_key(key)].append(key)
    for middle_key in sorted(set(asia_mid) & set(mlb_mid)):
        if not middle_key or len(asia_mid[middle_key]) != 1 or len(mlb_mid[middle_key]) != 1:
            continue
        akey, mkey = asia_mid[middle_key][0], mlb_mid[middle_key][0]
        pairs.setdefault((akey, mkey), "unique_middle_initial_removed")

    for (alias_league, akey), mkey in ALIASES.items():
        if alias_league == league and akey in asia and mkey in mlb:
            pairs[(akey, mkey)] = "external_alias_override"

    rows = []
    by_mlb_key: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (akey, mkey), method in pairs.items():
        by_mlb_key[mkey].append((akey, method))
    for mkey, source_matches in sorted(by_mlb_key.items()):
        source_matches = sorted(source_matches)
        source_items = [asia[akey] for akey, _ in source_matches]
        source_summary = merge_summaries(source_items, source_matches[0][0]) if len(source_items) > 1 else source_items[0]
        methods = {method for _, method in source_matches}
        method = "external_alias_override_merged" if len(source_items) > 1 and "external_alias_override" in methods else sorted(methods)[0]
        ext = None
        for akey, _ in source_matches:
            ext = ext or ext_lookup.get((league, akey))
        ext = ext or ext_lookup.get((league, mkey))
        rows.append(candidate_row(source_summary, mlb[mkey], method, ext))
    return rows


def parse_years(value: object) -> set[int]:
    years: set[int] = set()
    for token in str(value or "").split(";"):
        token = token.strip()
        if token.isdigit():
            years.add(int(token))
    return years


def year_ranges(values: Iterable[int]) -> str:
    years = sorted(set(int(value) for value in values))
    if not years:
        return ""
    groups: list[list[int]] = [[years[0]]]
    for year in years[1:]:
        if year == groups[-1][-1] + 1:
            groups[-1].append(year)
        else:
            groups.append([year])
    return ";".join(
        str(group[0]) if len(group) == 1 else f"{group[0]}-{group[-1]}"
        for group in groups
    )


def contract_only_rows(
    asia_players: dict[str, dict[str, PlayerSummary]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for (league, key), metadata in NO_MLB_APPEARANCE_TRANSFERS.items():
        source = asia_players[league].get(key)
        if source is None:
            continue
        transfer_year = int(metadata["transfer_year"])
        prior = sorted(year for year in source.years if year < transfer_year)
        if not prior:
            continue
        last_prior = max(prior)
        first_asia = min(source.years)
        birth = source.birth_year_estimate
        debut_age = source.first_age
        rows.append({
            "player_name": str(metadata["player_name"]),
            "source_league": league,
            "league": league,
            "asia_name": source.display_name,
            "mlb_name": str(metadata["player_name"]),
            "normalized_name": source.key,
            "mlb_normalized_name": key,
            "match_method": "external_verified_transfer_no_mlb_row",
            "first_npb_kbo_year": first_asia,
            "last_npb_kbo_year": last_prior,
            "last_npb_kbo_year_before_mlb": last_prior,
            "last_npb_kbo_year_global": max(source.years),
            "first_mlb_year": pd.NA,
            "first_mlb_year_in_integrated_data": pd.NA,
            "first_mlb_year_source": "No MLB regular-season appearance in integrated data through 2025",
            "first_mlb_year_source_url": str(metadata["source_url"]),
            "gap_years": pd.NA,
            "transfer_class": "signed_no_mlb_appearance",
            "returned_to_asia": any(year >= transfer_year for year in source.years),
            "asia_years": join_years(source.years),
            "mlb_years": "",
            "mlb_years_after_transition": "",
            "asia_role": source.role,
            "mlb_role": source.role,
            "asia_position": source.dominant_position,
            "mlb_position": "P" if source.role == "pitcher" else source.dominant_position,
            "estimated_birth_year_asia": round(birth, 1) if np.isfinite(birth) else pd.NA,
            "estimated_birth_year_mlb": pd.NA,
            "birth_year_difference": pd.NA,
            "inferred_asia_debut_age": round(debut_age, 1) if np.isfinite(debut_age) else pd.NA,
            "is_likely_foreign_import": pd.NA,
            "shared_mlbam_ids": "",
            "shared_player_ids": "",
            "external_status": "BOTH",
            "external_player_name": str(metadata["player_name"]),
            "external_source_type": str(metadata["source_type"]),
            "external_source_url": str(metadata["source_url"]),
            "confidence_tier": "external_confirmed",
            "homonym_exclusion_reason": "",
            "manual_review_reason": "No MLB regular-season appearance; retained as a verified organization transfer and excluded from training until re-evaluated.",
            "transfer_to_mlb_org_year": transfer_year,
            "transfer_to_mlb_org": str(metadata["mlb_org"]),
            "transfer_verification_url": str(metadata["source_url"]),
        })
    return rows


def career_path(history: dict[str, set[int]], mlb_year: int | None) -> str:
    segments: list[tuple[int, int, str]] = []
    for league, years in history.items():
        ordered = sorted(years)
        if not ordered:
            continue
        group = [ordered[0]]
        for year in ordered[1:]:
            if year == group[-1] + 1:
                group.append(year)
            else:
                label = str(group[0]) if len(group) == 1 else f"{group[0]}-{group[-1]}"
                segments.append((group[0], group[-1], f"{league} {label}"))
                group = [year]
        label = str(group[0]) if len(group) == 1 else f"{group[0]}-{group[-1]}"
        segments.append((group[0], group[-1], f"{league} {label}"))
    if mlb_year is not None:
        segments.append((mlb_year, mlb_year, f"MLB {mlb_year}"))
    return " → ".join(label for _, _, label in sorted(segments, key=lambda item: (item[0], item[1], item[2])))


def enrich_cross_asia(
    confirmed: pd.DataFrame,
    clean_rows: pd.DataFrame,
) -> pd.DataFrame:
    dataset_history: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    dataset_names: dict[str, dict[str, str]] = defaultdict(dict)
    for row in clean_rows.to_dict("records"):
        key = str(row.get("mlb_normalized_name", ""))
        league = str(row.get("source_league", ""))
        if not key or league not in {"NPB", "KBO"}:
            continue
        dataset_history[key][league].update(parse_years(row.get("asia_years", "")))
        dataset_names[key].setdefault(league, str(row.get("asia_name", "")))
    for row in confirmed.to_dict("records"):
        key = str(row.get("mlb_normalized_name", ""))
        league = str(row.get("source_league", ""))
        dataset_history[key][league].update(parse_years(row.get("asia_years", "")))
        dataset_names[key].setdefault(league, str(row.get("asia_name", "")))

    enriched: list[dict[str, object]] = []
    for row in confirmed.to_dict("records"):
        row = dict(row)
        key = str(row["mlb_normalized_name"])
        history = {league: set(years) for league, years in dataset_history.get(key, {}).items()}
        supplement = CROSS_ASIA_EXTERNAL_YEARS.get(key)
        supplement_url = ""
        supplement_note = ""
        if supplement:
            supplement_url = str(supplement.get("source_url", ""))
            supplement_note = str(supplement.get("note", ""))
            for league in ("NPB", "KBO"):
                history.setdefault(league, set()).update(supplement.get(league, set()))
        history = {league: years for league, years in history.items() if years}
        first_mlb_value = pd.to_numeric(pd.Series([row.get("first_mlb_year")]), errors="coerce").iloc[0]
        transfer_value = pd.to_numeric(pd.Series([row.get("transfer_to_mlb_org_year")]), errors="coerce").iloc[0]
        cutoff = int(first_mlb_value) if pd.notna(first_mlb_value) else (int(transfer_value) if pd.notna(transfer_value) else None)
        pre = {
            league: sorted(year for year in years if cutoff is None or year < cutoff)
            for league, years in history.items()
        }
        pre = {league: years for league, years in pre.items() if years}
        if pre:
            last_asia = max(max(years) for years in pre.values())
            latest_leagues = sorted(league for league, years in pre.items() if max(years) == last_asia)
            source_league = row["source_league"] if row["source_league"] in latest_leagues else latest_leagues[0]
        else:
            last_asia = row.get("last_npb_kbo_year_before_mlb", pd.NA)
            source_league = str(row["source_league"])
        cross = len(history) > 1
        pre_leagues = {league for league, years in history.items() if cutoff is not None and any(year < cutoff for year in years)}
        post_leagues = {league for league, years in history.items() if cutoff is not None and any(year > cutoff for year in years)}
        if cross and len(pre_leagues) > 1 and post_leagues:
            timing = "before_and_after_mlb"
        elif cross and len(pre_leagues) > 1:
            timing = "before_mlb"
        elif cross and post_leagues:
            timing = "after_mlb_only"
        elif cross:
            timing = "dual_asia_league_observation"
        else:
            timing = "single_asia_league"
        source_name = dataset_names.get(key, {}).get(source_league, str(row.get("player_name", "")))
        source_in_data = bool(
            pd.notna(last_asia)
            and int(last_asia) in dataset_history.get(key, {}).get(source_league, set())
        )
        row["cross_asia_transfer"] = cross
        row["cross_asia_timing"] = timing
        row["asia_leagues_observed"] = ";".join(sorted(history))
        row["all_asia_years_by_league"] = " | ".join(
            f"{league}:{year_ranges(years)}" for league, years in sorted(history.items())
        )
        row["asia_career_path"] = career_path(history, int(first_mlb_value) if pd.notna(first_mlb_value) else None)
        row["cross_asia_evidence_method"] = "integrated NPB/KBO data + external career supplement" if supplement else "integrated NPB/KBO data"
        row["cross_asia_evidence_url"] = supplement_url
        row["cross_asia_evidence_note"] = supplement_note
        row["last_asia_season_before_mlb"] = last_asia
        row["source_league_for_translation"] = source_league
        row["translation_source_player_name"] = source_name
        row["source_normalized_name_for_translation"] = norm_name(source_name)
        row["source_season_in_integrated_data"] = source_in_data
        row["last_npb_kbo_year"] = last_asia
        row["last_npb_kbo_year_before_mlb"] = last_asia
        if pd.notna(first_mlb_value) and pd.notna(last_asia):
            row["gap_years"] = int(first_mlb_value) - int(last_asia)
            row["transfer_class"] = "candidate_1_to_3_years" if 0 < row["gap_years"] <= 3 else "candidate_long_gap"
            if 0 < row["gap_years"] <= 3:
                reasons = [
                    part.strip() for part in str(row.get("manual_review_reason", "")).split(";")
                    if part.strip() and part.strip() != "gap exceeds 3 years"
                ]
                row["manual_review_reason"] = "; ".join(reasons)
                if row.get("external_status") == "BOTH" and not reasons:
                    row["confidence_tier"] = "external_confirmed"
        row["organization_transfer_gap_years"] = (
            int(transfer_value) - int(last_asia) if pd.notna(transfer_value) and pd.notna(last_asia) else pd.NA
        )
        enriched.append(row)
    result = pd.DataFrame(enriched)
    domestic_cross = result["mlb_normalized_name"].isin(CROSS_ASIA_DOMESTIC_KEYS)
    if domestic_cross.any():
        result.loc[domestic_cross, "player_origin_type"] = "domestic_developed"
        result.loc[domestic_cross, "is_foreign_import_via_asia"] = False
        result.loc[domestic_cross, "is_likely_foreign_import"] = False
        result.loc[domestic_cross, "origin_verification_method"] = "Verified birthplace + combined KBO/NPB chronology"
        result.loc[domestic_cross, "origin_verification_note"] = "Japan/Korea domestic development confirmed across the combined Asian-league career path."
    return result


def attach_meaningful_mlb_sample(
    confirmed: pd.DataFrame,
    mlb_players: dict[str, PlayerSummary],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in confirmed.to_dict("records"):
        row = dict(row)
        key = str(row["mlb_normalized_name"])
        summary = mlb_players.get(key)
        role = str(row.get("mlb_role", ""))
        metric = "IP" if role == "pitcher" else "PA"
        threshold = MEANINGFUL_IP_MIN if metric == "IP" else MEANINGFUL_PA_MIN
        values = summary.season_ip if summary is not None and metric == "IP" else (summary.season_pa if summary is not None else {})
        first_mlb_value = pd.to_numeric(pd.Series([row.get("first_mlb_year")]), errors="coerce").iloc[0]
        seasons = sorted(
            (year, value) for year, value in values.items()
            if pd.notna(first_mlb_value) and year >= int(first_mlb_value)
        )
        qualifying = [(year, value) for year, value in seasons if value >= threshold]
        row["mlb_sample_metric"] = metric
        row["meaningful_mlb_sample_threshold"] = threshold
        row["mlb_sample_by_season"] = ";".join(f"{year}:{value:.1f}" for year, value in seasons)
        row["has_meaningful_mlb_sample"] = bool(qualifying)
        row["first_meaningful_mlb_year"] = qualifying[0][0] if qualifying else pd.NA
        row["first_meaningful_mlb_sample_value"] = round(qualifying[0][1], 1) if qualifying else pd.NA
        row["mlb_target_season_for_translation"] = qualifying[0][0] if qualifying else pd.NA
        row["meaningful_mlb_sample_rule"] = f"batter PA >= {MEANINGFUL_PA_MIN}; pitcher IP >= {MEANINGFUL_IP_MIN:g} in at least one MLB season"
        origin = str(row.get("player_origin_type", "unknown"))
        row["translation_model_eligible"] = origin == "domestic_developed" and bool(qualifying)
        if origin == "foreign_import_via_asia":
            row["translation_model_exclusion_reason"] = "foreign_import_via_asia"
        elif origin == "unknown":
            row["translation_model_exclusion_reason"] = "origin_unknown"
        elif not qualifying:
            row["translation_model_exclusion_reason"] = "insufficient_mlb_sample"
        else:
            row["translation_model_exclusion_reason"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def consolidate_confirmed(confirmed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, group in confirmed.groupby("mlb_normalized_name", sort=False):
        candidates = group.copy()
        candidates["_source_match"] = candidates["source_league"].eq(candidates["source_league_for_translation"]).astype(int)
        candidates["_external"] = candidates["external_status"].eq("BOTH").astype(int)
        candidates = candidates.sort_values(["_source_match", "_external", "last_asia_season_before_mlb"], ascending=False)
        chosen = candidates.iloc[0].drop(labels=["_source_match", "_external"]).to_dict()
        chosen["consolidated_source_row_count"] = len(group)
        chosen["consolidated_source_leagues"] = ";".join(sorted(set(group["source_league"].astype(str))))
        rows.append(chosen)
    return pd.DataFrame(rows)


def external_comparison(
    catalog: pd.DataFrame,
    candidate_rows: pd.DataFrame,
    asia_players: dict[str, dict[str, PlayerSummary]],
    mlb_players: dict[str, PlayerSummary],
    classified_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    matched_external: set[tuple[str, str]] = set()
    for row in candidate_rows.to_dict("records"):
        if row["external_status"] != "BOTH":
            rows.append({
                "comparison_category": "OUR_ONLY",
                "source_league": row["source_league"],
                "player_name": row["player_name"],
                "our_classification": row["transfer_class"],
                "external_expected_mlb_appearance": pd.NA,
                "cause_or_review_note": row["manual_review_reason"] or "Exact full-name match; external list is not exhaustive for foreign imports/free agents.",
                "external_source_url": "",
            })
            continue
        ext_key = norm_name(row["external_player_name"])
        matched_external.add((row["source_league"], ext_key))
        rows.append({
            "comparison_category": "BOTH",
            "source_league": row["source_league"],
            "player_name": row["player_name"],
            "our_classification": row["transfer_class"],
            "external_expected_mlb_appearance": row["transfer_class"] != "signed_no_mlb_appearance",
            "cause_or_review_note": (
                "Verified MLB-organization transfer; no MLB regular-season appearance through the integrated 2025 data."
                if row["transfer_class"] == "signed_no_mlb_appearance"
                else "Present in integrated cross-league match and curated external reference."
            ),
            "external_source_url": row["external_source_url"],
        })

    for ext in catalog.to_dict("records"):
        identity = (str(ext["source_league"]), str(ext["external_key"]))
        if identity in matched_external:
            continue
        league = str(ext["source_league"])
        external_name = str(ext["external_player_name"])
        possible_asia_keys = {norm_name(external_name)}
        possible_asia_keys.update({akey for (src, akey), mkey in ALIASES.items() if src == league and mkey == norm_name(external_name)})
        asia_present = any(key in asia_players[league] for key in possible_asia_keys)
        mlb_keys = {norm_name(external_name)}
        mlb_keys.update({mkey for (src, _), mkey in ALIASES.items() if src == league and mkey == norm_name(external_name)})
        mlb_present = any(key in mlb_players for key in mlb_keys)
        related = pd.DataFrame()
        if classified_rows is not None and not classified_rows.empty:
            related = classified_rows[
                classified_rows["source_league"].eq(league)
                & classified_rows["external_player_name"].map(norm_name).eq(str(ext["external_key"]))
            ]
        if not related.empty and related["transfer_class"].eq("reverse_or_dual_career").any():
            cause = "Matched, but observed/external-corrected chronology places the case in reverse_or_dual_career.csv."
        elif not related.empty and related["confidence_tier"].eq("excluded_homonym").any():
            cause = "Matched name was removed by the role/age homonym rule; see homonym_excluded.csv."
        elif not bool(ext["external_expected_mlb_appearance"]):
            cause = "External list records posting/minor-league path, but no MLB appearance was expected through 2025."
        elif not asia_present:
            cause = "Source-league batting/pitching season is absent under the external-name/known-alias keys."
        elif not mlb_present:
            cause = "MLB season is absent under the external-name/known-alias keys in the integrated dataset."
        else:
            cause = "Both names exist, but chronology or identity rules did not produce a candidate; inspect manually."
        rows.append({
            "comparison_category": "EXTERNAL_ONLY",
            "source_league": league,
            "player_name": external_name,
            "our_classification": "not_matched",
            "external_expected_mlb_appearance": ext["external_expected_mlb_appearance"],
            "cause_or_review_note": cause,
            "external_source_url": ext["external_source_url"],
        })
    return pd.DataFrame(rows).sort_values(["comparison_category", "source_league", "player_name"]).reset_index(drop=True)


def season_map(confirmed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in confirmed.to_dict("records"):
        years = [int(value) for value in str(row["mlb_years_after_transition"]).split(";") if value]
        for year in years:
            rows.append({
                "player_name": row["player_name"],
                "source_league": row["source_league"],
                "source_league_for_translation": row["source_league_for_translation"],
                "last_npb_kbo_year_before_mlb": row["last_npb_kbo_year_before_mlb"],
                "first_mlb_year": row["first_mlb_year"],
                "mlb_season": year,
                "years_since_transition": year - int(row["first_mlb_year"]),
                "gap_years": row["gap_years"],
                "returned_to_asia": row["returned_to_asia"],
                "confidence_tier": row["confidence_tier"],
                "birth_country": row["birth_country"],
                "is_japanese_born": row["is_japanese_born"],
                "is_korean_born": row["is_korean_born"],
                "player_origin_type": row["player_origin_type"],
                "cross_asia_transfer": row["cross_asia_transfer"],
                "has_meaningful_mlb_sample": row["has_meaningful_mlb_sample"],
                "translation_model_eligible": row["translation_model_eligible"],
                "origin_source_url": row["origin_source_url"],
            })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    npb, npb_inventory = load_league("NPB")
    kbo, kbo_inventory = load_league("KBO")
    mlb, mlb_inventory = load_league("MLB")
    catalog = build_external_catalog()
    ext_lookup = external_lookup(catalog)
    rows = pair_players(npb, mlb, "NPB", ext_lookup) + pair_players(kbo, mlb, "KBO", ext_lookup)
    all_rows = pd.DataFrame(rows)

    homonym = all_rows[all_rows["confidence_tier"].eq("excluded_homonym")].copy()
    clean = all_rows[~all_rows["confidence_tier"].eq("excluded_homonym")].copy()
    reverse = clean[clean["transfer_class"].eq("reverse_or_dual_career")].copy()
    candidates = clean[clean["transfer_class"].isin(["candidate_1_to_3_years", "candidate_long_gap"])].copy()
    for column in ("transfer_to_mlb_org_year", "transfer_to_mlb_org", "transfer_verification_url"):
        candidates[column] = pd.NA if column.endswith("year") else ""
    contract_rows = pd.DataFrame(contract_only_rows({"NPB": npb, "KBO": kbo}))
    candidates = pd.concat([candidates, contract_rows], ignore_index=True, sort=False)
    candidates = attach_origin_columns(candidates)
    candidates = enrich_cross_asia(candidates, clean)
    candidates = attach_meaningful_mlb_sample(candidates, mlb)
    confirmed = consolidate_confirmed(candidates)

    missing_source = ~confirmed["source_season_in_integrated_data"].fillna(False).astype(bool)
    if missing_source.any():
        confirmed.loc[missing_source, "manual_review_reason"] = confirmed.loc[missing_source, "manual_review_reason"].map(
            lambda value: append_manual_reason(value, "translation-source season verified externally but raw integrated source row is missing")
        )
    origin_unknown = confirmed["player_origin_type"].eq("unknown")
    if origin_unknown.any():
        confirmed.loc[origin_unknown, "manual_review_reason"] = confirmed.loc[origin_unknown, "manual_review_reason"].map(
            lambda value: append_manual_reason(value, "player origin unresolved")
        )
    manual = confirmed[
        confirmed["confidence_tier"].eq("manual_review") | origin_unknown | missing_source
    ].copy()
    insufficient = confirmed[~confirmed["has_meaningful_mlb_sample"].fillna(False).astype(bool)].copy()
    training = confirmed[confirmed["translation_model_eligible"].fillna(False).astype(bool)].copy()
    cross_asia = confirmed[confirmed["cross_asia_transfer"].fillna(False).astype(bool)].copy()

    order = ["source_league_for_translation", "first_mlb_year", "player_name"]
    confirmed = confirmed.sort_values(order, na_position="last").reset_index(drop=True)
    training = training.sort_values(order, na_position="last").reset_index(drop=True)
    insufficient = insufficient.sort_values(order, na_position="last").reset_index(drop=True)
    cross_asia = cross_asia.sort_values(["cross_asia_timing", "player_name"]).reset_index(drop=True)
    reverse = reverse.sort_values(["source_league", "first_mlb_year", "player_name"]).reset_index(drop=True)
    homonym = homonym.sort_values(["source_league", "first_mlb_year", "player_name"]).reset_index(drop=True)
    manual = manual.sort_values(order, na_position="last").reset_index(drop=True)
    mapping = season_map(confirmed)
    # External cross-check is against the Asia->MLB candidate list, not the
    # much larger reverse/dual-career inventory.
    comparison = external_comparison(catalog, confirmed, {"NPB": npb, "KBO": kbo}, mlb, all_rows)

    cross_export_columns = [
        "player_name", "mlb_normalized_name", "player_origin_type", "source_league",
        "cross_asia_transfer", "cross_asia_timing", "asia_career_path",
        "all_asia_years_by_league", "last_asia_season_before_mlb",
        "source_league_for_translation", "translation_source_player_name",
        "source_normalized_name_for_translation", "source_season_in_integrated_data",
        "first_mlb_year", "first_meaningful_mlb_year", "has_meaningful_mlb_sample",
        "translation_model_eligible", "cross_asia_evidence_method",
        "cross_asia_evidence_url", "cross_asia_evidence_note",
    ]
    insufficient_export_columns = [
        "player_name", "mlb_normalized_name", "player_origin_type",
        "source_league_for_translation", "last_asia_season_before_mlb",
        "first_mlb_year", "transfer_to_mlb_org_year", "transfer_to_mlb_org",
        "mlb_role", "mlb_sample_metric", "meaningful_mlb_sample_threshold",
        "mlb_sample_by_season", "has_meaningful_mlb_sample",
        "translation_model_exclusion_reason", "cross_asia_transfer",
        "external_source_url",
    ]
    training_export_columns = [
        "player_name", "mlb_normalized_name", "player_origin_type",
        "cross_asia_transfer", "asia_career_path", "source_league_for_translation",
        "translation_source_player_name", "source_normalized_name_for_translation",
        "last_asia_season_before_mlb", "source_season_in_integrated_data",
        "first_mlb_year", "first_meaningful_mlb_year",
        "mlb_target_season_for_translation", "mlb_role", "mlb_sample_metric",
        "meaningful_mlb_sample_threshold", "first_meaningful_mlb_sample_value",
        "mlb_sample_by_season", "has_meaningful_mlb_sample",
        "translation_model_eligible", "origin_source_url", "external_source_url",
    ]

    file_map = {
        "npb_kbo_to_mlb_confirmed.csv": confirmed,
        "insufficient_mlb_sample.csv": insufficient[insufficient_export_columns],
        "translation_model_training_pairs.csv": training[training_export_columns],
        "cross_asia_transfer_players.csv": cross_asia[cross_export_columns],
        "reverse_or_dual_career.csv": reverse,
        "homonym_excluded.csv": homonym,
        "needs_manual_review.csv": manual,
        "npb_kbo_to_mlb_season_mapping.csv": mapping,
        "external_source_comparison.csv": comparison,
        "external_reference_catalog.csv": catalog,
    }
    for filename, frame in file_map.items():
        frame.to_csv(OUT / filename, index=False, encoding="utf-8-sig")

    spot_rows = []
    for name in SPOT_CHECK_NAMES:
        key = norm_name(name)
        found = confirmed[(confirmed["mlb_normalized_name"].eq(key)) | (confirmed["normalized_name"].eq(key))]
        if found.empty:
            spot_rows.append({
                "requested_player": name,
                "found": False,
                "source_league": "",
                "last_asia_year": pd.NA,
                "first_mlb_year": pd.NA,
                "gap_years": pd.NA,
                "external_status": "",
                "verification_url": "",
                "verification_note": "Not found in confirmed output; inspect aliases/source coverage.",
            })
        else:
            row = found.iloc[0]
            spot_rows.append({
                "requested_player": name,
                "found": True,
                "source_league": row["source_league"],
                "last_asia_year": row["last_npb_kbo_year_before_mlb"],
                "first_mlb_year": row["first_mlb_year"],
                "gap_years": row["gap_years"],
                "external_status": row["external_status"],
                "verification_url": row["external_source_url"],
                "verification_note": f"{row['asia_name']} -> {row['mlb_name']} ({row['match_method']})",
            })
    spot = pd.DataFrame(spot_rows)
    spot.to_csv(OUT / "spot_check_10_players.csv", index=False, encoding="utf-8-sig")

    origin_validation_rows = []
    for name in ORIGIN_VALIDATION_NAMES:
        key = norm_name(name)
        found = confirmed[(confirmed["mlb_normalized_name"].eq(key)) | (confirmed["normalized_name"].eq(key))]
        if found.empty and key == "timo perez":
            found = confirmed[confirmed["player_name"].map(norm_name).eq(key)]
        if found.empty:
            origin_validation_rows.append({
                "requested_player": name,
                "found": False,
                "source_league": "",
                "birth_country": "",
                "is_japanese_born": pd.NA,
                "is_korean_born": pd.NA,
                "player_origin_type": "unknown",
                "expected_origin_type": "",
                "validation_passed": False,
                "origin_source_url": "",
                "validation_note": "Player not found in confirmed output.",
            })
            continue
        row = found.iloc[0]
        expected = "foreign_import_via_asia" if name in {
            "Alfonso Soriano", "Timo Perez", "Robinson Checo", "Andy Abad", "Eric Knott",
            "Merrill Kelly", "Mike Cervenak",
        } else "domestic_developed"
        origin_validation_rows.append({
            "requested_player": name,
            "found": True,
            "source_league": row["source_league"],
            "birth_country": row["birth_country"],
            "is_japanese_born": row["is_japanese_born"],
            "is_korean_born": row["is_korean_born"],
            "player_origin_type": row["player_origin_type"],
            "expected_origin_type": expected,
            "validation_passed": row["player_origin_type"] == expected,
            "origin_source_url": row["origin_source_url"],
            "validation_note": row["origin_verification_note"],
        })
    origin_validation = pd.DataFrame(origin_validation_rows)
    origin_validation.to_csv(OUT / "origin_validation_checks.csv", index=False, encoding="utf-8-sig")

    def confirmed_player(name: str) -> pd.Series | None:
        found = confirmed[confirmed["mlb_normalized_name"].eq(norm_name(name))]
        return None if found.empty else found.iloc[0]

    validation_rows: list[dict[str, object]] = []
    for name, expected_last in (("Chang-Yong Lim", 2012), ("Seunghwan Oh", 2015)):
        row = confirmed_player(name)
        passed = bool(
            row is not None
            and bool(row["cross_asia_transfer"])
            and row["source_league_for_translation"] == "NPB"
            and int(row["last_asia_season_before_mlb"]) == expected_last
        )
        validation_rows.append({
            "check_id": f"cross_asia_{norm_name(name).replace(' ', '_')}",
            "passed": passed,
            "observed": "not found" if row is None else f"cross={row['cross_asia_transfer']}; source={row['source_league_for_translation']}; last={row['last_asia_season_before_mlb']}",
            "expected": f"cross=True; source=NPB; last={expected_last}",
            "details": "Required named-player chronology validation.",
        })
    go = confirmed_player("Woo-Suk Go")
    go_passed = bool(go is not None and not bool(go["has_meaningful_mlb_sample"]))
    validation_rows.append({
        "check_id": "woo_suk_go_insufficient_sample",
        "passed": go_passed,
        "observed": "not found" if go is None else f"meaningful={go['has_meaningful_mlb_sample']}; first_mlb={go['first_mlb_year']}",
        "expected": "meaningful=False; first_mlb blank",
        "details": "Verified Padres signing retained without inventing an MLB appearance.",
    })
    training_rule_passed = bool(
        training["player_origin_type"].eq("domestic_developed").all()
        and training["has_meaningful_mlb_sample"].fillna(False).astype(bool).all()
        and training["mlb_normalized_name"].is_unique
    )
    validation_rows.append({
        "check_id": "translation_training_selection_rule",
        "passed": training_rule_passed,
        "observed": f"rows={len(training)}; unique_players={training['mlb_normalized_name'].nunique()}",
        "expected": "all domestic_developed; all meaningful MLB sample; unique players",
        "details": "Cross-Asia rows use source_league_for_translation and last_asia_season_before_mlb.",
    })
    validation_rows.append({
        "check_id": "cross_asia_list_nonempty",
        "passed": len(cross_asia) > 0,
        "observed": f"rows={len(cross_asia)}",
        "expected": "at least Chang-Yong Lim and Seunghwan Oh",
        "details": "; ".join(cross_asia["player_name"].astype(str).tolist()),
    })
    validations = pd.DataFrame(validation_rows)
    validations.to_csv(OUT / "pattern_validation_checks.csv", index=False, encoding="utf-8-sig")

    exclusion_summary = pd.DataFrame([
        {"stage_or_reason": "existing_confirmed_rows_baseline", "count": 114, "note": "Prior output row count; included one duplicate player-source row."},
        {"stage_or_reason": "existing_unique_players_after_consolidation", "count": 113, "note": "Cedrick Bowers duplicate NPB/KBO source rows consolidated."},
        {"stage_or_reason": "verified_transfers_without_mlb_appearance_added", "count": len(contract_rows), "note": "Retained in confirmed; all have meaningful-sample=False."},
        {"stage_or_reason": "final_confirmed_unique_players", "count": len(confirmed), "note": "One row per MLB-normalized player identity."},
        {"stage_or_reason": "excluded_foreign_import_via_asia", "count": int(confirmed["player_origin_type"].eq("foreign_import_via_asia").sum()), "note": "Primary exclusion reason, regardless of MLB sample size."},
        {"stage_or_reason": "excluded_insufficient_mlb_sample_among_domestic", "count": int((confirmed["player_origin_type"].eq("domestic_developed") & ~confirmed["has_meaningful_mlb_sample"].fillna(False).astype(bool)).sum()), "note": f"No season with PA>={MEANINGFUL_PA_MIN} or IP>={MEANINGFUL_IP_MIN:g}, role-specific."},
        {"stage_or_reason": "translation_model_training_pairs", "count": len(training), "note": "Domestic-developed and meaningful MLB sample."},
    ])
    exclusion_summary.to_csv(OUT / "training_selection_summary.csv", index=False, encoding="utf-8-sig")

    confirmed_counts = confirmed.groupby("source_league_for_translation").size().to_dict()
    scale = {
        "NPB": {"actual": int(confirmed_counts.get("NPB", 0)), "benchmark": 65},
        "KBO": {"actual": int(confirmed_counts.get("KBO", 0)), "benchmark": 28},
    }
    for league, value in scale.items():
        value["ratio_to_benchmark"] = round(value["actual"] / value["benchmark"], 3)
        value["twofold_alert"] = bool(value["ratio_to_benchmark"] >= 2 or value["ratio_to_benchmark"] <= 0.5)

    summary = {
        "generated_on": "2026-08-07",
        "input_inventory": [npb_inventory, kbo_inventory, mlb_inventory],
        "matched_pairs_total": int(len(all_rows)),
        "confirmed_candidates": int(len(confirmed)),
        "confirmed_unique_players": int(confirmed["mlb_normalized_name"].nunique()),
        "confirmed_by_league": {key: int(value) for key, value in confirmed_counts.items()},
        "confidence_counts": {key: int(value) for key, value in confirmed["confidence_tier"].value_counts().items()},
        "reverse_or_dual": int(len(reverse)),
        "homonym_excluded": int(len(homonym)),
        "needs_manual_review": int(len(manual)),
        "returned_to_asia": int(confirmed["returned_to_asia"].fillna(False).astype(bool).sum()),
        "likely_foreign_import_true": int(confirmed["is_likely_foreign_import"].fillna(False).astype(bool).sum()),
        "foreign_import_flag_unknown": int(confirmed["is_likely_foreign_import"].isna().sum()),
        "origin_counts": {
            league: {key: int(value) for key, value in group["player_origin_type"].value_counts().items()}
            for league, group in confirmed.groupby("source_league_for_translation")
        },
        "origin_unknown": int(confirmed["player_origin_type"].eq("unknown").sum()),
        "origin_validation_passed": int(origin_validation["validation_passed"].sum()),
        "origin_validation_total": int(len(origin_validation)),
        "cross_asia_transfer_count": int(len(cross_asia)),
        "cross_asia_transfer_players": cross_asia["player_name"].astype(str).tolist(),
        "insufficient_mlb_sample_count": int(len(insufficient)),
        "insufficient_mlb_sample_players": insufficient["player_name"].astype(str).tolist(),
        "translation_model_training_pairs": int(len(training)),
        "translation_source_rows_missing": int((~confirmed["source_season_in_integrated_data"].fillna(False).astype(bool)).sum()),
        "pattern_validations_passed": int(validations["passed"].fillna(False).astype(bool).sum()),
        "pattern_validations_total": int(len(validations)),
        "all_required_pattern_validations_passed": bool(validations["passed"].fillna(False).astype(bool).all()),
        "external_comparison_counts": {key: int(value) for key, value in comparison["comparison_category"].value_counts().items()},
        "spot_checks_found": int(spot["found"].sum()),
        "scale_check": scale,
    }
    (OUT / "summary_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
