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
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT=_config.ROOT / "raw_extract" / "dataset"
OUT = Path(__file__).resolve().parent
YEAR_RE = re.compile(r"(19|20)\d{2}")


def family_for(path: Path) -> str:
    rel = path.relative_to(ROOT)
    return "/".join(rel.parts[:2])


def read_csv(path: Path):
    raw = path.read_bytes()
    encoding = "utf-8-sig"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp932"
        text = raw.decode(encoding)
    rows = list(csv.reader(text.splitlines()))
    return raw, encoding, rows


records = []
family_columns: dict[str, Counter] = defaultdict(Counter)
family_years: dict[str, list[int]] = defaultdict(list)
family_rows: Counter = Counter()
family_names: dict[str, set[str]] = defaultdict(set)
family_ids: dict[str, Counter] = defaultdict(Counter)
hashes: dict[str, list[str]] = defaultdict(list)

for path in sorted(ROOT.rglob("*.csv")):
    rel = path.relative_to(ROOT).as_posix()
    fam = family_for(path)
    try:
        raw, encoding, rows = read_csv(path)
        header = rows[0] if rows else []
        data = rows[1:] if rows else []
        malformed = sum(len(r) != len(header) for r in data)
        blank_rows = sum(not any(c.strip() for c in r) for r in data)
        duplicate_rows = len(data) - len({tuple(r) for r in data})
        year_match = YEAR_RE.search(path.stem)
        year = int(year_match.group()) if year_match else None
        if year:
            family_years[fam].append(year)
        family_rows[fam] += len(data)
        family_columns[fam][tuple(header)] += 1
        name_col = next((c for c in ("NameASCII", "Name", "Player", "player_name") if c in header), None)
        if name_col:
            idx = header.index(name_col)
            family_names[fam].update(r[idx].strip() for r in data if len(r) > idx and r[idx].strip())
        for id_col in ("MLBAMID", "PlayerId", "player_id", "ID"):
            if id_col in header:
                idx = header.index(id_col)
                nonblank = sum(len(r) > idx and bool(r[idx].strip()) for r in data)
                family_ids[fam][id_col] += nonblank
        sha = hashlib.sha256(raw).hexdigest()
        hashes[sha].append(rel)
        records.append(
            {
                "path": rel,
                "family": fam,
                "year": year,
                "encoding": encoding,
                "rows": len(data),
                "columns": len(header),
                "header": "|".join(header),
                "malformed_rows": malformed,
                "blank_rows": blank_rows,
                "duplicate_rows": duplicate_rows,
                "size_bytes": len(raw),
                "sha256": sha,
                "error": "",
            }
        )
    except Exception as exc:
        records.append(
            {
                "path": rel,
                "family": fam,
                "year": None,
                "encoding": "",
                "rows": None,
                "columns": None,
                "header": "",
                "malformed_rows": None,
                "blank_rows": None,
                "duplicate_rows": None,
                "size_bytes": path.stat().st_size,
                "sha256": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

summary = []
for fam in sorted(family_rows):
    years = family_years[fam]
    summary.append(
        {
            "family": fam,
            "files": sum(r["family"] == fam for r in records),
            "rows": family_rows[fam],
            "year_min": min(years) if years else None,
            "year_max": max(years) if years else None,
            "distinct_years": len(set(years)),
            "schema_variants": len(family_columns[fam]),
            "unique_names": len(family_names[fam]),
            "id_nonblank_counts": dict(family_ids[fam]),
        }
    )

duplicate_file_groups = [paths for paths in hashes.values() if len(paths) > 1]
quality = {
    "csv_files": len(records),
    "total_rows": sum(r["rows"] or 0 for r in records),
    "read_errors": [r for r in records if r["error"]],
    "files_with_malformed_rows": [r for r in records if r["malformed_rows"]],
    "files_with_blank_rows": [r for r in records if r["blank_rows"]],
    "files_with_duplicate_rows": [r for r in records if r["duplicate_rows"]],
    "exact_duplicate_file_groups": duplicate_file_groups,
    "families": summary,
    "schema_variants": {
        fam: [
            {"files": count, "columns": list(cols)}
            for cols, count in schemas.most_common()
        ]
        for fam, schemas in sorted(family_columns.items())
    },
}

with (OUT / "dataset_file_profile.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

(OUT / "dataset_quality_summary.json").write_text(
    json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(quality, ensure_ascii=False, indent=2))
