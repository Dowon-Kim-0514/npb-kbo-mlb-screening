from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


YEAR_RE = re.compile(r"(?:19|20)\d{2}")


def read_header(path: Path) -> tuple[str, list[str], int]:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            frame = pd.read_csv(path, encoding=encoding, nrows=0)
            with path.open("r", encoding=encoding, errors="strict") as handle:
                rows = max(sum(1 for _ in handle) - 1, 0)
            return encoding, list(frame.columns), rows
        except Exception as exc:  # pragma: no cover - diagnostics only
            last_error = exc
    raise RuntimeError(f"Could not read {path}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("analysis_work/current_source_inventory.json"))
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    families: dict[str, dict[str, object]] = defaultdict(
        lambda: {
            "files": 0,
            "rows": 0,
            "years": [],
            "encodings": Counter(),
            "schemas": Counter(),
            "examples": [],
        }
    )
    errors: list[dict[str, str]] = []

    for path in sorted(root.rglob("*.csv")):
        rel = path.relative_to(root)
        family = "/".join(rel.parts[:-1])
        info = families[family]
        info["files"] = int(info["files"]) + 1
        if len(info["examples"]) < 3:
            info["examples"].append(path.name)
        match = YEAR_RE.search(path.name)
        if match:
            info["years"].append(int(match.group()))
        try:
            encoding, columns, rows = read_header(path)
            info["rows"] = int(info["rows"]) + rows
            info["encodings"][encoding] += 1
            info["schemas"][tuple(columns)] += 1
        except Exception as exc:
            errors.append({"path": rel.as_posix(), "error": f"{type(exc).__name__}: {exc}"})

    rendered: dict[str, object] = {}
    for family, info in sorted(families.items()):
        years = info.pop("years")
        schemas = info.pop("schemas")
        encodings = info.pop("encodings")
        rendered[family] = {
            **info,
            "year_min": min(years) if years else None,
            "year_max": max(years) if years else None,
            "distinct_years": len(set(years)),
            "encodings": dict(encodings),
            "schema_variants": [
                {"files": count, "columns": list(columns)}
                for columns, count in schemas.most_common()
            ],
        }

    payload = {
        "dataset_root": str(root),
        "csv_files": sum(v["files"] for v in rendered.values()),
        "total_rows": sum(v["rows"] for v in rendered.values()),
        "read_errors": errors,
        "families": rendered,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "csv_files": payload["csv_files"],
        "total_rows": payload["total_rows"],
        "read_errors": len(errors),
        "families": {
            key: {
                "files": value["files"],
                "rows": value["rows"],
                "years": [value["year_min"], value["year_max"]],
                "schema_variants": len(value["schema_variants"]),
            }
            for key, value in rendered.items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
