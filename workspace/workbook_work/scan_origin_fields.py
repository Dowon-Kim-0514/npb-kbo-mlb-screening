
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import re
import pandas as pd

roots = [
    Path("external_input /Stats/2026 summer/project/Baseball _Data/claude/dataset/NPB"),
    Path("external_input /Stats/2026 summer/project/Baseball _Data/claude/dataset/KBO"),
]
pattern = re.compile(r"birth|country|nation|국적|출생|출신", re.I)
rows = []
for root in roots:
    for path in root.rglob("*.csv"):
        try:
            columns = pd.read_csv(path, nrows=0).columns.tolist()
        except Exception:
            continue
        matched = [column for column in columns if pattern.search(str(column))]
        if matched:
            rows.append((str(path), matched))
for path, columns in rows:
    print(path, columns)
print("matched_files", len(rows))
