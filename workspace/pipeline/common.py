from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import html
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


CFIP_ANCHORS = {
    2011: 3.025,
    2019: 3.214,
    2023: 3.255,
    2024: 3.166,
    2025: 3.135,
}

IDENTITY_COLUMNS = {
    "name",
    "nameascii",
    "player",
    "last_name, first_name",
    "team",
    "age",
    "playerid",
    "player_id",
    "mlbamid",
    "season",
    "year",
    "rank",
    "t",
    "#",
}


def read_csv(path: Path, **kwargs: object) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp932", "shift_jis"):
        try:
            return pd.read_csv(path, encoding=encoding, low_memory=False, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"Unable to read {path}: {last_error}")


def clean_player_name(value: object) -> str | pd.NA:
    if value is None or pd.isna(value):
        return pd.NA
    text = html.unescape(str(value)).strip()
    text = re.sub(r"<[^>]+>", "", text).strip()
    return text or pd.NA


def _reorder_comma_name(text: str) -> str:
    if "," not in text:
        return text
    last, first = text.split(",", 1)
    return f"{first.strip()} {last.strip()}".strip()


def norm_name(value: object, loose: bool = False) -> str:
    cleaned = clean_player_name(value)
    if cleaned is pd.NA or pd.isna(cleaned):
        return ""
    text = _reorder_comma_name(str(cleaned))
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if loose:
        tokens = []
        for token in text.split():
            token = re.sub(r"ou", "o", token)
            token = re.sub(r"oh", "o", token)
            token = re.sub(r"oo", "o", token)
            token = re.sub(r"([aeiou])\1+", r"\1", token)
            tokens.append(token)
        text = " ".join(tokens)
    return text


def first_existing(frame: pd.DataFrame, names: Sequence[str]) -> str | None:
    by_lower = {str(column).lower(): str(column) for column in frame.columns}
    for name in names:
        if name in frame.columns:
            return name
        if name.lower() in by_lower:
            return by_lower[name.lower()]
    return None


def numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip()
    text = text.str.replace(",", "", regex=False)
    text = text.str.replace("$", "", regex=False)
    text = text.replace({"": pd.NA, "-": pd.NA, "--": pd.NA, "NA": pd.NA})
    return pd.to_numeric(text, errors="coerce")


def rate(series: pd.Series) -> pd.Series:
    text = series.astype("string")
    had_percent = text.str.contains("%", regex=False, na=False)
    values = numeric(text.str.replace("%", "", regex=False))
    values = values.where(~had_percent, values / 100.0)
    finite = values.dropna().abs()
    if not finite.empty and finite.quantile(0.90) > 1.5:
        values = values / 100.0
    return values


def baseball_innings_to_outs(value: object) -> float:
    if value is None or pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    if " " in text and "/" in text:
        whole, fraction = text.split(None, 1)
        numerator, denominator = fraction.split("/", 1)
        return float(whole) * 3.0 + float(numerator) * 3.0 / float(denominator)
    try:
        number = float(text)
    except ValueError:
        return np.nan
    whole = int(number)
    decimal = round(number - whole, 6)
    if abs(decimal - 0.1) < 1e-5:
        return float(whole * 3 + 1)
    if abs(decimal - 0.2) < 1e-5:
        return float(whole * 3 + 2)
    return number * 3.0


def innings_series(series: pd.Series) -> pd.Series:
    return series.map(baseball_innings_to_outs).astype(float) / 3.0


def coalesce(*series: pd.Series) -> pd.Series:
    if not series:
        raise ValueError("coalesce requires at least one series")
    result = series[0].copy()
    for candidate in series[1:]:
        result = result.combine_first(candidate)
    return result


def cfip_for_year(year: int) -> float:
    years = np.array(sorted(CFIP_ANCHORS), dtype=float)
    values = np.array([CFIP_ANCHORS[int(item)] for item in years], dtype=float)
    return float(np.interp(year, years, values))


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    numerator = numeric(numerator)
    denominator = numeric(denominator)
    return numerator.div(denominator.where(denominator.ne(0)))


def canonical_position(value: object) -> str | pd.NA:
    if value is None or pd.isna(value):
        return pd.NA
    text = str(value).upper().strip()
    if not text:
        return pd.NA
    text = re.split(r"[,/\-]", text)[0].strip()
    aliases = {
        "LEFT FIELD": "LF",
        "RIGHT FIELD": "RF",
        "CENTER FIELD": "CF",
        "CATCHER": "C",
        "FIRST BASE": "1B",
        "SECOND BASE": "2B",
        "THIRD BASE": "3B",
        "SHORTSTOP": "SS",
        "DESIGNATED HITTER": "DH",
        "OUTFIELD": "OF",
        "PITCHER": "P",
    }
    return aliases.get(text, text)


def tier_position(value: object) -> str | pd.NA:
    position = canonical_position(value)
    if position is pd.NA or pd.isna(position):
        return pd.NA
    if position in {"LF", "RF", "OF"}:
        return "COF"
    if position in {"C", "1B", "2B", "3B", "SS", "CF", "DH"}:
        return str(position)
    return pd.NA


def unique_join(values: Iterable[object]) -> str | pd.NA:
    cleaned = []
    for value in values:
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text and text not in cleaned:
            cleaned.append(text)
    return "/".join(cleaned) if cleaned else pd.NA


def stable_first(series: pd.Series) -> object:
    nonblank = series.dropna()
    if nonblank.empty:
        return pd.NA
    for value in nonblank:
        if str(value).strip():
            return value
    return pd.NA


def make_unique_columns(columns: Iterable[object]) -> list[str]:
    counts: dict[str, int] = {}
    output: list[str] = []
    for raw in columns:
        column = str(raw).strip()
        key = column.lower()
        count = counts.get(key, 0)
        counts[key] = count + 1
        output.append(column if count == 0 else f"{column}__dup{count}")
    return output


def reorder_identity_columns(frame: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "player_name",
        "team",
        "age",
        "position",
        "season",
        "league",
        "player_id",
        "PlayerId",
        "MLBAMID",
    ]
    front = [column for column in preferred if column in frame.columns]
    rest = [column for column in frame.columns if column not in front]
    return frame.loc[:, front + rest]


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")

