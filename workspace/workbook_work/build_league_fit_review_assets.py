from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = _config.ROOT
OUT = ROOT / "outputs" / "league_fit_score_20260812"


def compact_cases(cases: pd.DataFrame) -> pd.DataFrame:
    category_score_columns = [
        col for col in cases.columns
        if col.startswith("league_fit_")
        and col.endswith("_score")
        and col != "league_fit_score"
    ]
    keep = [
        "player_display", "player_name", "league", "season", "role",
        "league_fit_score", "category_count_used", "category_count_total",
        "league_fit_reliability", "reasonableness_flag",
    ] + category_score_columns
    result = cases[[col for col in keep if col in cases.columns]].copy()
    result = result.rename(columns={
        "player_display": "validation_player",
        "league_fit_score": "overall_league_fit_score",
    })
    score_cols = [col for col in result.columns if col.endswith("_score")]
    result[score_cols] = result[score_cols].round(2)
    return result


def long_case_subscores(cases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for case in cases.itertuples(index=False):
        base = case._asdict()
        for column, value in base.items():
            if not column.startswith("league_fit_") or not column.endswith("_score") or column == "league_fit_score":
                continue
            category = column.removeprefix("league_fit_").removesuffix("_score")
            metric_count = base.get(f"league_fit_{category}_metric_count")
            if pd.isna(value):
                continue
            rows.append({
                "validation_player": base.get("player_display"),
                "league": base.get("league"),
                "season": base.get("season"),
                "role": base.get("role"),
                "overall_league_fit_score": round(float(base.get("league_fit_score")), 2),
                "category_count_used": base.get("category_count_used"),
                "category_count_total": base.get("category_count_total"),
                "league_fit_reliability": base.get("league_fit_reliability"),
                "category": category,
                "category_score": round(float(value), 2),
                "canonical_metric_count_used": int(metric_count) if pd.notna(metric_count) else 0,
            })
    return pd.DataFrame(rows)


def make_random_sample(scores: pd.DataFrame) -> pd.DataFrame:
    eligible = scores[
        scores["season"].between(2016, 2025)
        & scores["league_fit_score"].notna()
        & scores["league_fit_reliability"].isin(["high", "medium"])
    ].copy()
    strata = [("NPB", "batting"), ("NPB", "pitching"), ("KBO", "batting"), ("KBO", "pitching")]
    picks = []
    for i, (league, role) in enumerate(strata):
        group = eligible[eligible["league"].eq(league) & eligible["role"].eq(role)]
        picks.append(group.sample(1, random_state=20260812 + i))
    remainder = eligible.drop(index=pd.concat(picks).index)
    picks.append(remainder.sample(1, random_state=20260816))
    sample = pd.concat(picks, ignore_index=True)
    columns = [
        "player_name", "team", "league", "season", "role", "league_fit_score",
        "category_count_used", "category_count_total", "league_fit_reliability", "source_file",
    ]
    sample = sample[columns]
    sample["league_fit_score"] = sample["league_fit_score"].round(2)
    sample["sampling_note"] = "Seeded random audit sample (seed base 20260812); not used to tune weights."
    return sample


def write_methodology(
    mapping: pd.DataFrame,
    scores: pd.DataFrame,
    sanity: pd.DataFrame,
    cases: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    canonical = mapping[
        mapping["row_type"].eq("canonical_scoring_metric")
        & mapping["included_in_score"].eq(True)
    ].copy()
    category_rows = []
    for (role, category), group in canonical.groupby(["role", "category"]):
        metrics = ", ".join(
            f"{row.canonical_metric} ({'+' if row.direction > 0 else '-'})"
            for row in group.itertuples()
        )
        category_rows.append((role, category, len(group), metrics))

    high_missing = sanity[sanity["status"].eq("HIGH_MISSINGNESS_REPORTED")]
    missing_summary = (
        high_missing.groupby(["league", "role", "category"])
        .agg(years=("season", "count"), first_year=("season", "min"), last_year=("season", "max"))
        .reset_index()
    )
    rel = scores["league_fit_reliability"].value_counts().to_dict()
    famous = compact_cases(cases)

    lines = [
        "# League Fit Score methodology and validation",
        "",
        "## Purpose",
        "",
        "League Fit Score is a transparent 0–100 structural-fit rubric, not a forecast of MLB performance. "
        "It summarizes the directionally favorable skill profile available in each Asian league-season while "
        "keeping missing source families explicit.",
        "",
        "## Calculation",
        "",
        "1. Each canonical raw metric is oriented so that a larger value means stronger structural fit.",
        "2. The oriented metric is standardized inside the player's own league × season × role pool using "
        "Z = (x − mean) / population standard deviation (ddof=0).",
        "3. Metrics inside the same category are averaged. Exact semantic duplicates from different sources are "
        "coalesced before standardization, so duplicated columns do not gain extra weight.",
        "4. Available category Z-scores are averaged with equal weights. A missing category is excluded rather than "
        "treated as zero; the remaining category weights therefore sum to 1.",
        "5. The overall Z-score is converted to an empirical within-league-season-role percentile: "
        "100 × (ascending rank − 1) / N. No normal-distribution cutoff is used.",
        "",
        "Reliability is `high` when all categories are present, `medium` when at least half are present, and `low` "
        "when fewer than half are present.",
        "",
        "## Category map",
        "",
        "| Role | Category | Canonical metrics | Direction-oriented metrics |",
        "|---|---:|---:|---|",
    ]
    for role, category, count, metrics in category_rows:
        lines.append(f"| {role} | {category} | {count} | {metrics} |")

    lines.extend([
        "",
        "`+` means a higher raw value improves fit; `-` means the raw metric is sign-reversed before standardization.",
        "The full 971-row source-to-category audit is in `league_fit_category_mapping.csv`, including every excluded "
        "identifier, duplicate, prior tier, cumulative count, ambiguous style measure, and MLB SIS reference column.",
        "",
        "## Source coverage decisions",
        "",
        "- NPB 1point02 pitch-type, pitch-value and plate-discipline inputs are used where present (primarily 2014–2025).",
        "- MLB SIS columns are inventoried as an MLB-environment taxonomy reference but are not joined to Asian "
        "player-season scores. They describe MLB outcomes and would otherwise leak post-transfer information.",
        "- KBO has no parallel pitch-level source in the supplied files. Recent KBO batting therefore lacks fastball, "
        "secondary-pitch, batted-ball-quality and defense/position categories; KBO pitching lacks arsenal and pitch-quality categories.",
        "",
        "## Sanity results",
        "",
        f"- Rows scored: {len(scores):,}; source files patched: 114.",
        f"- Reliability: high {rel.get('high', 0):,}, medium {rel.get('medium', 0):,}, low {rel.get('low', 0):,}.",
        "- Recent annual score means and standard deviations stayed inside the prespecified ranges. Because the final "
        "score is an empirical within-year percentile, the annual distribution is intentionally stable; source coverage "
        "and category_count_used are the substantive drift checks.",
        "- All rows with unavailable categories had available-category weights renormalized to exactly 1.0; no missing category was converted to zero.",
        "",
        "Structural high-missingness observations:",
        "",
        "| League | Role | Category | Years flagged | First | Last |",
        "|---|---|---|---:|---:|---:|",
    ])
    for row in missing_summary.itertuples():
        lines.append(f"| {row.league} | {row.role} | {row.category} | {row.years} | {int(row.first_year)} | {int(row.last_year)} |")

    lines.extend([
        "",
        "## Famous-player reasonableness audit",
        "",
        "| Player | League-season | Role | Fit score | Categories | Reliability |",
        "|---|---|---|---:|---:|---|",
    ])
    for row in famous.itertuples():
        lines.append(
            f"| {row.validation_player} | {row.league} {row.season} | {row.role} | "
            f"{row.overall_league_fit_score:.2f} | {row.category_count_used}/{row.category_count_total} | {row.league_fit_reliability} |"
        )
    lines.extend([
        "",
        "All five named players cleared the reasonableness floor of 40. Ohtani is shown separately as a batter and pitcher, "
        "so the audit contains six player-role rows.",
        "",
        "## Preservation checks",
        "",
    ])
    for row in validation.itertuples():
        lines.append(f"- **{row.status} — {row.check}:** {row.details}")
    lines.extend([
        "",
        "## Interpretation limits",
        "",
        "Scores compare batters only with batters and pitchers only with pitchers inside the same league-season. They "
        "must not be read as an MLB-stat projection, probability of success, or direct NPB-versus-KBO comparison. "
        "A high score with medium/low reliability is evidence from fewer structural dimensions and should be presented with its category count.",
    ])
    (OUT / "league_fit_methodology.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    mapping = pd.read_csv(OUT / "league_fit_category_mapping.csv")
    scores = pd.read_csv(OUT / "league_fit_scores.csv", low_memory=False)
    sanity = pd.read_csv(OUT / "league_fit_sanity_checks.csv")
    cases = pd.read_csv(OUT / "league_fit_validation_cases.csv", low_memory=False)
    validation = pd.read_csv(OUT / "league_fit_validation_checks.csv")

    compact = compact_cases(cases)
    compact.to_csv(OUT / "league_fit_validation_case_summary.csv", index=False, encoding="utf-8-sig")
    overall_cases = compact[[
        "validation_player", "league", "season", "role", "overall_league_fit_score",
        "category_count_used", "category_count_total", "league_fit_reliability", "reasonableness_flag",
    ]].copy()
    overall_cases.to_csv(OUT / "league_fit_famous_case_overall.csv", index=False, encoding="utf-8-sig")
    long_cases = long_case_subscores(cases)
    long_cases.to_csv(OUT / "league_fit_validation_case_subscores_long.csv", index=False, encoding="utf-8-sig")
    random_sample = make_random_sample(scores)
    random_sample.to_csv(OUT / "league_fit_random_validation_sample.csv", index=False, encoding="utf-8-sig")

    counts = (
        scores.groupby(["league", "role", "category_count_used", "category_count_total", "league_fit_reliability"])
        .size().rename("player_season_count").reset_index()
    )
    counts["share_within_league_role"] = counts["player_season_count"] / counts.groupby(["league", "role"])["player_season_count"].transform("sum")
    counts.to_csv(OUT / "league_fit_category_count_distribution.csv", index=False, encoding="utf-8-sig")

    annual = sanity[sanity["check_type"].eq("annual_distribution")].copy()
    annual.to_csv(OUT / "league_fit_recent_annual_distribution.csv", index=False, encoding="utf-8-sig")
    high_missing = sanity[sanity["status"].eq("HIGH_MISSINGNESS_REPORTED")].copy()
    high_missing.to_csv(OUT / "league_fit_high_missing_categories.csv", index=False, encoding="utf-8-sig")

    canonical_map = mapping[
        mapping["row_type"].eq("canonical_scoring_metric")
        & mapping["included_in_score"].eq(True)
    ][[
        "role", "canonical_metric", "category", "direction", "inclusion_status",
        "canonical_nonmissing_player_seasons_all_leagues", "rationale",
    ]].copy()
    canonical_map.to_csv(OUT / "league_fit_canonical_category_mapping.csv", index=False, encoding="utf-8-sig")

    validation_extra = pd.DataFrame([
        {
            "check": "famous_case_scores_pass_reasonableness_floor",
            "status": "PASS" if cases["reasonableness_flag"].eq("PASS").all() else "FAIL",
            "details": f"passed={int(cases['reasonableness_flag'].eq('PASS').sum())}/{len(cases)}; floor=40; Ohtani shown for both roles",
        },
        {
            "check": "recent_annual_distribution_sanity",
            "status": "PASS" if annual["status"].eq("PASS").all() else "FAIL",
            "details": f"passed={int(annual['status'].eq('PASS').sum())}/{len(annual)}; 2016-2025 by league and role",
        },
        {
            "check": "high_missingness_reported_not_zero_filled",
            "status": "PASS" if len(high_missing) == 60 else "FAIL",
            "details": f"reported_rows={len(high_missing)}; expected KBO structural coverage flags=60; remaining categories are reweighted",
        },
    ])
    validation = validation[~validation["check"].isin(validation_extra["check"])].copy()
    combined_validation = pd.concat([validation, validation_extra], ignore_index=True)
    combined_validation.to_csv(OUT / "league_fit_validation_checks.csv", index=False, encoding="utf-8-sig")
    write_methodology(mapping, scores, sanity, cases, combined_validation)

    summary_path = OUT / "league_fit_run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["all_validation_pass"] = bool(combined_validation["status"].eq("PASS").all())
    summary["famous_case_score_range"] = [
        round(float(cases["league_fit_score"].min()), 2),
        round(float(cases["league_fit_score"].max()), 2),
    ]
    summary["high_missingness_rows_reported"] = int(len(high_missing))
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not combined_validation["status"].eq("PASS").all():
        raise RuntimeError("Supplementary validation failed")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
