#!/usr/bin/env python3
"""Independent output-level validation for Acquisition Opportunity v4."""

from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT=_config.ROOT
OUTPUT = ROOT / "outputs" / "Model_4(acquisition_opportunity_v4)"


def add(rows, check: str, passed: bool, detail: str) -> None:
    rows.append({"check": check, "status": "PASS" if passed else "FAIL", "detail": detail})


def main() -> None:
    ranking = pd.read_csv(OUTPUT / "acquisition_opportunity_ranking_2025.csv", low_memory=False)
    historical = pd.read_csv(OUTPUT / "historical_76_model_input_v4.csv", low_memory=False)
    cohort = pd.read_csv(OUTPUT / "historical_move_likelihood_training.csv", low_memory=False)
    contract = pd.read_csv(OUTPUT / "contract_model_oof_v4.csv", low_memory=False)
    release = pd.read_csv(OUTPUT / "validation_checks_v4.csv", low_memory=False)
    rows: list[dict[str, str]] = []

    add(rows, "ranking_rows", len(ranking) == 707, f"rows={len(ranking)}")
    add(rows, "target_id_unique", ranking["target_id"].nunique() == 707, f"unique={ranking['target_id'].nunique()}")
    ranks = pd.to_numeric(ranking["opportunity_rank"], errors="coerce")
    add(
        rows,
        "rank_is_complete_permutation",
        set(ranks.dropna().astype(int)) == set(range(1, 708)),
        f"min={ranks.min()}, max={ranks.max()}, unique={ranks.nunique()}",
    )
    add(
        rows,
        "file_sorted_by_rank",
        ranks.tolist() == list(range(1, 708)),
        "CSV row order equals opportunity rank",
    )
    score_cols = [
        "empirical_move_score",
        "elite_trait_score",
        "acquisition_readiness_score",
        "impact_percentile",
        "conditional_contract_percentile",
        "opportunity_score",
        "sample_reliability_score",
    ]
    finite = np.isfinite(ranking[score_cols].apply(pd.to_numeric, errors="coerce").to_numpy()).all()
    bounded = ranking[score_cols].apply(pd.to_numeric, errors="coerce").ge(0).all().all() and ranking[
        score_cols
    ].apply(pd.to_numeric, errors="coerce").le(100).all().all()
    add(rows, "scores_finite_and_bounded", bool(finite and bounded), f"columns={len(score_cols)}")

    interval_cols = [
        "contract_conditional_p10_usd",
        "contract_conditional_p25_usd",
        "contract_decision_low_usd",
        "contract_conditional_median_usd",
        "contract_decision_high_usd",
        "contract_conditional_p75_usd",
        "contract_conditional_p90_usd",
    ]
    interval = ranking[interval_cols].apply(pd.to_numeric, errors="coerce")
    ordered = interval.notna().all().all() and (np.diff(interval.to_numpy(), axis=1) >= -1e-8).all()
    add(rows, "intervals_complete_and_ordered", bool(ordered), "P10 <= P25 <= P35 <= median <= P65 <= P75 <= P90")
    add(
        rows,
        "decision_band_tighter_than_p25_p75",
        bool((ranking["contract_decision_width_usd"] <= ranking["contract_likely_width_usd"] + 1e-8).all()),
        f"median ratios: decision={ranking['contract_decision_width_ratio'].median():.3f}, P25-P75={ranking['contract_likely_width_ratio'].median():.3f}",
    )

    expected = {
        "Sato, Teruaki": (1, "Priority"),
        "Okamoto, Kazuma": (2, "Priority"),
        "Murakami, Munetaka": (3, "Priority"),
    }
    named_detail = []
    named_ok = True
    for name, (max_rank, segment) in expected.items():
        row = ranking.loc[ranking["player_name"].eq(name)]
        ok = len(row) == 1 and int(row.iloc[0]["opportunity_rank"]) <= max_rank and row.iloc[0]["board_segment"] == segment
        named_ok &= ok
        named_detail.append(f"{name}={row.iloc[0]['opportunity_rank'] if len(row) else 'missing'}")
    add(rows, "core_three_expected_order", named_ok, ", ".join(named_detail))

    speed = ranking.loc[ranking["player_name"].isin(["Shuto, Ukyo", "Tatsumi, Ryosuke"])]
    speed_ok = len(speed) == 2 and speed["board_segment"].eq("Watchlist").all() and (~speed["mlb_acquisition_trait_gate"].astype(bool)).all()
    add(
        rows,
        "shuto_tatsumi_watchlist",
        bool(speed_ok),
        "; ".join(f"{r.player_name}: rank {r.opportunity_rank}, {r.board_segment}" for r in speed.itertuples()),
    )
    top30 = ranking.head(30)
    add(
        rows,
        "top30_no_farm_primary_proxy",
        not top30["farm_primary_proxy"].fillna(False).astype(bool).any(),
        f"farm_primary={top30['farm_primary_proxy'].fillna(False).astype(bool).sum()}",
    )
    add(
        rows,
        "farm_stats_never_detected",
        not ranking["farm_stat_contamination_detected"].fillna(False).astype(bool).any(),
        f"detected={ranking['farm_stat_contamination_detected'].fillna(False).astype(bool).sum()}",
    )
    add(rows, "historical_translation_rows", len(historical) == 76, f"rows={len(historical)}")
    add(rows, "contract_observed_rows", len(contract) == 63, f"rows={len(contract)}")
    add(
        rows,
        "move_cohort_key_unique",
        not cohort.duplicated(["normalized_name", "source_league", "source_role", "source_season"]).any(),
        f"rows={len(cohort)}, positives={int(cohort['moved_to_mlb_next'].sum())}",
    )
    add(
        rows,
        "embedded_release_gates_pass",
        release["status"].eq("PASS").all(),
        f"passed={release['status'].eq('PASS').sum()}/{len(release)}",
    )

    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "independent_validation_v4.csv", index=False, encoding="utf-8-sig")
    status = "PASS" if result["status"].eq("PASS").all() else "HOLD"
    summary = {
        "status": status,
        "passed": int(result["status"].eq("PASS").sum()),
        "total": len(result),
        "failed": result.loc[result["status"].ne("PASS"), "check"].tolist(),
    }
    (OUTPUT / "independent_validation_summary_v4.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
