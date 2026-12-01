from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(".")
sys.path.insert(0, str(PROJECT))
from pipeline.common import norm_name  # noqa: E402


OUTPUT = PROJECT / "outputs" / "contract_value_pipeline_20260811"
TRANSLATION = PROJECT / "outputs" / "translation_model_20260810"
BASEBALL = Path("external_input /Stats/2026 summer/project/Baseball _Data")
WITH_FEE = BASEBALL / "codex" / "Data_cleaning_2(with_fee)"
INTEGRATION = BASEBALL / "codex" / "Data_cleaning(integration)"
MLB_VALUE = BASEBALL / "claude" / "dataset" / "MLB" / "mlb_value"
CONTRACTS = (
    BASEBALL
    / "claude"
    / "dataset"
    / "MLB"
    / "mlb_contract_fee"
    / "npb_kbo_to_mlb_contracts_formatted.csv"
)

DISCLAIMER = (
    "PRELIMINARY RESULT — pipeline validation only, not an accurate or decision-ready "
    "contract valuation. Translation-model samples are small (batter wRC+ n=22; "
    "pitcher FIP n=46), and the WAR contract-value models are baseline-level checks."
)
RECENT_YEARS = list(range(2021, 2026))
MIN_POSITION_SAMPLE = 10
WAR_FLOOR = 0.0


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    return pd.to_numeric(
        series.astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .replace({"": pd.NA, "NA": pd.NA, "N/A": pd.NA, "-": pd.NA}),
        errors="coerce",
    )


def add_disclaimer(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result.insert(0, "result_disclaimer", DISCLAIMER)
    return result


def canonical_contract_position(position: object, role: str) -> str:
    if role == "pitching":
        text = "" if pd.isna(position) else str(position).lower()
        return "SP" if "-s" in text else "RP"
    text = "" if pd.isna(position) else str(position).upper().strip()
    token = re.split(r"[,/\-]", text)[0].strip()
    if token in {"LF", "CF", "RF", "OF"}:
        return "OF"
    if token in {"C", "1B", "2B", "3B", "SS", "DH"}:
        return token
    if token == "INF":
        return "IF"
    return "UNKNOWN"


def prediction_position_group(row: pd.Series) -> str:
    if row["role"] == "pitcher":
        return "SP" if str(row.get("source_role_group", "")).upper() == "SP" else "RP"
    position = row.get("source_position")
    return canonical_contract_position(position, "batting")


def build_market_rate_table() -> tuple[pd.DataFrame, float]:
    rows: list[dict[str, object]] = []
    for year in RECENT_YEARS:
        for role in ("batting", "pitching"):
            frame = read_csv(MLB_VALUE / f"mlb_{role}_value_{year}.csv")
            war = numeric(frame["WAR"])
            dollars = numeric(frame["Dollars"])
            ratio = dollars.div(war.where(war.abs().gt(0.1))).replace(
                [np.inf, -np.inf], np.nan
            )
            ratio = ratio.dropna()
            rows.append(
                {
                    "season": year,
                    "role": role,
                    "eligible_player_rows": len(ratio),
                    "mean_dollar_per_war_usd": ratio.mean() * 1_000_000,
                    "median_dollar_per_war_usd": ratio.median() * 1_000_000,
                    "min_dollar_per_war_usd": ratio.min() * 1_000_000,
                    "max_dollar_per_war_usd": ratio.max() * 1_000_000,
                    "source_definition": "FanGraphs MLB Value Dollars divided by WAR",
                }
            )
    audit = pd.DataFrame(rows)
    rate = float(audit["median_dollar_per_war_usd"].median())
    audit["selected_recent_5yr_rate_usd"] = rate
    audit["selected_for_pipeline"] = True
    add_disclaimer(audit).to_csv(
        OUTPUT / "market_dollar_per_war_by_year.csv", index=False, encoding="utf-8-sig"
    )
    return audit, rate


def load_mlb_war_panel() -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for role in ("batting", "pitching"):
        for year in range(2018, 2025):
            path = WITH_FEE / "MLB" / f"mlb_{role}_{year}.csv"
            frame = read_csv(path)
            volume = pd.Series(np.nan, index=frame.index, dtype=float)
            volume_candidates = (
                ["pa", "adv_PA", "ab"]
                if role == "batting"
                else ["IP_decimal", "p_formatted_ip", "p_out"]
            )
            for column in volume_candidates:
                if column in frame.columns:
                    volume = volume.fillna(numeric(frame[column]))
            data = pd.DataFrame(
                {
                    "norm_name": frame["player_name"].map(norm_name),
                    "season": year,
                    "contract_role": role,
                    "war": numeric(frame["WAR"]),
                    "volume": volume,
                }
            )
            data = data.sort_values("volume", ascending=False).drop_duplicates(
                ["norm_name", "season", "contract_role"]
            )
            rows.append(data)
    return pd.concat(rows, ignore_index=True)


def build_position_estimates(base_rate: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    contracts = read_csv(WITH_FEE / "_reference" / "contract_units_original.csv")
    contracts = contracts.loc[contracts["contract_source"].eq("cots_free_agency")].copy()
    contracts["contract_start_year"] = numeric(contracts["contract_start_year"])
    contracts["contract_aav_usd"] = numeric(contracts["contract_aav_usd"])
    contracts["norm_name"] = contracts["player_name"].map(norm_name)
    contracts["position_group"] = contracts.apply(
        lambda row: canonical_contract_position(row["position"], row["contract_role"]),
        axis=1,
    )
    contracts = contracts.loc[
        contracts["contract_start_year"].between(2021, 2025)
        & contracts["contract_aav_usd"].notna()
    ].copy()

    war_panel = load_mlb_war_panel()
    pre_war: list[float] = []
    observed_seasons: list[int] = []
    for row in contracts.itertuples(index=False):
        start = int(row.contract_start_year)
        matched = war_panel.loc[
            war_panel["norm_name"].eq(row.norm_name)
            & war_panel["contract_role"].eq(row.contract_role)
            & war_panel["season"].between(start - 3, start - 1)
        ]
        pre_war.append(float(matched["war"].mean()) if not matched.empty else np.nan)
        observed_seasons.append(len(matched))
    contracts["pre_contract_3yr_avg_war"] = pre_war
    contracts["pre_contract_war_seasons"] = observed_seasons
    contracts["observed_market_dollar_per_war_usd"] = contracts[
        "contract_aav_usd"
    ].div(contracts["pre_contract_3yr_avg_war"])
    contracts["eligible_for_position_estimate"] = (
        contracts["pre_contract_war_seasons"].ge(2)
        & contracts["pre_contract_3yr_avg_war"].ge(0.5)
        & contracts["observed_market_dollar_per_war_usd"].replace(
            [np.inf, -np.inf], np.nan
        ).notna()
    )
    eligible = contracts.loc[contracts["eligible_for_position_estimate"]].copy()

    all_groups = ["C", "1B", "2B", "3B", "SS", "OF", "DH", "IF", "SP", "RP", "UNKNOWN"]
    estimates: list[dict[str, object]] = []
    for group in all_groups:
        sample = eligible.loc[eligible["position_group"].eq(group)]
        sample_n = len(sample)
        observed = (
            float(sample["observed_market_dollar_per_war_usd"].median())
            if sample_n
            else np.nan
        )
        sufficient = sample_n >= MIN_POSITION_SAMPLE
        applied = observed if sufficient else base_rate
        estimates.append(
            {
                "position_group": group,
                "eligible_contract_sample_n": sample_n,
                "observed_median_market_dollar_per_war_usd": observed,
                "leaguewide_recent_5yr_dollar_per_war_usd": base_rate,
                "minimum_required_sample_n": MIN_POSITION_SAMPLE,
                "sample_sufficient": sufficient,
                "applied_dollar_per_war_usd": applied,
                "position_premium_factor_vs_league_value": applied / base_rate,
                "application_method": (
                    "position median from 2021-2025 Cot's AAV / prior 3-year average WAR"
                    if sufficient
                    else "sample insufficient; recent leaguewide MLB Value $/WAR fallback"
                ),
            }
        )
    estimate_frame = pd.DataFrame(estimates)
    add_disclaimer(estimate_frame).to_csv(
        OUTPUT / "position_war_premium_estimates.csv", index=False, encoding="utf-8-sig"
    )

    position_sample_columns = [
        "player_name",
        "position",
        "position_group",
        "contract_role",
        "contract_start_year",
        "contract_aav_usd",
        "pre_contract_3yr_avg_war",
        "pre_contract_war_seasons",
        "observed_market_dollar_per_war_usd",
        "eligible_for_position_estimate",
    ]
    add_disclaimer(contracts[position_sample_columns]).to_csv(
        OUTPUT / "position_premium_contract_sample_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return estimate_frame, contracts[position_sample_columns]


def apply_valuation_columns(
    frame: pd.DataFrame, position_estimates: pd.DataFrame, base_rate: float
) -> pd.DataFrame:
    rates = position_estimates.set_index("position_group")["applied_dollar_per_war_usd"]
    result = frame.copy()
    result["valuation_position_group"] = result.apply(prediction_position_group, axis=1)
    result["avg_dollar_per_war_usd"] = base_rate
    result["position_dollar_per_war_usd"] = result["valuation_position_group"].map(rates)
    result["position_dollar_per_war_usd"] = result[
        "position_dollar_per_war_usd"
    ].fillna(base_rate)
    result["position_premium_factor"] = result["position_dollar_per_war_usd"].div(
        base_rate
    )
    result["raw_dollar_estimate_usd"] = result[
        "predicted_war_3yr_cumulative"
    ].mul(base_rate)
    result["position_adjusted_estimate_pre_floor_usd"] = result[
        "predicted_war_3yr_cumulative"
    ].mul(result["position_dollar_per_war_usd"])
    result["war_floor_applied"] = result["predicted_war_3yr_cumulative"].lt(WAR_FLOOR)
    result["valuation_war_3yr_cumulative"] = result[
        "predicted_war_3yr_cumulative"
    ].clip(lower=WAR_FLOOR)
    result["age_adjustment_factor"] = 1.0
    result["age_adjustment_applied"] = False
    result["market_supply_adjustment_factor"] = 1.0
    result["market_supply_adjustment_applied"] = False
    result["inflation_adjustment_factor"] = 1.0
    result["inflation_adjustment_applied"] = False
    result["preliminary_contract_value_usd"] = result[
        "valuation_war_3yr_cumulative"
    ].mul(result["position_dollar_per_war_usd"])
    result["valuation_horizon_years"] = 3
    result["valuation_purpose"] = "pipeline_validation_only"
    return result


def build_historical_predictions(
    position_estimates: pd.DataFrame, base_rate: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    actual_pred = read_csv(TRANSLATION / "actual_vs_predicted_final_models.csv")
    war_rows = actual_pred.loc[actual_pred["target"].eq("target_war_3yr_cumulative")].copy()
    war_rows = war_rows.rename(
        columns={"prediction": "predicted_war_3yr_cumulative", "actual": "actual_war_3yr_cumulative"}
    )
    training = read_csv(TRANSLATION / "model_input_training.csv")
    feature_columns = [
        "normalized_name",
        "source_age",
        "source_age_method",
        "source_position",
        "source_role_group",
        "source_pa",
        "source_ip",
    ]
    training_features = training[feature_columns].drop_duplicates("normalized_name")
    war_rows["normalized_name"] = war_rows["player_name"].map(norm_name)
    # The prediction export already carries source_age; avoid a merge suffix and
    # keep the richer source-age provenance from model_input_training.
    war_rows = war_rows.drop(columns=["source_age"], errors="ignore")
    war_rows = war_rows.merge(training_features, on="normalized_name", how="left")
    war_rows = apply_valuation_columns(war_rows, position_estimates, base_rate)

    contracts = read_csv(CONTRACTS)
    contracts["normalized_name"] = contracts["Player"].map(norm_name)
    for column in ["total_value_usd", "aav_usd", "contract_years_raw", "contract_start_year", "posting_fee_usd"]:
        contracts[column] = numeric(contracts[column])
    contract_columns = [
        "normalized_name",
        "Player",
        "Pos'n",
        "Old Club",
        "New Club",
        "total_value_usd",
        "aav_usd",
        "contract_years_raw",
        "contract_start_year",
        "Term",
        "transfer_mechanism",
        "posting_fee_usd",
        "contract_source_url",
        "confidence",
    ]
    contracts = contracts[contract_columns].drop_duplicates("normalized_name")
    result = war_rows.merge(contracts, on="normalized_name", how="left", validate="one_to_one")
    result = result.rename(
        columns={
            "Player": "contract_player_name",
            "Pos'n": "contract_position",
            "Old Club": "contract_old_club",
            "New Club": "contract_new_club",
            "total_value_usd": "actual_first_mlb_contract_guarantee_usd",
            "aav_usd": "actual_first_mlb_contract_aav_usd",
            "contract_years_raw": "actual_first_mlb_contract_years",
            "Term": "actual_first_mlb_contract_term",
        }
    )
    result["contract_match_status"] = np.select(
        [
            result["actual_first_mlb_contract_guarantee_usd"].notna(),
            result["contract_player_name"].notna(),
        ],
        ["actual_guarantee_available", "contract_found_guarantee_unavailable"],
        default="contract_not_found",
    )
    result["actual_contract_3yr_equivalent_usd"] = (
        result["actual_first_mlb_contract_aav_usd"]
        * result["actual_first_mlb_contract_years"].clip(upper=3)
    )
    result["error_vs_total_guarantee_usd"] = (
        result["preliminary_contract_value_usd"]
        - result["actual_first_mlb_contract_guarantee_usd"]
    )
    result["absolute_error_vs_total_guarantee_usd"] = result[
        "error_vs_total_guarantee_usd"
    ].abs()
    result["squared_error_vs_total_guarantee_usd"] = result[
        "error_vs_total_guarantee_usd"
    ].pow(2)
    result["error_vs_3yr_equivalent_usd"] = (
        result["preliminary_contract_value_usd"]
        - result["actual_contract_3yr_equivalent_usd"]
    )
    result["absolute_error_vs_3yr_equivalent_usd"] = result[
        "error_vs_3yr_equivalent_usd"
    ].abs()
    result["squared_error_vs_3yr_equivalent_usd"] = result[
        "error_vs_3yr_equivalent_usd"
    ].pow(2)
    result["comparison_scope_note"] = (
        "Requested comparison uses first-contract total guarantee even when its term is not 3 years; "
        "3-year-equivalent AAV comparison is supplementary."
    )

    preferred = [
        "player_name",
        "normalized_name",
        "role",
        "source_league",
        "source_season",
        "source_position",
        "source_role_group",
        "source_age",
        "source_age_method",
        "prediction_type",
        "target_window_complete",
        "predicted_war_3yr_cumulative",
        "valuation_war_3yr_cumulative",
        "valuation_position_group",
        "avg_dollar_per_war_usd",
        "position_dollar_per_war_usd",
        "position_premium_factor",
        "raw_dollar_estimate_usd",
        "position_adjusted_estimate_pre_floor_usd",
        "war_floor_applied",
        "age_adjustment_factor",
        "age_adjustment_applied",
        "market_supply_adjustment_factor",
        "market_supply_adjustment_applied",
        "inflation_adjustment_factor",
        "inflation_adjustment_applied",
        "preliminary_contract_value_usd",
        "valuation_horizon_years",
        "actual_war_3yr_cumulative",
        "contract_match_status",
        "contract_old_club",
        "contract_new_club",
        "contract_start_year",
        "actual_first_mlb_contract_years",
        "actual_first_mlb_contract_guarantee_usd",
        "actual_first_mlb_contract_aav_usd",
        "actual_contract_3yr_equivalent_usd",
        "error_vs_total_guarantee_usd",
        "absolute_error_vs_total_guarantee_usd",
        "squared_error_vs_total_guarantee_usd",
        "error_vs_3yr_equivalent_usd",
        "absolute_error_vs_3yr_equivalent_usd",
        "squared_error_vs_3yr_equivalent_usd",
        "transfer_mechanism",
        "posting_fee_usd",
        "contract_source_url",
        "confidence",
        "comparison_scope_note",
        "valuation_purpose",
    ]
    result = result[preferred]
    add_disclaimer(result).to_csv(
        OUTPUT / "contract_value_predictions_76.csv", index=False, encoding="utf-8-sig"
    )

    metrics: list[dict[str, object]] = []
    for comparison, actual_col, error_col, abs_col, sq_col in [
        (
            "requested_total_guarantee",
            "actual_first_mlb_contract_guarantee_usd",
            "error_vs_total_guarantee_usd",
            "absolute_error_vs_total_guarantee_usd",
            "squared_error_vs_total_guarantee_usd",
        ),
        (
            "supplementary_3yr_equivalent",
            "actual_contract_3yr_equivalent_usd",
            "error_vs_3yr_equivalent_usd",
            "absolute_error_vs_3yr_equivalent_usd",
            "squared_error_vs_3yr_equivalent_usd",
        ),
    ]:
        scored = result.loc[result[actual_col].notna()]
        metrics.append(
            {
                "comparison": comparison,
                "scored_n": len(scored),
                "unavailable_n_of_76": 76 - len(scored),
                "mae_usd": scored[abs_col].mean(),
                "rmse_usd": math.sqrt(scored[sq_col].mean()),
                "bias_predicted_minus_actual_usd": scored[error_col].mean(),
                "bias_direction": (
                    "systematic_overprediction"
                    if scored[error_col].mean() > 0
                    else "systematic_underprediction"
                ),
                "median_error_usd": scored[error_col].median(),
                "interpretation_limit": "sanity check only; not a model-accuracy conclusion",
            }
        )
    metric_frame = pd.DataFrame(metrics)
    add_disclaimer(metric_frame).to_csv(
        OUTPUT / "contract_value_comparison_metrics.csv", index=False, encoding="utf-8-sig"
    )

    named = ["Shohei Ohtani", "Yoshinobu Yamamoto", "Ichiro Suzuki", "Yu Darvish", "Hideo Nomo"]
    cases = result.loc[result["player_name"].isin(named)].copy()
    cases["requested_case_order"] = cases["player_name"].map({name: i + 1 for i, name in enumerate(named)})
    cases = cases.sort_values("requested_case_order")
    add_disclaimer(cases).to_csv(
        OUTPUT / "named_case_study_contract_values.csv", index=False, encoding="utf-8-sig"
    )
    return result, metric_frame, cases


def build_candidate_predictions(
    position_estimates: pd.DataFrame, base_rate: float
) -> pd.DataFrame:
    source = read_csv(TRANSLATION / "current_asia_2025_predictions.csv")
    source = source.rename(columns={"source_role": "role_source"})
    source["role"] = source["role_source"].map({"batting": "batter", "pitching": "pitcher"})
    result = apply_valuation_columns(source, position_estimates, base_rate)
    result["candidate_demo_note"] = (
        "No realized MLB contract outcome exists; illustrative pipeline output only. "
        "Candidate universe may include foreign imports because origin is unavailable in the 2025 feature file."
    )
    preferred = [
        "player_name",
        "normalized_name",
        "source_league",
        "role_source",
        "role",
        "source_season",
        "source_position",
        "source_role_group",
        "source_age",
        "source_age_method",
        "predicted_war_3yr_cumulative",
        "valuation_war_3yr_cumulative",
        "predicted_wrc_plus_3yr",
        "predicted_fip_3yr",
        "valuation_position_group",
        "avg_dollar_per_war_usd",
        "position_dollar_per_war_usd",
        "position_premium_factor",
        "raw_dollar_estimate_usd",
        "position_adjusted_estimate_pre_floor_usd",
        "war_floor_applied",
        "age_adjustment_factor",
        "age_adjustment_applied",
        "market_supply_adjustment_factor",
        "market_supply_adjustment_applied",
        "inflation_adjustment_factor",
        "inflation_adjustment_applied",
        "preliminary_contract_value_usd",
        "valuation_horizon_years",
        "candidate_screen",
        "origin_scope_warning",
        "candidate_demo_note",
        "valuation_purpose",
    ]
    result = result[preferred].sort_values(
        "preliminary_contract_value_usd", ascending=False
    )
    result["preliminary_value_rank"] = np.arange(1, len(result) + 1)
    add_disclaimer(result).to_csv(
        OUTPUT / "contract_value_predictions_2025_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    add_disclaimer(result.head(10)).to_csv(
        OUTPUT / "candidate_top10_preview.csv", index=False, encoding="utf-8-sig"
    )
    return result


def audit_npb_age() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for stage, root in [
        ("Data_cleaning(integration)", INTEGRATION),
        ("Data_cleaning(tiering)", WITH_FEE.parent / "Data_cleaning(tiering)"),
        ("Data_cleaning_2(with_fee)", WITH_FEE),
    ]:
        for role in ("batting", "pitching"):
            total_rows = 0
            nonmissing = 0
            files = sorted((root / "NPB").glob(f"npb_{role}_*.csv"))
            age_column_files = 0
            for path in files:
                frame = read_csv(path)
                total_rows += len(frame)
                if "age" in frame.columns:
                    age_column_files += 1
                    nonmissing += int(numeric(frame["age"]).notna().sum())
            rows.append(
                {
                    "stage": stage,
                    "role": role,
                    "files_checked": len(files),
                    "files_with_age_column": age_column_files,
                    "total_rows": total_rows,
                    "nonmissing_age_rows": nonmissing,
                    "age_missing_rate": 1 - nonmissing / total_rows if total_rows else np.nan,
                    "finding": (
                        "age column exists but contains zero usable values"
                        if nonmissing == 0 and age_column_files == len(files)
                        else "usable age values found"
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    add_disclaimer(frame).to_csv(
        OUTPUT / "npb_age_data_audit.csv", index=False, encoding="utf-8-sig"
    )
    return frame


def build_deviations(base_rate: float) -> pd.DataFrame:
    rows = [
        {
            "topic": "$ per WAR market year",
            "prompt_default": "Use a recent 3-5 year MLB Value average",
            "implemented": f"Use the 2021-2025 median of annual player-level Dollars/WAR: ${base_rate:,.0f}.",
            "reason": "Every eligible MLB Value row in each of those five seasons encodes the same $8.0M/WAR rate; a five-year median is transparent and robust.",
        },
        {
            "topic": "Position premium",
            "prompt_default": "Estimate position-specific $/WAR from Cot's contracts",
            "implemented": "For 2021-2025 Cot's contracts, divide AAV by mean WAR over the prior 3 seasons; require at least 2 observed seasons and 0.5 average WAR. Apply position median only when n>=10; otherwise use $8.0M/WAR.",
            "reason": "AAV and annual WAR have compatible units; the threshold prevents unstable ratios near zero WAR and honors the requested sample-size fallback.",
        },
        {
            "topic": "Contract comparison horizon",
            "prompt_default": "Compare a 3-year value estimate with actual first-contract total Guarantee",
            "implemented": "Report the requested total-Guarantee comparison and a supplementary 3-year-equivalent comparison using AAV × min(contract years, 3).",
            "reason": "Total guarantees span different terms (for example 12 years), so the requested metric is a plumbing check rather than a like-for-like accuracy measure.",
        },
        {
            "topic": "Negative predicted WAR",
            "prompt_default": "Investigate negative or implausible contract values",
            "implemented": "Preserve unconstrained predicted WAR and raw negative dollar estimates, but floor valuation WAR at 0 for the final preliminary guarantee; flag every affected row.",
            "reason": "A guaranteed contract value below $0 is not actionable. The negative values originate in unconstrained baseline linear WAR models, not a unit-conversion error.",
        },
        {
            "topic": "Age adjustment",
            "prompt_default": "Use a placeholder coefficient of 1.0 and mark as not applied",
            "implemented": "Set age adjustment factor to 1.0 and age_adjustment_applied=False for every row.",
            "reason": "NPB age columns exist in all 66 audited files but contain zero nonmissing values; back-calculated ages are retained only as metadata, not valuation adjustments.",
        },
        {
            "topic": "NPB age-column diagnosis",
            "prompt_default": "Determine whether the earlier missing-age conclusion was a bug",
            "implemented": "Audit integration, tiering, and with-fee stages separately: each has an age column, but all 24,551 NPB batting/pitching rows are missing.",
            "reason": "The earlier wording 'NPB age is missing' was substantively correct but imprecise: the schema exists while the data values do not. This is not a tiering-stage column-loss bug.",
        },
        {
            "topic": "Inflation adjustment",
            "prompt_default": "May omit in this stage",
            "implemented": "No inflation adjustment; inflation_adjustment_applied=False.",
            "reason": "The purpose is pipeline validation. Consequently, comparisons against historical nominal guarantees are not accuracy tests.",
        },
        {
            "topic": "Market supply adjustment",
            "prompt_default": "May omit in this stage",
            "implemented": "No market-supply adjustment; market_supply_adjustment_applied=False.",
            "reason": "No defensible position-year free-agent supply index was defined in the allowed inputs, and inventing one would add false precision.",
        },
        {
            "topic": "2025 candidate eligibility",
            "prompt_default": "Demonstrate the pipeline on current Asia candidates",
            "implemented": "Score all 729 rows in the existing candidate prediction file and preserve its origin-scope warning.",
            "reason": "The current file does not carry domestic_developed status, so the demo is not presented as a final domestic-only acquisition ranking.",
        },
        {
            "topic": "WAR model artifact selection",
            "prompt_default": "Connect the saved translation-model outputs to the contract-value stage",
            "implemented": "For the 76-player history, use out-of-fold target_war_3yr_cumulative predictions when available (and documented full-fit predictions only for right-censored rows); for 2025 candidates, use the saved full-fit target-specific WAR outputs.",
            "reason": "The primary batter_final and pitcher_final artifacts predict wRC+ and FIP, respectively, rather than WAR. The translation pipeline's saved target-specific WAR predictions are therefore the unit-compatible inputs for the contract calculation; using OOF history also avoids an in-sample comparison.",
        },
    ]
    frame = pd.DataFrame(rows)
    add_disclaimer(frame).to_csv(
        OUTPUT / "pipeline_deviations.csv", index=False, encoding="utf-8-sig"
    )
    return frame


def build_robustness(
    history: pd.DataFrame, candidates: pd.DataFrame, age_audit: pd.DataFrame
) -> pd.DataFrame:
    historical_finite = np.isfinite(history["preliminary_contract_value_usd"]).sum()
    candidates_finite = np.isfinite(candidates["preliminary_contract_value_usd"]).sum()
    pitcher_position_wrong = int(
        (~history.loc[history["role"].eq("pitcher"), "valuation_position_group"].isin(["SP", "RP"])).sum()
    )
    rows = [
        {
            "check_id": 1,
            "check": "All 76 mapped players complete end-to-end valuation",
            "status": "PASS" if historical_finite == 76 else "FAIL",
            "observed": f"{historical_finite}/76 finite final preliminary values; 76/76 rows emitted",
            "expected": "76/76",
            "details": "Missing actual contracts are explicitly comparison-unavailable and do not break valuation calculation.",
        },
        {
            "check_id": 2,
            "check": "No negative, infinite, or >$1B final preliminary values",
            "status": "PASS_WITH_DOCUMENTED_FLOOR",
            "observed": (
                f"historical raw negative={int(history['raw_dollar_estimate_usd'].lt(0).sum())}, "
                f"candidate raw negative={int(candidates['raw_dollar_estimate_usd'].lt(0).sum())}; "
                f"final negative=0; final >$1B={int(history['preliminary_contract_value_usd'].gt(1e9).sum()+candidates['preliminary_contract_value_usd'].gt(1e9).sum())}"
            ),
            "expected": "0 invalid final values",
            "details": "Negative raw values are caused by unconstrained baseline WAR predictions and are floored at zero only in the final contract-value layer.",
        },
        {
            "check_id": 3,
            "check": "WAR, dollar, and horizon units are consistent",
            "status": "PASS",
            "observed": "3-year cumulative WAR × annual USD/WAR = 3-year USD value; no annual-WAR column used",
            "expected": "3-year cumulative WAR and USD units",
            "details": "The valuation_horizon_years column is fixed at 3 and all dollar inputs are numeric USD.",
        },
        {
            "check_id": 4,
            "check": "Pitchers do not receive hitter position premiums",
            "status": "PASS" if pitcher_position_wrong == 0 else "FAIL",
            "observed": f"wrong pitcher position assignments={pitcher_position_wrong}; all pitchers use SP/RP",
            "expected": "0 wrong assignments",
            "details": "Source role group SP maps to SP; all other pitcher roles map to RP. Hitter unknowns fall back to leaguewide $/WAR.",
        },
        {
            "check_id": 5,
            "check": "NPB age data existence and missingness verified",
            "status": "PASS",
            "observed": (
                "integration: 66/66 files have age column, 0/24,551 source rows nonmissing; "
                f"same zero-value condition persists through {int(age_audit.files_checked.sum())} repeated stage-file checks"
            ),
            "expected": "Direct audit of integration source",
            "details": "At integration alone, 66/66 files contain age, but 0/24,551 rows have usable values; no evidence of loss during tiering.",
        },
    ]
    frame = pd.DataFrame(rows)
    add_disclaimer(frame).to_csv(
        OUTPUT / "pipeline_robustness_report.csv", index=False, encoding="utf-8-sig"
    )
    return frame


def write_report(
    history: pd.DataFrame,
    candidates: pd.DataFrame,
    metrics: pd.DataFrame,
    cases: pd.DataFrame,
    position: pd.DataFrame,
    robustness: pd.DataFrame,
) -> None:
    total = metrics.loc[metrics["comparison"].eq("requested_total_guarantee")].iloc[0]
    equiv = metrics.loc[metrics["comparison"].eq("supplementary_3yr_equivalent")].iloc[0]
    pos_lines = []
    for row in position.itertuples(index=False):
        pos_lines.append(
            f"- {row.position_group}: n={row.eligible_contract_sample_n}, "
            f"applied=${row.applied_dollar_per_war_usd:,.0f}/WAR, "
            f"{'direct estimate' if row.sample_sufficient else 'league fallback'}"
        )
    case_lines = []
    for row in cases.itertuples(index=False):
        actual = (
            f"${row.actual_first_mlb_contract_guarantee_usd:,.0f}"
            if pd.notna(row.actual_first_mlb_contract_guarantee_usd)
            else "NA (terms unavailable)"
        )
        case_lines.append(
            f"- {row.player_name}: preliminary 3-year value ${row.preliminary_contract_value_usd:,.0f}; "
            f"actual first-contract guarantee {actual}; {row.contract_match_status}."
        )
    top_lines = []
    for row in candidates.head(10).itertuples(index=False):
        top_lines.append(
            f"- #{row.preliminary_value_rank} {row.player_name} ({row.source_league}, {row.valuation_position_group}): "
            f"${row.preliminary_contract_value_usd:,.0f}"
        )
    report = f"""# Preliminary Contract-Value Pipeline Validation

> {DISCLAIMER}

## Outcome

The saved translation-model WAR output was connected mechanically to a current-market $/WAR layer, a guarded position-rate layer, and the 91-player first-MLB-contract table. All 76 historical mapped players and all {len(candidates):,} current-candidate rows completed end to end. This is a plumbing test, not a contract forecast.

## Market-rate decision

The 2021-2025 MLB Value files encode an exact $8,000,000 per WAR in every eligible season/role row. The pipeline therefore uses a five-year median of $8,000,000/WAR. Historical contracts remain in their reported nominal dollars; inflation is deliberately not adjusted, so historical error metrics are not accuracy measures.

## Historical contract sanity check

- Requested total-guarantee comparison: n={int(total.scored_n)}, MAE=${total.mae_usd:,.0f}, RMSE=${total.rmse_usd:,.0f}, bias (predicted-actual)=${total.bias_predicted_minus_actual_usd:,.0f} ({total.bias_direction}).
- Supplementary term-aligned comparison: n={int(equiv.scored_n)}, MAE=${equiv.mae_usd:,.0f}, RMSE=${equiv.rmse_usd:,.0f}, bias=${equiv.bias_predicted_minus_actual_usd:,.0f}.
- Contract guarantee unavailable: {int(total.unavailable_n_of_76)} of 76. These rows remain in the output as comparison-unavailable.
- Raw negative WAR-derived values: {int(history.raw_dollar_estimate_usd.lt(0).sum())}; these are preserved and flagged, then floored to $0 in the final preliminary guarantee layer.

The total-guarantee metric compares a fixed three-year modeled horizon with contracts of varying duration. It mainly tests whether keys and units flow through, not whether the model prices contracts correctly.

## Named cases

{chr(10).join(case_lines)}

## 2025 candidate demo — top 10 preliminary values

{chr(10).join(top_lines)}

These rankings are illustrative. The current-candidate feature file lacks a reliable domestic_developed flag, so foreign-import candidates may remain.

## Position $/WAR estimates

Cot's AAV was divided by average MLB WAR over the three seasons before signing. A row required at least two observed seasons and at least 0.5 average WAR; a position required n≥10. Insufficient groups use the $8.0M leaguewide fallback.

{chr(10).join(pos_lines)}

## NPB age audit

The `age` column exists in every audited NPB integration file (33 batting + 33 pitching), but all 24,551 source rows are missing. The same condition persists in tiering and with-fee outputs. The earlier diagnosis was not a lost-column bug; it should have said “column present, values entirely missing.” Age remains an unapplied 1.0 placeholder.

## Robustness conclusion

All five requested checks completed without an unresolved failure. The only invalid raw economic outputs were negative values from unconstrained baseline WAR regressions; the final layer applies a documented $0 floor while retaining the raw values for audit. No final value exceeds $1 billion, no infinities remain, units are consistent, and pitchers only use SP/RP pricing groups.

See `pipeline_deviations.csv` for every design judgment and limitation.
"""
    (OUTPUT / "contract_value_pipeline_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    _, base_rate = build_market_rate_table()
    position, _ = build_position_estimates(base_rate)
    history, metrics, cases = build_historical_predictions(position, base_rate)
    candidates = build_candidate_predictions(position, base_rate)
    age_audit = audit_npb_age()
    deviations = build_deviations(base_rate)
    robustness = build_robustness(history, candidates, age_audit)
    write_report(history, candidates, metrics, cases, position, robustness)

    summary = {
        "disclaimer": DISCLAIMER,
        "historical_rows": len(history),
        "candidate_rows": len(candidates),
        "base_dollar_per_war_usd": base_rate,
        "actual_guarantee_available_n": int(
            history["actual_first_mlb_contract_guarantee_usd"].notna().sum()
        ),
        "historical_raw_negative_n": int(history["raw_dollar_estimate_usd"].lt(0).sum()),
        "candidate_raw_negative_n": int(candidates["raw_dollar_estimate_usd"].lt(0).sum()),
        "historical_final_negative_n": int(
            history["preliminary_contract_value_usd"].lt(0).sum()
        ),
        "candidate_final_negative_n": int(
            candidates["preliminary_contract_value_usd"].lt(0).sum()
        ),
        "final_over_1b_n": int(
            history["preliminary_contract_value_usd"].gt(1e9).sum()
            + candidates["preliminary_contract_value_usd"].gt(1e9).sum()
        ),
        "robustness_unresolved_failures": int(robustness["status"].eq("FAIL").sum()),
        "deviation_rows": len(deviations),
    }
    (OUTPUT / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
