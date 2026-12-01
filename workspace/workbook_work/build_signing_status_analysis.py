from __future__ import annotations

# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(".")
OUTPUT = PROJECT / "outputs" / "signing_status_feasibility_20260821"
CONFIRMED_PATH = (
    PROJECT
    / "outputs"
    / "npb_kbo_to_mlb_mapping_20260805"
    / "npb_kbo_to_mlb_confirmed.csv"
)
TRAINING_PATH = (
    PROJECT
    / "outputs"
    / "npb_kbo_to_mlb_mapping_20260805"
    / "translation_model_training_pairs.csv"
)
CONTRACT_PATH = (
    PROJECT
    / "outputs"
    / "npb_kbo_to_mlb_contracts_cots_20260810"
    / "npb_kbo_to_mlb_contracts_formatted.csv"
)
V3_INPUT_PATH = (
    PROJECT
    / "outputs"
    / "Model_1(translation_v3_full_age)"
    / "model_input_training_v3.csv"
)
BIRTHDATES_PATH = (
    PROJECT / "outputs" / "npb_age_patch_v2_20260812" / "researched_birthdates.csv"
)
V3_FOLDER = PROJECT / "outputs" / "Model_1(translation_v3_full_age)"

RULE_URL = "https://www.mlb.com/news/details-of-mlb-mlbpa-labor-agreement-c210125462"
OHTANI_URL = "https://www.mlb.com/news/recap-shohei-ohtani-meets-with-7-mlb-teams-c263024586"
SASAKI_URL = "https://www.mlb.com/news/roki-sasaki-contract-with-dodgers.html"
COLAS_URL = "https://www.mlb.com/press-release/press-release-white-sox-deals-with-oscar-colas-and-erick-hernandez"

STATUS_SCOPE = (
    "NPB/KBO-to-MLB transition contract; an earlier pre-Asia MLB/MiLB signing is not "
    "treated as the transition contract"
)
MIN_AMATEUR_N = 5


def norm_name(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).lower().replace(",", " ").replace("á", "a").replace("í", "i")
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text).split())


def first_present(*values: object) -> object:
    for value in values:
        if value is None or pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            return value
    return pd.NA


def folder_digest(folder: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    for path in files:
        digest.update(str(path.relative_to(folder)).encode("utf-8"))
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return len(files), digest.hexdigest()


def age_on_date(birth_date: pd.Timestamp, signing_date: pd.Timestamp) -> float:
    before_birthday = (signing_date.month, signing_date.day) < (
        birth_date.month,
        birth_date.day,
    )
    return float(signing_date.year - birth_date.year - int(before_birthday))


def json_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for raw in frame.to_dict("records"):
        cleaned: dict[str, object] = {}
        for key, value in raw.items():
            if value is None or pd.isna(value):
                cleaned[key] = None
            elif isinstance(value, np.generic):
                cleaned[key] = value.item()
            else:
                cleaned[key] = value
        records.append(cleaned)
    return records


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    v3_file_count_before, v3_digest_before = folder_digest(V3_FOLDER)

    confirmed = pd.read_csv(CONFIRMED_PATH, low_memory=False)
    training = pd.read_csv(TRAINING_PATH, low_memory=False)
    contracts = pd.read_csv(CONTRACT_PATH, low_memory=False)
    v3 = pd.read_csv(V3_INPUT_PATH, low_memory=False)
    births = pd.read_csv(BIRTHDATES_PATH, low_memory=False)

    for frame, column in (
        (confirmed, "player_name"),
        (training, "player_name"),
        (v3, "player_name"),
        (births, "player_name"),
    ):
        frame["normalized_name_join"] = frame[column].map(norm_name)
    contracts["normalized_name_join"] = contracts["Player"].map(norm_name)

    contract_cols = [
        "normalized_name_join",
        "transfer_mechanism",
        "contract_start_year",
        "contract_agreement_date",
        "contract_years_raw",
        "total_value_usd",
        "contract_source_url",
        "Details",
        "notes_raw",
    ]
    contract_one = contracts[contract_cols].drop_duplicates("normalized_name_join")
    result = confirmed.merge(contract_one, on="normalized_name_join", how="left")
    result["in_translation_training_76"] = result["normalized_name_join"].isin(
        set(training["normalized_name_join"])
    )

    # Existing full-date research is the preferred age source. The v3 season age and
    # confirmed-file estimated birth years are used only as explicitly labeled proxies.
    births["birth_date_parsed"] = pd.to_datetime(births["birth_date"], errors="coerce")
    birth_one = births[
        ["normalized_name_join", "birth_date_parsed", "source_url", "confidence"]
    ].rename(
        columns={
            "source_url": "birthdate_source_url",
            "confidence": "birthdate_confidence",
        }
    )
    v3_age = v3[
        ["normalized_name_join", "source_season", "source_age_v3", "source_age_method_v3"]
    ].copy()
    v3_age["v3_implied_birth_year"] = (
        pd.to_numeric(v3_age["source_season"], errors="coerce")
        - pd.to_numeric(v3_age["source_age_v3"], errors="coerce")
    )
    result = result.merge(birth_one, on="normalized_name_join", how="left")
    result = result.merge(
        v3_age[
            [
                "normalized_name_join",
                "v3_implied_birth_year",
                "source_age_method_v3",
            ]
        ],
        on="normalized_name_join",
        how="left",
    )

    verified_birthdates = {
        "robinson checo": ("1971-09-09", "https://www.baseball-reference.com/bullpen/Robinson_Checo"),
        "alfonso soriano": ("1976-01-07", "https://en.wikipedia.org/wiki/Alfonso_Soriano"),
        "sang hoon lee": ("1971-03-11", "https://www.baseball-reference.com/bullpen/Sang-Hoon_Lee"),
        "timo perez": ("1975-04-08", "https://www.baseball-reference.com/players/p/perezti01.shtml"),
        "andy abad": ("1972-08-25", "https://www.baseball-reference.com/bullpen/Andy_Abad"),
        "eric knott": ("1974-09-23", "https://www.baseball-reference.com/bullpen/Eric_Knott"),
        "alan zinter": ("1968-05-19", "https://www.baseball-reference.com/players/z/zinteal01.shtml"),
        "kevin ohme": ("1971-04-13", "https://www.baseball-reference.com/players/o/ohmeke01.shtml"),
    }
    for normalized, (date_text, url) in verified_birthdates.items():
        mask = result["normalized_name_join"].eq(normalized)
        result.loc[mask, "birth_date_parsed"] = pd.Timestamp(date_text)
        result.loc[mask, "birthdate_source_url"] = url
        result.loc[mask, "birthdate_confidence"] = "high"

    # MLB regulatory treatment overrides a literal reading of "professional history":
    # Ohtani and Sasaki had substantial NPB experience but were still pool-limited.
    amateur_evidence = {
        "shohei ohtani": {
            "url": OHTANI_URL,
            "age": 23.0,
            "year": 2017.0,
            "structure": "international bonus-pool limited; Minor League contract; MLB minimum after promotion",
            "note": "Official MLB reporting says he was under 25, subject to international signing limits, and signed a Minor League contract.",
        },
        "roki sasaki": {
            "url": SASAKI_URL,
            "age": 23.0,
            "year": 2025.0,
            "structure": "international bonus-pool limited; rookie salary and six years of club control",
            "note": "Official MLB reporting identifies him as an amateur international free agent because he was under 25.",
        },
        "oscar colas": {
            "url": COLAS_URL,
            "age": 23.0,
            "year": 2022.0,
            "structure": "$2.7 million international signing; Minor League development path",
            "note": "White Sox official release lists the 23-year-old as an international prospect signed for $2.7 million.",
        },
    }
    identity_uncertain = {"jose nunez"}

    result["player_signing_status"] = "foreign_professional"
    result.loc[
        result["normalized_name_join"].isin(identity_uncertain), "player_signing_status"
    ] = "unknown"
    result.loc[
        result["normalized_name_join"].isin(amateur_evidence), "player_signing_status"
    ] = "international_amateur"

    result["classification_basis"] = np.where(
        result["transfer_mechanism"].isin(["posting", "domestic_fa", "voluntary_retirement"]),
        "existing transfer_mechanism plus professional NPB/KBO service",
        "confirmed professional NPB/KBO service and post-Asia MLB transition evidence",
    )
    result.loc[
        result["normalized_name_join"].isin(identity_uncertain), "classification_basis"
    ] = "identity/contract-status ambiguity prevents a reliable classification"
    result.loc[
        result["normalized_name_join"].isin(amateur_evidence), "classification_basis"
    ] = "official MLB/club source documents international amateur bonus-pool treatment"

    result["contract_structure_at_transition"] = np.where(
        result["player_signing_status"].eq("foreign_professional"),
        "posting, domestic/free-agent, rights transfer, or professional return contract; not documented as bonus-pool limited",
        pd.NA,
    )
    result.loc[result["player_signing_status"].eq("unknown"), "contract_structure_at_transition"] = (
        "not established"
    )

    result["evidence_source_url"] = result.apply(
        lambda row: first_present(
            row.get("contract_source_url"),
            row.get("transfer_verification_url"),
            row.get("external_source_url"),
            row.get("first_mlb_year_source_url"),
            row.get("origin_source_url"),
        ),
        axis=1,
    )
    result["classification_confidence"] = np.where(
        result["evidence_source_url"].notna(), "high", "medium"
    )
    result.loc[result["player_signing_status"].eq("unknown"), "classification_confidence"] = "low"
    result["classification_note"] = np.where(
        result["player_signing_status"].eq("foreign_professional"),
        "No source found showing international amateur bonus-pool treatment for the post-Asia transition.",
        pd.NA,
    )

    for normalized, evidence in amateur_evidence.items():
        mask = result["normalized_name_join"].eq(normalized)
        result.loc[mask, "evidence_source_url"] = evidence["url"]
        result.loc[mask, "classification_confidence"] = "high"
        result.loc[mask, "contract_structure_at_transition"] = evidence["structure"]
        result.loc[mask, "classification_note"] = evidence["note"]

    result.loc[
        result["normalized_name_join"].isin(identity_uncertain), "classification_note"
    ] = (
        "The confirmed mapping contains a full-name collision/era ambiguity; no contract-status inference was forced."
    )

    result["status_scope_definition"] = STATUS_SCOPE
    result["rule_reference_url"] = RULE_URL
    result["international_amateur_pool_rule_applied"] = result[
        "player_signing_status"
    ].eq("international_amateur")

    # Signing year: exact contract year where available; otherwise the first season
    # after the final Asia season is an explicitly labeled transition-year proxy.
    result["signing_year"] = pd.to_numeric(result["contract_start_year"], errors="coerce")
    result["signing_year_source"] = np.where(
        result["signing_year"].notna(), "contract_start_year", "last_asia_season_plus_one_proxy"
    )
    proxy_year = pd.to_numeric(result["last_asia_season_before_mlb"], errors="coerce") + 1
    result["signing_year"] = result["signing_year"].fillna(proxy_year)

    result["signing_date"] = pd.to_datetime(result["contract_agreement_date"], errors="coerce")
    for normalized, evidence in amateur_evidence.items():
        mask = result["normalized_name_join"].eq(normalized)
        result.loc[mask, "signing_year"] = evidence["year"]
        result.loc[mask, "signing_year_source"] = "official_source_year"

    estimated_birth_year = pd.to_numeric(result["v3_implied_birth_year"], errors="coerce")
    estimated_birth_year = estimated_birth_year.fillna(
        pd.to_numeric(result["estimated_birth_year_mlb"], errors="coerce")
    ).fillna(pd.to_numeric(result["estimated_birth_year_asia"], errors="coerce"))
    result["age_at_signing"] = np.nan
    result["age_at_signing_precision"] = "not_available"
    result["age_at_signing_source"] = pd.NA

    exact_mask = result["birth_date_parsed"].notna() & result["signing_date"].notna()
    result.loc[exact_mask, "age_at_signing"] = result.loc[exact_mask].apply(
        lambda row: age_on_date(row["birth_date_parsed"], row["signing_date"]), axis=1
    )
    result.loc[exact_mask, "age_at_signing_precision"] = "exact_date"
    result.loc[exact_mask, "age_at_signing_source"] = result.loc[
        exact_mask, "birthdate_source_url"
    ]

    july_mask = (
        result["birth_date_parsed"].notna()
        & result["signing_year"].notna()
        & result["age_at_signing"].isna()
    )
    result.loc[july_mask, "age_at_signing"] = result.loc[july_mask].apply(
        lambda row: age_on_date(
            row["birth_date_parsed"], pd.Timestamp(int(row["signing_year"]), 7, 1)
        ),
        axis=1,
    )
    result.loc[july_mask, "age_at_signing_precision"] = "birthdate_plus_year_proxy_july1"
    result.loc[july_mask, "age_at_signing_source"] = result.loc[
        july_mask, "birthdate_source_url"
    ]

    year_mask = (
        estimated_birth_year.notna()
        & result["signing_year"].notna()
        & result["age_at_signing"].isna()
    )
    result.loc[year_mask, "age_at_signing"] = (
        result.loc[year_mask, "signing_year"] - estimated_birth_year[year_mask]
    )
    result.loc[year_mask, "age_at_signing_precision"] = "year_level_approximation"
    result.loc[year_mask, "age_at_signing_source"] = np.where(
        result.loc[year_mask, "v3_implied_birth_year"].notna(),
        result.loc[year_mask, "source_age_method_v3"],
        "confirmed_mapping_estimated_birth_year",
    )

    for normalized, evidence in amateur_evidence.items():
        mask = result["normalized_name_join"].eq(normalized)
        result.loc[mask, "age_at_signing"] = evidence["age"]
        result.loc[mask, "age_at_signing_precision"] = "official_reported_age"
        result.loc[mask, "age_at_signing_source"] = evidence["url"]

    output_columns = [
        "player_name",
        "normalized_name",
        "source_league",
        "player_origin_type",
        "in_translation_training_76",
        "first_npb_kbo_year",
        "last_asia_season_before_mlb",
        "first_mlb_year",
        "signing_year",
        "signing_year_source",
        "age_at_signing",
        "age_at_signing_precision",
        "age_at_signing_source",
        "transfer_mechanism",
        "player_signing_status",
        "international_amateur_pool_rule_applied",
        "contract_structure_at_transition",
        "classification_basis",
        "classification_confidence",
        "classification_note",
        "evidence_source_url",
        "rule_reference_url",
        "status_scope_definition",
    ]
    classification = result[output_columns].sort_values(
        ["player_signing_status", "source_league", "signing_year", "player_name"],
        na_position="last",
    )
    classification.to_csv(
        OUTPUT / "player_signing_status_classification.csv",
        index=False,
        encoding="utf-8-sig",
    )

    status_counts = (
        classification.groupby(["in_translation_training_76", "player_signing_status"], dropna=False)
        .size()
        .rename("player_count")
        .reset_index()
    )
    overall_counts = (
        classification.groupby("player_signing_status", dropna=False)
        .size()
        .rename("player_count")
        .reset_index()
    )
    overall_counts.insert(0, "scope", "confirmed_118")
    training_counts = (
        classification[classification["in_translation_training_76"]]
        .groupby("player_signing_status", dropna=False)
        .size()
        .rename("player_count")
        .reset_index()
    )
    training_counts.insert(0, "scope", "training_76")
    status_summary = pd.concat([overall_counts, training_counts], ignore_index=True)
    status_summary.to_csv(
        OUTPUT / "signing_status_distribution.csv", index=False, encoding="utf-8-sig"
    )

    age_data = classification[classification["age_at_signing"].notna()].copy()
    age_data["age_at_signing_integer"] = age_data["age_at_signing"].round().astype(int)
    age_distribution = (
        age_data.groupby(["player_signing_status", "age_at_signing_integer"])
        .size()
        .rename("player_count")
        .reset_index()
    )
    age_distribution.to_csv(
        OUTPUT / "signing_age_distribution_data.csv", index=False, encoding="utf-8-sig"
    )

    international = classification[
        classification["player_signing_status"].eq("international_amateur")
    ]
    international_n = len(international)
    training_international_n = int(
        international["in_translation_training_76"].sum()
    )
    proceed_v4 = international_n >= MIN_AMATEUR_N and training_international_n >= MIN_AMATEUR_N

    professional_ages = age_data.loc[
        age_data["player_signing_status"].eq("foreign_professional"), "age_at_signing"
    ]
    amateur_ages = age_data.loc[
        age_data["player_signing_status"].eq("international_amateur"), "age_at_signing"
    ]

    feasibility_text = f"""# Signing-status feasibility report

## Decision

**Translation v4 was not run.** The confirmed 118-player set contains only **{international_n} international-amateur cases**, and the actual 76-player translation-training set contains only **{training_international_n}**. Both are below the pre-specified minimum of {MIN_AMATEUR_N}; separate curves or an age-by-status interaction would be unstable and would not support a defensible LOOCV comparison.

## Classification scope

`player_signing_status` describes the contract connected to the **NPB/KBO→MLB transition**. It does not relabel a foreign-import player's earlier pre-Asia MLB/MiLB entry contract. Existing `posting`, `domestic_fa`, and `voluntary_retirement` evidence was used first, but actual contract structure overrides the mechanism label.

This override matters: Shohei Ohtani and Roki Sasaki had substantial NPB professional experience and were posted, yet official MLB reporting says their age/service status made them international-amateur, bonus-pool-limited signings. Oscar Colás was also signed through the international class for $2.7 million. These three are therefore `international_amateur`, not `foreign_professional`.

## Observed distribution

| Scope | Foreign professional | International amateur | Unknown | Total |
|---|---:|---:|---:|---:|
| Confirmed | {int((classification.player_signing_status == 'foreign_professional').sum())} | {international_n} | {int((classification.player_signing_status == 'unknown').sum())} | {len(classification)} |
| Translation training | {int(((classification.player_signing_status == 'foreign_professional') & classification.in_translation_training_76).sum())} | {training_international_n} | {int(((classification.player_signing_status == 'unknown') & classification.in_translation_training_76).sum())} | {int(classification.in_translation_training_76.sum())} |

The sole `unknown` is José Núñez. The confirmed mapping has an era/full-name identity ambiguity, so the contract status was not guessed.

## Discontinuity and age threshold

All three observed international-amateur transition signings occurred at age **23**. The authoritative rule boundary is not learned from these three points: the 2016 MLB/MLBPA framework defines a pool-exempt foreign professional as at least **25 years old with at least six professional seasons**. Therefore the practical discontinuity lies at the regulatory age/service boundary, not at a smooth performance-aging peak.

The historical rule has changed. MLB's 2013 explanation used a 23-year/five-season exemption and also exempted players who had previously signed an MLB/MiLB contract. Consequently, age alone does not uniquely determine signing status across the full 1993–2025 sample.

## Why candidates 6 and 7 were not fit

- Candidate 6 would estimate an independent amateur curve from only {training_international_n} training players.
- Candidate 7 would estimate a status main effect and age×status interaction from the same {training_international_n} observations, producing an effectively unidentified interaction.
- LOOCV would leave at most {max(training_international_n - 1, 0)} amateur observations in each relevant training fold.

The correct conclusion is **current sample cannot validate the reviewer analyst hypothesis quantitatively**, even though the contract-rule discontinuity is real and directly observed in contract structure.

## Files and preservation

- No `Model_1(translation_v4_signing_status)` folder was created.
- Existing `Model_1(translation_v3_full_age)` was read only and preserved.
- Age values in the chart combine exact researched dates with clearly labeled year-level proxies; missing ages remain missing.
"""
    (OUTPUT / "signing_status_feasibility_report.md").write_text(
        feasibility_text, encoding="utf-8"
    )

    executive_text = f"""# Executive summary — signing-status discontinuity

The reviewer feedback is conceptually correct: MLB contract treatment can jump at a regulatory boundary rather than change smoothly with age. In this sample, Shohei Ohtani, Roki Sasaki, and Oscar Colás were bonus-pool-limited international-amateur signings even though each had professional experience outside MLB.

However, the current data cannot support a new age curve. Only **{international_n} of 118** confirmed players—and only **{training_international_n} of 76** translation-training players—fall in the international-amateur group. That is below the minimum five-case threshold, so separate status curves and the age×status interaction were not estimated. The v3 model remains unchanged.

The observed amateur signings are all age 23, while current MLB rules use a combined age/service threshold (25 years and six professional seasons for pool-exempt foreign professionals). This boundary should be stored as a contract-eligibility feature for future contract-value work, but not forced into the performance translation model until more qualifying cases exist.
"""
    (OUTPUT / "executive_summary_signing_status.md").write_text(
        executive_text, encoding="utf-8"
    )

    deviations = pd.DataFrame(
        [
            {
                "decision_id": "D01",
                "prompt_suggestion": "posting and domestic_fa imply foreign_professional",
                "implemented_decision": "actual contract structure overrides mechanism label",
                "alternatives_considered": "mechanism-only classification; literal prior-professional-history classification",
                "quantitative_result": f"mechanism-only would misclassify {international_n - 1} posted NPB players (Ohtani and Sasaki); structure-first identifies {international_n} amateur cases total",
                "reason": "The feedback concerns regulatory contract status, not merely transfer mechanism.",
            },
            {
                "decision_id": "D02",
                "prompt_suggestion": "run candidates 6 and 7 only if international-amateur cases are sufficient",
                "implemented_decision": "do not run v4",
                "alternatives_considered": "fit separate linear curves; fit status dummy plus interaction",
                "quantitative_result": f"confirmed amateur n={international_n}; training amateur n={training_international_n}; threshold={MIN_AMATEUR_N}",
                "reason": "Both groups fail the pre-specified feasibility threshold; LOOCV would be unstable.",
            },
            {
                "decision_id": "D03",
                "prompt_suggestion": "estimate a discontinuity age from observed transfers",
                "implemented_decision": "report observed age 23 but use 25/6 only as the regulatory reference, not a fitted cutoff",
                "alternatives_considered": "derive a cutoff from three observations; use age alone",
                "quantitative_result": "all three amateur observations are age 23; n=3 is not sufficient to estimate a cutoff",
                "reason": "Eligibility also depends on professional seasons and historical CBA rules.",
            },
        ]
    )
    deviations.to_csv(
        OUTPUT / "signing_status_methodology_deviations.csv",
        index=False,
        encoding="utf-8-sig",
    )

    v3_file_count_after, v3_digest_after = folder_digest(V3_FOLDER)
    checks = pd.DataFrame(
        [
            ("confirmed_row_count", len(classification) == 118, len(classification), 118),
            (
                "confirmed_unique_normalized_names",
                classification["normalized_name"].nunique() == 118,
                classification["normalized_name"].nunique(),
                118,
            ),
            (
                "training_membership_count",
                int(classification["in_translation_training_76"].sum()) == 76,
                int(classification["in_translation_training_76"].sum()),
                76,
            ),
            ("international_amateur_below_threshold", international_n < 5, international_n, "<5"),
            (
                "training_international_amateur_below_threshold",
                training_international_n < 5,
                training_international_n,
                "<5",
            ),
            (
                "all_three_expected_amateur_cases_present",
                set(international["player_name"]) == {"Shohei Ohtani", "Roki Sasaki", "Oscar Colás"},
                "; ".join(sorted(international["player_name"])),
                "Oscar Colás; Roki Sasaki; Shohei Ohtani",
            ),
            (
                "classification_status_complete",
                classification["player_signing_status"].notna().all(),
                int(classification["player_signing_status"].notna().sum()),
                118,
            ),
            (
                "v3_folder_preserved",
                v3_digest_before == v3_digest_after and v3_file_count_before == v3_file_count_after,
                f"files={v3_file_count_after};sha256={v3_digest_after}",
                f"files={v3_file_count_before};sha256={v3_digest_before}",
            ),
            (
                "v4_model_correctly_not_created",
                not (PROJECT / "outputs" / "Model_1(translation_v4_signing_status)").exists(),
                (PROJECT / "outputs" / "Model_1(translation_v4_signing_status)").exists(),
                False,
            ),
            (
                "age_distribution_has_all_amateur_cases",
                len(amateur_ages) == international_n,
                len(amateur_ages),
                international_n,
            ),
        ],
        columns=["check", "passed", "observed", "expected"],
    )
    checks.to_csv(
        OUTPUT / "signing_status_validation_checks.csv", index=False, encoding="utf-8-sig"
    )

    payload = {
        "summary": {
            "confirmed_n": len(classification),
            "training_n": int(classification["in_translation_training_76"].sum()),
            "foreign_professional_n": int(
                (classification["player_signing_status"] == "foreign_professional").sum()
            ),
            "international_amateur_n": international_n,
            "unknown_n": int((classification["player_signing_status"] == "unknown").sum()),
            "training_international_amateur_n": training_international_n,
            "minimum_required_n": MIN_AMATEUR_N,
            "v4_run": proceed_v4,
            "age_available_n": int(classification["age_at_signing"].notna().sum()),
        },
        "status_summary": json_records(status_summary),
        "classification": json_records(classification),
        "age_distribution": json_records(age_distribution),
        "deviations": json_records(deviations),
        "validation": json_records(checks),
    }
    (OUTPUT / "workbook_payload.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    run_summary = {
        **payload["summary"],
        "output_folder": str(OUTPUT),
        "v3_digest_before": v3_digest_before,
        "v3_digest_after": v3_digest_after,
        "validation_all_passed": bool(checks["passed"].all()),
    }
    (OUTPUT / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
