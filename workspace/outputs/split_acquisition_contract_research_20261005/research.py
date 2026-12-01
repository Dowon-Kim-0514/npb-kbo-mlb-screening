
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Isolated research: split acquisition screening from conditional contract pricing."""
from pathlib import Path
import hashlib, json, math, os, re, unicodedata
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
R=_config.ROOT
SEED = 20261005
RNG = np.random.default_rng(SEED)
TARGET_SCOPE = "player_guarantee"  # Switch to club_total_outlay here; missing fees stay missing.
TARGET_DESCRIPTION = "player total guarantee excluding posting fee" if TARGET_SCOPE == "player_guarantee" else "club total outlay including documented posting fee"

HIST = R / "outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv"
RANK = R / "outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv"
AGE = R / "outputs/aging_curve_research_20261002/ranking_change_707.csv"
CONTRACTS = R / "Data_cleaning_2(with_fee)/_reference/contract_units_original.csv"

CPI_U = {int(key): value for key, value in _config.read_reference('annual_cpi.json')['CPI_U'].items()}
CPI_SOURCE = "https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm"
CPI_EARLY_SOURCE = "https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202401.pdf"

BAT = ["contact", "power", "discipline", "baserunning"]
PIT = ["k", "bb", "hr", "ip"]


def save(frame, name):
    frame.to_csv(O / name, index=False, float_format="%.12g")


def norm(value):
    if pd.isna(value):
        return ""
    text = str(value)
    if "," in text:
        first, rest = text.split(",", 1)
        text = rest + " " + first
    text = "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot():
    result = {}
    roots = [
        "outputs", "pipeline", "workbook_work", "document_work", "App(scouting_report_site)",
        "Data_cleaning(integration)", "Data_cleaning(tiering)", "Data_cleaning_2(with_fee)",
    ]
    for root in roots:
        base = R / root
        if not base.exists():
            continue
        for parent, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in {".git", "node_modules", "__pycache__", O.name}]
            if O in Path(parent).parents or Path(parent) == O:
                continue
            for filename in files:
                path = Path(parent) / filename
                result[str(path.relative_to(R))] = sha256(path)
    return result


if not (O / "integrity_before.json").exists():
    (O / "integrity_before.json").write_text(json.dumps(snapshot(), indent=2), encoding="utf-8")


def weighted_score(values, weights):
    matrix = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(matrix)
    denominator = valid @ weights
    return np.divide(
        np.nan_to_num(matrix) @ weights,
        denominator,
        out=np.full(len(matrix), np.nan),
        where=denominator > 0,
    )


def hedges_g(positive, negative):
    positive = np.asarray(positive, dtype=float)
    negative = np.asarray(negative, dtype=float)
    positive = positive[np.isfinite(positive)]
    negative = negative[np.isfinite(negative)]
    pooled = math.sqrt(((len(positive)-1)*positive.var(ddof=1) + (len(negative)-1)*negative.var(ddof=1)) / (len(positive)+len(negative)-2))
    correction = 1 - 3 / (4 * (len(positive) + len(negative)) - 9)
    return (positive.mean() - negative.mean()) / pooled * correction


def auc_metric(y, score):
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    pos, neg = score[y == 1], score[y == 0]
    return float(np.mean((pos[:, None] > neg[None, :]) + .5 * (pos[:, None] == neg[None, :])))


def average_precision(y, score):
    y = np.asarray(y, int)
    order = np.argsort(-np.asarray(score, float), kind="mergesort")
    ranked = y[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float((precision * ranked).sum() / max(ranked.sum(), 1))


def screen_metrics(pos, neg, weights_by_role):
    scores, labels = [], []
    role_rows = []
    for role, cats in [("batting", BAT), ("pitching", PIT)]:
        p = pos[pos.source_role.eq(role)]
        n = neg[neg.source_role.eq(role)]
        ps = weighted_score(p[["source_z_" + c for c in cats]], weights_by_role[role])
        ns = weighted_score(n[["source_z_" + c for c in cats]], weights_by_role[role])
        mean, std = np.nanmean(ns), np.nanstd(ns)
        ps, ns = (ps - mean) / max(std, 1e-12), (ns - mean) / max(std, 1e-12)
        y = np.r_[np.ones(len(ps), int), np.zeros(len(ns), int)]
        s = np.r_[ps, ns]
        threshold = np.quantile(ns, .9)
        role_rows.append((role, len(ps), len(ns), auc_metric(y, s), average_precision(y, s), float(np.mean(ps >= threshold))))
        scores.extend(s); labels.extend(y)
    y, s = np.asarray(labels), np.asarray(scores)
    threshold = np.quantile(s[y == 0], .9)
    combined = ("all_roles", int(y.sum()), int((y == 0).sum()), auc_metric(y, s), average_precision(y, s), float(np.mean(s[y == 1] >= threshold)))
    return role_rows + [combined]


def stable_partition(value):
    return int(hashlib.sha256(str(value).encode()).hexdigest()[:8], 16) % 3


h = pd.read_csv(HIST, low_memory=False)
d = pd.read_csv(RANK, usecols=lambda c: c not in {"risk_flags", "comp_details_json"}, low_memory=False)
age = pd.read_csv(AGE, low_memory=False).set_index("target_id")
contracts = pd.read_csv(CONTRACTS, low_memory=False)
h["normalized_name"] = h.normalized_name.fillna(h.player_name.map(norm))
d["normalized_name"] = d.normalized_name.fillna(d.player_name.map(norm))
h["join_norm"] = h.player_name.map(norm)
assert len(h) == 76 and len(d) == 707 and len(contracts[contracts.contract_source.eq("core_91_first_mlb")]) == 91

# Acquisition design: time-separated transferred players and deterministic thirds of current censored controls.
h["screen_period"] = np.select(
    [h.source_season.le(2014), h.source_season.between(2015, 2019)],
    ["development", "selection"], default="evaluation"
)
d["screen_partition"] = d.target_id.map(stable_partition)
period_to_partition = {"development": 0, "selection": 1, "evaluation": 2}


def empirical_weights(pos, neg, include_running):
    effects = np.array([max(hedges_g(pos["source_z_" + c], neg["source_z_" + c]), 0) for c in BAT])
    if not include_running:
        effects[-1] = 0
    if effects.sum() == 0:
        effects = np.array([1., 1., 1., 0. if not include_running else 1.])
    return effects / effects.sum(), effects


dev_pos = h[h.screen_period.eq("development")]
dev_neg = d[d.screen_partition.eq(0)]
prior_effect_file = R / "outputs/category_weighting_research_20261003/posted_vs_unposted_category_analysis.csv"
prior_effect = pd.read_csv(prior_effect_file)
prior_effect = prior_effect[
    prior_effect.comparison.eq("all_historical_76") & prior_effect.role.eq("batting")
].set_index("category").reindex(BAT)
effects_dev = prior_effect.hedges_g.clip(lower=0).to_numpy(float)
w_small_dev = effects_dev / effects_dev.sum()
w_drop_dev = effects_dev.copy(); w_drop_dev[-1] = 0; w_drop_dev = w_drop_dev / w_drop_dev.sum()
acq_alternatives = {
    "equal_25": {"batting": np.full(4, .25), "pitching": np.full(4, .25)},
    "drop_baserunning": {"batting": w_drop_dev, "pitching": np.full(4, .25)},
    "small_empirical_baserunning": {"batting": w_small_dev, "pitching": np.full(4, .25)},
}

acq_rows = []
for period, partition in period_to_partition.items():
    pos = h[h.screen_period.eq(period)]
    neg = d[d.screen_partition.eq(partition)]
    for alternative, weights in acq_alternatives.items():
        for role, n_pos, n_neg, auc, ap, top10 in screen_metrics(pos, neg, weights):
            acq_rows.append({
                "alternative": alternative, "period": period, "role": role,
                "n_transferred": n_pos, "n_current_censored": n_neg,
                "roc_auc": auc, "average_precision": ap, "top_decile_transfer_recall": top10,
                "weight_contact": weights["batting"][0], "weight_power": weights["batting"][1],
                "weight_discipline": weights["batting"][2], "weight_baserunning": weights["batting"][3],
                "pitcher_weights_frozen_equal": True,
                "control_group_warning": "current candidates are right-censored, not permanently unposted",
            })
acq = pd.DataFrame(acq_rows)

# Choose on selection hitters only. Require a material AP improvement to justify the more complex small weight.
selection = acq[(acq.period.eq("selection")) & (acq.role.eq("batting"))].set_index("alternative")
small_gain = selection.loc["small_empirical_baserunning", "average_precision"] - selection.loc["drop_baserunning", "average_precision"]
chosen_acq_structure = "small_empirical_baserunning" if small_gain > .01 else "drop_baserunning"
evaluation = acq[(acq.period.eq("evaluation")) & (acq.role.eq("batting"))].set_index("alternative")
acq_validation_pass = (
    evaluation.loc[chosen_acq_structure, "average_precision"] >= evaluation.loc["equal_25", "average_precision"]
    and evaluation.loc[chosen_acq_structure, "roc_auc"] >= evaluation.loc["equal_25", "roc_auc"]
)
deployed_acq_structure = chosen_acq_structure if acq_validation_pass else "equal_25"
acq["chosen_on_selection"] = acq.alternative.eq(chosen_acq_structure)
acq["passes_time_validation"] = np.where(acq.alternative.eq(chosen_acq_structure), acq_validation_pass, np.nan)
acq["deployed_structure"] = acq.alternative.eq(deployed_acq_structure)
save(acq, "acquisition_screen_alternatives.csv")

# Final weights re-estimated only after the structure is fixed and evaluation is recorded.
all_pos_bat = h[h.source_role.eq("batting")]
all_neg_bat = d[d.source_role.eq("batting")]
w_drop_all, effects_all = empirical_weights(all_pos_bat, all_neg_bat, False)
w_small_all, _ = empirical_weights(all_pos_bat, all_neg_bat, True)
if deployed_acq_structure == "equal_25":
    final_bat_weights = np.full(4, .25)
elif deployed_acq_structure == "small_empirical_baserunning":
    final_bat_weights = w_small_all
else:
    final_bat_weights = w_drop_all
final_weights = {"batting": final_bat_weights, "pitching": np.full(4, .25)}

# Recompute 2025 hitter domestic percentiles from original tier pools. Pitchers remain frozen.
season_cache = {}


def season(league, role, year=2025):
    key = (league, role, year)
    if key not in season_cache:
        path = R / f"Data_cleaning(tiering)/{league}/{league.lower()}_{role}_{year}.csv"
        frame = pd.read_csv(path, low_memory=False)
        season_cache[key] = frame
    return season_cache[key]


def numeric(frame, names):
    result = pd.Series(np.nan, index=frame.index)
    for name in names:
        if name in frame:
            result = result.fillna(pd.to_numeric(frame[name], errors="coerce"))
    return result


domestic = d.domestic_performance_score.copy()
d["acquisition_category_raw"] = d.source_tier_raw
for league in ["NPB", "KBO"]:
    frame = season(league, "batting")
    columns = [f"bat_{cat}_z_leaguewide" for cat in BAT]
    raw = weighted_score(frame[columns], final_bat_weights)
    volume = numeric(frame, ["PA", "pa", "advanced_PA", "npb_intl_standard_PA"])
    ref = volume.ge(50) & ~frame.position.fillna("").str.upper().eq("P") & np.isfinite(raw)
    reference = np.sort(raw[ref])
    ids = frame.player_id.astype(str).str.replace(r"\.0$", "", regex=True)
    lookup = pd.Series(raw, index=ids)
    mask = d.source_role.eq("batting") & d.source_league.eq(league)
    target_ids = d.loc[mask, "league_fit_player_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    values = target_ids.map(lookup).to_numpy(float)
    assert np.isfinite(values).all()
    percentile = 100 * (np.searchsorted(reference, values, "left") + np.searchsorted(reference, values, "right")) / (2 * len(reference))
    eligible = d.loc[mask, "source_volume"].ge(50)
    domestic.loc[mask] = np.where(eligible, percentile, np.nan)
    d.loc[mask, "acquisition_category_raw"] = values

d["fixed_age_factor"] = d.target_id.map(age.new_age_factor)
d["acquisition_screen_score"] = ((.7 * domestic + .3 * d.elite_trait_score) * d.league_strength_factor * d.fixed_age_factor * d.evidence_reliability).fillna(0)
d["acquisition_domestic_score"] = domestic
d = d.sort_values(["acquisition_screen_score", "acquisition_domestic_score", "target_id"], ascending=[False, False, True]).reset_index(drop=True)
d["acquisition_rank"] = np.arange(1, len(d) + 1)
d["acquisition_review_eligible"] = (
    d.acquisition_age.between(24, 34) & d.evidence_seasons.ge(3) & d.acquisition_domestic_score.gt(70)
    & d.mlb_acquisition_trait_gate & ~d.farm_primary_proxy.fillna(False)
    & d.sample_reliability_score.ge(45) & d.evidence_reliability.ge(.65)
    & d.acquisition_screen_score.ge(60)
)
d["acquisition_status"] = np.select(
    [d.acquisition_age.ge(35), d.acquisition_age.isna(), d.evidence_seasons.lt(3) | d.acquisition_age.lt(24), d.acquisition_review_eligible],
    ["Veteran review", "Age unverified", "Long-term prospect watch", "Acquisition review"],
    default="Watchlist",
)

# Label construction from all 91 first MLB contracts. Total guarantee excludes posting fee.
core = contracts[contracts.contract_source.eq("core_91_first_mlb")].copy()
core["normalized_name"] = core.player_name.map(norm)
core["join_norm"] = core.player_name.map(norm)
core["contract_start_year"] = pd.to_numeric(core.contract_start_year, errors="coerce")
core["contract_guarantee_usd"] = pd.to_numeric(core.contract_guarantee_usd, errors="coerce")
core["contract_years"] = pd.to_numeric(core.contract_years, errors="coerce")
core["contract_aav_usd"] = pd.to_numeric(core.contract_aav_usd, errors="coerce")
formatted = pd.read_csv(R / "outputs/npb_kbo_to_mlb_contracts_cots_20260810/npb_kbo_to_mlb_contracts_formatted.csv", low_memory=False)
formatted["join_norm"] = formatted.Player.map(norm)
core = core.merge(formatted[["join_norm", "contract_source_url", "notes_raw", "mlb_contract_terms"]], on="join_norm", how="left", validate="one_to_one")
core["original_contract_start_year"] = core.contract_start_year
core["label_audit_note"] = "Transcribed documented guarantee; no missing amount imputed"
core.loc[core.join_norm.eq("tsuyoshi wada"), "contract_start_year"] = 2012
core.loc[core.join_norm.eq("tsuyoshi wada"), "label_audit_note"] = "2012-2013 first MLB contract; original2014 was debut year; https://www.mlb.com/news/orioles-sign-lhp-tsuyoshi-wada/c-26166132"
core.loc[core.join_norm.eq("hyeon jong yang"), "label_audit_note"] = "1.3M payable upon MLB promotion; minimum guaranteed minor-league amount undocumented; excluded"
core["nominal_target_usd"] = core.contract_guarantee_usd
if TARGET_SCOPE == "club_total_outlay":
    fees = pd.to_numeric(core.posting_fee_usd, errors="coerce")
    fees = fees.where(core.transfer_mechanism.eq("posting"), 0.)
    core["nominal_target_usd"] = core.contract_guarantee_usd + fees
elif TARGET_SCOPE != "player_guarantee":
    raise ValueError("Unknown target definition")
core.loc[core.join_norm.eq('hyeon jong yang'), 'nominal_target_usd'] = np.nan
core["cpi_u_annual"] = core.contract_start_year.map(CPI_U)
core["inflation_factor_to_2025"] = CPI_U[2025] / core.cpi_u_annual
core["total_guarantee_2025_usd"] = core.nominal_target_usd * core.inflation_factor_to_2025
core["aav_2025_usd"] = core.total_guarantee_2025_usd / core.contract_years
feature_names = set(h.join_norm)
core["feature_row_available"] = core.join_norm.isin(feature_names)
core["label_status"] = np.select(
    [core.normalized_name.eq("shohei ohtani"), core.normalized_name.eq("hyeon jong yang"), core.nominal_target_usd.isna(), ~core.feature_row_available],
    ["excluded_international_amateur_bonus_pool", "excluded_conditional_MLB_salary_not_guarantee", "missing_or_undocumented_total_guarantee", "usable_label_but_no_verified_76_feature_row"],
    default="usable_for_model",
)
core["target_definition"] = TARGET_DESCRIPTION
core["reference_year"] = 2025
core["inflation_index"] = "BLS CPI-U annual average, U.S. city average, all items"
label_cols = [
    "player_name", "normalized_name", "contract_start_year", "contract_guarantee_usd", "posting_fee_usd",
    "contract_years", "contract_aav_usd", "cpi_u_annual", "inflation_factor_to_2025",
    "total_guarantee_2025_usd", "aav_2025_usd", "feature_row_available", "label_status",
    "target_definition", "reference_year", "inflation_index", "source_file", "contract_id", "original_contract_start_year", "label_audit_note", "contract_source_url", "notes_raw", "mlb_contract_terms", "transfer_mechanism",
]
save(core[label_cols], "contract_label_construction.csv")

# Model frame: 63 verified feature rows with documented guarantees; Ohtani remains excluded.
labels = core[core.label_status.eq("usable_for_model")].copy()
model = h.merge(labels[["join_norm", "contract_start_year", "contract_years", "total_guarantee_2025_usd", "aav_2025_usd"]], on="join_norm", how="inner", validate="one_to_one")
print("model join rows", len(model), flush=True)
assert len(model) == len(labels) and model.total_guarantee_2025_usd.notna().all()


def add_model_features(frame, is_candidate=False):
    out = frame.copy()
    bat_mask = out.source_role.eq("batting")
    pit_mask = out.source_role.eq("pitching")
    out["cat1"] = np.where(bat_mask, out.source_z_contact, out.source_z_k)
    out["cat2"] = np.where(bat_mask, out.source_z_power, out.source_z_bb)
    out["cat3"] = np.where(bat_mask, out.source_z_discipline, out.source_z_hr)
    out["cat4"] = np.where(bat_mask, out.source_z_baserunning, out.source_z_ip)
    out["fielding_z"] = np.where(bat_mask, pd.to_numeric(out.source_fielding_z, errors="coerce").fillna(0), 0)
    out["fielding_available"] = np.where(bat_mask, pd.to_numeric(out.source_fielding_z, errors="coerce").notna().astype(float), 0)
    if is_candidate:
        out["age"] = pd.to_numeric(out.acquisition_age, errors="coerce")
        out["projected_war"] = pd.to_numeric(out.projected_mlb_war_3yr, errors="coerce")
        out["acquisition_raw"] = pd.to_numeric(out.acquisition_category_raw, errors="coerce")
    else:
        out["age"] = pd.to_numeric(out.source_age_actual, errors="coerce") + (out.contract_start_year - out.source_season)
        out["projected_war"] = pd.to_numeric(out.impact_oof_war_3yr, errors="coerce")
        bat_values = out[["source_z_" + c for c in BAT]].to_numpy(float)
        pit_values = out[["source_z_" + c for c in PIT]].to_numpy(float)
        out["acquisition_raw"] = np.where(bat_mask, weighted_score(bat_values, final_bat_weights), weighted_score(pit_values, np.full(4, .25)))
    out["role_pitcher"] = pit_mask.astype(float)
    out["league_kbo"] = out.source_league.eq("KBO").astype(float)
    out["log_volume_model"] = np.log1p(pd.to_numeric(out.source_volume, errors="coerce"))
    out["age_missing"] = out.age.isna().astype(float)
    return out


model = add_model_features(model)
candidate_features = add_model_features(d, True)

FEATURE_SETS = {
    "acquisition_score": ["acquisition_raw", "age", "age_missing", "role_pitcher", "league_kbo", "log_volume_model"],
    "underlying_categories": ["cat1", "cat2", "cat3", "cat4", "fielding_z", "fielding_available", "age", "age_missing", "role_pitcher", "league_kbo", "log_volume_model"],
    "projected_war": ["projected_war", "age", "age_missing", "role_pitcher", "league_kbo", "log_volume_model"],
    "categories_plus_war": ["cat1", "cat2", "cat3", "cat4", "fielding_z", "fielding_available", "projected_war", "age", "age_missing", "role_pitcher", "league_kbo", "log_volume_model"],
}
METHODS = ["direct_log", "direct_dollars", "term_x_aav_log", "term_x_aav_dollars"]
ALPHAS = [.01, .1, 1., 10., 100.]


def matrix(frame, features, fit=None):
    values = frame[features].to_numpy(dtype=float)
    if fit is None:
        mean = np.nanmean(values, axis=0)
        values = np.where(np.isfinite(values), values, mean)
        std = np.std(values, axis=0)
        std[std < 1e-9] = 1
        return (values - mean) / std, (mean, std)
    mean, std = fit
    values = np.where(np.isfinite(values), values, mean)
    return (values - mean) / std


def ridge_fit(x, y, alpha):
    design = np.column_stack([np.ones(len(x)), x])
    penalty = np.eye(design.shape[1]); penalty[0, 0] = 0
    return np.linalg.pinv(design.T @ design + alpha * penalty) @ design.T @ y


war_cache = {}
def fold_safe_war(train, test):
    """Rebuild WAR inside the contract fold using only matured training outcomes.

    Existing OOF WAR may have learned from the contract evaluation player's WAR
    when it generated another player's feature. It is not reused here.
    """
    cutoff = int(test.contract_start_year.min()) if "contract_start_year" in test else 2026
    names = tuple(sorted(train.join_norm))
    testnames = tuple(test.join_norm) if "join_norm" in test else tuple(test.target_id)
    key = (names, testnames, cutoff)
    if key in war_cache:
        return war_cache[key]
    features = ["cat1", "cat2", "cat3", "cat4", "fielding_z", "fielding_available", "age", "age_missing", "role_pitcher", "league_kbo", "log_volume_model"]
    source_x = train[features].to_numpy(dtype=float)
    target_x = test[features].to_numpy(dtype=float)
    source_y = train.target_war_3yr_cumulative.to_numpy(dtype=float)
    available = np.isfinite(source_y) & train.target_window_end.lt(cutoff).to_numpy()
    def predict_one(keep, testing):
        yy = source_y[keep]
        if len(yy) < 8:
            # No future or outside-fold outcome is used to fill a sparse early fold.
            return np.full(len(testing), float(np.median(yy)) if len(yy) else 0.)
        raw = source_x[keep]
        mean = np.nanmean(raw, axis=0)
        raw = np.where(np.isfinite(raw), raw, mean)
        scale = np.std(raw, axis=0); scale[scale < 1e-9] = 1.
        xx = (raw - mean) / scale
        xt = (np.where(np.isfinite(testing), testing, mean) - mean) / scale
        bb = ridge_fit(xx, yy, 10.)
        return np.column_stack([np.ones(len(testing)), xt]) @ bb
    train_war = []
    for i in range(len(train)):
        own_out = available.copy(); own_out[i] = False
        train_war.append(predict_one(own_out, source_x[i:i+1])[0])
    test_war = predict_one(available, target_x)
    result = (np.asarray(train_war), test_war)
    war_cache[key] = result
    return result


def fit_predict(train, test, spec):
    features = FEATURE_SETS[spec["feature_set"]]
    if "projected_war" in features:
        train, test = train.copy(), test.copy()
        train["projected_war"], test["projected_war"] = fold_safe_war(train, test)
    x_train, scaling = matrix(train, features)
    x_test = matrix(test, features, scaling)
    alpha = spec["alpha"]
    method = spec["method"]
    total = train.total_guarantee_2025_usd.to_numpy(float) / 1e6
    years = train.contract_years.to_numpy(float)
    aav = train.aav_2025_usd.to_numpy(float) / 1e6
    design_test = np.column_stack([np.ones(len(x_test)), x_test])
    if method == "direct_log":
        pred = np.exp(design_test @ ridge_fit(x_train, np.log(total), alpha))
        years_pred = np.full(len(test), np.nan); aav_pred = np.full(len(test), np.nan)
    elif method == "direct_dollars":
        pred = np.maximum(design_test @ ridge_fit(x_train, total, alpha), 0)
        years_pred = np.full(len(test), np.nan); aav_pred = np.full(len(test), np.nan)
    elif method == "term_x_aav_log":
        years_pred = np.exp(design_test @ ridge_fit(x_train, np.log(years), alpha))
        aav_pred = np.exp(design_test @ ridge_fit(x_train, np.log(aav), alpha))
        years_pred = np.clip(years_pred, 1, train.contract_years.max())
        pred = years_pred * aav_pred
    else:
        years_pred = np.clip(design_test @ ridge_fit(x_train, years, alpha), 1, train.contract_years.max())
        aav_pred = np.maximum(design_test @ ridge_fit(x_train, aav, alpha), 0)
        pred = years_pred * aav_pred
    return pred * 1e6, years_pred, aav_pred * 1e6


def metric_values(actual, predicted):
    actual = np.asarray(actual, float); predicted = np.maximum(np.asarray(predicted, float), 1)
    error = predicted - actual
    return {
        "log_mae": float(np.mean(np.abs(np.log(predicted) - np.log(actual)))),
        "dollar_mae": float(np.mean(np.abs(error))),
        "dollar_median_ae": float(np.median(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def folds(frame, k=5):
    order = np.argsort(frame.contract_start_year.to_numpy() + frame.role_pitcher.to_numpy() * .01, kind="mergesort")
    groups = np.empty(len(frame), int)
    groups[order] = np.arange(len(frame)) % min(k, len(frame))
    return groups


SPECS = [dict(feature_set=f, method=m, alpha=a) for f in FEATURE_SETS for m in METHODS for a in ALPHAS]


def cv_predictions(frame, spec, k=5):
    groups = folds(frame, k)
    prediction = np.full(len(frame), np.nan)
    for group in np.unique(groups):
        train = frame.iloc[np.flatnonzero(groups != group)]
        test = frame.iloc[np.flatnonzero(groups == group)]
        prediction[groups == group] = fit_predict(train, test, spec)[0]
    return prediction


def choose_spec(frame, return_table=False):
    rows = []
    actual = frame.total_guarantee_2025_usd.to_numpy(float)
    for spec in SPECS:
        prediction = cv_predictions(frame, spec)
        metrics = metric_values(actual, prediction)
        abs_log = np.abs(np.log(np.maximum(prediction, 1)) - np.log(actual))
        rows.append({**spec, **metrics, "log_mae_se": abs_log.std(ddof=1) / math.sqrt(len(abs_log)), "feature_count": len(FEATURE_SETS[spec["feature_set"]])})
    table = pd.DataFrame(rows)
    spec = choose_from_table(table)
    return (spec, table) if return_table else spec


def choose_from_table(table):
    best = table.sort_values("log_mae").iloc[0]
    eligible = table[table.log_mae.le(best.log_mae + best.log_mae_se)].copy()
    method_complexity = {"direct_log": 0, "direct_dollars": 1, "term_x_aav_log": 2, "term_x_aav_dollars": 3}
    eligible["method_complexity"] = eligible.method.map(method_complexity)
    selected = eligible.sort_values(["feature_count", "method_complexity", "log_mae", "alpha"]).iloc[0]
    spec = {"feature_set": selected.feature_set, "method": selected.method, "alpha": float(selected.alpha)}
    return spec


development = model[model.contract_start_year.le(2017)].reset_index(drop=True)
time_eval = model[model.contract_start_year.ge(2018)].reset_index(drop=True)
assert len(development) >= 35 and len(time_eval) >= 8

# Nested leave-one-player-out resampling. Each outer player is absent from fitting and inner selection.
nested_pred, nested_base, selected_mix = [], [], []
nested_intervals=[]
family_pred = {"method:" + m: [] for m in METHODS}
family_pred.update({"input:" + f: [] for f in FEATURE_SETS})
for index in range(len(development)):
    inner = development.drop(index=index).reset_index(drop=True)
    outer = development.iloc[[index]]
    selected, inner_table = choose_spec(inner, True)
    nested_pred.append(fit_predict(inner, outer, selected)[0][0])
    nested_base.append(float(inner.total_guarantee_2025_usd.median()))
    selected_mix.append(json.dumps(selected, sort_keys=True))
    # Outer evaluation player is excluded from calibration and interval design,
    # as well as point-model fitting and model selection.
    inner_pred = cv_predictions(inner, selected)
    inner_resid = np.abs(np.log(inner.total_guarantee_2025_usd.to_numpy()) - np.log(np.maximum(inner_pred,1)))
    inner_space, inner_scale = matrix(inner, FEATURE_SETS[selected['feature_set']])
    outer_space = matrix(outer, FEATURE_SETS[selected['feature_set']], inner_scale)
    nearest = np.argsort(np.sum((inner_space-outer_space[0])**2,axis=1))[:15]
    for nominal in [.8,.9]:
        for interval_method, residuals in [('global_log_conformal',inner_resid),('local15_log_conformal',inner_resid[nearest])]:
            ordered=np.sort(residuals);rank=min(len(ordered),math.ceil((len(ordered)+1)*nominal));qvalue=ordered[rank-1]
            point=nested_pred[-1]
            nested_intervals.append(dict(player_name=outer.player_name.iloc[0],interval_method=interval_method,nominal_coverage=nominal,actual=outer.total_guarantee_2025_usd.iloc[0],point=point,low=point*np.exp(-qvalue),high=point*np.exp(qvalue),calibration_n=len(residuals)))
    for family, values in family_pred.items():
        field, value = family.split(":", 1)
        field = "feature_set" if field == "input" else field
        family_spec = choose_from_table(inner_table[inner_table[field].eq(value)])
        values.append(fit_predict(inner, outer, family_spec)[0][0])
    if index % 10 == 0:
        print(f"Nested validation {index + 1}/{len(development)}", flush=True)

selected_spec, target_table = choose_spec(development, True)
target_table["selected_by_one_se_rule"] = (
    target_table.feature_set.eq(selected_spec["feature_set"])
    & target_table.method.eq(selected_spec["method"])
    & target_table.alpha.eq(selected_spec["alpha"])
)
target_table["target_reference_year"] = 2025
target_table["target_definition"] = TARGET_DESCRIPTION
target_table["development_n"] = len(development)
save(target_table, "contract_target_comparison.csv")

time_pred = fit_predict(development, time_eval, selected_spec)[0]
time_base = np.full(len(time_eval), development.total_guarantee_2025_usd.median())
evaluation_detail = []
family_metrics = []
for family, predictions in family_pred.items():
    field, value = family.split(":", 1)
    field = "feature_set" if field == "input" else field
    spec = choose_from_table(target_table[target_table[field].eq(value)])
    family_time_pred = fit_predict(development, time_eval, spec)[0]
    for evaluation_name, frame, pred, base in [
        ("nested_leave_one_player_out_development", development, np.array(predictions), np.array(nested_base)),
        ("time_ordered_holdout_2018_plus", time_eval, family_time_pred, time_base),
    ]:
        family_metrics.append(dict(family=family, evaluation=evaluation_name, n=len(frame), **metric_values(frame.total_guarantee_2025_usd, pred), baseline_log_mae=metric_values(frame.total_guarantee_2025_usd, base)["log_mae"], baseline_dollar_mae=metric_values(frame.total_guarantee_2025_usd, base)["dollar_mae"], development_selected_spec=json.dumps(spec), selection_excludes_evaluation_player=True))
save(pd.DataFrame(family_metrics), "contract_family_vs_baseline.csv")
comparison_rows = []
for evaluation, frame, predictions, baseline in [
    ("nested_leave_one_player_out_development", development, np.array(nested_pred), np.array(nested_base)),
    ("time_ordered_holdout_2018_plus", time_eval, time_pred, time_base),
]:
    for j, row in frame.reset_index(drop=True).iterrows():
        evaluation_detail.append(dict(evaluation=evaluation, player_name=row.player_name, contract_year=row.contract_start_year, actual_2025_usd=row.total_guarantee_2025_usd, predicted_2025_usd=predictions[j], baseline_2025_usd=baseline[j]))
    for name, values in [("selected_model", predictions), ("constant_training_median", baseline)]:
        comparison_rows.append({
            "evaluation": evaluation, "model": name, "n": len(frame),
            "evaluation_year_min": int(frame.contract_start_year.min()), "evaluation_year_max": int(frame.contract_start_year.max()),
            **metric_values(frame.total_guarantee_2025_usd, values),
            "selected_feature_set": selected_spec["feature_set"] if name == "selected_model" else "none",
            "selected_method": selected_spec["method"] if name == "selected_model" else "median",
            "selected_alpha": selected_spec["alpha"] if name == "selected_model" else np.nan,
            "evaluation_players_excluded_from_fit_and_selection": True,
        })
comparison = pd.DataFrame(comparison_rows)
save(comparison, "contract_model_vs_baseline.csv")
save(pd.DataFrame(evaluation_detail), "contract_evaluation_players.csv")

def better_than_baseline(evaluation, metric):
    rows = comparison[comparison.evaluation.eq(evaluation)].set_index("model")
    return rows.loc["selected_model", metric] < rows.loc["constant_training_median", metric]

model_validated = all(
    better_than_baseline(evaluation, metric)
    for evaluation in comparison.evaluation.unique()
    for metric in ["log_mae", "dollar_mae"]
)

# Fixed selected specification: OOF residuals for conformal calibration; final time holdout remains untouched.
dev_oof = np.full(len(development), np.nan)
for i in range(len(development)):
    train = development.drop(index=i).reset_index(drop=True)
    dev_oof[i] = fit_predict(train, development.iloc[[i]], selected_spec)[0][0]
dev_abs_log_resid = np.abs(np.log(development.total_guarantee_2025_usd.to_numpy()) - np.log(np.maximum(dev_oof, 1)))


def conformal_quantile(values, coverage):
    values = np.sort(np.asarray(values, float))
    rank = min(len(values), math.ceil((len(values) + 1) * coverage))
    return float(values[rank - 1])


def wilson_lower(successes, trials, z=1.6448536269514722):
    """One-sided 90% Wilson lower bound for a binomial proportion."""
    if trials <= 0:
        return np.nan
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = proportion + z * z / (2 * trials)
    margin = z * math.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials))
    return (center - margin) / denominator


def standardized_space(train, test):
    return matrix(test, FEATURE_SETS[selected_spec["feature_set"]], matrix(train, FEATURE_SETS[selected_spec["feature_set"]])[1])


dev_space, dev_scaling = matrix(development, FEATURE_SETS[selected_spec["feature_set"]])
eval_space = matrix(time_eval, FEATURE_SETS[selected_spec["feature_set"]], dev_scaling)


def local_q(points, reference_points, residuals, coverage, exclude_self=False, k=15):
    output = []
    for i, point in enumerate(points):
        distance = np.sqrt(np.sum((reference_points - point) ** 2, axis=1))
        if exclude_self and len(points) == len(reference_points):
            distance[i] = np.inf
        selected = np.argsort(distance)[:min(k, np.isfinite(distance).sum())]
        output.append(conformal_quantile(residuals[selected], coverage))
    return np.asarray(output)


coverage_rows = []
interval_cache = {}
for nominal in [.8, .9]:
    global_q = conformal_quantile(dev_abs_log_resid, nominal)
    local_dev_q = local_q(dev_space, dev_space, dev_abs_log_resid, nominal, True)
    local_eval_q = local_q(eval_space, dev_space, dev_abs_log_resid, nominal)
    for method, frame, pred, qvalues, evaluation in [
        ("global_log_conformal", development, dev_oof, np.full(len(development), global_q), "development_oof"),
        ("local15_log_conformal", development, dev_oof, local_dev_q, "development_oof"),
        ("global_log_conformal", time_eval, time_pred, np.full(len(time_eval), global_q), "time_ordered_holdout_2018_plus"),
        ("local15_log_conformal", time_eval, time_pred, local_eval_q, "time_ordered_holdout_2018_plus"),
    ]:
        low, high = pred * np.exp(-qvalues), pred * np.exp(qvalues)
        actual = frame.total_guarantee_2025_usd.to_numpy(float)
        width_ratio = (high - low) / np.maximum(pred, 1)
        covered = (actual >= low) & (actual <= high)
        coverage_rows.append({
            "interval_method": method, "nominal_coverage": nominal, "evaluation": evaluation,
            "n": len(frame), "covered_n": int(covered.sum()), "measured_coverage": float(covered.mean()),
            "coverage_wilson_lower_90": wilson_lower(int(covered.sum()), len(covered)),
            "median_interval_width_usd": float(np.median(high - low)),
            "median_width_to_point_ratio": float(np.median(width_ratio)),
            "calibration_n": len(development), "evaluation_excluded_from_calibration": evaluation.startswith("time_"),
        })
        interval_cache[(method, nominal, evaluation)] = (low, high, width_ratio, qvalues)
ni=pd.DataFrame(nested_intervals)
save(ni,'nested_interval_evaluation_players.csv')
for (method,nominal),qq in ni.groupby(['interval_method','nominal_coverage']):
    covered=qq.actual.between(qq.low,qq.high)
    coverage_rows.append(dict(interval_method=method,nominal_coverage=nominal,evaluation='nested_leave_one_player_out_development',n=len(qq),covered_n=int(covered.sum()),measured_coverage=covered.mean(),coverage_wilson_lower_90=wilson_lower(int(covered.sum()),len(qq)),median_interval_width_usd=(qq.high-qq.low).median(),median_width_to_point_ratio=((qq.high-qq.low)/qq.point).median(),calibration_n=int(qq.calibration_n.median()),evaluation_excluded_from_calibration=True))
coverage_table = pd.DataFrame(coverage_rows)
save(coverage_table, "interval_coverage_measured.csv")

# Pick the nominal level on development only. Global is the calibrated reference;
# local intervals are used to test whether uncertainty can be narrowed for a subset.
dev_interval = coverage_table[coverage_table.evaluation.eq("development_oof")].copy()
eligible_intervals = dev_interval[dev_interval.measured_coverage.ge(dev_interval.nominal_coverage - .05)]
if len(eligible_intervals):
    chosen_interval_row = eligible_intervals.sort_values(["median_width_to_point_ratio", "nominal_coverage"]).iloc[0]
else:
    chosen_interval_row = dev_interval.sort_values(["measured_coverage", "median_width_to_point_ratio"], ascending=[False, True]).iloc[0]
chosen_interval_method = chosen_interval_row.interval_method
chosen_nominal = float(chosen_interval_row.nominal_coverage)

# The reference width is the global conformal interval required to attain measured coverage.
# A useful withholding rule must find a development subset with a narrower local interval
# while preserving coverage; otherwise no price is supported.
dev_low, dev_high, dev_width, dev_q = interval_cache[(chosen_interval_method, chosen_nominal, "development_oof")]
local_dev_low, local_dev_high, local_dev_width, local_dev_q = interval_cache[("local15_log_conformal", chosen_nominal, "development_oof")]
dev_actual = development.total_guarantee_2025_usd.to_numpy(float)
global_width_threshold = float(np.median(dev_width))

def nearest_other_distance(points):
    result = []
    for i, point in enumerate(points):
        distance = np.sqrt(np.sum((points - point) ** 2, axis=1)); distance[i] = np.inf
        result.append(distance.min())
    return np.asarray(result)

dev_support = nearest_other_distance(dev_space)
support_threshold = float(np.quantile(dev_support, .95))
eval_support = np.min(np.sqrt(((eval_space[:, None, :] - dev_space[None, :, :]) ** 2).sum(axis=2)), axis=1)
eval_low, eval_high, eval_width, eval_q = interval_cache[(chosen_interval_method, chosen_nominal, "time_ordered_holdout_2018_plus")]
local_eval_low, local_eval_high, local_eval_width, local_eval_q = interval_cache[("local15_log_conformal", chosen_nominal, "time_ordered_holdout_2018_plus")]

rule_rows = []
rule_definitions = [
    ("global_width_ratio", dev_width <= global_width_threshold, eval_width <= global_width_threshold, dev_low, dev_high, eval_low, eval_high, chosen_interval_method, False),
    ("training_support", dev_support <= support_threshold, eval_support <= support_threshold, dev_low, dev_high, eval_low, eval_high, chosen_interval_method, False),
    ("local_narrower_than_global", local_dev_width < global_width_threshold, local_eval_width < global_width_threshold, local_dev_low, local_dev_high, local_eval_low, local_eval_high, "local15_log_conformal", True),
    ("local_narrower_and_support", (local_dev_width < global_width_threshold) & (dev_support <= support_threshold), (local_eval_width < global_width_threshold) & (eval_support <= support_threshold), local_dev_low, local_dev_high, local_eval_low, local_eval_high, "local15_log_conformal", True),
]
for name, dev_keep, eval_keep, rule_dev_low, rule_dev_high, rule_eval_low, rule_eval_high, interval_method, narrows_global in rule_definitions:
    for evaluation_name, keep, actual, low, high in [
        ("development_oof", dev_keep, dev_actual, rule_dev_low, rule_dev_high),
        ("time_ordered_holdout_2018_plus", eval_keep, time_eval.total_guarantee_2025_usd.to_numpy(float), rule_eval_low, rule_eval_high),
    ]:
        rule_rows.append({
            "rule": name, "evaluation": evaluation_name, "n": len(keep), "retained_n": int(keep.sum()),
            "retained_fraction": float(keep.mean()),
            "measured_coverage_retained": float(np.mean((actual[keep] >= low[keep]) & (actual[keep] <= high[keep]))) if keep.any() else np.nan,
            "coverage_wilson_lower_90": wilson_lower(int(((actual[keep] >= low[keep]) & (actual[keep] <= high[keep])).sum()), int(keep.sum())) if keep.any() else np.nan,
            "width_ratio_threshold": global_width_threshold if ("width" in name or "narrower" in name) else np.nan,
            "support_distance_threshold": support_threshold if "support" in name else np.nan,
            "interval_method": interval_method, "nominal_coverage": chosen_nominal,
            "narrows_global_calibrated_interval": narrows_global,
        })

# Candidate experimental inference is used only to compare withholding counts unless validation passes.
full_selected_spec, _ = choose_spec(model, True)
candidate_point, candidate_term, candidate_aav = fit_predict(model, candidate_features, full_selected_spec)
full_oof = np.full(len(model), np.nan)
for i in range(len(model)):
    full_oof[i] = fit_predict(model.drop(index=model.index[i]).reset_index(drop=True), model.iloc[[i]], full_selected_spec)[0][0]
full_resid = np.abs(np.log(model.total_guarantee_2025_usd.to_numpy()) - np.log(np.maximum(full_oof, 1)))
full_space, full_scaling = matrix(model, FEATURE_SETS[full_selected_spec["feature_set"]])
cand_space = matrix(candidate_features, FEATURE_SETS[full_selected_spec["feature_set"]], full_scaling)
global_cand_q = np.full(len(d), conformal_quantile(full_resid, chosen_nominal))
local_cand_q = local_q(cand_space, full_space, full_resid, chosen_nominal)
global_cand_low, global_cand_high = candidate_point * np.exp(-global_cand_q), candidate_point * np.exp(global_cand_q)
local_cand_low, local_cand_high = candidate_point * np.exp(-local_cand_q), candidate_point * np.exp(local_cand_q)
global_cand_width = (global_cand_high - global_cand_low) / np.maximum(candidate_point, 1)
local_cand_width = (local_cand_high - local_cand_low) / np.maximum(candidate_point, 1)
cand_support = np.min(np.sqrt(((cand_space[:, None, :] - full_space[None, :, :]) ** 2).sum(axis=2)), axis=1)

candidate_rule_masks = {
    "global_width_ratio": global_cand_width <= global_width_threshold,
    "training_support": cand_support <= support_threshold,
    "local_narrower_than_global": local_cand_width < global_width_threshold,
    "local_narrower_and_support": (local_cand_width < global_width_threshold) & (cand_support <= support_threshold),
}
for name, keep in candidate_rule_masks.items():
    narrows_global = "local_narrower" in name
    rule_rows.append({
        "rule": name, "evaluation": "2025_candidates", "n": len(keep), "retained_n": int(keep.sum()),
        "retained_fraction": float(keep.mean()), "measured_coverage_retained": np.nan,
        "coverage_wilson_lower_90": np.nan,
        "width_ratio_threshold": global_width_threshold if ("width" in name or "narrower" in name) else np.nan,
        "support_distance_threshold": support_threshold if "support" in name else np.nan,
        "interval_method": "local15_log_conformal" if narrows_global else chosen_interval_method,
        "nominal_coverage": chosen_nominal, "narrows_global_calibrated_interval": narrows_global,
    })
rule_table = pd.DataFrame(rule_rows)

# Choose on development only. A deployable rule must narrow the globally calibrated
# interval and preserve measured coverage. Support-only and global-width rules are comparisons.
dev_rules = rule_table[rule_table.evaluation.eq("development_oof")].copy()
valid_rules = dev_rules[
    dev_rules.narrows_global_calibrated_interval
    & dev_rules.retained_n.ge(5)
    & dev_rules.coverage_wilson_lower_90.ge(chosen_nominal - .05)
]
if len(valid_rules):
    chosen_rule = valid_rules.sort_values(["retained_fraction", "rule"], ascending=[False, True]).iloc[0].rule
else:
    chosen_rule = "no_supported_narrow_rule"
rule_time = rule_table[(rule_table.rule.eq(chosen_rule)) & rule_table.evaluation.eq("time_ordered_holdout_2018_plus")]
rule_time_pass = bool(len(rule_time) and rule_time.retained_n.iloc[0] >= 3 and rule_time.coverage_wilson_lower_90.iloc[0] >= chosen_nominal - .05)
pricing_deployable = bool(model_validated and chosen_rule != "no_supported_narrow_rule" and rule_time_pass)
rule_table["chosen_rule"] = rule_table.rule.eq(chosen_rule) if chosen_rule != "no_supported_narrow_rule" else False
rule_table["contract_model_validated"] = model_validated
rule_table["pricing_deployable_after_interval_gate"] = pricing_deployable
rule_table["candidate_price_deployed"] = rule_table.chosen_rule & rule_table.evaluation.eq("2025_candidates") & pricing_deployable
save(rule_table, "withholding_rule_comparison.csv")

# Split board. Passing the predictive baseline is necessary but not sufficient;
# an interval rule must also pass the usefulness and time-ordered coverage gate.
chosen_mask = candidate_rule_masks.get(chosen_rule, np.zeros(len(d), dtype=bool)) & pricing_deployable
if chosen_rule.startswith("local_"):
    candidate_low, candidate_high = local_cand_low, local_cand_high
else:
    candidate_low, candidate_high = global_cand_low, global_cand_high
board = d[[
    "target_id", "player_name", "source_league", "source_role", "source_season", "source_position",
    "acquisition_age", "fixed_age_factor", "evidence_seasons", "source_volume", "source_ops", "source_fip", "performance_tier", "domestic_performance_score", "projected_mlb_war_3yr",
    "elite_trait_score", "league_strength_factor", "evidence_reliability", "acquisition_category_raw",
    "acquisition_domestic_score", "acquisition_screen_score", "acquisition_rank", "acquisition_review_eligible", "acquisition_status",
]].copy()
board["contract_target"] = "first MLB contract " + TARGET_DESCRIPTION + ", 2025 USD"
board["contract_point_2025_usd"] = np.where(chosen_mask, candidate_point, np.nan)
board["contract_low_2025_usd"] = np.where(chosen_mask, candidate_low, np.nan)
board["contract_high_2025_usd"] = np.where(chosen_mask, candidate_high, np.nan)
board["contract_interval_nominal"] = np.where(chosen_mask, chosen_nominal, np.nan)
board["contract_price_status"] = np.where(
    chosen_mask, "priced conditional on signing",
    "withheld: contract model did not beat the constant baseline" if not model_validated else "withheld: insufficient evidence for narrower interval coverage" if not pricing_deployable else "withheld: insufficient verified support or interval too wide",
)
board["contract_model_validated"] = model_validated
board["contract_interval_gate_passed"] = pricing_deployable
board["outputs_are_separate"] = True
save(board, "board_707_split_outputs.csv")

ok = board[board.player_name.isin(["Okamoto, Kazuma", "Tatsumi, Ryosuke"])].copy()
ok["acquisition_structure_selected_before_validation"] = chosen_acq_structure
ok["acquisition_weight_structure_deployed"] = deployed_acq_structure
ok["contract_withholding_rule"] = chosen_rule
save(ok, "okamoto_tatsumi_split_view.csv")

# Top-30 review as a supporting audit.
top30 = board.nsmallest(30, "acquisition_rank").copy()
top30["sanity_flags"] = top30.apply(lambda row: "; ".join(flag for flag, condition in [
    ("age 35+", row.acquisition_age >= 35),
    ("under 24", row.acquisition_age < 24),
    ("under 3 evidence seasons", row.evidence_seasons < 3),
    ("hitter OPS below .750", row.source_role == "batting" and row.source_ops < .750),
    ("not acquisition-review eligible", not row.acquisition_review_eligible),
] if condition) or "no predefined flag", axis=1)
save(top30, "top30_acquisition_sanity.csv")

# Decision/deviation log.
selected_mix_counts = pd.Series(selected_mix).value_counts().to_dict()
deviations = [
    ("acquisition_baserunning", "equal versus drop versus small empirical weight", f"pre-specified prior-study effects={effects_dev.tolist()}; small weights={w_small_dev.tolist()}; selection AP gain small-minus-drop={small_gain:.6f}; time validation pass={acq_validation_pass}", deployed_acq_structure, "drop/small use the completed prior separation study; equal retained because the planned change did not beat equal on the late-transfer robustness period"),
    ("acquisition_metric", "ROC AUC, average precision, top-decile recall", "all reported by role and period", "average precision primary", "rare transferred cases make precision-recall informative; AUC and top-decile recall remain checks"),
    ("contract_input", "acquisition score, categories, projected WAR, categories+WAR", f"selected={selected_spec['feature_set']}", selected_spec["feature_set"], "one-standard-error rule chooses the simplest model near the best development CV result"),
    ("contract_scale", "dollars versus log dollars", f"selected method={selected_spec['method']}", selected_spec["method"], "selected only inside development data"),
    ("contract_structure", "direct total versus term times AAV", f"selected method={selected_spec['method']}", "direct" if selected_spec["method"].startswith("direct") else "term_x_aav", "same development CV and untouched time holdout"),
    ("baseline", "trained model versus constant training median", f"validated={model_validated}", "deploy only if both resampling and time holdout beat baseline on log and dollar MAE", "prevents an attractive but unvalidated model from reaching the board"),
    ("interval", "global versus local15 log conformal at80% and90%", f"chosen={chosen_interval_method}, nominal={chosen_nominal}", chosen_interval_method, "development coverage and width only; time holdout is evaluation"),
    ("withholding", "global width, training support, local narrower-than-global, local narrower plus support", f"chosen={chosen_rule}; global calibrated width ratio={global_width_threshold:.6f}; support={support_threshold:.6f}; deployable={pricing_deployable}", chosen_rule, "a rule must narrow the globally calibrated interval and retain measured development coverage; time holdout is a deployment gate"),
    ("inflation", "nominal dollars versus CPI-U adjusted", f"reference CPI-U={CPI_U[2025]}", "2025 CPI-U dollars", "avoids mixing three decades of nominal guarantees"),
    ("final_refit", "development-selected spec versus all-label refit", f"nested selection mix={selected_mix_counts}", "all-label refit only after honest evaluation", "evaluation players remain excluded from reported evaluation; refit is deployment-only"),
]
save(pd.DataFrame(deviations, columns=["decision", "alternatives_tried", "quantitative_outcome", "final_choice", "justification"]), "separation_deviations.csv")

# Hash and validation evidence.
before = json.loads((O / "integrity_before.json").read_text(encoding="utf-8"))
after = snapshot()
changes = [{"path": path, "before": digest, "after": after.get(path, "MISSING")} for path, digest in before.items() if after.get(path) != digest]
save(pd.DataFrame(changes, columns=["path", "before", "after"]), "existing_file_changes.csv")
(O / "integrity_after.json").write_text(json.dumps(after, indent=2), encoding="utf-8")

summary = {
    "target_scope": TARGET_SCOPE,
    "target_definition": TARGET_DESCRIPTION,
    "numeric_amounts_in_source_91": int(core.contract_guarantee_usd.notna().sum()),
    "usable_total_guarantees_91": int(core.label_status.isin(['usable_for_model','usable_label_but_no_verified_76_feature_row']).sum()),
    "usable_model_rows": len(model), "development_n": len(development), "time_evaluation_n": len(time_eval),
    "acquisition_structure_selected_before_validation": chosen_acq_structure,
    "acquisition_time_validation_pass": bool(acq_validation_pass),
    "acquisition_structure_deployed": deployed_acq_structure, "final_batting_weights": final_bat_weights.tolist(),
    "selected_contract_spec_development": selected_spec, "selected_contract_spec_full_refit": full_selected_spec,
    "contract_model_validated": bool(model_validated), "chosen_interval_method": chosen_interval_method,
    "chosen_nominal_coverage": chosen_nominal, "chosen_withholding_rule": chosen_rule,
    "pricing_deployable_after_interval_gate": bool(pricing_deployable),
    "candidate_priced_n": int(chosen_mask.sum()), "existing_files_changed": len(changes),
    "cpi_sources": [CPI_SOURCE, CPI_EARLY_SOURCE],
}
(O / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
