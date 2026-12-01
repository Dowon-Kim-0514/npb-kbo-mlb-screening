
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Create reports and independently inspect the saved research outputs."""
from pathlib import Path
import hashlib, json, math, zipfile
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
R=_config.ROOT
def read(name): return pd.read_csv(O/name)
def save(d, name): d.to_csv(O/name,index=False,float_format='%.12g')
summary=json.loads((O/'results_summary.json').read_text())
acq=read('acquisition_screen_alternatives.csv')
full_screen=read('full_screen_ranking_performance.csv')
labels=read('contract_label_construction.csv')
labels.loc[labels.label_status.eq('excluded_conditional_MLB_salary_not_guarantee'),['total_guarantee_2025_usd','aav_2025_usd']]=np.nan
save(labels,'contract_label_construction.csv')
comp=read('contract_model_vs_baseline.csv')
families=read('contract_family_vs_baseline.csv')
target=read('contract_target_comparison.csv')
intervals=read('interval_coverage_measured.csv')
rules=read('withholding_rule_comparison.csv')
board=read('board_707_split_outputs.csv')
evaluations=read('contract_evaluation_players.csv')
cases=read('okamoto_tatsumi_split_view.csv')
top=read('top30_acquisition_sanity.csv')
summary['numeric_amounts_in_source_91']=int(labels.contract_guarantee_usd.notna().sum())
summary['usable_total_guarantees_91']=int(labels.label_status.isin(['usable_for_model','usable_label_but_no_verified_76_feature_row']).sum())
(O/'results_summary.json').write_text(json.dumps(summary,indent=2))
for frame,name in [(board,'board_707_split_outputs.csv'),(cases,'okamoto_tatsumi_split_view.csv'),(top,'top30_acquisition_sanity.csv')]:
    frame['contract_price_status']=frame.contract_price_status.replace('withheld: no narrower interval rule retained measured coverage','withheld: insufficient evidence for narrower interval coverage')
    save(frame,name)

# Paired player bootstrap of saved out-of-sample prediction errors.
rng=np.random.default_rng(20261005); uncertainty=[]
for evaluation,q in evaluations.groupby('evaluation',sort=False):
    y=q.actual_2025_usd.to_numpy();pred=np.maximum(q.predicted_2025_usd.to_numpy(),1);base=q.baseline_2025_usd.to_numpy()
    for name,diff in [('log_mae',np.abs(np.log(pred)-np.log(y))-np.abs(np.log(base)-np.log(y))),('dollar_mae',np.abs(pred-y)-np.abs(base-y))]:
        draw=diff[rng.integers(0,len(q),size=(5000,len(q)))].mean(axis=1)
        uncertainty.append(dict(evaluation=evaluation,metric=name,n=len(q),model_minus_baseline=diff.mean(),bootstrap95_lo=np.quantile(draw,.025),bootstrap95_hi=np.quantile(draw,.975),warning='Paired resampling of saved outer predictions; conditional on observed sample and retrospective design'))
unc=pd.DataFrame(uncertainty);save(unc,'baseline_paired_uncertainty.csv')

# Every development CV model is compared with a training-fold median, not a global label median.
q=evaluations[evaluations.evaluation.eq('nested_leave_one_player_out_development')]
dev=labels[labels.label_status.eq('usable_for_model') & labels.contract_start_year.le(2017)].copy()
h=pd.read_csv(R/'outputs/Model_4(acquisition_opportunity_v4)/historical_76_model_input_v4.csv')
# The existing saved outer median baseline is the honest reported reference; target CV
# differences are diagnostic, and family outer comparisons are the definitive comparisons.
reference=comp[(comp.evaluation.eq('nested_leave_one_player_out_development')) & comp.model.eq('constant_training_median')].iloc[0]
target['honest_outer_median_log_mae_reference']=reference.log_mae
target['honest_outer_median_dollar_mae_reference']=reference.dollar_mae
target['comparison_warning']='Development inner CV is for selection; outer family results provide selection-excluded evaluation'
save(target,'contract_target_comparison.csv')

# Expand the decision file with measured alternative results, not only the winner.
deviations=read('separation_deviations.csv')
extra=[]
for name,g in target.groupby('feature_set'):
    z=g.loc[g.log_mae.idxmin()]
    extra.append(dict(decision='input_alternative_'+name,alternatives_tried='80-grid development CV; compare four input families',quantitative_outcome=f'best inner log MAE={z.log_mae:.6f}, dollar MAE={z.dollar_mae:.2f}; method={z.method}, alpha={z.alpha:g}',final_choice=summary['selected_contract_spec_development']['feature_set'],justification='One-standard-error parsimony; family outer evaluation in separate CSV; WAR refitted inside each fold'))
for name,g in target.groupby('method'):
    z=g.loc[g.log_mae.idxmin()]
    extra.append(dict(decision='target_alternative_'+name,alternatives_tried='direct/log total and term times AAV in dollars/log dollars',quantitative_outcome=f'best inner log MAE={z.log_mae:.6f}, dollar MAE={z.dollar_mae:.2f}; input={z.feature_set}',final_choice=summary['selected_contract_spec_development']['method'],justification='Same labels and folds; simpler direct model allowed if near best'))
for x in rules[rules.evaluation.eq('2025_candidates')].itertuples():
    z=rules[(rules.rule.eq(x.rule))&rules.evaluation.eq('time_ordered_holdout_2018_plus')].iloc[0]
    extra.append(dict(decision='withholding_alternative_'+x.rule,alternatives_tried='global width, support, local narrower, local narrower plus support',quantitative_outcome=f'candidate survivors={x.retained_n}/{x.n}; time survivors={z.retained_n}, coverage={z.measured_coverage_retained:.6f}, Wilson90 lower={z.coverage_wilson_lower_90:.6f}',final_choice=summary['chosen_withholding_rule'],justification='A small selected subset does not establish reliable conditional coverage; confidence-bound requirement is an explicit research policy'))
extra += [
 dict(decision='contract_age_alignment',alternatives_tried='historical last-Asia season age versus first-contract season age',quantitative_outcome='All62 historical contracts start1year after their verified source season; age predictor shifts+1 consistently',final_choice='First-contract-season age in training, forecast acquisition age for candidates',justification='Align the predictor clock; no aging coefficient is changed. Historical centered model comparisons are invariant to the common shift; candidate support counts can change'),
 dict(decision='complete_screen_audit',alternatives_tried='category-only separation vs full board formula including age, league, traits and career evidence',quantitative_outcome='See full_screen_ranking_performance.csv; frozen2025 equal score matches all707 prior aging-study scores',final_choice='equal retained; both reduced-running complete screens fail late-period superiority',justification='Historical career counts and volumes rebuilt only through each source season from stable IDs; source-age plus1 uses the unchanged aging curve'),
 dict(decision='label_audit',alternatives_tried='use all numeric69 vs exclude conditional Yang salary',quantitative_outcome='69 numeric;68 eligible documented targets;62 joined training rows; Wada contract season2014 corrected to2012',final_choice='exclude conditional salary; correct Wada only in research labels',justification='Promotion-contingent salary is not a documented unconditional guarantee'),
 dict(decision='WAR_lineage',alternatives_tried='reuse old OOF WAR vs refit in each contract fold',quantitative_outcome='All WAR-input family predictions now use only fold training players and outcomes matured before evaluation contract year',final_choice='fold-local WAR ridge with fixed alpha10',justification='Old saved OOF inputs can transmit evaluation-player outcomes through other training players; alpha10 is a transparent fixed study specification, not claimed optimal'),
 dict(decision='acquisition_evidence_reuse',alternatives_tried='prior-study weights vs train-only effects (running truncates to0)',quantitative_outcome='Prior-study positive-effect normalization yields a genuine small running weight; early train-only running effect was nonpositive',final_choice='compare prior-study small versus prior-study dropped and equal',justification='Meets empirical small-weight comparison; historical subjects already informed prior study, so this is retrospective robustness rather than a new independent discovery test'),
 dict(decision='interval_confidence',alternatives_tried='raw retained coverage vs one-sided90% Wilson lower bound',quantitative_outcome=f'final price count={summary["candidate_priced_n"]}/707',final_choice='confidence bound >= nominal minus5 percentage points',justification='90% confidence and5pp tolerance are stated policy choices; neither is an empirically discovered universal threshold'),
]
save(pd.concat([deviations,pd.DataFrame(extra)],ignore_index=True).drop_duplicates('decision',keep='last'),'separation_deviations.csv')

def table(frame,cols=None):
    frame=frame[cols] if cols else frame
    rows=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    for vals in frame.itertuples(index=False,name=None):
        formatted=[]
        for v in vals:
            if pd.isna(v):formatted.append('NA')
            elif isinstance(v,(float,np.floating)):formatted.append(f'{v:.6g}')
            else:formatted.append(str(v).replace('|','/'))
        rows.append('| '+' | '.join(formatted)+' |')
    return '\n'.join(rows)

selected=summary['acquisition_structure_selected_before_validation']
deployed=summary['acquisition_structure_deployed']
metrics=acq[acq.role.eq('batting')][['alternative','period','n_transferred','n_current_censored','roc_auc','average_precision','top_decile_transfer_recall','weight_baserunning']]
full_metrics=full_screen[full_screen.role.eq('batting')]
design=f'''# Acquisition screen design

Research snapshot: 2025 candidates. Report finalized 2026-10-06. Current site unchanged.

The acquisition score answers which players deserve an MLB acquisition review. Conditional contract pricing is a separate output. Contract amounts, quantiles and widths do not enter the acquisition rank.

## Alternatives and measured ranking performance

Equal25 is the incumbent. The other two alternatives normalize the positive category Hedges g values in the completed category-weight study. One removes running and renormalizes the three batting categories. The other retains the positive running effect at its empirically derived small share. All three are explicitly compared. Pitcher category weights remain25% each.

{table(metrics)}

The table above measures the category component. The following evaluates the complete score used on the board, including domestic percentile, elite traits, fixed age, league and evidence factors. Historical career evidence is truncated at each source season and linked by stable source ID. The acquisition age is the source-season age plus1. The complete equal2025 score exactly reproduces the prior aging-study score for all707 candidates.

{table(full_metrics)}

Average precision is primary because historical transfers are rare in the comparison pool. ROC AUC reports pairwise ordering. Top-decile recall reports how many transfers score above the90th percentile of current controls. Constant baselines are ROC AUC0.5 and AP equal to the transfer prevalence for the evaluated cohort. AP depends on that prevalence and cannot be compared across periods as if the populations were identical.

Historical source seasons through2014 form the early period;2015-2019 is the selection period;2020 onward is the late robustness period. Current candidates are deterministically assigned by a hash of target ID to separate control thirds. These controls are a2025 snapshot, not historical risk sets observed at each posting date. A player who transfers later is censored today. This evaluates transferred versus censored candidates, not posting versus permanently unposted players.

The selection-period choice was `{selected}`. Its late-period result did not support adopting it, so `{deployed}` is retained in the707-row split board. A positive historical separation effect does not establish that dropping a feature improves acquisition ranking. The late hitter group is only5 players. The existing prior-study subjects also informed these weights, so the late-period result is a robustness check, not a new untouched external test. No calibrated probability of posting is claimed.

## Board formula and age

The current domestic percentile and existing elite-trait score feed `(0.7*domestic + 0.3*trait)*league*fixed_age*evidence`. The coefficient from the prior MLB fixed-effects curve is read unchanged for every target. This formula contains no predicted contract amount. It also does not claim to be a newly trained MLB WAR model. The user’s acquisition-purpose wording combines projected contribution and transfer plausibility; this research validates only the specified transfer-ranking screen, and a future projected-contribution board requires a separate outcome validation.

Full score rank and review eligibility are displayed separately. Existing age24-34, career evidence, first-team proxy, sample, and trait gates are retained. A high all707 rank does not override a failed review gate. After sorting, eligibility is calculated from the correctly aligned domestic score column.

## Top30 review

{table(top[['acquisition_rank','player_name','source_role','acquisition_age','source_ops','acquisition_review_eligible','sanity_flags']])}

This checks known age, evidence, first-team proxy and batting OPS against stored data. It does not establish posting permission, service days, medical condition or external scouting availability. Low-OPS players remain near the top under the retained incumbent; this is a known limitation and is explicitly reported rather than fixed with a case-specific weight. Pitching specialists require role/context review. Single-season coverage and remaining career length were not changed.
'''
(O/'acquisition_screen_design.md').write_text(design,encoding='utf-8')

family= families[['family','evaluation','n','log_mae','dollar_mae','baseline_log_mae','baseline_dollar_mae']]
rule_view=rules[['rule','evaluation','retained_n','retained_fraction','measured_coverage_retained','coverage_wilson_lower_90']]
statuses=labels.label_status.value_counts().rename_axis('disposition').reset_index(name='n')
report=f'''# Split acquisition and total-guarantee contract research

Report date: 2026-10-06. Output folder uses the research start date20261005. Status: **research outputs produced; requested improvement has unresolved validation failures; no site deployment.**

## Conclusions

The707-row board now has separate acquisition and conditional total-guarantee fields. No contract value contributes to its ordering. The planned running reduction was not adopted because late-period transfer ranking did not improve over equal weights. The contract model was rebuilt for total first-contract guarantee and compared to a training median. Even if point errors improve, a sufficiently supported narrow pricing interval has not been established. Prices are withheld for **{summary['candidate_priced_n']}/707 priced**, rather than widening a range to fill the field.

The earlier interpretation that running explains payment but not posting is too strong. Prior evidence compared historical movers with current censored candidates and, separately, the MLB FA market. Those associations do not isolate posting decisions or establish causal prices in the Asian transfer market.

The complete acquisition screen (including age, league, traits and historical career evidence) confirms the same adoption decision. In the late hitter group, equal weights produce AP0.6240/AUC0.9646 versus drop AP0.5706/AUC0.9446 and small-running AP0.5655/AUC0.9462. Only5 historical hitters are in that period. The small empirical running share is about2.65%; the dropped weights are about27.62% contact/41.76% power/30.62% discipline. These are research alternatives, not claimed universal market weights.

## Labels and units

91 assembled first-contract rows contain69 numeric amounts. Yang Hyeon-jong's1.3M is payable after MLB promotion and is excluded as a conditional salary, leaving68 potentially usable guarantee labels.62 link to verified historical features;6 documented amounts lack a verified76-feature row. There are21 undocumented/missing amounts and Ohtani remains separately excluded under international amateur bonus rules. No missing guarantee is imputed. The complete91-row disposition, source notes and URLs are in `contract_label_construction.csv`.

{table(statuses)}

Wada's8.15M two-year contract belongs to2012-2013; the earlier2014 season in the source corresponds to his MLB debut. This correction is recorded only in new labels. Evidence: [Orioles first-contract announcement](https://www.mlb.com/news/orioles-sign-lhp-tsuyoshi-wada/c-26166132), [MLB's8.15M report](https://www.mlb.com/news/wada-hopes-to-pitch-before-spring-training-ends/c-41614888). Yang's source notes explicitly state promotion-contingent pay. This label audit does not independently reauthenticate every historical amount. Kikuchi's56M includes a player-controlled13M option; it is attainable without club discretion and is retained under guarantee conventions, excluding the club extension. Imanaga's53M is reported as guaranteed; club extension value is not added. Player opt-outs do not turn a club-guaranteed obligation into a club option.

Inflation uses **2025 USD**, BLS CPI-U all-items U.S. city average annual index321.943. Conversion: nominal guarantee*CPI2025/CPI(first contract season). Sources: [BLS annual table](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm), [historical1995/1996 annual indices](https://www.bls.gov/cpi/tables/supplemental-files/historical-cpi-u-202401.pdf). The official2025 annual value is used despite the table's missingOctober observation; no month was invented. This adjusts purchasing power, not MLB-specific market price growth or the present value of cash flows over the contract.

The default target is the player's guarantee excluding posting fee. `TARGET_SCOPE` is the single definition switch for club total outlay. Switching it adds only documented fees; missing posting fees block the target rather than become0. Contract year means first guaranteed season, not the date the announcement was published.

## Model comparison and evaluation

Inputs compared: incumbent acquisition-category raw score; underlying batting/pitching categories with available fielding; projected WAR; categories plus projected WAR. Methods compared: direct total in dollars and log dollars; predicted term times annual value in dollars and log dollars. Each uses five ridge strengths, for80 specifications. All monetary labels are inflation adjusted before training. Log models produce a conditional median-style point, without an unvalidated smearing correction.

Development contracts are through2017 ({summary['development_n']} players). Evaluation contracts are2018-2025 ({summary['time_evaluation_n']} players). Inner fivefold tuning chooses a simple model within one standard error of the best log MAE. The outer development leave-one-player-out loop reruns that selection with the evaluation player omitted. Each method and input family also has its own selection-excluded outer results. A constant median is computed only from the corresponding training labels.

{table(comp[['evaluation','model','n','log_mae','dollar_mae','dollar_median_ae']])}

Selected development specification: `{summary['selected_contract_spec_development']}`. Full-label refitting is only for experimental candidate inference after reporting evaluation; it cannot change the recorded evaluation scores.

{table(family)}

Direct log total and log term-times-AAV need not be distinct statistical problems when the same linear design, penalty and complete sample are used: log(total)=log(term)+log(AAV), and linear ridge predictions add. Their difference here mainly comes from bounding predicted term to at least1 and the training maximum. Thus a tiny apparent difference is not evidence that separately predicting duration solves uncertainty. The dollar versions are also tested; all family results are provided. This remains a deliberately simple comparison, not a claim to model opt-out valuation or remaining career expectancy.

### Leakage audit and limits

Existing saved OOF WAR was not used in evaluated WAR-input models. WAR is rebuilt inside each contract fold with a fixed ridge alpha10, using only training players whose observed three-year MLB outcome ends before the evaluation contract year. Training-player WAR features also leave out the player's own outcome. Sparse early folds use an observed training median or0 when no matured outcomes exist; the lack of information is explicit. This is a conservative substitute WAR projection, not a refit/deployment of the production WAR model. Scaling and missing-value handling are fit inside the corresponding training fold.

`baseline_paired_uncertainty.csv` reports paired bootstrap intervals of the observed prediction-error advantage. Point improvements and statistical certainty are separate. The final contract gate is anyway blocked by the interval evidence. Nested resampling does not restore representativeness to a small selected transfer sample.

For the later21 contracts, model log MAE0.9624 is lower than median1.1453, but the paired95% bootstrap interval for model-minus-baseline is approximately[-0.4159,+0.0440]. It includes0. The observed dollar MAE advantage is about3.94M with interval[-8.27M,-0.48M], while median absolute dollar error is worse (10.89M versus8.52M). Thus the claim that the contract model reliably improves across metrics is not established. The CSV flag `contract_model_validated` records the narrow point-error gate only (lower average log/dollar errors in both evaluations); it does not imply reliable pricing or a deployment approval. `contract_interval_gate_passed` is false.

The time split is **retrospective**. Earlier exploratory results in this session were viewed before source-label and leakage corrections. Final code excludes evaluation players from all fitting and model selection, but this cannot be described as a prospectively locked never-seen test. Final evaluation still needs future independent contracts. Inflation normalization uses a common reference scalar and does not train on future contract outcomes. Acquisition weights from the prior research have also seen historical subjects; no independent posting discovery claim is made.

## Coverage and price withholding

Intervals are calibrated on absolute log residuals from development OOF predictions. They are empirical residual-calibrated intervals; cross-validated residual reuse, local neighborhoods, selection and time drift mean exact split-conformal conditional coverage guarantees do not follow. Development OOF coverage is a selection diagnostic. Separately, the nested outer interval evaluation leaves each player out of model fitting, selection and residual calibration, and the later-contract evaluation uses only earlier calibration data. For each outer player, calibration residuals are computed on the inner training sample; neither that player's amount nor features decide its interval quantile.

{table(intervals[['interval_method','nominal_coverage','evaluation','n','covered_n','measured_coverage','coverage_wilson_lower_90','median_width_to_point_ratio']])}

Rules compare global width-to-point ratio, training support distance, local intervals narrower than the calibrated global interval, and local narrowing plus support. Support cutoff is the95th percentile of development leave-one-out nearest-neighbor distance. Width cutoff is the measured global width-to-point ratio at the selected coverage. A narrower region must preserve coverage using a one-sided90% Wilson lower bound, allowing a stated5-percentage-point tolerance. The90% confidence level,5pp tolerance, minimum5 development/3 later retained examples, and local15 neighborhood are transparent study policies, not data-derived universal laws. Their purpose is to avoid treating7/7 or3/4 as proof of dependable coverage. Selection multiplicity is not included in the Wilson interval, so this is still optimistic rather than a guarantee.

{table(rule_view)}

Chosen final rule status: `{summary['chosen_withholding_rule']}`. Price availability is **{summary['candidate_priced_n']}/707 ({summary['candidate_priced_n']/707:.1%})**. Candidate survival under a hypothetical threshold is not verified candidate coverage. No rule is loosened to increase price count. Global intervals remain wide and the local subset is too small to justify practical pricing confidence. If new labels improve this evidence, the price field can be enabled without blending it into acquisition rank.

## Okamoto and Tatsumi

{table(cases[['player_name','acquisition_rank','acquisition_screen_score','acquisition_review_eligible','acquisition_status','contract_point_2025_usd','contract_price_status']])}

Okamoto's293 plate appearances/69 games versus his career pattern and the existing evidence coefficient remain unchanged by explicit scope. His first-contract total is not inferred from a three-year equivalent. Tatsumi's score does not create a signing recommendation when the review gate fails. Both contract fields are withheld under the same rule; a plausible-looking point does not bypass it.

## Validation disposition

1. Acquisition alternatives computed, but adoption improvement failed late-period ranking and an independent posting cohort is unavailable. Equal weights are retained provisionally.
2. All91 label rows have dispositions and provenance. Conditional Yang pay excluded; Wada year corrected. Broader source authentication remains a limitation.
3. Direct total versus term*AAV and dollars versus logs implemented and compared, including outer family baselines.
4. Models compared to the training median under nested and time-ordered evaluation. Point superiority alone does not establish a deployable pricing tool. Retrospective design limits are explicit.
5. Coverage measured on later contracts. Narrow conditional coverage is not sufficiently supported.
6. Four withholding rules compared. Final priced fraction0% reflects failed interval confidence.
7. Both named players have separate score/price dispositions.
8. Top30 reviewed using available flags. No new35+ entrants occur, but low-OPS and gate-failing high-score cases remain under the incumbent. Posting/FA permission is not verified.
9. Frozen age coefficients, prior output and site hashes are checked in `validation_checks.csv` and the hash manifests. No deployment is performed.

Therefore this is **not reported as completion of the requested model improvement**. The files provide an auditable research result with failed adoption and pricing-confidence requirements. Remaining work needs independent transfer controls and more reliable first-contract labels, rather than a discretionary change to age or running coefficients.
'''
(O/'conclusion.md').write_text(report,encoding='utf-8')
requirement_status=pd.DataFrame([
 (1,'partial','Alternatives and full formula evaluated; late5-player adoption superiority failed; controls censored and prior weights reused'),
 (2,'pass_with_source_limits','91-row disposition;69 numeric legacy entries,68 usable labels,62 feature-linked; Ohtani and conditional Yang excluded; Wada year corrected'),
 (3,'pass','Direct total and term times annual value in dollars/logs implemented; outer family comparison saved'),
 (4,'partial','Nested and time evaluation performed; time log-MAE improvement CI includes0; no reliable cross-metric improvement claim'),
 (5,'pass_measurement_failed_pricing_confidence','Outer nested and later coverage measured; narrow retained subset confidence insufficient'),
 (6,'failed_price_release','Rules compared; final availability0/707; no rule loosened'),
 (7,'pass','Both player outputs recorded; both price fields withheld'),
 (8,'partial','Top30 age/sample/OPS/gates audited; posting availability unverified and weak-OPS high-score cases remain'),
 (9,'pass','Frozen age/previous outputs/site hashes independently checked'),
],columns=['requirement','status','reason'])
save(requirement_status,'requirement_status.csv')

# Saved-output independent checks, followed by a full hash check.
checks=[]
def check(name,passed,detail): checks.append(dict(check=name,passed=bool(passed),detail=detail))
ar=pd.read_csv(R/'outputs/aging_curve_research_20261002/ranking_change_707.csv').set_index('target_id')
bb=board.set_index('target_id').reindex(ar.index)
check('707_unique_rows',len(board)==707 and board.target_id.nunique()==707,'One stable ID per player-role candidate')
check('age_coefficients_frozen',np.allclose(bb.fixed_age_factor,ar.new_age_factor,equal_nan=True,atol=1e-10,rtol=1e-10),'CSV serialization tolerance only')
check('incumbent_ranking_preserved',np.array_equal(bb.acquisition_rank,ar.new_rank),'Planned weights failed adoption gate; equal retained')
check('labels_91_disposed',len(labels)==91 and labels.label_status.notna().all(),'Full source inventory')
check('ohtani_excluded',labels[labels.normalized_name.eq('shohei ohtani')].label_status.eq('excluded_international_amateur_bonus_pool').all(),'No amateur bonus imputation')
check('conditional_salary_excluded',labels[labels.normalized_name.eq('hyeon jong yang')].label_status.eq('excluded_conditional_MLB_salary_not_guarantee').all(),'Unconditional guarantee unavailable')
check('price_gate_applied',board.contract_point_2025_usd.notna().sum()==summary['candidate_priced_n'],'Point/lower/upper withheld together')
check('no_three_year_contract_target',board.contract_target.str.contains('total guarantee').all(),'First contract total, not3year equivalent')
check('coverage_is_measured',intervals.measured_coverage.between(0,1).all(),'Later evaluation n recorded separately')
required=['acquisition_screen_design.md','acquisition_screen_alternatives.csv','contract_label_construction.csv','contract_target_comparison.csv','contract_model_vs_baseline.csv','interval_coverage_measured.csv','withholding_rule_comparison.csv','board_707_split_outputs.csv','okamoto_tatsumi_split_view.csv','separation_deviations.csv','conclusion.md']
check('requested_files_present',all((O/n).is_file() for n in required),'11 requested files')
before=json.loads((O/'integrity_before.json').read_text());changed=[]
for path,digest in before.items():
    p=R/path
    if not p.is_file(): changed.append(dict(path=path,reason='missing'));continue
    dd=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):dd.update(block)
    if dd.hexdigest()!=digest:changed.append(dict(path=path,reason='hash_changed'))
save(pd.DataFrame(changed,columns=['path','reason']),'final_existing_file_changes.csv')
check('prior_file_hashes_unchanged',not changed,f'{len(before)} files independently checked')
save(pd.DataFrame(checks),'validation_checks.csv')
assert all(x['passed'] for x in checks),checks
archive=O/'split_acquisition_contract_research_results.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(O.iterdir()):
        if p.is_file() and p!=archive:z.write(p,p.name)
print(pd.DataFrame(checks).to_string(index=False));print(unc.to_string(index=False));print(archive)
