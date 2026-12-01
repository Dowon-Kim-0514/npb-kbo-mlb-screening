
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,re,zipfile
O=Path(__file__).resolve().parent;R=_config.ROOT
def read(n):return pd.read_csv(O/n)
def save(f,n):f.to_csv(O/n,index=False,float_format='%.12g')
def write(n,t):(O/n).write_text(t,encoding='utf-8')
def table(f):
    def fmt(x):return 'NA' if pd.isna(x) else f'{x:.5g}' if isinstance(x,(float,np.floating)) else str(x).replace('|','/')
    return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(x) for x in t)+' |' for t in f.itertuples(index=False,name=None))
z=read('time_ordered_deal_results.csv');summary=read('loo_coverage_width_by_option.csv');th=read('threshold_development_comparison.csv');inv=read('deal_inventory_by_cell.csv');f=read('historical_feature_provenance.csv');state=json.loads((O/'summary.json').read_text());rules=state['rules'];display=read('candidate_price_display_707.csv');named=read('named_player_comparables.csv')
# Explicitly retain unavailable trials:62 targets times24 designs.
availability=[]
for opt in z.option.unique():
    matched=set(z.loc[z.option.eq(opt),'name'])
    for x in f.itertuples():availability.append(dict(option=opt,name=x.name,year=x.year,league=x.league,role=x.group,eligible=x.name in matched,reason='evaluated using strictly earlier signings' if x.name in matched else 'missing pre-signing position/features' if not x.feature_valid else 'fewer than required earlier exact-role/position comparables'))
save(pd.DataFrame(availability),'all62_trial_availability.csv')
display['reference_deals_json']='[]' # No approved ranges/bands: do not smuggle a price through a failed display rule.
assert not rules['range_support'] and not rules['band_support']
save(display,'candidate_price_display_707.csv')
# Review every named list, making broad positional classification limitations explicit.
for i,x in named.iterrows():
    agegap=abs(x.candidate_age-x.age_at_signing)
    if x.candidate_group=='BAT':
        review='Broad infield group matches, but specific corner-power versus middle-infield profile is not matched; unsuitable as a priced reference list'
        if x.comparable=='Akinori Iwamura':review='Closest position-family reference in this list; era and power profile remain unverified; insufficient basis for a displayed range'
    else:review='Pitcher role matches exactly; no velocity, pitch shape, health or posting permission match; descriptive reference only'
    if agegap>3:review+='; age gap exceeds3 years'
    named.loc[i,'review']=review
save(named,'named_player_comparables.csv')
margin=[];rng=np.random.default_rng(20261103)
for (opt,period),g in z.assign(period=np.where(z.year>=2018,'holdout2018plus','development_pre2018')).groupby(['option','period']):
    v=g.covered.to_numpy(float)-g.random_coverage.to_numpy(float)
    draws=np.array([np.mean(rng.choice(v,len(v))) for _ in range(1000)])
    margin.append(dict(option=opt,segment=period,n=len(g),paired_margin=float(np.mean(v)),lower95=float(np.quantile(draws,.025)),upper95=float(np.quantile(draws,.975))))
save(pd.DataFrame(margin),'random_margin_uncertainty.csv')
dev=[]
for x in summary.itertuples():
    dev.append(dict(decision='features count era and range',alternative=x.option,segment=x.segment,n=x.n,coverage=x.coverage,width=x.median_width_ratio,margin=x.coverage_margin,choice='No display rule adopted',reason='Strict earlier-signing test; superiority at actionable width not established'))
for x in th.itertuples():dev.append(dict(decision='distance width display threshold',alternative=x.option,segment='development_pre2018',n=x.n,coverage=x.coverage,width=x.width_limit,margin=x.margin,choice='Rejected' if not x.accepted else 'Eligible development rule',reason=f'distance quantile{x.distance_quantile}; cutoff{x.distance_limit}; paired lower95{x.margin95_lower}; require n>=8, coverage>=.8 and lower95>0'))
for x in summary[summary.segment.eq('holdout2018plus')].itertuples():dev.append(dict(decision='coarse band fallback',alternative=x.option,segment=x.segment,n=x.n,coverage=x.band_accuracy,width=np.nan,margin=x.band_accuracy-x.random_band_accuracy,choice='Rejected',reason='Development-selected band failed later paired superiority check'))
save(pd.DataFrame(dev),'comparable_deals_deviations.csv')
hold=summary[summary.segment.eq('holdout2018plus')]
baseline=summary[summary.option.eq('balanced_k3_allera_full')]
bandrow=summary[(summary.option==rules['band_rule'])&summary.segment.isin(['development_pre2018','holdout2018plus'])]
write('display_threshold.md',f'''# Display rule fixed before candidate application

Research date: November3,2026. Current outcome: no supported rule; all707 keep the label.

The model design and display threshold were selected using only historical targets signed before2018. For each target, all reference contracts had to be signed in an earlier calendar year. No same-year ordering was invented. The2018+ segment is a subsequent check of that locked design, not a source of repeated retuning. These are retrospective, repeatedly inspected project data, not a fresh independent prospective validation.

The predeclared sensitivity grid uses distance cutoffs at the50th,75th and100th percentiles of development kth-neighbor distances, a minimum k of3/5/7, and high/low limits2/3/5. A display rule must retain at least8 historical targets, achieve coverage at least.80, and have a positive lower95% paired bootstrap margin versus random comparables at similar width. A passing development rule would then require the same coverage and superiority check on at least8 later targets. The development rule is chosen by largest retained n, then narrower width and lexical option tie-break. These adequacy and width limits are explicit research policy assumptions, not empirically identified definitions of practitioner actionability. The grid is reported in full; no cutoff was adjusted after viewing candidate yield.

Qualified development rules: {int(th.accepted.sum())}. Accordingly no distance/k/width rule is approved for display. Claiming an80% covered candidate interval would be unsupported. The null choice was written to threshold_locked_before_candidates.json before candidate records were read. File contents:

{json.dumps(rules,indent=2)}

Band boundaries use the suggested20M and60M in2025 purchasing power. The nearest-reference majority band is selected on development data, ties going to the lower band. The chosen band design has development paired lower95% margin{rules['band_development_margin95_lower']:.4f}, but later lower95% margin{rules['band_holdout_margin95_lower']:.4f} across{rules['band_holdout_n']} later targets, so it is not approved.

{table(bandrow[['option','segment','n','band_accuracy','random_band_accuracy']])}

No candidate has been given an average comparable price, model interval, point estimate, band or contract recommendation. The actual deal list is retained for named review only.
''')
write('comparable_deals_design.md',f'''# Past-transfer deal comparison research

November3,2026. Local research only. Nothing is deployed.

## Data and estimand

The62 usable first-MLB contract guarantees from the existing contract-label audit are retained. They exclude posting fees and are inflation adjusted to2025 using that audit's fixed CPI adjustments. This is a comparison with recorded deals, conditional on signing, not a prediction of what an unsigned player is worth. International amateur signings and nonmeaningful guarantees remain excluded.

{table(inv)}

There are9 KBO deals (7 hitters and2 starters) and53 NPB deals (15 hitters,25 starters and13 relievers). Seven KBO hitters have unknown pre-signing position group in the frozen source inputs, leaving55 fully usable matching-feature rows. Missing is not filled from post-signing history. A single catcher deal cannot supply3 earlier catcher references. The inventory table lists existing cells; absent cells, including KBO relievers, contain zero deals.

Matching uses source domestic seasons only: the release's S3 three-year domestic percentile and elite trait score, signing age computed as source age plus signing year minus source season, source league, and exact BAT/SP/RP role. Hitters additionally require the exact existing broad position group (infield/outfield/catcher/dh). Unknown hitter position never matches anything. Broad infield does not mean shortstop and corner slugger are interchangeable; the named review explicitly records this limitation.

source_season must precede signing year. No projected or actual MLB outcomes enter feature matching. No MLB free-agent contracts enter the reference pool. Target guarantee, term, or later MLB performance never determines similarity. Contract terms and recorded guarantees are shown only as outcomes of reference deals.

## Implemented alternatives

Twenty-four designs combine two distances, k=3/5/7, all earlier eras versus only the target's pre/post2018 regime, and full min/max versus20th–80th percentile bounds. Balanced distance gives age, percentile and trait equal standardized squared weight with a league-mismatch penalty1. Age/trait distance uses squared weights2/1/2 and league-mismatch penalty2. Standard deviations are computed from the eligible earlier feature pool only; a zero scale uses1. The options are explicit alternative modeling assumptions, not fitted causal feature weights. No guarantee is used to standardize features.

Era restriction uses a2018 cutoff as proposed. Actual transfer mechanism is not completely stratified, so this is an era sensitivity, not a posting-rule causal analysis. For candidates, all62 deals are considered before validity, exact group, and optional era restrictions. Same league is a distance feature rather than a mandatory filter because some cells are tiny; cross-league references are flagged in the review.

## Historical evaluation

Every deal is attempted under every design: all62_trial_availability.csv contains62×24=1488 rows, including unavailable targets and reasons. time_ordered_deal_results.csv records only evaluable trials. Coverage denominators are the explicitly reported evaluable n, not all62. This avoids treating insufficient history as a missed range or silently assigning prices.

For each evaluable target,300 sets of random references are drawn without replacement from the identical earlier exact-role/position/era pool at the same k. The random baseline is deliberately as constrained as matching. Full ranges and inner ranges use the identical range definition in both arms. We report coverage, median high/low width, paired target-level margin, and random coverage conditional on width within20% of the matched width. Some targets have no random draw near that width; those width-controlled comparisons are unavailable and are not silently set to zero. The margin uncertainty is target-level, not a confidence interval treating300 random sets as300 new players.

2018+ results for every design:

{table(hold[['option','n','coverage','median_width_ratio','random_coverage','random_median_width_ratio','random_similar_width_coverage','coverage_margin']])}

A simple3-reference design, with role/league breakdown:

{table(baseline[['segment','n','coverage','median_width_ratio','random_coverage','coverage_margin']])}

Raw coverage margins differ by design. No design establishes the required combination of adequate coverage, manageable width and positive random-baseline margin under the frozen decision procedure. It would be incorrect to call all matching margins negative or to advertise the most favorable one after inspecting all24 evaluations.

## Model-interval reference

matched_vs_model_intervals.csv compares matched and stored model intervals on overlapping target names. Development uses the old nested leave-one-player-out intervals; that old protocol was not strictly earlier-only and is labeled accordingly. The2018+ global80% log interval is reconstructed from its stored fixed width-to-point ratio and the unchanged stored held-out predictions; no model is retrained. The reported4.5× point width is not high/low. We convert to high/low using q=asinh(width_to_point/2), then high/low=exp(2q), so the width scales are comparable. CSV rounding is retained. The historical model intervals appear only in this evaluation table, never in candidate displays.

{table(read('matched_vs_model_intervals.csv')[['option','n','matched_coverage','matched_median_high_low','model_coverage','model_median_high_low']])}

## Candidate application and manual review

The display thresholds and rejection of the band fallback were frozen before application. Candidate counts:0 range,0 band-only,707 label. candidate_price_display_707.csv retains every release ID; approved-reference arrays are empty because no display was approved. Inspecting failed-rule comparable names does not create a candidate valuation.

named_player_comparables.csv includes the three named hitters and five top30 pitchers, with actual signing year, recorded term and2025-adjusted guarantee. The inspection design is balanced k3 all-era full range, explicitly a diagnostic fallback rather than a selected pricing rule. For the hitters, the pool is dominated by earlier middle-infield deals because the position taxonomy is broad. This is not a satisfactory power-hitter market comparison. Pitcher roles match exactly, but velocity, pitch shape, injury history and market access are absent. Age differences over3 years and cross-league cases are flagged. A plausible role label does not make these complete baseball scouting matches.

## Reproducibility and boundaries

research.py performs the prequential experiment; report.py creates this report and the integrity checks. before.json and integrity_verification.csv cover the post-deployment October research directories and the complete local release_20261103 tree, excluding Git, cache and dependency directories. Scores, curves, weights, model objects, the release and deployed website are not modified. The saved data snapshot remains through2025; this work does not update current market knowledge or actual2026 transactions.
''')
before=json.loads((O/'before.json').read_text());integrity=[]
for rel,h in before.items():
    p=R/rel;after=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'MISSING';integrity.append(dict(path=rel,before_sha256=h,after_sha256=after,unchanged=h==after))
it=pd.DataFrame(integrity);save(it,'integrity_verification.csv')
checks=[('62 original usable guarantees',len(f)==62),('positive documented guarantees',f.guarantee.gt(0).all()),('strict earlier target provenance',f.loc[f.feature_valid,'source_season'].lt(f.loc[f.feature_valid,'year']).all()),('all62 trials attempted24options',len(availability)==1488),('707 unique release candidates',len(display)==display.id.nunique()==707),('no point or interval candidate output',display[['low_2025','high_2025']].isna().all().all()),('range and band rejected before candidates',not rules['range_support'] and not rules['band_support']),('eight named candidates reviewed',named.candidate.nunique()==8),('prior outputs and release unchanged',it.unchanged.all())]
save(pd.DataFrame(checks,columns=['check','passed']),'validation_checks.csv')
write('conclusion.md',f'''# Comparable transfer deal study conclusion

November3,2026. **Defensible displayed ranges:0. Band-only displays:0. Retained labels:707.** This research did not achieve the goal of restoring a defensible price reference to candidates. It does not justify replacing “Not enough evidence to price.” No deployment was performed.

All24 proposed combinations were evaluated on strictly earlier signings. No development display rule met the joint evidence requirements. Some options show positive raw coverage margins, but matching has not established superiority to random reference sets at a historically acceptable width. Selecting the best-looking later result would repeat the project's previous selection problem.

The selected band fallback was {rules['band_rule']}. Its paired bootstrap lower95% margin over random was{rules['band_development_margin95_lower']:.4f} in development, then{rules['band_holdout_margin95_lower']:.4f} on{rules['band_holdout_n']} later targets. Band-only display is therefore not supported.

{table(bandrow[['segment','n','band_accuracy','random_band_accuracy']])}

The62 contracts are retained in the inventory, but only55 have complete pre-signing matching features. All7 KBO hitters have missing source position group. NPB has only4 infield,1 catcher and10 outfield deals; the broad infield group creates visibly weak references for the three power hitters. KBO has only2 starter deals and zero reliever deals. These are material data limits, not thresholds to loosen.

Matched versus random coverage, widths and margins for all options are in matched_vs_random.csv. The original withheld model is compared on overlapping target names in matched_vs_model_intervals.csv, with its different development protocol and width conversion disclosed. Neither its intervals nor a comparable average is used for any candidate.

All eight requested named lists were inspected. The hitter lists mix middle-infield reference profiles with corner-power candidates; pitcher lists match SP/RP but lack pitch-shape, velocity, health and availability matches. Those limitations are recorded per comparable. No named-player plausibility override was used.

The output and measurement checks pass: {all(v for k,v in checks)}. {len(it)} prior research/release files were hashed, with{int((~it.unchanged).sum())} changes or missing files. The unsuccessful display criteria are retained as research findings, not called validated prices or a completed pricing improvement. Missing position data and limited clean first-contract samples remain unresolved.

Requested files and supporting full trial records are provided. The recommended product behaviour remains the label for all707. Any future attempt needs additional verified pre-signing position/role and trait data, more historical transfer contracts, and a new validation sample; it should not relax this study's thresholds to obtain more displayed prices.
''')
assert all(v for k,v in checks)
with zipfile.ZipFile(O/'comparable_deals_research_bundle.zip','w',zipfile.ZIP_DEFLATED) as a:
    for p in sorted(O.iterdir()):
        if p.is_file() and p.suffix!='.zip':a.write(p,p.name)
print('checks',checks,'integrity_files',len(it))
