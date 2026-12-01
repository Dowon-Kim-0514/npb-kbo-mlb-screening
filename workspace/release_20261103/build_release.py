
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
from pathlib import Path
import pandas as pd, numpy as np, hashlib,json,os,re
O=Path(__file__).resolve().parent; R=O.parent; OUT=R/'outputs'; B=OUT/'baserunning_separation_20261013'; W=OUT/'window_career_research_20261009'; I=OUT/'inversion_test_redesign_20261011'; A=OUT/'aging_curve_research_20261002'; D=O/'checkout/release-static'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def manifest():
    roots=[p for p in OUT.iterdir() if p.is_dir() and (re.search(r'202610\d{2}$',p.name) or p.name=='model_generalization_audit_20260913')]
    return {str(p.relative_to(R)):sha(p) for root in roots for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
if not (O/'research_before.json').exists():(O/'research_before.json').write_text(json.dumps(manifest()))
checks=[]
def check(k,ok,v):checks.append(dict(check=k,passed=bool(ok),evidence=str(v)))
scores=pd.read_csv(B/'all_subject_screen_scores.csv'); s=scores.query("window=='three_year' and variant=='S3' and not transfer").copy().sort_values(['score','domestic','key'],ascending=[False,False,True]);s['rank']=np.arange(1,len(s)+1)
old=pd.read_json(O/'v13_display_reference.json').set_index('id');ref=pd.read_csv(OUT/'Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv',usecols=['target_id','source_tier_percentile','mlb_acquisition_trait_gate','farm_primary_proxy','sample_reliability_score','evidence_seasons']).set_index('target_id')
check('707 unique existing candidates',len(s)==s.key.nunique()==707 and set(s.key)==set(old.index),len(s))
s['league_factor']=np.where(s.league.eq('NPB'),1,.9);s['weighted_domestic']=.7*s.domestic;s['weighted_trait']=.3*s.trait
calc=(s.weighted_domestic+s.weighted_trait)*s.league_factor*s.age_factor*s.evidence
check('released score components',np.allclose(calc.fillna(0),s.score,atol=1e-8),float((calc-s.score).abs().max()))
top=pd.read_csv(B/'top30_by_variant.csv').query("window=='three_year' and variant=='S3'").sort_values('rank');check('top 30 stored ranking reproduced',list(top.key)==list(s.head(30).key),f'max age {top.age.max()}; 35+ {top.age.ge(35).sum()}')
pair=s[s.name.isin(['Okamoto, Kazuma','Tatsumi, Ryosuke'])];pair.to_csv(O/'okamoto_tatsumi_release.csv',index=False);s.head(30).to_csv(O/'top30_release.csv',index=False)
check('named case ranks',list(pair['rank'])==[3,39],list(zip(pair.name,pair['rank'],pair.score)))
ag=pd.read_csv(A/'ranking_change_707.csv');ag['calc']=ag.score_no_age*ag.new_age_factor
pairs=pd.read_csv(A/'inversion_resolution_83pairs.csv');resolved=0
for p in pairs.itertuples():
    rows=ag[(ag.source_league==p.league)&(ag.source_role==p.role)]
    a=rows[rows.player_name.eq(p.older_player)&rows.acquisition_age.eq(p.older_age)].iloc[0];b=rows[rows.player_name.eq(p.younger_player)&rows.acquisition_age.eq(p.younger_age)].iloc[0];resolved+=int(a.calc>b.calc)
check('aging-only legacy pairs',resolved==81 and len(pairs)==83,f'{resolved}/83')
def ap(pos,neg):
    y=np.r_[np.ones(len(pos)),np.zeros(len(neg))];q=y[np.argsort(-np.r_[pos,neg],kind='stable')];return np.sum(q*np.cumsum(q)/np.arange(1,len(q)+1))/len(pos)
for win,role,expected in [('single','batting',.597727),('three_year','batting',.607632),('single','pitching',.709180),('three_year','pitching',.664601)]:
    f=scores[(scores.window==win)&scores.variant.eq('S3')&scores.period.eq('evaluation')&scores.role.eq(role)];v=ap(f[f.transfer].score,f[~f.transfer].score);check('S3 AP '+win+' '+role,abs(v-expected)<1e-6,f'{v:.9f}; transfers {f.transfer.sum()}')
pit=scores.query("variant=='S3' and role=='pitching' and period=='evaluation'");g=pit[pit.window.eq('single')].set_index('key');h=pit[pit.window.eq('three_year')].set_index('key').loc[g.index]
pos=np.where(g.transfer)[0];neg=np.where(~g.transfer)[0];x=g.score.to_numpy();y=h.score.to_numpy();rng=np.random.default_rng(20261103);deltas=[]
for _ in range(10000):
    i=rng.choice(pos,len(pos));j=rng.choice(neg,len(neg));deltas.append(ap(y[i],y[j])-ap(x[i],x[j]))
lo,hi=np.quantile(deltas,[.025,.975]);delta=ap(y[pos],y[neg])-ap(x[pos],x[neg]);check('paired pitcher bootstrap',len(pos)==11 and len(neg)==110,f'delta={delta:.6f}; 95% [{lo:.6f},{hi:.6f}]; stratified paired 10000, seed 20261103')
u=pd.read_csv(I/'pair_universe.csv').query('primary_universe');metrics=scores.query("window=='three_year' and variant=='S0' and not transfer").set_index('key').metric
gap=(u.older_id.map(metrics)-u.younger_id.map(metrics))*np.where(u.role.eq('batting'),1,-1)
for win,n in [('single',443),('three_year',364)]:
    f=scores[(scores.window==win)&scores.variant.eq('S0')&~scores.transfer].set_index('key').score
    hits=int(((gap>1e-9)&(u.older_id.map(f)<u.younger_id.map(f)-1e-9)).sum());check('window-only X2 '+win,hits==n and len(u)==3550,f'{hits}/{len(u)}')
ip=pd.read_csv(B/'input_independence_proof.csv');files=['contract_input_snapshot.csv','contract_candidate_input_snapshot.csv','contract_category_snapshot.csv'];buf=b''
for n in files:
    data=(B/n).read_bytes();buf+=n.encode()+b'\0'+str(len(data)).encode()+b'\0'+data
ch=hashlib.sha256(buf).hexdigest();check('contract inputs exact; negative control detected',ip.query("window!='negative_control'").contract_input_sha256_before.eq(ch).all() and not ip.query("window=='negative_control'").byte_identical.any(),ch)
price='Not enough evidence to price'
board=[]
for t in s.itertuples():
    z=old.loc[t.key];f=ref.loc[t.key];known=pd.notna(t.age);eligible=known and 24<=t.age<35 and f.evidence_seasons>=3 and f.source_tier_percentile<30 and f.mlb_acquisition_trait_gate and not f.farm_primary_proxy and f.sample_reliability_score>=45 and t.evidence>=.65 and t.score>=60
    status='Age unverified' if not known else 'Veteran review' if t.age>=35 else 'Prospect watch' if t.age<24 or f.evidence_seasons<3 else 'Recommended' if eligible else 'Watchlist'
    board.append(dict(id=t.key,rank=t.rank,name=t.name,league=t.league,role=t.group,team=z.firstTeamTeam,position=z.position,age2025=z.age,moveAge=t.age,tier=z.performanceTier,domestic2025=z.domesticScore,sourceWAR=z.sourceWar,projectedWAR=round(z.predictedWar3yr,1) if pd.notna(z.predictedWar3yr) else None,score=t.score if known else None,screenPercentile=t.domestic,trait=t.trait,ageFactor=t.age_factor,leagueFactor=t.league_factor,reliability=t.evidence,seasons=t.window_n,similarity=z.moveProfileScore,status=status,pricing=price))
f=pd.DataFrame(board);(D/'board.json').write_text(f.to_json(orient='records',force_ascii=False,double_precision=10));nrec=int(f.status.eq('Recommended').sum())
ci=f'{delta:+.3f} (paired 95% bootstrap interval {lo:+.3f} to {hi:+.3f}; 11 transferred pitchers and 110 current controls)';cross='The interval includes zero.' if lo<=0<=hi else 'IMPORTANT: The interval excludes zero.'
notes=f'''# Acquisition board release — November 3, 2026

Data through 2025 season. All 707 candidates remain on the board; {nrec} meet the existing recommendation rules.

- EVIDENCE — MLB player fixed effects replace the hand-set age factors. Estimated production peaks at age 26. The age-only comparison resolved 81 of 83 previously flagged pairs.
- EVIDENCE — Screening and contract inputs are independent. The unchanged contract inputs match byte for byte; a deliberate contamination test detected a difference.
- POLICY — Only the hitter acquisition screen penalizes running below the comparison-group median and gives no credit above it. Approved November 3. Five held-out transferred hitters did not establish a predictive gain.
- POLICY — Both roles use three calendar seasons. Recency weights are 43.24%, 32.43%, and 24.32% before playing-time weighting; short histories shrink toward their group mean. In the window-only comparison, three-year performance inversions fell from 12.48% to 10.25%. Pitching average precision fell from 0.709 to 0.665: {ci}. {cross} This repeatedly viewed evaluation was not used to decide inclusion.
- POLICY — Every player displays “Not enough evidence to price.” Contract estimates are withheld.
- POLICY — Remaining career length is not built. Reliable MLB ages start in 2015 and many careers are unfinished. A per-season production rate does not tell us how many seasons remain.

Projected WAR is cumulative over the first three MLB seasons and rounded to one decimal; errors can span several WAR. Direct raw-stat entry remains pending. Historical transfer similarity does not measure posting eligibility, club willingness or player intent.
'''
(O/'release_notes.md').write_text(notes);(D/'methodology.txt').write_text(notes.replace('# ','').replace('**',''))
check('no candidate prices',len(f)==707 and f.pricing.eq(price).all(),'707/707')
check('WAR precision',all(pd.isna(v) or round(v,1)==v for v in f.projectedWAR),'at most one decimal')
before=json.loads((O/'research_before.json').read_text());after=manifest();check('research SHA256 unchanged',before==after,f'{len(before)} files');(O/'research_after.json').write_text(json.dumps(after))
pd.DataFrame(checks).to_csv(O/'release_validation.csv',index=False)
print(pd.DataFrame(checks).to_string(index=False));print('recommended',nrec)
assert all(c['passed'] for c in checks)
