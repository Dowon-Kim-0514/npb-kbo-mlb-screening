
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Retry only missing snapshot files; leave originals and verified copies intact."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import archive_scouting_data as archive

D = archive.DEST
WORKER = '''import sys,json,hashlib,shutil
from pathlib import Path
s,t=map(Path,sys.argv[1:])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
h=sha(s)
t.parent.mkdir(parents=True,exist_ok=True)
if not t.exists():shutil.copy2(s,t)
if sha(t)!=h or sha(s)!=h:raise RuntimeError('Content differs; existing target preserved')
print(json.dumps({'bytes':s.stat().st_size,'sha256':h}))
'''

def main():
    status=json.loads((D/'ARCHIVE_STATUS.json').read_text())
    with (D/'FILE_MANIFEST.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    known={r['source_path'] for r in rows}
    groups=sorted(status['source_groups'],key=lambda g:len(g['source']),reverse=True)
    pending=[]; unresolved=[]
    for item in status['missing_or_excluded_sources']:
        p=Path(item['path'])
        if str(p) in known:continue
        group=next((g for g in groups if p==Path(g['source']) or Path(g['source']) in p.parents),None)
        if group is None or not p.is_file():unresolved.append(item);continue
        rel=p.relative_to(group['source'])
        dest=D/group['destination']/rel
        if p==Path(group['source']):dest=D/group['destination']
        if p.name=='archive_scouting_data.py':dest=dest.with_name('archive_scouting_data_current.py')
        pending.append((p,dest,group['purpose']))
    def run(job):
        p,t,purpose=job
        try:
            result=subprocess.run([sys.executable,'-c',WORKER,str(p),str(t)],capture_output=True,text=True,timeout=30 if '--long-timeout' in sys.argv else 8,check=True)
            value=json.loads(result.stdout)
            return {'source_path':str(p),'snapshot_path':str(t.relative_to(D)),**value,'copy_verified':True,'purpose':purpose},None
        except Exception as exc:
            return None,{'path':str(p),'reason':'Retry failed: '+str(exc)[-350:]}
    print(f'Retrying {len(pending)} files',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,f in enumerate(as_completed([pool.submit(run,j) for j in pending]),1):
            row,error=f.result()
            if row:rows.append(row)
            else:unresolved.append(error)
            if i%100==0:print(f'{i}/{len(pending)} attempted',flush=True)
    keys=['source_path','snapshot_path','bytes','sha256','copy_verified','purpose']
    with (D/'FILE_MANIFEST.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    raw={}
    for r in rows:
        for label in ['initial_analysis_extract/dataset','later_source_bundle']:
            prefix='01_RAW/'+label+'/'
            if r['snapshot_path'].startswith(prefix):raw.setdefault(r['snapshot_path'][len(prefix):],{})[label]=r['sha256']
    comparisons=[]; counts={}
    for p,h in sorted(raw.items()):
        a=h.get('initial_analysis_extract/dataset');b=h.get('later_source_bundle')
        tag='identical' if a and a==b else 'different_content' if a and b else 'only_initial' if a else 'only_later'
        counts[tag]=counts.get(tag,0)+1
        comparisons.append(dict(relative_path=p,initial_sha256=a,later_sha256=b,comparison=tag))
    with (D/'RAW_VERSION_COMPARISON.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['relative_path','initial_sha256','later_sha256','comparison']);w.writeheader();w.writerows(comparisons)
    status.update(status='PARTIAL_WITH_EXPLICIT_GAPS' if unresolved else 'COMPLETE_VERIFIED',files_copied=len(rows),bytes_copied=sum(int(r['bytes']) for r in rows),missing_or_excluded_sources=unresolved,raw_version_comparison=counts)
    for g in status['source_groups']:
        subset=[r for r in rows if r['snapshot_path']==g['destination'] or r['snapshot_path'].startswith(g['destination']+'/')]
        g.update(files=len(subset),bytes=sum(int(r['bytes']) for r in subset))
    (D/'ARCHIVE_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=2))
    with (D/'MISSING_FILES.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','reason']);w.writeheader();w.writerows(unresolved)
    print(json.dumps({'verified_files':len(rows),'bytes':status['bytes_copied'],'unresolved':len(unresolved),'raw_comparison':counts},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
