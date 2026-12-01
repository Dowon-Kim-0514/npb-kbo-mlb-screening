
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Non-destructive data snapshot with byte-level source/destination verification."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import sys
import signal
import multiprocessing

def read_timeout(signum, frame):
    raise TimeoutError('File read/copy exceeded 10 seconds')

signal.signal(signal.SIGALRM, read_timeout)

ROOT = _config.ROOT
BASE = Path('external_input /Stats/2026 summer/project/Baseball _Data')
DEST = BASE / 'Data_set_final/scouting_data_snapshot_2026-09-12'
SKIP = {'.DS_Store', '__pycache__', '.git', 'node_modules', '.pnpm-store', '.venv', '.env', '.env.local'}

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def copy_worker(source, target, connection):
    try:
        source_hash = digest(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        if source_hash != digest(target) or source_hash != digest(source):
            raise RuntimeError('Source/destination content mismatch; existing target not overwritten')
        connection.send((source.stat().st_size, source_hash, None))
    except Exception as exc:
        connection.send((None, None, str(exc)))
    finally:
        connection.close()

def bounded_copy(source, target):
    context = multiprocessing.get_context('fork')
    parent, child = context.Pipe(duplex=False)
    worker = context.Process(target=copy_worker, args=(source, target, child))
    worker.start()
    child.close()
    try:
        if not parent.poll(4):
            raise TimeoutError('Source/destination did not respond within 4 seconds; copy not verified')
        size, checksum, error = parent.recv()
        if error:
            raise RuntimeError(error)
        return size, checksum
    finally:
        if worker.is_alive():
            worker.terminate()
        worker.join(1)
        if worker.is_alive():
            worker.kill()
            worker.join(1)
        parent.close()

def main():
    if DEST.exists() and '--resume' not in sys.argv:
        raise SystemExit(f'Refusing to overwrite existing snapshot: {DEST}')
    sources = [
        (ROOT/'analysis_work/raw_extract', '01_RAW/initial_analysis_extract', 'Initial analysis extracted files; retained as found'),
        (BASE/'claude/dataset', '01_RAW/later_source_bundle', 'Later source bundle used by age, contract and NPB audits'),
        (BASE/'zip file/dataset.zip', '01_RAW/available_archives/dataset.zip', 'Available source archive; not asserted identical to initial dataset(1차).zip'),
        (BASE/'zip file/Dataset_cleaning_1.zip', '08_LEGACY_RECEIVED/archives/Dataset_cleaning_1.zip', 'Received historical cleaning archive'),
        (ROOT/'Data_cleaning(integration)', '02_INTEGRATION/Data_cleaning(integration)', 'Current integration stage'),
        (ROOT/'Data_cleaning(tiering)', '03_TIERING/Data_cleaning(tiering)', 'Current tiering stage'),
        (ROOT/'Data_cleaning_2(with_fee)', '04_WITH_FEE/Data_cleaning_2(with_fee)', 'Contract information joined to cleaned data'),
        (ROOT/'outputs', '05_MODELS_AND_PATCHES/outputs', 'All available model inputs, outputs, age patches, fitted models and audit comparisons'),
        (BASE/'claude/Dataset_cleaning_1', '08_LEGACY_RECEIVED/claude/Dataset_cleaning_1', 'Legacy received stage; not current release'),
        (BASE/'claude/Data_cleaning(tiering)', '08_LEGACY_RECEIVED/claude/Data_cleaning(tiering)', 'Legacy received tiers; not current release'),
        (BASE/'codex/Data_cleaning(mapping)', '08_LEGACY_RECEIVED/codex/Data_cleaning(mapping)', 'Legacy mapping reference'),
    ]
    for name in ['pipeline', 'scripts', 'workbook_work', 'transition_work']:
        sources.append((ROOT/name, '06_REPRODUCTION/'+name, 'Code and supporting evidence; paths may require relocation'))
    for path in (ROOT/'analysis_work').iterdir():
        if path.name != 'raw_extract' and path.name not in SKIP:
            sources.append((path, '06_REPRODUCTION/analysis_work/'+path.name, 'Initial profiling and analysis evidence'))
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix.lower() in {'.csv', '.md', '.docx'}:
            sources.append((path, '09_REPORTS/'+path.name, 'Project reports and diagnosis outputs'))
    site = ROOT/'App(scouting_report_site)'
    for name in ['public/data','app/scouting-app.tsx','scripts/prepare_encrypted_data.py','tests','package.json']:
        sources.append((site/name, '07_WEB_RELEASE/'+name, 'Published release data or its interpretation/packaging code'))

    DEST.mkdir(parents=True, exist_ok='--resume' in sys.argv)
    manifest = []
    missing = []
    source_groups = []
    expanded = []
    for source, relative, purpose in sources:
        if source in [ROOT/'outputs', BASE/'claude/dataset']:
            expanded.extend((child, relative+'/'+child.name, purpose) for child in sorted(source.iterdir()) if child.name not in SKIP)
        else:
            expanded.append((source, relative, purpose))
    sources = expanded
    # Local processed datasets first; an unavailable Desktop source must not
    # prevent archiving the remaining independent stages.
    sources.sort(key=lambda item: (not str(item[0]).startswith(str(ROOT)), item[1]))
    for source, relative, purpose in sources:
        if not source.exists():
            missing.append({'path':str(source), 'reason':'Not found during archive creation'})
            continue
        paths = sorted(source.rglob('*')) if source.is_dir() else [source]
        count = 0
        size = 0
        failures = 0
        for path in paths:
            local = path.relative_to(source) if source.is_dir() else Path('.')
            if any(part in SKIP or part.startswith('.env') for part in local.parts):
                continue
            if path.is_symlink():
                missing.append({'path':str(path), 'reason':'Symlink not followed'})
                continue
            if not path.is_file():
                continue
            if failures >= 3:
                missing.append({'path':str(path), 'reason':'Not attempted after three read/copy failures in this source group; source availability needs review'})
                continue
            target = DEST/relative/local if source.is_dir() else DEST/relative
            try:
                verified_size, source_hash = bounded_copy(path, target)
            except (OSError, RuntimeError) as exc:
                failures += 1
                missing.append({'path':str(path), 'reason':str(exc)})
                print(f'UNVERIFIED: {path}: {exc}', flush=True)
                continue
            finally:
                signal.alarm(0)
            manifest.append({'source_path':str(path), 'snapshot_path':str(target.relative_to(DEST)),
                             'bytes':verified_size, 'sha256':source_hash, 'copy_verified':True, 'purpose':purpose})
            count += 1
            size += verified_size
        source_groups.append({'source':str(source), 'destination':relative,'files':count,'bytes':size,'purpose':purpose})
        print(f'{relative}: {count} files verified', flush=True)

    # Compare retained raw versions without merging them or claiming which is pristine.
    raw_versions = {}
    for row in manifest:
        for label in ['initial_analysis_extract/dataset','later_source_bundle']:
            prefix = '01_RAW/'+label+'/'
            if row['snapshot_path'].startswith(prefix):
                raw_versions.setdefault(row['snapshot_path'][len(prefix):], {})[label] = row['sha256']
    differences = []
    for path, hashes in sorted(raw_versions.items()):
        a = hashes.get('initial_analysis_extract/dataset')
        b = hashes.get('later_source_bundle')
        differences.append({'relative_path':path, 'initial_sha256':a,'later_sha256':b,
                            'comparison':'identical' if a and a == b else 'different_content' if a and b else 'only_initial' if a else 'only_later'})
    for filename, rows, keys in [
        ('FILE_MANIFEST.csv',manifest,['source_path','snapshot_path','bytes','sha256','copy_verified','purpose']),
        ('RAW_VERSION_COMPARISON.csv',differences,['relative_path','initial_sha256','later_sha256','comparison']),
    ]:
        with (DEST/filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)

    for pattern in ['npb_idb2_*.html','npb_idp2_*.html']:
        if not list((_config.ROOT/'tmp').glob(pattern)):
            missing.append({'path':'tmp/'+pattern, 'reason':'Historical official NPB farm-page cache used by diagnosis is no longer present; derived CSVs and source URLs retained'})
    missing.append({'path':'Original attachment dataset(1차).zip', 'reason':'Exact original attachment archive not located; retained analysis extraction and separately available dataset.zip are included without asserting archive equivalence'})
    counts = {}
    for row in differences:
        counts[row['comparison']] = counts.get(row['comparison'],0)+1
    summary = {'status':'AVAILABLE_FILES_COPIED_AND_VERIFIED_WITH_DOCUMENTED_GAPS',
               'destination':str(DEST),'files_copied':len(manifest), 'bytes_copied':sum(r['bytes'] for r in manifest),
               'sha256_verification':'All copied files match their current source byte-for-byte',
               'original_files_overwritten':False,'source_groups':source_groups,'raw_version_comparison':counts,
               'missing_or_excluded_sources':missing}
    (DEST/'ARCHIVE_STATUS.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (DEST/'README_데이터_구성과_변경사항.md').write_text('''# 데이터 전체 보관본

## 범위와 보존

기존 파일은 이동·삭제·덮어쓰기하지 않았다. 이 보관본은 현재 찾을 수 있는 원본 묶음과 단계별 가공·모델 데이터를 복사한 시점별 스냅샷이다. 과거 모든 실행에서 읽힌 파일을 기록한 완전한 실행 로그가 없으므로, 모델/패치 outputs 전체와 관련 지원자료를 넓게 포함했다. 모든 포함 파일이 최신 모델 입력이라는 뜻은 아니다.

- 01_RAW: 최초 분석 추출본과 이후 사용한 원본 묶음을 분리 보관. 원본 폴더에 들어 있다고 전부 웹에서 직접 받은 미가공 자료라고 단정하지 않는다. 계약 정리 자료 등은 파일별 성격을 확인해야 한다.
- 02_INTEGRATION: 소스 결합 및 지표 정리 단계.
- 03_TIERING: 티어와 상대점수 계산 단계.
- 04_WITH_FEE: 계약정보 결합 단계.
- 05_MODELS_AND_PATCHES: 나이 보정본, 76명 학습표본, 후보 입력, 번역/계약모델, v4/v4.1/v4.2/v4.3와 재학습 전후 결과 전체.
- 06_REPRODUCTION: 계산·검증 코드와 초기 분석자료. 원래 절대경로가 남아 있어 이 폴더에서 바로 실행 가능한 독립 배포 패키지는 아니다.
- 07_WEB_RELEASE: 배포용 데이터와 포장/표시 코드. 암호화 데이터는 사이트의 공개 키로 열리는 배포 형식이며 접근통제가 아니다.
- 08_LEGACY_RECEIVED: 초기 전달된 클리닝/매핑 비교본. 최신 결과와 혼용 금지.
- 09_REPORTS: 진단 및 기존 프로젝트 보고서. 오래된 PASS/성능 주장은 최신 감사보고서의 제한사항과 함께 읽어야 한다.

## 이번에 무엇을 바꿨는가

최근 감사 수정에서는 원본 성적 CSV를 덮어쓰지 않았다. 변경한 것은 처리 코드와 별도 파생 산출물이다.

1. 포지션 결측으로 누락된 KBO 타자 3,232개 선수-시즌을 학습 비교집단에 복구하고 재학습했다.
2. 경력 브레이크 후 WAR를 계약모델에도 다시 입력했다. 이전에는 WAR만 바뀌고 계약값은 동결되어 있었다.
3. 계약 연령 범위를 타자/투수별로 구분했다. 계약 표시 가능 후보는 409명에서 345명으로 바뀌었지만 전체 707명은 유지했다.
4. 국내 백분위를 최소 표본과 BAT/SP/RP 비교집단으로 재산정했다. 최신 추천 검토 대상은 42명이다.
5. 관측되지 않은 고급지표와 FA 잔여기간은 최신 표시용 출력에서 미확인 처리했다. KBO WAR를 만들어 넣지 않았다.
6. 앞선 버전에는 나이/리그/경력 계수, 계약 회귀 및 범위 표현의 변경도 있었다. 가공 데이터가 원래와 같은 것은 아니다. 파일명이 비슷해도 버전별로 구분해야 한다.

최신 파일: 05_MODELS_AND_PATCHES/outputs/Model_4_3(audited_release)/acquisition_opportunity_ranking_2025.csv
수정 전후: 같은 폴더의 ranking_before_after_audit.csv
미해결 문제: 같은 폴더의 AUDIT_REVIEW.md

## 검증 및 빠진 자료

FILE_MANIFEST.csv의 SHA-256은 현재 원본과 복사본의 일치를 검증한다. 역사적으로 한 번도 수정되지 않았다는 증명은 아니다.
RAW_VERSION_COMPARISON.csv는 두 원본 폴더의 같은 상대경로 파일을 비교한다. 차이가 있다고 이번 감사가 원본을 수정했다는 뜻은 아니며, 제공 시기·자료 범위·이전 처리 이력이 다를 수 있다.

최초 첨부명 dataset(1차).zip 자체의 정확한 위치는 확인하지 못했다. 최초 분석 추출본과 현재 존재하는 dataset.zip은 포함했지만 둘을 동일한 원본 압축파일이라고 단정하지 않는다.
2군 검증에 사용된 tmp/npb_idb2_*.html, tmp/npb_idp2_*.html 임시 캐시는 현재 없다. 파생 검증 CSV와 공식 URL은 보존했다. 새로 다운로드한 페이지를 당시 원본인 것처럼 대체하지 않았다.

따라서 '현존 자료 전부 복사·검증'은 완료할 수 있지만, '과거 사용했던 원본의 100% 복구'는 위 결손 때문에 완료라고 할 수 없다. 정확한 수량과 누락 항목은 ARCHIVE_STATUS.json을 확인한다.

## 현재 자료로 최선까지 했는가

아직 아니다. 중첩/시간분리 검증, 단순 기준모델과의 비교, 가중치·브레이크 민감도 및 역할별 계약 오차 분석처럼 새 데이터 없이도 추가로 할 수 있는 작업이 남아 있다. 실제 서비스타임·트래킹·미제공 WAR 확보는 별도의 데이터 보완이 필요한 문제다.
''',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'source_groups'},ensure_ascii=False,indent=2),flush=True)

if __name__ == '__main__':
    main()
