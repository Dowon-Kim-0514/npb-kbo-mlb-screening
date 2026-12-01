
# Resolve workspace and interpreter through the package configuration.
import sys as _sys
from pathlib import Path as _Path
_package=next(p for p in _Path(__file__).resolve().parents if (p/'repro_config.py').exists())
_sys.path.insert(0,str(_package))
import repro_config as _config
"""Archive existing code beside data stages; never execute data pipelines."""
from pathlib import Path
import ast
import hashlib
import json
import shutil

ROOT=_config.ROOT
DEST = Path('external_input /Stats/2026 summer/project/Baseball _Data/Data_set_final/scouting_data_snapshot_2026-09-12')
CENTRAL = '06_REPRODUCTION/code_snapshot_20260913'
EXT = {'.py', '.mjs', '.R', '.r', '.Rmd', '.ipynb', '.sh'}

def main():
    assert DEST.is_dir()
    sources = sorted(p for folder in ['pipeline', 'scripts', 'workbook_work', 'transition_work', 'analysis_work']
                     for p in (ROOT / folder).rglob('*')
                     if p.is_file() and p.suffix in EXT
                     and not {'node_modules', '__pycache__', 'raw_extract'} & set(p.parts))
    by_stem = {p.stem: p for p in sources}
    stages = {
        '01_RAW': ['profile_datasets', 'find_cross_league_candidates', 'inventory_sources'],
        '02_INTEGRATION/Data_cleaning(integration)': ['common', 'inventory_sources', 'stage1_integration', 'final_qa', 'build_validation_workbook'],
        '03_TIERING/Data_cleaning(tiering)': ['common', 'stage2_tiering', 'final_qa', 'build_validation_workbook'],
        '04_WITH_FEE/Data_cleaning_2(with_fee)': ['build_data_cleaning_2_with_fee', 'build_fee_integration_review'],
        '09_REPORTS': ['diagnose_npb_minor_contamination'],
    }
    models = {
        'npb_kbo_to_mlb_mapping_20260805': ['build_transition_mapping', 'qa_and_report', 'build_review_workbook', 'build_non_posted_contracts'],
        'npb_kbo_to_mlb_all_players_20260810': ['build_all_confirmed_asian_transfers', 'build_all_confirmed_players_review'],
        'npb_kbo_to_mlb_contracts_cots_20260810': ['format_cots_contracts', 'build_cots_compatible_review', 'build_contracts_review'],
        'translation_model_20260810': ['prepare_translation_model_data', 'train_translation_models', 'build_translation_model_review'],
        'Model_1(translation_v2_full_search)': ['run_translation_v2_search', 'build_translation_v2_review', 'create_translation_v2_inline_visual'],
        'Model_1(translation_v3_full_age)': ['run_translation_v3_full_age', 'postprocess_translation_v3_outputs', 'validate_translation_v3', 'build_v3_review_workbook'],
        'contract_value_pipeline_20260811': ['build_contract_value_pipeline', 'build_contract_value_review'],
        'Model_2(contract_value_final)': ['build_contract_value_final', 'audit_contract_value_final_inputs', 'prepare_contract_value_final_workbook_payload', 'build_contract_value_final_review'],
        'Model_2(contract_value_comp_based)': ['build_comp_based_contract_value', 'build_comp_based_review'],
        'Model_2(contract_value_comp_based_career_fit)': ['build_career_league_fit', 'build_comp_based_contract_value'],
        'Model_2(contract_value_comp_fallback_fixed)': ['build_comp_fallback_fix', 'verify_comp_fallback_csvs'],
        'Model_2(contract_value_comp_high_value_fixed)': ['build_comp_high_value_fix', 'verify_comp_high_value_csvs'],
        'Model_2(contract_value_comp_age_service)': ['build_comp_age_service_filter', 'verify_comp_age_service_csvs'],
        'Model_2(contract_value_comp_lower_bound_fixed)': ['build_comp_lower_bound_fix', 'verify_lower_bound_csv'],
        'league_fit_score_20260812': ['build_league_fit_scores', 'build_league_fit_review_assets', 'build_league_fit_review'],
        'league_fit_career_scope_20260822': ['build_career_league_fit'],
        'npb_age_patch_20260812': ['build_npb_age_patch', 'validate_installed_npb_age_patch', 'build_npb_age_patch_review'],
        'npb_age_patch_v2_20260812': ['build_npb_age_patch_v2'],
        'signing_status_feasibility_20260821': ['build_signing_status_analysis', 'build_signing_status_review', 'scan_origin_fields'],
        'Model_4(acquisition_opportunity_v4)': ['build_acquisition_model_v4', 'validate_acquisition_model_v4', 'test_acquisition_cohort', 'build_acquisition_v4_review'],
        'Model_4_1(evidence_brakes)': ['build_acquisition_model_v41', 'validate_acquisition_model_v41', 'test_contract_brakes'],
        'Model_4_2(performance_age_league)': ['build_acquisition_model_v42'],
        'Model_4_3(audited_release)': ['build_acquisition_model_v43', 'rebuild_audit_staging'],
        'audit_rebuild_20260911': ['rebuild_audit_staging'],
    }
    stages.update({'05_MODELS_AND_PATCHES/outputs/' + k: v for k, v in models.items()})
    records = []
    def save(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError(f'Refusing to overwrite different file: {path}')
        if not path.exists():
            path.write_bytes(data)
    def copy(src, target):
        data = src.read_bytes()
        save(target, data)
        digest = hashlib.sha256(data).hexdigest()
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
        records.append({'source': str(src), 'snapshot_path': str(target.relative_to(DEST)), 'sha256': digest, 'bytes': len(data)})
    for src in sources:
        if src.suffix == '.py':
            ast.parse(src.read_text(encoding='utf-8-sig'), filename=str(src))
        copy(src, DEST / CENTRAL / src.relative_to(ROOT))
    intro = ('# 단계별 코드 안내\n\n'
             '2026-09-13 현재 보존된 작업 코드의 사본입니다. 과거 산출 당시의 정확한 코드 버전을 보장하지 않습니다.\n'
             '원본 데이터와 기존 산출물은 변경하지 않았고, 이번 작업에서 모델을 재실행하지 않았습니다.\n\n'
             '전체 코드와 공통 의존 코드는 `06_REPRODUCTION/code_snapshot_20260913`에 원래 폴더 구조로 보존했습니다. '
             '단계별 `_code`는 관련 진입점 및 정적으로 찾은 로컬 import의 참고 사본입니다. '
             '동적 import, 외부 패키지, 데이터 경로가 모두 해결된 독립 실행 패키지는 아닙니다.\n\n'
             '실행 전 ROOT/BASE/OUT 등 경로, 입력 파일, Python/Node 패키지를 확인해야 합니다. '
             '옛 절대경로가 남아 있어 그대로 실행하면 원래 작업 폴더에 결과를 쓸 수 있습니다.\n\n'
             '개념적 순서: 원본 점검 → integration → tiering → 계약/이적 정보 결합 → 번역모델 '
             '→ 계약모델/보정 → 감사 재구축 → 최신 랭킹 → 웹 데이터 패키징. '
             '모델 버전들은 대안·패치 이력이므로 아래 모든 코드를 순서대로 실행하는 방식이 아닙니다.\n\n')
    index = [intro, '## 데이터 폴더별 관련 코드\n\n']
    for stage, names in stages.items():
        assert (DEST / stage).is_dir(), stage
        chosen = {by_stem[name] for name in names}
        pending = list(chosen)
        while pending:
            src = pending.pop()
            if src.suffix != '.py':
                continue
            for node in ast.walk(ast.parse(src.read_text(encoding='utf-8-sig'))):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ''] if isinstance(node, ast.ImportFrom) else []
                for mod in modules:
                    dep = by_stem.get(mod.split('.')[-1])
                    if dep and dep not in chosen:
                        chosen.add(dep)
                        pending.append(dep)
        for src in sorted(chosen):
            copy(src, DEST / stage / '_code' / src.relative_to(ROOT))
        listing = ''.join(f'- `{by_stem[n].relative_to(ROOT)}`\n' for n in names)
        save(DEST / stage / '_code/README.md', (intro + '## 이 단계 관련 진입점·검증 코드\n\n' + listing).encode())
        index.append(f'### {stage}\n\n{listing}\n')
    index.append('## 보존 한계\n\n'
                 '- 원본 소스 제공자의 수집·클리닝 코드 및 수령한 legacy 데이터의 최초 생성 코드는 이번 사본으로 복구되지 않습니다.\n'
                 '- `08_LEGACY_RECEIVED`는 수령본이며 현재 파이프라인을 그 수령본의 정확한 생성 코드로 표시하지 않았습니다.\n'
                 '- 2군 진단에 사용했던 `tmp/npb_idb2_*.html`, `tmp/npb_idp2_*.html` 캐시가 없어 해당 진단의 완전 재현에는 재수집이 필요합니다.\n'
                 '- 웹 데이터 변환 코드는 기존 `07_WEB_RELEASE/scripts/prepare_encrypted_data.py`에 있습니다.\n'
                 '- Python 구문 검사와 사본 SHA-256 일치를 확인했습니다. 모델 정확도·결과 재현 검증을 새로 수행한 것은 아닙니다.\n'
                 '- 기존 FILE_MANIFEST.csv는 데이터 아카이브 기록으로 유지합니다. 이번 추가 코드 목록은 CODE_MANIFEST.json에 별도로 기록합니다.\n')
    save(DEST / 'CODE_INDEX.md', ''.join(index).encode())
    save(DEST / 'CODE_MANIFEST.json', json.dumps(records, ensure_ascii=False, indent=2).encode())
    status = {'unique_source_files': len(sources), 'verified_code_copies': len(records), 'stage_folders': len(stages), 'python_syntax_checks': sum(p.suffix == '.py' for p in sources), 'pipeline_executed': False}
    save(DEST / 'CODE_ARCHIVE_STATUS.json', json.dumps(status, indent=2).encode())
    print(json.dumps(status))

if __name__ == '__main__':
    main()
