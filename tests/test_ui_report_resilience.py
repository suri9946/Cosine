import json
import os
from pathlib import Path
import uuid

from streamlit.testing.v1 import AppTest
from ui.report import _safe_coverage_compounds

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / 'data' / 'processed' / 'evaluations'
REPORT_APP = Path(__file__).with_name('report_app_test_page.py')


def saved_reports():
    results = []
    for folder in sorted(PREDICTIONS.glob('cosin-research-benchmark-v1_*')):
        path = folder / 'predictions.json'
        if not path.exists():
            continue
        blob = json.loads(path.read_text(encoding='utf-8-sig'))
        predictions = blob if isinstance(blob, list) else blob.get('predictions', [])
        for prediction in predictions:
            case = prediction.get('case_id')
            if case not in {'Q001', 'Q003'}:
                continue
            audit_path = Path(prediction.get('audit_path') or '')
            audit_path = audit_path if audit_path.is_absolute() else ROOT / audit_path
            if not audit_path.exists():
                continue
            report = json.loads(audit_path.read_text(encoding='utf-8-sig'))
            report.update({
                'status': prediction.get('final_status', report.get('status', 'UNKNOWN')),
                'answer': prediction.get('answer', report.get('answer', '')),
                'scientific_verdict': prediction.get('scientific_verdict'),
                'administrative_decision': prediction.get('administrative_decision'),
                'technical_execution_failure': prediction.get('technical_execution_failure'),
                'abstained': prediction.get('abstained'),
            })
            results.append((folder.name, case, report))
    return results


def assert_report_renders(result):
    fixture_dir = ROOT / 'reports' / 'test_artifacts'
    fixture_dir.mkdir(parents=True, exist_ok=True)
    fixture = fixture_dir / f'report_{uuid.uuid4().hex}.json'
    old = os.environ.get('COSIN_REPORT_TEST_PAYLOAD')
    try:
        fixture.write_text(json.dumps(result, ensure_ascii=False), encoding='utf-8')
        os.environ['COSIN_REPORT_TEST_PAYLOAD'] = str(fixture)
        app = AppTest.from_file(str(REPORT_APP)).run(timeout=45)
        assert not app.exception, [e.message for e in app.exception]
    finally:
        fixture.unlink(missing_ok=True)
        if old is None:
            os.environ.pop('COSIN_REPORT_TEST_PAYLOAD', None)
        else:
            os.environ['COSIN_REPORT_TEST_PAYLOAD'] = old


def test_coverage_compound_display_handles_legacy_and_malformed_types():
    assert _safe_coverage_compounds({'compounds_covered': ['aspirin']}) == 'aspirin'
    assert _safe_coverage_compounds({'compounds_covered': ('aspirin',)}) == 'aspirin'
    assert _safe_coverage_compounds({'compounds_covered': {'aspirin'}}) == 'aspirin'
    assert _safe_coverage_compounds({'compounds_covered': 'aspirin'}) == 'aspirin'
    assert _safe_coverage_compounds({'compounds_covered': []}) == 'None'
    for value in (None, True, False, {'aspirin': True}, 2, ['aspirin', None], [['aspirin']]):
        assert _safe_coverage_compounds({'compounds_covered': value}) == 'Coverage details unavailable'


def test_complete_saved_q001_and_q003_report_rendering_has_no_streamlit_exceptions():
    rows = saved_reports()
    q001 = [row for row in rows if row[1] == 'Q001']
    q003 = [row for row in rows if row[1] == 'Q003']
    assert any(row[2].get('technical_execution_failure') is False for row in q001)
    assert any(row[2].get('technical_execution_failure') is True for row in q001)
    assert q003
    assert any('20261226T121204Z_5446b33b' in row[0] for row in q003)
    for _, _, report in rows:
        assert_report_renders(report)


def test_partial_abstain_report_renders_without_optional_agents_or_scores():
    report = {
        'status': 'ABSTAIN', 'workflow': 'B', 'question': 'Is there direct evidence?',
        'answer': '', 'compounds': ['aspirin'], 'evidence': [], 'evidence_package': {},
        'interpretation': {'claims': []}, 'verification': None, 'judgment': None,
        'relevance_score': None, 'decision_score': None,
    }
    assert_report_renders(report)


def test_report_renders_for_boolean_null_empty_and_string_coverage_values():
    for value in (True, False, None, [], ["aspirin"]):
        report = {
            'status': 'ABSTAIN', 'workflow': 'B', 'question': 'Is there direct evidence?',
            'answer': '', 'compounds': ['aspirin'], 'evidence': [],
            'evidence_package': {'coverage': {'compounds_covered': value}},
            'interpretation': {'claims': []}, 'verification': None, 'judgment': None,
            'relevance_score': None, 'decision_score': None,
        }
        assert_report_renders(report)


def test_saved_replay_page_renders_without_uncaught_streamlit_exception():
    app = AppTest.from_file(str(ROOT / 'cosin_app.py')).run(timeout=45)
    app.radio[0].set_value('Saved Experiment Replay').run()
    assert not app.exception, [e.message for e in app.exception]
