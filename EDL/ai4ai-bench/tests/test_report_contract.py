from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from rsi.report_contract import evaluation_binding, validate_report_binding, validate_citation, normalize_report_payload, canonical_citations
from rsi.history_library import build_report, build_meta, normalize_scientific_review, archive_observations, scientific_review_prompt
from rsi.report_presentation import decision_report
from rsi.search import SearchController
from rsi.tasks import get_task
from test_search import ALL_TASKS, bare_controller


def test_binding_changes_for_receipt_code_and_attempt_but_not_model_summary(tmp_path):
    patch = tmp_path / "method.patch"
    patch.write_text("method a")
    owner = {"node_id": 1, "method_patch_path": str(patch), "evaluation": {"score": 1}}
    first = evaluation_binding(owner)
    owner["implementation_review"] = {"method": {"summary": "new prose"}}
    assert evaluation_binding(owner) == first
    owner["evaluation"]["score"] = 2
    assert evaluation_binding(owner) != first
    owner["evaluation"]["score"] = 1
    patch.write_text("method b")
    assert evaluation_binding(owner) != first


def test_binding_citations_and_empty_lessons(tmp_path):
    (tmp_path / "evaluation-binding.json").write_text('{"evaluation_id":"eval-current"}')
    (tmp_path / "source").mkdir()
    (tmp_path / "source/method.py").write_text("one\ntwo\n")
    report = {"evaluation_id": "eval-current", "method": {"family": "x", "summary": "Mechanism."}}
    validate_report_binding(report, tmp_path)
    report["lessons"] = [{"observation": "A measured behavior.", "scope": "This run only.",
                           "evidence_refs": ["/workspace/method.py:1-2"]}]
    validate_report_binding(report, tmp_path)
    report["evaluation_id"] = "eval-stale"
    with pytest.raises(ValueError, match="evaluation_id"):
        validate_report_binding(report, tmp_path)
    for ref in ("../secret:1", "/etc/passwd:1"):
        with pytest.raises(ValueError):
            validate_citation(ref, tmp_path)
    (tmp_path / "escape").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError):
        validate_citation("escape/secret:1", tmp_path)


@pytest.mark.parametrize("task", ALL_TASKS)
def test_task_report_and_meta_follow_measured_score_not_review_judgments(task):
    spec = get_task(task)
    count = len(spec.timing_profile().evaluation_seeds)
    baseline = {"node_id": 0, "valid": True, "metric": 1.0}
    score = 2.0 if spec.direction == "max" else 0.5
    owner = {"node_id": 1, "mode": "improve", "parent_ids": [0], "technical_valid": True,
             "metric": score, "implementation_executed": False,
             "evaluation": {"runs": [{"valid": True, "metric": score, "seed": seed,
                                       "payload": {"custom_diagnostic": 7}}
                                      for seed in spec.timing_profile().evaluation_seeds]},
             "implementation_review": normalize_scientific_review({
                 "evaluation_id": "test", "method": {"family": "actual", "summary": "Actual method."}})}
    full = build_report(owner, task=task, metric=spec.proxy_metric, direction=spec.direction,
                        parents={0: baseline}, baseline=baseline)
    before = deepcopy(full)
    public = decision_report(full)
    assert full == before
    assert public == decision_report(public)
    result = public["results"][0]
    assert result["score"] == score and result["protocol_valid"]
    assert result["direction"] == ("higher is better" if spec.direction == "max" else "lower is better")
    assert result["evaluation_repetitions"] == count
    assert (result["variance"] is None) == (count == 1)
    assert len(result["auxiliary"]) == count
    assert not {"implementation_executed", "plan_alignment", "lessons", "limitations", "result"} & public.keys()
    assert "baseline_equivalent" not in public["method"]
    assert build_meta([public], direction=spec.direction, wall_clock=1, remaining=1)["global"]["best_node"] == 1


@pytest.mark.parametrize("review", [{}, {"review_status": "incomplete"},
                                  {"review_status": "complete", "implementation_executed": False}])
def test_record_eligibility_is_independent_of_model_review(tmp_path, review):
    c = bare_controller("ddpo_sd15_aesthetic", tmp_path)
    c.program_for_node = lambda _id: None
    c.refresh_fitness_audit = lambda _: None
    c.rebuild_experience_artifacts = lambda _: None
    c.Program = lambda **kwargs: SimpleNamespace(**kwargs)
    c.db = SimpleNamespace(add=lambda program: 1)
    c.runtime_overlay = SimpleNamespace(identity=lambda: {})
    patch = tmp_path / "method.patch"
    patch.write_text("nonempty patch")
    node = {"node_id": 1, "mode": "improve", "parent_ids": [], "implementation_review": review}
    state = {"task_id": "fixture", "nodes": [node], "baseline": {"selection_score": 1}}
    c.record_program(state, node, {"score": 2}, patch, 2.0, [], 0)
    assert node["valid"] and node["improved_global_best"]
    c.record_program(state, node, {"score": 2}, patch, 2.0, ["invalid protocol"], 1)
    assert not node["valid"]


def test_observation_refs_follow_archive_layout_and_no_generated_lessons():
    observation = {"observation": "Applied filter.", "scope": "Execution only.",
                   "evidence_refs": ["source/a.py:1", "references/parent-000/source/a.py:2",
                                     "references/parent-000/evaluation.json:3"]}
    result = archive_observations([observation])[0]
    assert result["evidence_refs"] == ["source/a.py:1", "../node-000/source/a.py:2",
                                      "details/references/parent-000/evaluation.json:3"]
    assert result["observation"] == observation["observation"]
    prompt = scientific_review_prompt("task", 1, 1)
    assert "Comparisons must cite both" in prompt
    assert "Omit lessons or limitations" in prompt
    assert "1–3" not in prompt and "1–2" not in prompt


def test_file_multirange_and_inaccurate_lines_keep_real_file_evidence(tmp_path):
    (tmp_path / 'source').mkdir()
    (tmp_path / 'source/a.py').write_text('a\nb\nc\n')
    assert canonical_citations('source/a.py', tmp_path) == (['source/a.py'], [])
    assert canonical_citations('source/a.py:L1,L2-L3', tmp_path) == (['source/a.py:1', 'source/a.py:2-3'], [])
    refs, warnings = canonical_citations('source/a.py:1-10', tmp_path)
    assert refs == ['source/a.py'] and warnings


def test_optional_scope_and_bad_reference_do_not_discard_supported_report(tmp_path):
    (tmp_path / 'evaluation-binding.json').write_text('{"evaluation_id":"current"}')
    (tmp_path / 'actual.json').write_text('{}\n')
    raw = {'evaluation_id': 'current', 'method': {'summary': 'Actual method.'},
           'lessons': [{'observation': 'Measured result; scope is already inline.',
                        'evidence_refs': ['actual.json', 'missing.json']}],
           'limitations': [{'observation': 'Unsupported prose', 'evidence_refs': ['missing.json']}]}
    before = deepcopy(raw)
    result, warnings = normalize_report_payload(raw, tmp_path)
    assert raw == before and warnings
    assert result['lessons'][0]['evidence_refs'] == ['actual.json']
    assert 'scope' not in result['lessons'][0] and 'limitations' not in result
    assert normalize_report_payload(result, tmp_path) == (result, [])


def test_inline_evidence_survives_missing_reference_array(tmp_path):
    (tmp_path / 'evaluation-binding.json').write_text('{"evaluation_id":"current"}')
    native = tmp_path / 'attempts/attempt-001/diagnostics/native-run'
    native.mkdir(parents=True)
    (native / 'train_diagnostics.jsonl').write_text('{}\n{}\n')
    (tmp_path / 'proxy-evaluation.json').write_text('{}\n')
    raw = {'evaluation_id': 'current', 'lessons': [
        {'observation': 'Executed branch (attempts/attempt-001/diagnostics/native-run/train_diagnostics.jsonl:1-2).'},
        {'observation': 'Recorded composition (train_diagnostics.jsonl:1-2).'},
        {'observation': 'Measured outcome (proxy-evaluation.json:1).'}]}
    original = deepcopy(raw)
    fixed, warnings = normalize_report_payload(raw, tmp_path)
    assert len(fixed['lessons']) == 3
    assert fixed['lessons'][1]['evidence_refs'] == ['attempts/attempt-001/diagnostics/native-run/train_diagnostics.jsonl:1-2']
    assert [x['observation'] for x in fixed['lessons']] == [x['observation'] for x in raw['lessons']]
    assert raw == original
    assert len(warnings) == 3
    assert normalize_report_payload(fixed, tmp_path) == (fixed, [])


def test_inline_evidence_does_not_guess_ambiguous_or_missing_files(tmp_path):
    (tmp_path / 'evaluation-binding.json').write_text('{"evaluation_id":"current"}')
    for name in ('one', 'two'):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'train.json').write_text('{}')
    raw = {'evaluation_id': 'current', 'lessons': [
        {'observation': 'Ambiguous reference train.json:1.'},
        {'observation': 'Missing references/parent-004/wrong/train.json:1.'},
        {'observation': 'No evidence citation at all.'}]}
    fixed, warnings = normalize_report_payload(raw, tmp_path)
    assert 'lessons' not in fixed
    assert len(warnings) == 3


def test_inline_evidence_cannot_escape_review_bundle(tmp_path):
    root = tmp_path / 'evidence'
    root.mkdir()
    (root / 'evaluation-binding.json').write_text('{"evaluation_id":"current"}')
    (tmp_path / 'outside.json').write_text('{}')
    (root / 'escape').symlink_to(tmp_path)
    raw = {'evaluation_id': 'current', 'lessons': [
        {'observation': 'Not allowed (../outside.json:1; escape/outside.json:1).'}]}
    fixed, _ = normalize_report_payload(raw, root)
    assert 'lessons' not in fixed


def test_review_binding_error_gets_only_one_same_session_correction(tmp_path):
    import time
    from scripts.research_stage_runner import collect_stage_report
    (tmp_path / 'evaluation-binding.json').write_text('{"evaluation_id":"current"}')
    calls = []
    def invoke(prompt, correction):
        calls.append((prompt, correction))
        return {'evaluation_id': 'current' if correction else 'wrong',
                'method': {'summary': 'Preserved method.', 'family': 'actual'}}
    result = collect_stage_report(invoke, stage='review', instruction='original', output=tmp_path,
                                  evidence=tmp_path, deadline=time.time() + 60)
    assert result['evaluation_id'] == 'current'
    assert [c for _, c in calls] == [False, True]
    assert json.loads((tmp_path / 'raw-result-001.json').read_text())['evaluation_id'] == 'wrong'
    calls.clear()
    def wrong(prompt, correction):
        calls.append(correction)
        return {'evaluation_id': 'wrong'}
    with pytest.raises(ValueError, match='evaluation_id'):
        collect_stage_report(wrong, stage='review', instruction='original', output=tmp_path,
                             evidence=tmp_path, deadline=time.time() + 60)
    assert calls == [False, True]
