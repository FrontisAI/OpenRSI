"""Regression fixtures for the V14 semantic-status/heartbeat failure bugs."""

import importlib.util
from pathlib import Path

import pytest


EXPERIENCE_PATH = Path(__file__).resolve().parents[1] / "src/dojo/solvers/evo/experience.py"
spec = importlib.util.spec_from_file_location("failure_experience_under_test", EXPERIENCE_PATH)
experience = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(experience)

HEARTBEAT = "[HB] 2026-09-06 This is Heart Beat to avoid no_change_timeout bug of AIO Sandbox.[HB]"


@pytest.mark.parametrize(
    ("status", "code", "raw", "clear", "expected"),
    [
        ("code_execution_error", 200, HEARTBEAT + "\nNameError: name 'labels' is not defined", "", "name_error"),
        ("code_execution_error", "200", HEARTBEAT, "ValueError: test_size = 72 should be greater or equal to the number of classes = 99", "value_error"),
        ("code_execution_error", 200, HEARTBEAT, "TypeError: unsupported operand type(s)", "type_error"),
        ("code_execution_error", 200, HEARTBEAT, "KeyError: 'target'", "key_error"),
        ("code_execution_error", 200, HEARTBEAT, "IndexError: index 99 is out of bounds", "index_error"),
        ("code_execution_error", 200, HEARTBEAT, "ModuleNotFoundError: No module named 'lightgbm'", "import_error"),
        ("code_execution_error", 200, HEARTBEAT, "pandas.errors.ParserError: Expected 4 fields, saw 5", "parser_error"),
        ("code_execution_error", 200, HEARTBEAT, "FileNotFoundError: model.bin", "file_not_found"),
        ("code_execution_error", 200, HEARTBEAT, "FileNotFoundError: submission.csv not found", "submission_missing"),
        ("code_execution_error", 200, HEARTBEAT, "ValueError: columns mismatch: missing target", "column_mismatch"),
        ("code_execution_error", 200, HEARTBEAT, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1 GiB", "out_of_memory"),
        ("code_execution_error", 200, HEARTBEAT, "MemoryError: unable to allocate array", "out_of_memory"),
        ("code_execution_error", 200, HEARTBEAT, "MemoryError", "out_of_memory"),
        ("code_execution_error", 200, HEARTBEAT, "numpy.core._exceptions._ArrayMemoryError: Unable to allocate 9 GiB for an array", "out_of_memory"),
        ("timeout", 200, HEARTBEAT, "Training execution timed out after 7200 seconds", "timeout"),
        ("code_execution_error", 200, HEARTBEAT, "TimeoutError: training exceeded the execution budget", "timeout"),
        ("timeout", None, "", "", "timeout"),
        ("timeout", 200, "ValueError: earlier handled split error", "Execution timed out after 7200 seconds", "timeout"),
        ("code_execution_error", 200, HEARTBEAT, "requests.exceptions.ReadTimeout: HTTPSConnectionPool(host='huggingface.co'): Read timed out", "network_error"),
        ("code_execution_error", 200, HEARTBEAT, "urllib.error.URLError: <urlopen error timed out>", "network_error"),
        ("code_execution_error", 200, HEARTBEAT, "ConnectionError: Cannot download model weights", "network_error"),
        ("code_execution_error", 200, HEARTBEAT, "TimeoutError: download of weights from https://example.com failed", "network_error"),
        ("scoring_failed", 200, HEARTBEAT + "\nValueError: invalid metric", "", "scoring_failed"),
        ("sandbox_error", 503, HEARTBEAT, "Service unavailable", "sandbox_error"),
        ("failed", 503, "", "Service unavailable", "sandbox_error"),
        (None, 401, "", "Unauthorized sandbox request", "sandbox_error"),
        ("submission_missing", 200, HEARTBEAT, "", "submission_missing"),
        ("code_execution_error", 200, HEARTBEAT, "", "unknown_failure"),
        ("unrecognized_backend_status", 200, "", "", "unknown_failure"),
        (None, 200, "", "", "unknown_failure"),
        ("successful", 200, HEARTBEAT + "\nValueError: earlier caught error", "", None),
        ("success", None, "previous attempt timed out", "", None),
        ("successful", 503, "", "Service unavailable", "sandbox_error"),
        ("code_execution_error", 200, "ReadTimeoutError: previous attempt failed\n" + HEARTBEAT, "NameError: name 'encoder' is not defined", "name_error"),
        ("code_execution_error", 200, "RuntimeError: validation timed out", "ValueError: n_splits=5 cannot be greater than members in each class", "value_error"),
    ],
)
def test_semantic_failure_signature_ignores_transport_success_and_heartbeat(status, code, raw, clear, expected):
    assert experience.detect_error_signature(status, code, raw, clear) == expected


def test_failure_fingerprint_ignores_run_noise_but_keeps_error_identity_and_stage():
    first = experience.extract_failure_evidence(
        "code_execution_error", 200,
        HEARTBEAT + '\nFile "/tmp/run-a/main.py", line 12, in fit\nNameError: name \'labels\' is not defined', "",
    )
    second = experience.extract_failure_evidence(
        "code_execution_error", 200,
        '\nFile "/tmp/run-b/main.py", line 71, in fit\nNameError: name \'labels\' is not defined\n' + HEARTBEAT, "",
    )
    different_error = experience.extract_failure_evidence("code_execution_error", 200, "", "NameError: name 'features' is not defined")
    different_stage = experience.extract_failure_evidence(
        "code_execution_error", 200,
        'File "/tmp/run-a/main.py", line 12, in predict\nNameError: name \'labels\' is not defined', "",
    )
    assert first["fingerprint"] == second["fingerprint"]
    assert first["fingerprint"] != different_error["fingerprint"]
    assert first["fingerprint"] != different_stage["fingerprint"]
    assert "Heart Beat" not in first["message"]


def test_fingerprint_preserves_numeric_contract_differences():
    small = experience.extract_failure_evidence("failed", 200, "", "ValueError: test_size=72 must cover 99 classes")
    large = experience.extract_failure_evidence("failed", 200, "", "ValueError: test_size=90 must cover 99 classes")
    assert small["fingerprint"] != large["fingerprint"]


def test_network_request_identifiers_do_not_change_failure_fingerprint():
    first = experience.extract_failure_evidence("failed", 200, "", "ReadTimeout: download timed out (Request ID: 04ff3bae-69e8-4580-8657-8f05c9450556)")
    second = experience.extract_failure_evidence("failed", 200, "", "ReadTimeout: download timed out (Request ID: 04ff3bae-69e8-4580-8657-8f05c9450557)")
    assert first["fingerprint"] == second["fingerprint"]


@pytest.mark.parametrize("status", ["failed", "timeout", "unknown_backend_status"])
def test_status_only_or_unclassified_errors_do_not_have_repeat_stop_fingerprint(status):
    result = experience.extract_failure_evidence(status, 200, HEARTBEAT, "")
    assert result["fingerprint"] is None


def test_exception_class_without_details_is_not_proof_of_identical_failure():
    result = experience.extract_failure_evidence("code_execution_error", 200, "", "MemoryError")
    assert result["signature"] == "out_of_memory"
    assert result["fingerprint"] is None


@pytest.mark.parametrize(
    ("status", "message", "is_resource"),
    [
        ("timeout", "Training execution timed out", True),
        ("code_execution_error", "CUDA out of memory", True),
        ("code_execution_error", "requests.exceptions.ReadTimeout: download timed out", False),
        ("code_execution_error", "NameError: name 'a' is not defined", False),
    ],
)
def test_resource_classification_excludes_network_timeouts(status, message, is_resource):
    result = experience.extract_failure_evidence(status, 200, HEARTBEAT, message)
    assert result["is_resource_failure"] is is_resource


def test_success_evidence_is_empty_even_when_logs_contain_prior_errors():
    result = experience.extract_failure_evidence("success", 200, HEARTBEAT, "NameError: previous caught error")
    assert result == {"signature": None, "message": "", "fingerprint": None, "is_resource_failure": False}
