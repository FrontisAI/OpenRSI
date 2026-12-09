import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("v15_health", ROOT / "scripts/check_v15_run_health.py")
health = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(health)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def task(tmp_path, name="leaf"):
    path = tmp_path / "program_ep_0" / name
    write_json(path / "aira_evo/dojo_config.json", {"solver": {
        "cross_improve": {"planner_mode": "v15_reliable_feedback"},
        "debug_gate": {"enabled": True, "mode": "shadow"},
        "repair_prompt": {"enabled": True},
    }})
    return path


def test_empty_launch_is_pending_and_read_only(tmp_path):
    before = list(tmp_path.iterdir())
    result = health.check_run(tmp_path)
    assert result["state"] == "pending"
    assert result["invariant_violations"] == {}
    assert result["pending_observations"]["expected_dojo_configs_remaining"] == 66
    assert list(tmp_path.iterdir()) == before


def test_runtime_config_detects_the_v14_dropped_gate(tmp_path):
    path = task(tmp_path)
    write_json(path / "aira_evo/dojo_config.json", {"solver": {
        "cross_improve": {"planner_mode": "v15_reliable_feedback"},
        "debug_gate": {}, "repair_prompt": {"enabled": True},
    }})
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["runtime_config"]["v15_mode_pass"] == 1
    assert result["invariant_violations"]["runtime_config_gate_enabled"] == 1
    assert result["invariant_violations"]["runtime_config_gate_shadow"] == 1


def test_http200_code_error_signature_missing_is_a_violation(tmp_path):
    path = task(tmp_path)
    write_json(path / "step_0/stat.json", {
        "operator": "draft", "node_id": "n1", "status_code": 200,
        "status": "code_execution_error", "is_buggy": True,
    })
    write_json(path / "step_0/experience_card.json", {"error_signature": None})
    result = health.check_run(tmp_path)
    assert result["nodes"]["failed"] == 1
    assert result["nodes"]["success"] == 0
    assert result["invariant_violations"]["failed_signature_missing"] == 1
    # A failed node not yet debugged is only observational, never a missing-event fault.
    assert result["repair"]["failed_nodes_without_decision_observation"] == 1
    assert "repair_events_missing" not in result["invariant_violations"]


def test_true_debug_operator_and_actual_prompt_marker(tmp_path):
    path = task(tmp_path)
    write_json(path / "step_0/stat.json", {
        "operators_used": ["debug", "analysis", "rich_memory_summary"],
        "node_id": "n1", "status": "success", "is_buggy": False,
    })
    write_json(path / "step_0/experience_card.json", {"error_signature": None})
    (path / "step_0/user_prompt.md").write_text("V15 minimal repair policy:\nminimal fix")
    result = health.check_run(tmp_path)
    assert result["nodes"]["by_operator"] == {"debug": 1}
    assert result["repair"]["minimal_repair_prompt_present"] == 1
    assert result["invariant_violations"] == {}


def test_shadow_proposal_is_not_actual_abandon_and_terminal_is_counted(tmp_path):
    path = task(tmp_path)
    events = [
        {"event_id": "e1", "event": "decision", "node_id": "n1", "root_node_id": "n1",
         "mode": "shadow", "proposed_action": "abandon", "actual_action": "debug_once"},
        {"event_id": "e2", "event": "terminal", "node_id": "n2", "root_node_id": "n1",
         "mode": "repair", "recovered": True, "outcome": "recovered"},
    ]
    (path / "repair_events.jsonl").write_text("\n".join(map(json.dumps, events)))
    result = health.check_run(tmp_path)
    assert result["repair"]["shadow_proposed_abandon"] == 1
    assert result["repair"]["roots_with_terminal"] == 1
    assert result["repair"]["roots_without_terminal_pending"] == 0
    assert result["invariant_violations"] == {}
    events[0]["actual_action"] = "abandon"
    (path / "repair_events.jsonl").write_text("\n".join(map(json.dumps, events)))
    result = health.check_run(tmp_path)
    assert result["invariant_violations"]["shadow_actual_abandon"] == 1


def test_planner_history_counts_are_whitelisted_and_no_secrets_returned(tmp_path):
    path = task(tmp_path)
    node = {"id": "n1", "operators_used": ["improve", "portfolio_search_brain_v11"], "operators_metrics": [
        {"prompt_messages": [{"content": "sk-do-not-print"}], "reasoning_content": "private reasoning"},
        {"model_call_count": 3, "tool_call_count": 2, "tool_calls": [
            {"tool": "get_exemplar_code", "result": {"code": "private code"}},
            {"tool": "inspect_direction_history", "result": {"attempts": [
                {"failure_signatures": ["code_execution_error", "success"], "analysis": "private analysis"},
            ]}},
        ]},
    ]}
    journal = path / "aira_evo/checkpoint/journal.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps(node) + "\n")
    result = health.check_run(tmp_path)
    assert result["planner"]["model_calls"] == 3
    assert result["planner"]["history_nonempty"] == 1
    assert result["planner"]["tools"]["get_exemplar_code"] == 1
    assert result["invariant_violations"]["history_success_as_failure"] == 1
    rendered = json.dumps(result)
    for secret in ["sk-do-not-print", "private reasoning", "private code", "private analysis"]:
        assert secret not in rendered


def test_runner_errors_are_separate_from_model_tracebacks(tmp_path):
    path = task(tmp_path)
    raw = path / "step_0/raw_run_log.txt"
    raw.parent.mkdir()
    raw.write_text("Traceback (most recent call last):\nNameError: nn\n")
    assert health.check_run(tmp_path)["invariant_violations"] == {}
    write_json(tmp_path / "runner_failures.json", [{
        "error": "Traceback (most recent call last): single_task_runner.py FileNotFoundError: leaderboard no such file sk-secret",
    }] * 3)
    result = health.check_run(tmp_path)
    assert result["runner"]["failed_episodes"] == 3
    assert "leaderboard_path_error" in result["runner"]["systematic_error_categories"]
    assert "sk-secret" not in json.dumps(result)


def test_missing_card_and_partial_journal_are_pending(tmp_path):
    path = task(tmp_path)
    write_json(path / "step_0/stat.json", {"operator": "improve", "status": "success"})
    journal = path / "aira_evo/checkpoint/journal.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text('{"id": "currently-being-written"')
    result = health.check_run(tmp_path)
    assert result["failure_feedback"]["cards_pending"] == 1
    assert result["pending_observations"]["snapshot_parse_incomplete"] == 1
    assert result["invariant_violations"] == {}


def test_live_logger_wrapper_and_missing_repair_marker(tmp_path):
    path = task(tmp_path)
    write_json(path / "step_1/stat.json", {
        "operator": "debug", "node_id": "n2", "status": "success", "is_buggy": False,
    })
    write_json(path / "step_1/experience_card.json", {"error_signature": None})
    # The runner exports the actual creation metric's user prompt. A missing
    # policy here remains a real violation, even though the repair succeeded.
    (path / "step_1/user_prompt.md").write_text("Fix the previous code.")
    payload = {"timestamp": "2026-09-08", "step": 2, "data": {
        "id": "n2", "operators_used": ["debug", "portfolio_search_brain_v11"],
        "operators_metrics": [{"prompt_messages": [{"role": "user", "content": "Fix the previous code."}]}, {
            "model_call_count": 4, "tool_call_count": 2,
            "tool_calls": [{"tool": "get_exemplar_code"}, {"tool": "inspect_direction_history", "result": {"attempts": []}}],
        }],
    }}
    journal = path / "aira_evo/json/JOURNAL.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps(payload) + "\n")
    result = health.check_run(tmp_path)
    assert result["planner"]["planner_records"] == 1
    assert result["planner"]["model_calls"] == 4
    assert result["planner"]["tools"]["get_exemplar_code"] == 1
    assert "planner_not_yet_observed" not in result["pending_observations"]
    assert result["invariant_violations"]["minimal_repair_prompt_missing"] == 1


def launch_log(tmp_path, run_name="v15_r2"):
    run = tmp_path / "output" / run_name
    task(run)
    log = tmp_path / "logs" / (run_name + ".launch.log")
    log.parent.mkdir(exist_ok=True)
    return run, log


def http_line(status):
    return f'2026-09-08 12:20:00 INFO httpx HTTP Request: POST https://example.test/v1/chat/completions "HTTP/1.1 {status} response"\n'


def test_external_exact_launch_recent_401_overrides_late_node_progress(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text(http_line(200) + http_line(401) + "openai.AuthenticationError: 无效的令牌 sk-do-not-print\n")
    write_json(run / "program_ep_0/leaf/step_0/stat.json", {"operator": "draft", "status": "success"})
    write_json(run / "program_ep_0/leaf/step_0/experience_card.json", {"error_signature": None})
    result = health.check_run(run, expected_episodes=1)
    assert result["state"] == "invariant_violation"
    assert result["api"]["recent_http_status_counts"] == {"200": 1, "401": 1}
    assert result["invariant_violations"]["api_auth_or_quota"] > 0
    assert result["api"]["current_error_categories"] == ["api_auth_or_quota"]
    assert str(log) in result["evidence_paths"]["api_auth_or_quota"]
    assert "sk-do-not-print" not in json.dumps(result)


def test_old_401_followed_by_100_successes_is_historical_not_current(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text(http_line(401) + "openai.AuthenticationError: 无效的令牌\n" + http_line(200) * 100)
    result = health.check_run(run, expected_episodes=1)
    assert result["api"]["recent_http_status_counts"] == {"200": 100}
    assert result["api"]["historical_error_categories"] == ["api_auth_or_quota"]
    assert result["api"]["current_error_categories"] == []
    assert "api_auth_or_quota" not in result["invariant_violations"]
    assert result["state"] == "pending"  # Brain has not run yet.
    assert result["pending_observations"]["planner_not_yet_observed"] == 1


def test_other_runs_launch_errors_are_not_attributed_to_this_run(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text(http_line(200))
    (log.parent / "v15_r1.launch.log").write_text(http_line(401))
    result = health.check_run(run, expected_episodes=1)
    assert result["api"]["recent_http_status_counts"] == {"200": 1}
    assert result["invariant_violations"] == {}


def test_launch_parameter_rate_and_service_errors_are_visible_without_raw_text(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text("".join(http_line(status) for status in (400, 429, 503)))
    result = health.check_run(run, expected_episodes=1)
    assert set(result["api"]["current_error_categories"]) == {
        "api_parameter_error", "api_rate_limit", "api_service_error",
    }
    assert result["state"] == "invariant_violation"
    assert "example.test" not in json.dumps(result)


def test_runner_error_marker_counts_failed_episode_before_final_aggregate(tmp_path):
    path = task(tmp_path)
    (path / "runner_error.txt").write_text("Task runner exited with code 1: sk-do-not-print")
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["runner"]["failed_episodes"] == 1
    assert result["runner"]["runner_error_markers"] == 1
    assert result["invariant_violations"]["runner_error_markers"] == 1
    assert result["state"] == "invariant_violation"
    assert "sk-do-not-print" not in json.dumps(result)


def test_runner_failure_aggregate_and_marker_count_same_episode_once(tmp_path):
    path = task(tmp_path)
    (path / "runner_error.txt").write_text("Task runner exited with code 1")
    write_json(tmp_path / "runner_failures.json", [{
        "output_dir": str(path), "task_name": "leaf", "epoch_index": 0, "error": "Task runner failed",
    }])
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["runner"]["failed_episodes"] == 1
    assert result["runner"]["runner_error_markers"] == 1


def test_generated_python_traceback_in_launch_is_not_a_runner_failure(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text(http_line(200) + 'Traceback (most recent call last):\n  File "/workspace/main.py", line 3\nNameError: nn\n')
    result = health.check_run(run, expected_episodes=1)
    assert result["runner"]["failed_episodes"] == 0
    assert result["invariant_violations"] == {}


def test_actual_openai_http_response_debug_log_format(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text(
        'DEBUG:openai._base_client:HTTP Request: POST https://example.test/v1/chat/completions\n'
        'DEBUG:openai._base_client:HTTP Response: POST https://example.test/v1/chat/completions "401 Unauthorized" Headers({"sensitive": "sk-do-not-print"})\n'
    )
    result = health.check_run(run, expected_episodes=1)
    assert result["api"]["recent_http_status_counts"] == {"401": 1}
    assert result["api"]["current_error_categories"] == ["api_auth_or_quota"]
    assert "sensitive" not in json.dumps(result)
    assert "sk-do-not-print" not in json.dumps(result)


def test_unrelated_launch_metadata_does_not_turn_code_error_into_infra_error(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text(
        http_line(200) + "INFO single_task_runner.py progress, leaderboard configured\n"
        'Traceback (most recent call last):\n  File "/workspace/main.py", line 3\nFileNotFoundError: missing training.csv\n'
    )
    result = health.check_run(run, expected_episodes=1)
    assert result["invariant_violations"] == {}


def test_real_node_metrics_logger_payload_is_not_system_diagnostics(tmp_path):
    run, log = launch_log(tmp_path)
    payload = {"prompt_messages": [{"content": "leaderboard not found; FileNotFoundError: example"}],
               "reasoning_content": "private reasoning sk-secret"}
    log.write_text("INFO:root:\x1b[31m\x1b[1m[MISC] - Draft Node Created - Metrics: " + repr(payload) + "\n" + http_line(200))
    result = health.check_run(run, expected_episodes=1)
    assert result["invariant_violations"] == {}
    assert result["api"]["recent_http_status_counts"] == {"200": 1}
    assert result["api"]["ignored_payload_lines"] == 1
    assert "private reasoning" not in json.dumps(result)
    assert "sk-secret" not in json.dumps(result)


def test_real_request_options_payload_cannot_invent_path_or_api_errors(tmp_path):
    run, log = launch_log(tmp_path)
    payload = {"messages": [{"content": "leaderboard not found; AuthenticationError; " + http_line(401)}]}
    log.write_text("DEBUG:openai._base_client:Request options: " + repr(payload) + "\n" + http_line(200))
    result = health.check_run(run, expected_episodes=1)
    assert result["invariant_violations"] == {}
    assert result["api"]["recent_http_status_counts"] == {"200": 1}
    assert result["api"]["ignored_payload_lines"] == 1


def test_path_warning_prose_is_not_independent_exception_context(tmp_path):
    run, log = launch_log(tmp_path)
    log.write_text("INFO:root:Possible files include leaderboard; report if not found.\n" + http_line(200))
    result = health.check_run(run, expected_episodes=1)
    assert result["invariant_violations"] == {}


def test_long_real_exception_and_runner_error_marker_remain_visible(tmp_path):
    run, log = launch_log(tmp_path)
    # Explicit logger-payload recognition must never become a line-length filter.
    log.write_text("FileNotFoundError: leaderboard path not found " + "/long" * 10000 + "\n" + http_line(200))
    (run / "program_ep_0/leaf/runner_error.txt").write_text("Task runner failed")
    result = health.check_run(run, expected_episodes=1)
    assert result["invariant_violations"]["leaderboard_path_error"] == 1
    assert result["runner"]["failed_episodes"] == 1
    assert result["runner"]["runner_error_markers"] == 1
    assert result["api"]["recent_http_status_counts"] == {"200": 1}


def test_debug_related_history_reports_placeholder_and_real_failed_history(tmp_path):
    path = task(tmp_path)
    write_json(path / "step_1/stat.json", {"operator": "debug", "node_id": "n2", "status": "success"})
    write_json(path / "step_1/experience_card.json", {"error_signature": None})
    (path / "step_1/user_prompt.md").write_text(
        "V15 minimal repair policy:\nRelated previous debug/error memories:\n"
        "- related_error_node: empty-root, operator=unknown, family=unknown, status=unknown, score=n/a, delta_vs_parent=n/a, runtime_seconds=n/a\n"
        "- related_error_node: failed-real, operator=draft, family=catboost, status=code_execution_error, score=n/a, delta_vs_parent=n/a, runtime_seconds=6.4\n"
        "- related_error_summary: private reasoning sk-do-not-print\n"
    )
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["repair"]["debug_related_history_records"] == 2
    assert result["repair"]["debug_related_history_placeholders"] == 1
    assert result["repair"]["debug_related_history_real_records"] == 1
    assert result["invariant_violations"]["debug_related_history_placeholder"] == 1
    assert "private reasoning" not in json.dumps(result)
    assert "sk-do-not-print" not in json.dumps(result)


def test_debug_without_previous_history_is_observation_not_violation(tmp_path):
    path = task(tmp_path)
    write_json(path / "step_1/stat.json", {"operator": "debug", "node_id": "n2", "status": "success"})
    write_json(path / "step_1/experience_card.json", {"error_signature": None})
    (path / "step_1/user_prompt.md").write_text("V15 minimal repair policy:\nCurrent error:\n- current_error_signature: name_error\n")
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["repair"]["debug_prompts_without_related_history"] == 1
    assert result["repair"].get("debug_related_history_placeholders", 0) == 0
    assert result["invariant_violations"] == {}


def debug_contract_journal(path, report):
    journal = path / "aira_evo/json/JOURNAL.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({"data": {
        "id": "debug-node", "operators_used": ["debug", "rich_memory_summary"],
        "exec_time": 3.0, "operators_metrics": [{"repair_contract": report}, {}],
    }}) + "\n")


def test_repair_contract_semantic_fail_open_is_warning_not_system_failure(tmp_path):
    path = task(tmp_path)
    debug_contract_journal(path, {
        "attempts": [{"status": "needs_revision", "feedback": "private text sk-secret"}] * 2,
        "retry_count": 1, "model_call_count": 2, "final_status": "needs_revision",
        "unresolved_semantic_issues": True,
    })
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["repair_contract"]["metrics_observed"] == 1
    assert result["repair_contract"]["attempts"] == 2
    assert result["repair_contract"]["retry_count"] == 1
    assert result["repair_contract"]["model_calls"] == 2
    assert result["repair_contract"]["unresolved_semantic_warnings"] == 1
    assert result["repair_contract"]["by_final_status"] == {"needs_revision": 1}
    assert result["runner"]["failed_episodes"] == 0
    assert result["invariant_violations"] == {}
    assert "repair_contract_not_yet_observed" not in result["pending_observations"]
    assert "private text" not in json.dumps(result)
    assert "sk-secret" not in json.dumps(result)


def test_executed_invalid_debug_candidate_is_invariant_violation(tmp_path):
    path = task(tmp_path)
    debug_contract_journal(path, {
        "attempts": [{"status": "invalid_candidate"}], "retry_count": 0,
        "model_call_count": 1, "final_status": "invalid_candidate",
        "unresolved_semantic_issues": False,
    })
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["invariant_violations"]["executed_invalid_repair_candidate"] == 1


def test_no_retry_required_and_preflight_exhausted_is_not_api_or_runner_error(tmp_path):
    path = task(tmp_path)
    debug_contract_journal(path, {
        "attempts": [{"status": "ok"}], "retry_count": 0,
        "model_call_count": 1, "final_status": "ok", "unresolved_semantic_issues": False,
    })
    events = [
        {"event_id": "p1", "event": "preflight", "root_node_id": "other-root",
         "timestamp_utc": "2026-09-08T04:00:00+00:00", "accepted": False, "repair_contract": {
             "final_status": "invalid_candidate", "attempts": [{"status": "invalid_candidate"}] * 2,
         }},
        {"event_id": "t1", "event": "terminal", "root_node_id": "other-root",
         "timestamp_utc": "2026-09-08T04:00:01Z", "outcome": "preflight_exhausted", "recovered": False},
    ]
    (path / "repair_events.jsonl").write_text("\n".join(map(json.dumps, events)))
    result = health.check_run(tmp_path, expected_episodes=1)
    assert result["repair_contract"]["preflight_events"] == 1
    assert result["repair_contract"]["preflight_exhausted"] == 1
    assert result["repair_contract"]["preflight_invalid_candidate_reports"] == 1
    assert result["repair_contract"]["preflight_rejected_without_execution"] == 1
    assert result["repair_contract"]["attempts"] == 1  # Ledger is not double-counted as executed metrics.
    assert result["repair_contract"]["retry_count"] == 0
    assert result["repair"]["events_with_timestamp_utc"] == 2
    assert result["runner"]["failed_episodes"] == 0
    assert result["invariant_violations"] == {}
