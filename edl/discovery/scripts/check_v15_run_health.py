#!/usr/bin/env python3
"""Read-only V15 launch/feedback snapshot; no model calls or run mutations."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any


GENERATORS = {"draft", "debug", "improve", "crossover"}
SUCCESS = {"success", "successful", "valid", "passed", "ok"}
FAILURE = {
    "code_execution_error", "timeout", "scoring_failed", "submission_missing",
    "sandbox_error", "buggy", "error", "failed", "failure", "invalid",
}
REPAIR_MARKER = "V15 minimal repair policy:"
LOG_TAIL_BYTES = 8 * 1024 * 1024
RECENT_HTTP_RESULTS = 100
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
LOGGER_PAYLOAD = re.compile(
    r"^(?:DEBUG|INFO):(?:openai[\w.]*:Request options:|"
    r"root:(?:\[MISC\]\s*-\s*)?(?:Draft|Improve|Debug|Crossover) Node Created - Metrics:)"
)
MODEL_HTTP_STATUS = re.compile(
    r'HTTP (?:Request|Response):\s+POST\s+\S+/(?:chat/completions|responses)(?:\?\S*)?\s+"(?:HTTP/\S+\s+)?(\d{3})\b',
    re.IGNORECASE,
)
RELATED_HISTORY_LINE = re.compile(
    r"^- related_error_node: [^,\n]+, operator=([^,]+), family=[^,]+, "
    r"status=([^,]+), score=[^,]+, delta_vs_parent=[^,]+, runtime_seconds=([^\n]+)$"
)


def generation_operator(record: dict[str, Any]) -> str:
    operators = record.get("operators_used") or [record.get("operator", "")]
    return next((value for value in reversed(operators) if value in GENERATORS), "unknown")


def error_categories(text: str, *, structured_failure: bool = False) -> list[str]:
    """Return labels only: exception text can contain credentials."""
    lower = text.lower()
    lines = lower.splitlines()
    result = []
    # Do not combine an unrelated configuration/log line with a generated
    # program's exception somewhere else in a multi-megabyte launch tail.
    def path_diagnostic(line: str) -> bool:
        exception = re.search(r"\b(?:filenotfounderror|assertionerror|oserror)\s*:", line)
        independent = bool(exception and (structured_failure or not line[:exception.start()].strip()))
        error_log = bool(re.match(r"^(?:error|critical):[\w.]+:", line))
        missing_path = any(word in line for word in ("no such file", "not found", "does not exist"))
        return "leaderboard" in line and (independent or (error_log and missing_path))

    if any(path_diagnostic(line) for line in lines):
        result.append("leaderboard_path_error")
    runner_frame = re.search(
        r'''(?m)^\s*file ["'][^"']*(?:single_task_runner\.py|evaluate_airaevo\.py|tts_search/)''', lower,
    )
    inline_runner_trace = any(
        "traceback (most recent call last)" in line and any(word in line for word in (
            "single_task_runner.py", "evaluate_airaevo.py", "tts_search/", "error executing job with overrides",
        )) for line in lines
    )
    if "traceback (most recent call last)" in lower and (runner_frame or inline_runner_trace):
        result.append("runner_traceback")
    if any(word in lower for word in ("authenticationerror", "invalid api key", "unauthorized", "insufficient_quota")):
        result.append("api_auth_or_quota")
    return result


def http_error_category(status: int) -> str | None:
    if status in {401, 403}:
        return "api_auth_or_quota"
    if status == 429:
        return "api_rate_limit"
    if status in {400, 404, 405, 422}:
        return "api_parameter_error"
    if status >= 500:
        return "api_service_error"
    return None


def runtime_log_summary(path: Path) -> dict[str, Any]:
    # Bound IO even when launch logs contain large generated-code payloads.
    # Only status/category metadata survives this function, never URLs or text.
    size = path.stat().st_size
    offset = max(0, size - LOG_TAIL_BYTES)
    with path.open("rb") as stream:
        stream.seek(offset)
        raw = stream.read(LOG_TAIL_BYTES)
    lines = raw.decode("utf-8", errors="replace").splitlines()
    if offset and lines:
        lines = lines[1:]  # The first line may have been cut in the middle.
    # These exact logger messages serialize prompts/code/reasoning. They are
    # data, not runtime diagnostics; line length is deliberately irrelevant.
    ignored_payload_lines = 0
    for index, line in enumerate(lines):
        clean = ANSI_ESCAPE.sub("", line)
        if LOGGER_PAYLOAD.match(clean):
            ignored_payload_lines += 1
            lines[index] = ""
        else:
            lines[index] = clean
    statuses: list[tuple[int, int]] = []
    errors: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        match = MODEL_HTTP_STATUS.search(line)
        if match:
            status = int(match.group(1))
            statuses.append((index, status))
            category = http_error_category(status)
            if category:
                errors.append((index, category))
        lower = line.lower()
        if any(value in lower for value in (
            "authenticationerror", "permissiondeniederror", "invalid api key",
            "insufficient_quota", "无效的令牌",
        )):
            errors.append((index, "api_auth_or_quota"))
    recent = statuses[-RECENT_HTTP_RESULTS:]
    boundary = recent[0][0] if len(recent) == RECENT_HTTP_RESULTS else 0
    current = sorted({category for index, category in errors if index >= boundary})
    historical = sorted({category for index, category in errors if index < boundary})
    # A recovered historical authentication traceback must not permanently
    # mark a live run broken. Persistent task failures have their own markers.
    system_categories = [
        category for category in error_categories("\n".join(lines[boundary:]))
        if category != "api_auth_or_quota"
    ]
    return {
        "recent_http_status_counts": dict(Counter(str(status) for _, status in recent)),
        "scanned_http_status_counts": dict(Counter(str(status) for _, status in statuses)),
        "recent_http_limit": RECENT_HTTP_RESULTS,
        "last_http_status": recent[-1][1] if recent else None,
        "current_error_categories": current,
        "historical_error_categories": historical,
        "system_error_categories": system_categories,
        "scanned_bytes": len(raw),
        "scan_truncated": bool(offset),
        "ignored_payload_lines": ignored_payload_lines,
        "note": "Current means errors within the latest 100 model HTTP results in a bounded log tail; historical is not an all-time total.",
    }


def check_run(run: Path, *, expected_episodes: int = 66, now: float | None = None) -> dict[str, Any]:
    run = run.resolve()
    now = time.time() if now is None else now
    evidence: dict[str, list[str]] = {}
    pending: Counter[str] = Counter()
    violations: Counter[str] = Counter()
    latest: tuple[float, str] | None = None

    def note(category: str, path: Path) -> None:
        paths = evidence.setdefault(category, [])
        value = str(path)
        if value not in paths and len(paths) < 3:
            paths.append(value)

    def touch(path: Path) -> None:
        nonlocal latest
        stamp = path.stat().st_mtime
        if latest is None or stamp > latest[0]:
            latest = (stamp, str(path))

    def load(path: Path) -> Any:
        if not path.exists():
            return None
        touch(path)
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            pending["snapshot_parse_incomplete"] += 1
            note("snapshot_parse_incomplete", path)
            return None

    def lines(path: Path):
        if not path.exists():
            return
        touch(path)
        # Journals contain mixed metadata. Decode one record at a time and
        # retain only whitelisted counters; never return prompts or reasoning.
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pending["snapshot_parse_incomplete"] += 1
                    note("snapshot_parse_incomplete", path)

    task_dirs = sorted(path for path in run.glob("program_ep_*/*") if path.is_dir())
    config_counts: Counter[str] = Counter()
    node_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    operator_counts: Counter[str] = Counter()
    signature_counts: Counter[str] = Counter()
    repair_counts: Counter[str] = Counter()
    contract_counts: Counter[str] = Counter()
    contract_status_counts: Counter[str] = Counter()
    planner_counts: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    failure_categories: Counter[str] = Counter()
    failure_sources: dict[str, set[str]] = {}
    episodes_with_nodes = 0
    failed_node_keys: set[tuple[str, str]] = set()
    decision_node_keys: set[tuple[str, str]] = set()
    failed_episode_keys: set[str] = set()
    runner_error_markers = 0

    def collect_failure(text: str, path: Path, source: str) -> None:
        for category in error_categories(text, structured_failure=True):
            failure_categories[category] += 1
            failure_sources.setdefault(category, set()).add(source)
            note(category, path)

    for task_dir in task_dirs:
        task_key = str(task_dir.relative_to(run))
        persisted_node_ids: set[str] = set()
        runner_error_path = task_dir / "runner_error.txt"
        if runner_error_path.exists():
            # The marker is created by the task runner on failure; no need to
            # inspect exception contents to establish that the task terminated.
            runner_error_markers += 1
            failed_episode_keys.add(str(task_dir))
            touch(runner_error_path)
            note("runner_error_markers", runner_error_path)
        config_path = task_dir / "aira_evo/dojo_config.json"
        config = load(config_path)
        if config is None:
            pending["dojo_config_not_yet_readable"] += 1
        else:
            config_counts["observed"] += 1
            solver = config.get("solver") or {}
            checks = {
                "v15_mode": (solver.get("cross_improve") or {}).get("planner_mode") == "v15_reliable_feedback",
                "gate_enabled": (solver.get("debug_gate") or {}).get("enabled") is True,
                "gate_shadow": (solver.get("debug_gate") or {}).get("mode") == "shadow",
                "repair_prompt_enabled": (solver.get("repair_prompt") or {}).get("enabled") is True,
            }
            for name, good in checks.items():
                config_counts[name + "_pass"] += int(good)
                if not good:
                    violations["runtime_config_" + name] += 1
                    note("runtime_config_" + name, config_path)
            config_counts["all_pass"] += int(all(checks.values()))

        stats = sorted(task_dir.glob("step_*/stat.json"))
        episodes_with_nodes += bool(stats)
        for path in stats:
            record = load(path)
            if record is None:
                continue
            node_counts["persisted"] += 1
            persisted_node_ids.add(str(record.get("node_id")))
            operator = generation_operator(record)
            operator_counts[operator] += 1
            status = str(record.get("status") or "unknown").lower()
            status_counts[status] += 1
            failed = bool(record.get("is_buggy")) or status in FAILURE
            succeeded = not failed and status in SUCCESS
            node_counts["failed"] += int(failed)
            node_counts["success"] += int(succeeded)
            node_counts["other"] += int(not failed and not succeeded)
            if failed:
                failed_node_keys.add((task_key, str(record.get("node_id"))))
            card_path = path.parent / "experience_card.json"
            card = load(card_path)
            if card is None:
                signature_counts["cards_pending"] += 1
            else:
                signature = card.get("error_signature")
                signature_counts["cards_observed"] += 1
                if failed and not signature:
                    signature_counts["failed_signature_missing"] += 1
                    violations["failed_signature_missing"] += 1
                    note("failed_signature_missing", card_path)
                if succeeded and signature:
                    signature_counts["success_with_failure_signature"] += 1
                    violations["success_with_failure_signature"] += 1
                    note("success_with_failure_signature", card_path)
            if operator == "debug":
                prompt_path = path.parent / "user_prompt.md"
                if prompt_path.exists():
                    # Inspect fixed metadata lines, not code/history summaries.
                    marker_found = False
                    related_count = 0
                    with prompt_path.open(encoding="utf-8") as stream:
                        for line in stream:
                            marker_found |= REPAIR_MARKER in line
                            match = RELATED_HISTORY_LINE.fullmatch(line.rstrip("\n"))
                            if not match:
                                continue
                            related_count += 1
                            related_operator, related_status, _ = match.groups()
                            placeholder = related_operator == "unknown" and related_status == "unknown"
                            real = related_operator in GENERATORS and related_status in SUCCESS | FAILURE
                            repair_counts["debug_related_history_placeholders"] += int(placeholder)
                            repair_counts["debug_related_history_real_records"] += int(real)
                            repair_counts["debug_related_history_unverified_records"] += int(not placeholder and not real)
                            if placeholder:
                                violations["debug_related_history_placeholder"] += 1
                                note("debug_related_history_placeholder", prompt_path)
                    repair_counts["debug_related_history_records"] += related_count
                    repair_counts["debug_prompts_without_related_history"] += int(not related_count)
                    repair_counts["debug_prompts_checked"] += 1
                    repair_counts["minimal_repair_prompt_present"] += int(marker_found)
                    if not marker_found:
                        violations["minimal_repair_prompt_missing"] += 1
                        note("minimal_repair_prompt_missing", prompt_path)
                else:
                    pending["debug_prompt_not_yet_persisted"] += 1

        event_path = task_dir / "repair_events.jsonl"
        events = {str(event.get("event_id") or index): event for index, event in enumerate(lines(event_path))}
        roots: set[str] = set()
        terminal_roots: set[str] = set()
        for event in events.values():
            repair_counts["events"] += 1
            timestamp = event.get("timestamp_utc")
            if timestamp:
                try:
                    parsed_time = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
                    is_utc = parsed_time.utcoffset() is not None and parsed_time.utcoffset().total_seconds() == 0
                except ValueError:
                    is_utc = False
                repair_counts["events_with_timestamp_utc"] += int(is_utc)
                repair_counts["events_with_invalid_timestamp_utc"] += int(not is_utc)
            else:
                repair_counts["events_without_timestamp_utc"] += 1
            root = str(event.get("root_node_id") or event.get("node_id"))
            roots.add(root)
            if event.get("event") == "preflight":
                # Rejected candidates may never create a node. Keep ledger
                # observations separate from accepted Debug metric usage.
                contract_counts["preflight_events"] += 1
                contract_counts["preflight_accepted_for_execution"] += int(event.get("accepted") is True)
                contract_counts["preflight_rejected_without_execution"] += int(event.get("accepted") is False)
                report = event.get("repair_contract") or {}
                contract_counts["preflight_invalid_candidate_reports"] += int(report.get("final_status") == "invalid_candidate")
            if event.get("event") == "terminal":
                repair_counts["terminal_events"] += 1
                terminal_roots.add(root)
                repair_counts["terminal_recovered"] += int(bool(event.get("recovered")))
                contract_counts["preflight_exhausted"] += int(event.get("outcome") == "preflight_exhausted")
            if event.get("event") == "decision":
                repair_counts["decision_events"] += 1
                decision_node_keys.add((task_key, str(event.get("node_id"))))
                shadow = event.get("mode") == "shadow"
                repair_counts["shadow_decisions"] += int(shadow)
                repair_counts["shadow_proposed_abandon"] += int(shadow and event.get("proposed_action") == "abandon")
                actual = event.get("actual_action", event.get("action"))
                if shadow and actual == "abandon":
                    repair_counts["shadow_actual_abandon"] += 1
                    violations["shadow_actual_abandon"] += 1
                    note("shadow_actual_abandon", event_path)
        repair_counts["roots_observed"] += len(roots)
        repair_counts["roots_with_terminal"] += len(terminal_roots)
        repair_counts["roots_without_terminal_pending"] += len(roots - terminal_roots)

        journal_path = task_dir / "aira_evo/checkpoint/journal.jsonl"
        if not journal_path.exists():
            journal_path = task_dir / "aira_evo/json/JOURNAL.jsonl"
        seen_nodes: set[str] = set()
        for record in lines(journal_path):
            # Live logger records wrap node data; checkpoint snapshots store
            # bare nodes. Both are authoritative sources of operator metrics.
            node = record.get("data", record)
            node_id = str(node.get("id"))
            if node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)
            for operator, metric in zip(node.get("operators_used") or [], node.get("operators_metrics") or []):
                if operator == "debug" and metric.get("repair_contract"):
                    report = metric["repair_contract"]
                    contract_counts["metrics_observed"] += 1
                    contract_counts["attempts"] += len(report.get("attempts") or [])
                    contract_counts["retry_count"] += int(report.get("retry_count") or 0)
                    contract_counts["model_calls"] += int(report.get("model_call_count") or 0)
                    contract_counts["unresolved_semantic_warnings"] += int(bool(report.get("unresolved_semantic_issues")))
                    status = report.get("final_status")
                    known_statuses = {"ok", "needs_revision", "invalid_candidate", "not_comparable"}
                    contract_status_counts[status if status in known_statuses else "other"] += 1
                    executed = node_id in persisted_node_ids or float(node.get("exec_time") or 0) > 0
                    if executed and status == "invalid_candidate":
                        violations["executed_invalid_repair_candidate"] += 1
                        note("executed_invalid_repair_candidate", journal_path)
                if "search_brain" not in operator:
                    continue
                planner_counts["planner_records"] += 1
                planner_counts["model_calls"] += int(metric.get("model_call_count") or 0)
                planner_counts["reported_tool_calls"] += int(metric.get("tool_call_count") or 0)
                note("planner_observed", journal_path)
                for call in metric.get("tool_calls") or []:
                    tool = str(call.get("tool") or "unknown")
                    # A fixed vocabulary prevents unexpected payload text from
                    # becoming a JSON key in the diagnostic output.
                    known = {"get_exemplar_code", "inspect_direction_history", "reserve_portfolio", "estimate_execution_cost", "check_direction_novelty"}
                    tool_counts[tool if tool in known else "other"] += 1
                    if tool == "inspect_direction_history":
                        attempts = (call.get("result") or {}).get("attempts") or []
                        planner_counts["history_nonempty"] += int(bool(attempts))
                        for attempt in attempts:
                            if any(str(signature).lower() in SUCCESS for signature in attempt.get("failure_signatures") or []):
                                violations["history_success_as_failure"] += 1
                                note("history_success_as_failure", journal_path)

        final_path = task_dir / "stat.json"
        final = load(final_path)
        if final is not None:
            collect_failure(json.dumps(final.get("submit_attempts") or []), final_path, task_key)

    failure_path = run / "runner_failures.json"
    failures = load(failure_path)
    failures = failures if isinstance(failures, list) else []
    for index, failure in enumerate(failures):
        collect_failure(json.dumps(failure), failure_path, f"runner_failure_{index}")
        output_dir = failure.get("output_dir")
        if output_dir:
            path = Path(output_dir)
            failed_episode_keys.add(str(path.resolve() if path.is_absolute() else (run / path).resolve()))
        else:
            failed_episode_keys.add(f"unidentified_runner_failure_{index}")
    # Only runner-level logs: a traceback in a generated program is a model
    # failure, not evidence that the evaluation infrastructure has broken.
    log_paths = sorted(set(run.glob("*.log")) | set((run / ".hydra").glob("*.log")))
    # Official launchers write outside output/<run>; never glob sibling runs.
    launch_path = run.parent.parent / "logs" / (run.name + ".launch.log")
    if not launch_path.exists():
        launch_path = run / "launch.log"
    if launch_path.exists():
        log_paths = sorted(set(log_paths) | {launch_path})
    api_summary: dict[str, Any] = {"observed": False}
    for path in log_paths:
        touch(path)
        summary = runtime_log_summary(path)
        if path == launch_path:
            api_summary = {"observed": True, **summary}
        for category in summary["current_error_categories"] + summary["system_error_categories"]:
            failure_categories[category] += 1
            failure_sources.setdefault(category, set()).add(str(path))
            note(category, path)
    for category in failure_categories:
        violations[category] += failure_categories[category]
    if failures:
        violations["runner_failures"] += len(failures)
    if runner_error_markers:
        violations["runner_error_markers"] += runner_error_markers
    if config_counts["observed"] < expected_episodes:
        pending["expected_dojo_configs_remaining"] = expected_episodes - config_counts["observed"]
    if not repair_counts["events"]:
        pending["repair_not_yet_observed"] += 1
    if not contract_counts["metrics_observed"] and not contract_counts["preflight_events"]:
        pending["repair_contract_not_yet_observed"] += 1
    if not planner_counts["planner_records"]:
        pending["planner_not_yet_observed"] += 1
    if not tool_counts["get_exemplar_code"]:
        pending["code_tool_not_yet_observed"] += 1
    if not tool_counts["inspect_direction_history"]:
        pending["history_tool_not_yet_observed"] += 1
    repair_counts["failed_nodes_with_decision"] = len(failed_node_keys & decision_node_keys)
    repair_counts["failed_nodes_without_decision_observation"] = len(failed_node_keys - decision_node_keys)

    return {
        "run": str(run),
        "snapshot_at": datetime.fromtimestamp(now, timezone.utc).isoformat(),
        "state": "invariant_violation" if violations else "pending" if pending else "observed_ok",
        "task_episodes": {
            "expected": expected_episodes, "directories": len(task_dirs),
            "distinct_tasks": len({path.name for path in task_dirs}),
            "epochs": sorted({path.parent.name for path in task_dirs}),
            "with_persisted_nodes": episodes_with_nodes,
        },
        "runtime_config": dict(config_counts),
        "nodes": {**dict(node_counts), "by_status": dict(status_counts), "by_operator": dict(operator_counts)},
        "failure_feedback": dict(signature_counts),
        "repair": dict(repair_counts),
        "repair_contract": {**dict(contract_counts), "by_final_status": dict(contract_status_counts)},
        "planner": {**dict(planner_counts), "tools": dict(tool_counts)},
        "api": api_summary,
        "runner": {
            "failed_episodes": len(failed_episode_keys), "runner_error_markers": runner_error_markers,
            "error_categories": dict(failure_categories),
            "systematic_error_categories": sorted(key for key, sources in failure_sources.items() if len(sources) >= 3),
            "final_summary_present": (run / "stat.json").exists(),
        },
        "progress": {
            "latest_at": datetime.fromtimestamp(latest[0], timezone.utc).isoformat() if latest else None,
            "latest_path": latest[1] if latest else None,
            "age_seconds": max(0.0, now - latest[0]) if latest else None,
            "note": "File age alone does not establish a stall; an execution may legitimately take hours.",
        },
        "invariant_violations": dict(violations), "pending_observations": dict(pending),
        "evidence_paths": evidence,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, default=66)
    args = parser.parse_args()
    result = check_run(args.run, expected_episodes=args.expected_episodes)
    # Defense in depth for unusual filenames; no exception/request text is emitted.
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", output))


if __name__ == "__main__":
    main()
