"""Small, score-blind observations from an already retained native process log.

These are process-reported evidence, not controller-verified scientific claims.
No extra execution or evaluation is performed and raw logs never enter the prompt.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Mapping


_BOOLEAN_FIELDS = {
    "accepted", "validated", "fit_ok", "accept_ok", "wall_clock_stop",
    "stopped_by_wall_clock",
}
_NUMBER_FIELDS = {
    "fit_rounds", "accept_rounds", "max_departure_from_uniform",
    "negative_coefficients", "admitted", "n_members", "ingredients",
    "screened_removals", "global_step", "epochs_seen", "requested_epochs",
}
_HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_PRIVATE_KEY_RE = re.compile(r"password|passwd|secret|credential|api_key|auth|token", re.I)
_EVALUATION_BRANCHES = {"metrics", "scores", "evaluation", "proxy"}


def completed_work_receipt(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Separate DDPO's zero-based checkpoint epoch from completed work counts.

    The native checkpoint stores the last finished epoch as an index.
    Report its completed count alongside the recorded index.
    """
    value = dict(receipt)
    progress = receipt.get('authoritative_progress')
    if not (receipt.get('task') == 'ddpo_sd15_aesthetic'
            and receipt.get('primary_work_unit') == 'sampling_epoch'
            and str(receipt.get('progress_source', '')).endswith(
                '/training_metadata.json:selected_upstream_checkpoint')
            and _finite_number(progress) and progress >= 0 and float(progress).is_integer()):
        return value
    count = int(progress) + 1
    value['completed_units'] = count
    value['counters'] = {**(receipt.get('counters') or {}), 'sampling_epoch': count}
    metrics = dict(receipt.get('metrics') or {})
    metrics['work_units'] = {**(metrics.get('work_units') or {}), 'sampling_epoch': count}
    seconds = (receipt.get('process') or {}).get('elapsed_seconds')
    if _finite_number(seconds) and seconds > 0:
        metrics['throughput'] = count / seconds
    value['metrics'] = metrics
    return value


def latest_runtime_receipt(node: Mapping[str, Any]) -> Mapping[str, Any]:
    """Use the final replay's evidence, never an earlier failed attempt's log."""
    receipt = node.get("runtime_receipt")
    if isinstance(receipt, Mapping):
        return completed_work_receipt(receipt)
    return completed_work_receipt(next(
        (attempt["runtime_receipt"] for attempt in reversed(node.get("attempts") or [])
         if isinstance(attempt, Mapping) and isinstance(attempt.get("runtime_receipt"), Mapping)),
        {},
    ))


def reported_node_observations(node: Mapping[str, Any]) -> dict[str, Any]:
    return reported_runtime_observations(latest_runtime_receipt(node))


def _branch_decisions(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Keep small native accept/reject facts, not candidate-specific counters."""
    decisions: dict[str, Any] = {}

    def visit(value: Mapping[str, Any], path: tuple[str, ...]) -> None:
        for key, item in sorted(value.items()):
            if (not _KEY_RE.fullmatch(key) or _PRIVATE_KEY_RE.search(key)
                    or key in _EVALUATION_BRANCHES):
                continue
            nested = (*path, key)
            if key == "decision" and isinstance(item, str) and item in {
                "accept", "reject", "accepted", "rejected", "skipped",
            }:
                decisions[".".join(nested)] = item
            elif path and key in {"accepted", "validated", "fit_ok", "accept_ok"} and isinstance(item, bool):
                decisions[".".join(nested)] = item
            elif isinstance(item, Mapping) and len(nested) < 4:
                visit(item, nested)

    visit(summary, ())
    return decisions


def _finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def reported_runtime_observations(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """Read only allowlisted diagnostics, never scores, paths or free-form text."""
    process = receipt.get("process") or {}
    if not isinstance(process, Mapping):
        return {}
    log = process.get("log_tail")
    if not isinstance(log, str):
        return {}
    decoder = json.JSONDecoder()
    summary: dict[str, Any] = {}
    # Native drivers emit either one-line or pretty-printed JSON summaries.
    # Bounded scanning excludes arbitrary embedded text and incomplete tails.
    log = log[-32000:]
    consumed_until = 0
    for start in re.finditer(r"(?m)^[ \t]*\{", log):
        if start.start() < consumed_until:
            continue
        try:
            remainder = log[start.start():]
            value, end = decoder.raw_decode(remainder.lstrip())
        except (ValueError, json.JSONDecodeError):
            continue
        consumed_until = start.start() + len(remainder) - len(remainder.lstrip()) + end
        if isinstance(value, dict):
            summary = value
    if not summary:
        return {}
    result: dict[str, Any] = {}
    for key in sorted(_BOOLEAN_FIELDS):
        if isinstance(summary.get(key), bool):
            result[key] = summary[key]
    for key in sorted(_NUMBER_FIELDS):
        if _finite_number(summary.get(key)):
            result[key] = summary[key]
    decisions = _branch_decisions(summary)
    if decisions:
        result["reported_branch_decisions"] = dict(list(decisions.items())[:16])
        if len(decisions) > 16:
            result["reported_branch_decisions_omitted"] = len(decisions) - 16
    digest = summary.get("adapter_sha256")
    if isinstance(digest, str) and _HASH_RE.fullmatch(digest):
        result["reported_adapter_sha256"] = digest
    members = summary.get("selected")
    if isinstance(members, list):
        result["reported_selected_member_count"] = len(members)
    for key in ("coefficient_weights", "exported_weights", "coefficients"):
        weights = summary.get(key)
        if isinstance(weights, dict):
            values = list(weights.values())
        elif isinstance(weights, list):
            values = weights
            # Native drivers may serialize the same mapping as [member, weight]
            # pairs. Only normalize that explicit, unambiguous representation.
            if weights and all(
                isinstance(pair, list) and len(pair) == 2
                and isinstance(pair[0], (str, int)) and not isinstance(pair[0], bool)
                for pair in weights
            ):
                if len({pair[0] for pair in weights}) != len(weights):
                    continue
                values = [pair[1] for pair in weights]
        else:
            continue
        if values and all(_finite_number(value) for value in values):
            result["reported_coefficient_count"] = len(values)
            result["reported_equal_coefficients"] = min(values) == max(values)
            break
    return result
