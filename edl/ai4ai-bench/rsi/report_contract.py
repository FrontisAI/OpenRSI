"""Controller-owned evaluation identity and bounded report citations.

These checks establish provenance, not the truth of scientific prose.
"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping


def evaluation_binding(owner: Mapping[str, Any]) -> dict:
    attempts = owner.get("attempts") or []
    attempt = attempts[-1] if attempts else {}
    patch = owner.get("method_patch_path") or owner.get("patch_path")
    patch_hash = owner.get("patch_sha256")
    if patch and Path(patch).is_file():
        patch_hash = hashlib.sha256(Path(patch).read_bytes()).hexdigest()
    identity = {
        "node_id": int(owner.get("node_id", 0)),
        "revision": max(0, int(attempt.get("attempt", 1)) - 1),
        "patch_sha256": patch_hash,
        "runtime_receipt": attempt.get("runtime_receipt") or owner.get("runtime_receipt"),
        "evaluation": owner.get("evaluation") or owner.get("payload") or {},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                      default=str).encode()).hexdigest()
    return {"evaluation_id": "eval-" + digest, "node_id": identity["node_id"],
            "revision": identity["revision"], "patch_sha256": patch_hash,
            "receipt_ref": "details/evaluation.json"}


REPORT_CONTRACT_REVISION = "6.9.6.report2"


_INLINE_REFERENCE = re.compile(
    r"(?<![\w./-])(?:/?[\w.-]+/)*[\w.-]+\.(?:jsonl|json|py|sh|log|patch|md|toml|yaml|yml|txt)"
    r"(?![\w.-])(?:\:[Ll]?[1-9][0-9]*(?:\s*[-–—]\s*[Ll]?[1-9][0-9]*)?"
    r"(?:\s*,\s*[Ll]?[1-9][0-9]*(?:\s*[-–—]\s*[Ll]?[1-9][0-9]*)?)*)?"
)


def inline_references(observation: str, evidence_root: Path) -> list[str]:
    """Recover written citations, resolving a bare filename only when unique."""
    root = evidence_root.resolve()
    files = [p for p in root.rglob('*') if p.is_file() and p.resolve().is_relative_to(root)]
    references = []
    for match in _INLINE_REFERENCE.finditer(observation):
        name, separator, lines = match.group().partition(':')
        name = ('source/' + name.removeprefix('/workspace/') if name.startswith('/workspace/')
                else name.removeprefix('/review-evidence/'))
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            continue
        if not path.is_file() and '/' not in name:
            matches = [p for p in files if p.name == name]
            if len(matches) != 1:
                continue
            path = matches[0]
        if path.is_file():
            references.append(str(path.relative_to(root)) + (':' + lines if separator else ''))
    return list(dict.fromkeys(references))


def canonical_citations(reference: str, evidence_root: Path) -> tuple[list[str], list[str]]:
    """Accept file-wide and multi-range citations without inventing precision."""
    reference = reference.strip().strip('`')
    markdown = re.fullmatch(r"\[[^\]]*\]\((.*)\)", reference)
    if markdown:
        reference = markdown[1]
    name, separator, location = reference.partition(':')
    name = name.strip()
    if name.startswith("/workspace/"):
        name = "source/" + name.removeprefix("/workspace/")
    else:
        name = name.removeprefix("/review-evidence/")
    path = (evidence_root / name).resolve()
    if not path.is_relative_to(evidence_root.resolve()):
        raise ValueError(f"evidence reference is outside the supplied files: {reference}")
    if not path.is_file():
        raise FileNotFoundError(f"evidence file is unavailable: {reference}")
    lines = len(path.read_text(encoding="utf-8").splitlines())
    if not lines:
        return [name], [f"empty file citation: {reference}"]
    locations = location.replace('–', '-').replace('—', '-').split(',') if separator else []
    matches = [re.fullmatch(r"\s*[Ll]?([1-9][0-9]*)(?:\s*-\s*[Ll]?([1-9][0-9]*))?\s*", s)
               for s in locations]
    if not matches or not all(matches):
        # A whole-file citation makes no claim about a particular line.
        warnings = [f"kept as file-wide citation: {reference}"] if separator else []
        return [name], warnings
    ranges = [(int(m[1]), int(m[2] or m[1])) for m in matches]
    if any(end < start or end > lines for start, end in ranges):
        return [name], [f"line range unavailable; kept file-wide citation: {reference}"]
    return [f"{name}:{start}" if start == end else f"{name}:{start}-{end}"
            for start, end in ranges], []


def validate_citation(reference: str, evidence_root: Path) -> None:
    canonical_citations(reference, evidence_root)


def normalize_report_payload(payload: Mapping[str, Any], evidence_root: Path) -> tuple[dict, list[str]]:
    binding = json.loads((evidence_root / "evaluation-binding.json").read_text())
    if payload.get("evaluation_id") != binding["evaluation_id"]:
        raise ValueError("evaluation_id does not match the designated evaluation")
    result, warnings = deepcopy(dict(payload)), []
    for section in ("lessons", "limitations"):
        entries = payload.get(section) or []
        if isinstance(entries, dict):
            entries = [entries]
        if not isinstance(entries, list):
            warnings.append(f"unstructured {section} retained only in raw report")
            result.pop(section, None)
            continue
        accepted = []
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("observation"), str) or not entry["observation"].strip():
                warnings.append(f"non-observation in {section} retained only in raw report")
                continue
            item = deepcopy(entry)
            if not isinstance(item.get('scope'), str) or not item['scope'].strip():
                item.pop('scope', None)
            refs = entry.get("evidence_refs") or []
            recovered_inline = not refs
            if recovered_inline:
                refs = inline_references(entry['observation'], evidence_root)
            if isinstance(refs, str):
                refs = [refs]
            resolved = []
            if not isinstance(refs, list):
                refs = []
            for reference in refs:
                if not isinstance(reference, str):
                    warnings.append("non-text reference retained only in raw report")
                    continue
                try:
                    citations, notes = canonical_citations(reference, evidence_root)
                except FileNotFoundError as exc:
                    warnings.append(str(exc))
                    continue
                resolved.extend(citations)
                warnings.extend(notes)
            if not resolved:
                warnings.append(f"observation without resolvable evidence retained only in raw report: {entry['observation']}")
                continue
            if recovered_inline:
                warnings.append(f"recovered inline evidence_refs in {section}")
            item['evidence_refs'] = list(dict.fromkeys(resolved))
            accepted.append(item)
        if accepted:
            result[section] = accepted
        else:
            result.pop(section, None)
    return result, warnings


def validate_report_binding(payload: Mapping[str, Any], evidence_root: Path) -> None:
    normalize_report_payload(payload, evidence_root)


OBSOLETE_JUDGMENTS = frozenset({
    "implementation_executed", "plan_alignment", "baseline_equivalent",
    "implementation_execution_rate", "implementation_executed_count",
    "baseline_equivalent_count", "plan_alignment_counts",
})


def without_judgments(value: Any) -> Any:
    """Legacy audit records remain readable; obsolete judgments aren't evidence."""
    if isinstance(value, dict):
        return {k: without_judgments(v) for k, v in value.items() if k not in OBSOLETE_JUDGMENTS}
    if isinstance(value, list):
        return [without_judgments(v) for v in value]
    return value
