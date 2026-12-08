"""High-confidence, advisory checks on a Debug candidate's local changes.

This module does not execute code, validate library APIs, or decide whether a
repair should run. It exposes syntactic invalidity separately from observable
contract changes so callers can give bounded feedback without semantic gates.
"""

from __future__ import annotations

import ast
import re
from typing import Any


PARAMETER_ALIASES = {
    "learning_rate": "learning_rate", "lr": "learning_rate", "eta": "learning_rate",
    "n_clusters": "n_clusters", "num_clusters": "n_clusters",
    "num_boost_round": "num_boost_round", "n_estimators": "n_estimators",
    "epochs": "epochs", "n_epochs": "epochs", "num_epochs": "epochs", "max_epochs": "epochs",
    "folds": "folds", "n_folds": "folds", "num_folds": "folds", "n_splits": "folds",
    "batch_size": "batch_size", "train_batch_size": "batch_size",
    "per_device_train_batch_size": "batch_size",
    "img_size": "image_size", "image_size": "image_size", "input_size": "image_size",
    "resolution": "image_size",
    "test_size": "test_size", "train_size": "train_size",
    "early_stopping_rounds": "early_stopping_rounds", "stopping_rounds": "early_stopping_rounds",
}
EARLY_STOPPING_CALLS = {"early_stopping", "earlystopping"}
EARLY_STOPPING_KEYS = {"early_stopping_rounds", "early_stopping"}
EVALUATION_KEYS = {"eval_set", "valid_sets", "validation_data"}
CV_CALLS = {"kfold", "stratifiedkfold", "groupkfold", "stratifiedgroupkfold", "repeatedkfold", "repeatedstratifiedkfold"}
OOM_SIGNATURES = {"out_of_memory", "oom", "cuda_oom"}
TIMEOUT_SIGNATURES = {"timeout", "execution_timeout", "training_timeout"}
ITERATION_FIELDS = {"epochs", "n_estimators", "num_boost_round"}
MEMORY_FIELDS = {"batch_size", "image_size"}
VALIDATION_FIELDS = {"folds", "test_size", "train_size", "early_stopping_rounds"}


def _parse_program(code: str) -> ast.Module | None:
    try:
        tree = ast.parse(code)
        # Parsing alone accepts e.g. a top-level return; compilation validates
        # scope rules without importing packages or executing the candidate.
        compile(tree, "<repair-candidate>", "exec")
    except (SyntaxError, ValueError, TypeError):
        return None
    # A bare language label, ellipsis, imports, or prose string is not an
    # executable repair, even when Python's parser accepts it as a module.
    substantive = [
        node for node in tree.body
        if not isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass))
        and not (isinstance(node, ast.Expr) and isinstance(node.value, (ast.Name, ast.Constant)))
    ]
    return tree if substantive else None


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id.lower()
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        return str(node.slice.value).lower()
    return ""


def _number(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _number(node.operand)
        return (-value if isinstance(node.op, ast.USub) else value) if value is not None else None
    return None


def _enabled(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return bool(node.elts)
    return True


def _facts(tree: ast.Module) -> dict[str, Any]:
    values: dict[str, set[int | float]] = {}
    opaque: set[str] = set()
    flags = {"early_stopping": False, "evaluation_data": False, "validation_split": False, "cross_validation": False}

    def observe(name: str, value: ast.AST) -> None:
        canonical = PARAMETER_ALIASES.get(name.lower())
        if canonical:
            number = _number(value)
            if number is None:
                # Common constant references (n_splits=N_FOLDS, lr=LR) retain
                # the same named setting; its assignment supplies the value.
                if PARAMETER_ALIASES.get(_name(value)) != canonical:
                    opaque.add(canonical)
            else:
                values.setdefault(canonical, set()).add(number)
        if name.lower() in EARLY_STOPPING_KEYS and _enabled(value):
            flags["early_stopping"] = True
        if name.lower() in EVALUATION_KEYS and _enabled(value):
            flags["evaluation_data"] = True

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                observe(_name(target), node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            observe(_name(node.target), node.value)
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    observe(key.value, value)
        elif isinstance(node, ast.Call):
            call = _name(node.func)
            flags["validation_split"] |= call == "train_test_split"
            flags["cross_validation"] |= call in CV_CALLS
            if call in EARLY_STOPPING_CALLS:
                flags["early_stopping"] = True
                if node.args:
                    observe("early_stopping_rounds", node.args[0])
            for keyword in node.keywords:
                name = keyword.arg or ""
                if call in EARLY_STOPPING_CALLS and name in {"rounds", "stopping_rounds", "patience"}:
                    name = "early_stopping_rounds"
                observe(name, keyword.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args.posonlyargs + node.args.args
            for argument, default in zip(args[-len(node.args.defaults):], node.args.defaults):
                observe(argument.arg, default)
            for argument, default in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if default is not None:
                    observe(argument.arg, default)
    # If any occurrence uses a nonliteral value, global AST inspection cannot
    # confidently decide which literal controls execution. Do not invent one.
    return {"values": values, "opaque": opaque, "flags": flags}


def _receiver_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _receiver_name(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _receiver_controls(tree: ast.Module) -> tuple[dict, set[str]]:
    """Associate literal controls with a stable receiver in its lexical scope.

    This intentionally does not resolve aliases, containers, factory results or
    control flow. Constructor keywords and fit callbacks share a receiver, so
    supported API migration does not look like removal.
    """
    owners: dict[tuple, dict] = {}
    unbound: set[str] = set()

    class Visitor(ast.NodeVisitor):
        scope: tuple = ()

        def owner(self, name: str) -> dict:
            return owners.setdefault((self.scope, name), {"controls": set(), "constructors": set(), "uncertain": set()})

        def visit_FunctionDef(self, node):
            previous = self.scope
            self.scope = (*previous, node.name)
            self.generic_visit(node)
            self.scope = previous

        visit_AsyncFunctionDef = visit_FunctionDef
        visit_ClassDef = visit_FunctionDef

        def visit_Assign(self, node):
            # Only a direct, single binding supports constructor association.
            if len(node.targets) == 1 and isinstance(node.value, ast.Call):
                receiver = _receiver_name(node.targets[0])
                call_name = _name(node.value.func)
                if receiver and call_name not in {"fit", "partial_fit", "set_params", *EARLY_STOPPING_CALLS}:
                    record = self.owner(receiver)
                    record["constructors"].add(call_name)
                    self.add_controls(record, node.value)
            self.generic_visit(node)

        def add_controls(self, record, call):
            for keyword in call.keywords:
                name = keyword.arg
                if name in EARLY_STOPPING_KEYS and _enabled(keyword.value):
                    record["controls"].add("early_stopping")
                if name in EVALUATION_KEYS and _enabled(keyword.value):
                    record["controls"].add("evaluation_data")
                if name == "callbacks" and _enabled(keyword.value):
                    if any(isinstance(item, ast.Call) and _name(item.func) in EARLY_STOPPING_CALLS for item in ast.walk(keyword.value)):
                        record["controls"].add("early_stopping")
                    elif isinstance(keyword.value, (ast.Name, ast.Attribute, ast.Subscript, ast.Call)) or (
                        isinstance(keyword.value, (ast.List, ast.Tuple, ast.Set))
                        and any(isinstance(item, (ast.Name, ast.Attribute, ast.Subscript, ast.Call, ast.Starred)) for item in keyword.value.elts)
                    ):
                        record["uncertain"].add("early_stopping")

        def visit_Call(self, node):
            if isinstance(node.func, ast.Attribute) and _name(node.func) in {"fit", "partial_fit", "set_params", "train"}:
                receiver = _receiver_name(node.func.value)
                if receiver:
                    self.add_controls(self.owner(receiver), node)
                else:
                    record = {"controls": set(), "uncertain": set()}
                    self.add_controls(record, node)
                    unbound.update(record["controls"] | record["uncertain"])
            self.generic_visit(node)

    Visitor().visit(tree)
    return owners, unbound


def _removed_receiver_controls(parent: ast.Module, candidate: ast.Module) -> tuple[set[str], set[str]]:
    before, before_unbound = _receiver_controls(parent)
    after, after_unbound = _receiver_controls(candidate)
    removed: set[str] = set()
    uncompared = before_unbound | after_unbound
    for key, record in before.items():
        previous = record["controls"]
        current = after.get(key)
        if current is None or record["constructors"] != current["constructors"] or len(record["constructors"]) > 1:
            uncompared.update(previous)
            continue
        uncertain = record["uncertain"] | current["uncertain"]
        uncompared.update(uncertain)
        removed.update(previous - current["controls"] - uncertain)
    return removed, uncompared


def _split_error_names_field(field: str, signature: str, error_text: str) -> bool:
    if signature not in {"value_error", "valueerror"} or field not in {"folds", "test_size", "train_size"}:
        return False
    aliases = [name for name, canonical in PARAMETER_ALIASES.items() if canonical == field]
    names_field = any(re.search(r"\b" + re.escape(name) + r"\b", error_text, flags=re.IGNORECASE) for name in aliases)
    constraint = re.search(r"greater|less|at least|number of classes|number of samples|must be|should be|cannot have", error_text, flags=re.IGNORECASE)
    return bool(names_field and constraint)


def inspect_repair_contract(
    parent_code: str,
    candidate_code: str,
    failure_signature: str,
    error_text: str = "",
) -> dict[str, Any]:
    """Describe observable violations; never return code, values or raw errors."""
    candidate = _parse_program(candidate_code)
    parent = _parse_program(parent_code)
    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "ok",
        "candidate_valid": candidate is not None,
        "parent_comparable": parent is not None,
        "issues": [],
        "changed_fields": [],
        "allowed_resource_changes": [],
        "allowed_contract_repairs": [],
        "uncompared_fields": [],
        "library_api_signatures_checked": False,
    }
    if candidate is None:
        result["status"] = "invalid_candidate"
        result["issues"] = [{
            "category": "invalid_python_candidate", "fields": [],
            "guidance": "Return a complete parsable Python program, not a language label, empty block or prose fragment.",
        }]
        return result
    if parent is None:
        result["status"] = "not_comparable"
        return result

    before, after = _facts(parent), _facts(candidate)
    signature = str(failure_signature or "").strip().lower()
    changed: set[str] = set()
    forbidden: set[str] = set()
    for field in sorted(set(before["values"]) | set(after["values"])):
        old, new = before["values"].get(field, set()), after["values"].get(field, set())
        if field in before["opaque"] | after["opaque"] or len(old) != 1 or len(new) != 1:
            result["uncompared_fields"].append(field)
            continue
        old_value, new_value = next(iter(old)), next(iter(new))
        if old_value == new_value:
            continue
        changed.add(field)
        resource_reduction = 0 < new_value < old_value and (
            (signature in OOM_SIGNATURES and field in MEMORY_FIELDS)
            or (signature in TIMEOUT_SIGNATURES and field in ITERATION_FIELDS)
        )
        if resource_reduction:
            result["allowed_resource_changes"].append(field)
        elif _split_error_names_field(field, signature, error_text):
            result["allowed_contract_repairs"].append(field)
        else:
            forbidden.add(field)

    for category, fields, guidance in (
        ("unrelated_parameter_change", forbidden - VALIDATION_FIELDS,
         "Restore these previously specified settings; restrict the repair to the reported failure rather than tuning the model."),
        ("validation_parameter_change", forbidden & VALIDATION_FIELDS,
         "Preserve the validation split, fold count and stopping policy unless that specific setting caused the reported error."),
    ):
        if fields:
            result["issues"].append({"category": category, "fields": sorted(fields), "guidance": guidance})

    instructions = {
        "early_stopping": "Preserve early stopping through a supported constructor or callback API; do not simply delete it to silence an argument error.",
        "evaluation_data": "Retain evaluation data and its existing split; move the argument to a supported API if necessary.",
        "validation_split": "Retain the existing validation split rather than removing the split operation during a local repair.",
        "cross_validation": "Retain the existing cross-validation scheme rather than discarding it during a local repair.",
    }
    removed_controls, uncompared_controls = _removed_receiver_controls(parent, candidate)
    result["uncompared_fields"] = sorted(set(result["uncompared_fields"]) | uncompared_controls)
    for field, guidance in instructions.items():
        removed = (
            field in removed_controls
            if field in {"early_stopping", "evaluation_data"}
            else before["flags"][field] and not after["flags"][field]
        )
        if removed:
            changed.add(field)
            result["issues"].append({"category": "validation_control_removed", "fields": [field], "guidance": guidance})
    result["changed_fields"] = sorted(changed)
    if result["issues"]:
        result["status"] = "needs_revision"
    return result
