# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import random
import time
from typing import Optional, Callable

import humanize
from omegaconf import DictConfig

from dojo.core.solvers.llm_helpers.generic_llm import GenericLLM
from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.response import prompt_score_sanitization_enabled
from dojo.core.solvers.utils.response import sanitize_execution_output_for_prompt
from dojo.core.solvers.utils.response import wrap_code
from dojo.solvers.evo.experience import (
    append_experience_memory,
    build_operator_experience_memory,
    prompt_memory_enabled,
    prompt_memory_max_related_cards,
    prompt_memory_operator_k,
    prompt_memory_sibling_rank_weights,
    prompt_memory_use_base_memory,
)
from dojo.solvers.evo.debug_gate import failure_evidence

_EMPTY_DATA_PREVIEWS = {
    "data (missing)",
    "no data preview available",
    "(no data preview available)",
}


def _clean_data_preview(data_preview: Optional[str]) -> Optional[str]:
    if data_preview is None:
        return None
    data_preview = data_preview.strip()
    if not data_preview or data_preview.lower() in _EMPTY_DATA_PREVIEWS:
        return None
    return data_preview


def debug_op(
    debug_llm: GenericLLM,
    cfg: DictConfig,
    memory_op: Optional[Callable[[Journal, Optional[Node]], str]],
    prompt_context: dict[str, str],
    task_description: str,
    journal: Journal,
    input_node: Node,
    step_count: int,
    remaining_time: int,
    data_preview: Optional[str] = None,
    targeted_memory_renderer: Optional[Callable[..., str]] = None,
    repair_feedback: Optional[str] = None,
) -> str:
    pkgs = cfg.available_packages
    random.shuffle(pkgs)
    pkg_str = ", ".join([f"`{p}`" for p in pkgs])

    sanitize_prompt_scores = prompt_score_sanitization_enabled(cfg)
    memory_guidance = "\n".join(
        (
            "Use same-error memories first to avoid repeating known failure modes.",
            "Use recent related memories to preserve working modeling logic while fixing the bug.",
            "Make the smallest code change that resolves the failure before attempting extra improvements.",
        )
    )
    # Formal runners pass a dataclass; DictConfig also supports attributes.
    repair_prompt_cfg = getattr(cfg, "repair_prompt", {})
    if bool((repair_prompt_cfg or {}).get("enabled", False)):
        evidence = failure_evidence(input_node)
        memory_guidance += "\n" + "\n".join(
            (
                "V15 minimal repair policy:",
                f"Terminal failure classification: {evidence['signature'] or 'unknown'}.",
                "Make the smallest contract-preserving fix; do not optimize after the fix.",
                "Preserve the model family, data split, folds, epochs, and ensemble structure unless the failure requires a change.",
                "Do not switch algorithm families or add new modeling ideas during Debug; return such work to Search Brain Improve/Crossover.",
            )
        )
        if evidence["is_resource_failure"]:
            memory_guidance += (
                "\nFor this confirmed execution-timeout or out-of-memory failure, the repair must explicitly reduce compute or memory "
                "before rerunning; preserve the validation and submission contract."
            )
        elif evidence["signature"] == "network_error":
            memory_guidance += (
                "\nThis download/network failure is not evidence that training needs less compute. "
                "Repair model availability, cache use or bounded download retries without silently changing the model family."
            )
        if repair_prompt_cfg.get("contract_check", False):
            memory_guidance += (
                "\nPreserve learning rates, cluster counts, boosting rounds and validation controls unless directly required by this failure. "
                "For out-of-memory, first reduce batch size or resolution; do not silently reduce folds or change the split. "
                "When repairing a library API error, address the exact failing call: similarly named functions may have different signatures. "
                "If an early-stopping argument moved, preserve its behavior with the supported constructor or callback instead of deleting it."
            )
    if repair_feedback:
        memory_guidance += "\n" + repair_feedback
    if targeted_memory_renderer is not None:
        memory = targeted_memory_renderer(
            operator="debug",
            parent_nodes=[input_node],
            journal=journal,
            current_node=input_node,
        )
    else:
        use_targeted_memory = prompt_memory_enabled(cfg)
        if memory_op is not None and (
            not use_targeted_memory or prompt_memory_use_base_memory(cfg)
        ):
            memory = memory_op(journal, input_node)
        else:
            memory = None
        if use_targeted_memory:
            memory = append_experience_memory(
                memory,
                build_operator_experience_memory(
                    "debug",
                    [input_node],
                    journal=journal,
                    lower_is_better=bool(prompt_context.get("lower_is_better", False)),
                    current_node=input_node,
                    max_related_cards=prompt_memory_max_related_cards(cfg, "debug"),
                    ancestor_k=prompt_memory_operator_k(cfg, "debug", "ancestor_k", 0),
                    sibling_k=prompt_memory_operator_k(cfg, "debug", "sibling_k", 0),
                    sibling_rank_weights=prompt_memory_sibling_rank_weights(cfg),
                ),
            )

    prev_buggy_code = input_node.code
    execution_output = sanitize_execution_output_for_prompt(
        input_node.term_out,
        enabled=sanitize_prompt_scores,
    )

    exec_timeout = int(min(cfg.execution_timeout, remaining_time))
    steps_remaining = cfg.step_limit - step_count

    debug_data = {
        "task_desc": task_description,
        "task_description": prompt_context.get("task_description") or task_description,
        "data_description": prompt_context.get("data_description", ""),
        "public_system_prompt": prompt_context.get("public_system_prompt", ""),
        "public_user_prompt": prompt_context.get("public_user_prompt", ""),
        "prev_buggy_code": wrap_code(prev_buggy_code),
        "execution_output": wrap_code(execution_output, lang=""),
        "time_remaining": humanize.naturaldelta(remaining_time),
        "steps_remaining": steps_remaining,
        "execution_timeout": humanize.naturaldelta(exec_timeout),
        "other_remarks": None,
        "packages": pkg_str,
        "memory": None,
        "memory_guidance": memory_guidance,
        "data_overview": None,
    }

    if memory:
        debug_data["memory"] = memory

    if cfg.data_preview:
        debug_data["data_overview"] = _clean_data_preview(data_preview)

    return debug_llm(query_data=debug_data)
