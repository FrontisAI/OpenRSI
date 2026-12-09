from __future__ import annotations

import json
from typing import Any

from omegaconf import DictConfig

from dojo.core.solvers.llm_helpers.generic_llm import GenericLLM
from dojo.solvers.evo.task_memory_manager import task_memory_manager_config

NODE_CARD_EXTRACT_V1_SCHEMA = """{
  "type": "object",
  "properties": {
    "cards": {
      "type": "array",
      "minItems": 1,
      "maxItems": 1,
      "items": {
        "type": "object",
        "properties": {
          "node_id": {"type": "string", "minLength": 1},
          "method_summary": {"type": "string", "minLength": 1, "maxLength": 600},
          "strategy_tags": {
            "type": "array",
            "maxItems": 8,
            "items": {"type": "string", "minLength": 1, "maxLength": 48}
          },
          "change_type": {
            "type": "string",
            "enum": [
              "initial",
              "same_recipe_refinement",
              "material_recipe_switch",
              "crossover_combine",
              "routine_debug_fix",
              "unknown"
            ]
          },
          "changed_components": {
            "type": "array",
            "maxItems": 8,
            "items": {"type": "string", "minLength": 1, "maxLength": 48}
          },
          "change_summary": {"type": "string", "minLength": 1, "maxLength": 400},
          "lesson_disposition": {
            "type": "string",
            "enum": ["keep", "avoid", "fix", "test", "combine", "none"]
          },
          "outcome_lesson": {"type": "string", "minLength": 1, "maxLength": 400},
          "evidence_node_ids": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {"type": "string", "minLength": 1}
          }
        },
        "required": [
          "node_id",
          "method_summary",
          "strategy_tags",
          "change_type",
          "changed_components",
          "change_summary",
          "lesson_disposition",
          "outcome_lesson",
          "evidence_node_ids"
        ],
        "additionalProperties": false
      }
    }
  },
  "required": ["cards"],
  "additionalProperties": false
}"""


def node_card_extract_v1_op(
    node_card_llm: GenericLLM,
    cfg: DictConfig,
    task_description: str,
    observation: dict[str, Any],
) -> Any:
    semantic_cfg = task_memory_manager_config(cfg)["semantic"]
    observation_text = json.dumps(observation, ensure_ascii=False, sort_keys=True)
    total_limit = int(semantic_cfg["max_total_input_chars"])
    if len(observation_text) > total_limit:
        raise ValueError(
            "NodeCard observation exceeds max_total_input_chars; refusing to send "
            "truncated JSON"
        )
    task_limit = min(
        int(semantic_cfg["max_task_description_chars"]),
        max(0, total_limit - len(observation_text)),
    )
    query_data = {
        "task_description": str(task_description or "")[:task_limit],
        "observation": observation_text,
    }
    return node_card_llm(
        query_data=query_data,
        json_schema=NODE_CARD_EXTRACT_V1_SCHEMA,
        function_name="extract_task_memory_node_card_v1",
        function_description="Extract one bounded semantic memory card from deterministic ML experiment evidence.",
    )
