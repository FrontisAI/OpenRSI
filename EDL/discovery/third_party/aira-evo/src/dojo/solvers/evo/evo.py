# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Portions of this file are MIT-licensed
# Copyright (c) 2024 Rishi Hazra, Alkis Sygkounas
# See THIRD_PARTY_LICENSES.md for the full licence text.
# https://github.com/RishiHazra/Revolve/blob/main/LICENSE

# Portions of this file are Apache 2.0 licensed
# Copyright (c) 2023 Google DeepMind
# See THIRD_PARTY_LICENSES.md for the full licence text.
# https://github.com/google-deepmind/funsearch/blob/main/LICENSE

import json
import random
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy
import time

import dojo.core.solvers.utils.search_utils as utils
from dojo.core.solvers.base import Solver
from dojo.core.solvers.operators.analyze import analyze_op
from dojo.core.solvers.operators.core import execute_op_plan_code
from dojo.core.solvers.operators.crossover import crossover_op
from dojo.core.solvers.operators.draft import draft_op
from dojo.core.solvers.operators.improve import improve_op
from dojo.core.solvers.operators.debug import debug_op
from dojo.core.solvers.operators.rich_memory_summary import rich_memory_summary_op
from dojo.core.solvers.operators.node_card_extract_v1 import node_card_extract_v1_op
from dojo.core.solvers.operators.cross_improve_planner import cross_improve_planner_op
from dojo.core.solvers.operators.portfolio_search_brain import (
    evidence_calibrated_portfolio_search_brain_op,
    flexible_portfolio_search_brain_op,
    portfolio_search_brain_op,
)
from dojo.core.solvers.operators.memory import create_memory_op
from dojo.core.solvers.utils import data_preview
from dojo.core.solvers.utils.journal import Journal, Node
from dojo.core.solvers.utils.metric import MetricValue, WorstMetricValue
from dojo.core.solvers.utils.response import extract_code
from dojo.core.solvers.utils.response import prompt_score_sanitization_enabled
from dojo.core.solvers.utils.response import sanitize_execution_output_for_prompt
from dojo.core.solvers.utils.search_exporter import export_search_results
from dojo.solvers.utils import get_complextiy_level
from dojo.solvers.evo.experience import (
    build_operation_router_trace,
    collect_operator_memory_nodes,
    compute_parent_utilities,
    offspring_history_config,
    operation_router_config,
    prompt_memory_enabled,
    prompt_memory_max_related_cards,
    prompt_memory_operator_k,
    prompt_memory_sibling_rank_weights,
    detect_error_signature,
)
from dojo.solvers.evo.task_memory_manager import (
    TaskMemoryManagerV1,
    task_memory_manager_enabled,
)
from dojo.solvers.evo.direction_registry import (
    build_direction_registry,
    validate_generated_code,
)
from dojo.solvers.evo.search_brain_router import (
    is_search_brain_decision,
    route_search_brain_decision,
)
from dojo.solvers.evo.search_brain_agent import (
    AgenticSearchBrainError,
    agentic_search_brain_op,
    _usage_totals,
)
from dojo.solvers.evo.debug_gate import debug_gate_decision, failure_evidence
from dojo.solvers.evo.repair_contract import inspect_repair_contract
from dojo.solvers.evo.planner_modes import (
    PORTFOLIO_PLANNER_MODES,
    V10_PLANNER_MODE,
    V14_PLANNER_MODE,
    V15_PLANNER_MODE,
    V11_PLANNER_MODE,
    resolve_cross_improve_planner,
)
from dojo.utils.logger import CollectiveLogger, LogEvent
from dojo.utils.code_parsing import parse_json_output
from dojo.core.tasks.constants import (
    EXECUTION_OUTPUT,
    TASK_DESCRIPTION,
    VALID_SOLUTION_FEEDBACK,
    VALIDATION_FITNESS,
    AUX_EVAL_INFO,
    VALID_SOLUTION,
)
from dojo.config_dataclasses.solver.evo import EvolutionarySolverConfig
from dojo.utils.state import EvolutionaryState
from dojo.core.solvers.llm_helpers.generic_llm import GenericLLM


class RepairPreflightError(ValueError):
    """A bounded repair generation produced no executable candidate."""

    def __init__(self, metrics: dict):
        super().__init__("repair preflight exhausted without a valid Python candidate")
        self.metrics = metrics


class RepairGenerationError(RuntimeError):
    """Preserve known generation cost when a later API call interrupts repair."""

    def __init__(self, metrics: dict):
        super().__init__("repair generation interrupted")
        self.metrics = metrics


class Island:
    """A population of solutions (Nodes) in an island."""

    def __init__(
        self,
        island_id: int,
        initial_solution_nodes: List[Node],
        lower_is_better: bool,
        logger: CollectiveLogger,
    ):
        self.island_id = island_id
        self.lower_is_better = lower_is_better
        self.logger = logger
        self.nodes: List[Node] = initial_solution_nodes

    @property
    def size(self) -> int:
        return len(self.nodes)

    @property
    def fitness_scores(self) -> List[float]:
        """Returns fitness scores, using +/- inf for None metrics."""
        scores = []
        for node in self.nodes:
            fitness = node.metric.value
            if fitness is None:
                # Use +/- inf for comparison purposes
                scores.append(float("inf") if self.lower_is_better else float("-inf"))
            else:
                scores.append(fitness)
        return scores

    @property
    def best_fitness_score(self) -> float:
        """Returns the best fitness score in the island."""
        scores = self.fitness_scores
        if not scores:
            # Return worst possible score if island is empty
            return float("inf") if self.lower_is_better else float("-inf")
        op = numpy.min if self.lower_is_better else numpy.max
        return op(scores)

    @property
    def average_fitness_score(self):
        """Returns the average fitness score."""
        scores = self.fitness_scores
        if not scores:
            # Avoid numpy warning on empty list, return worst score
            return float("inf") if self.lower_is_better else float("-inf")
        # numpy.mean handles inf correctly (inf + finite = inf, inf + inf = inf, inf - inf = nan)
        # However, if all scores are inf/-inf, mean might be inf/-inf.
        # Filter out inf/-inf before calculating mean for a more representative average?
        # Or rely on the fact that inf/-inf indicates poor solutions.
        finite_scores = [s for s in scores if s != float("inf") and s != float("-inf")]
        if not finite_scores:
            # If only inf/-inf scores, return that score
            return scores[0] if scores else (float("inf") if self.lower_is_better else float("-inf"))
        return numpy.mean(finite_scores)

    @property
    def fittest_individual(self) -> Optional[Node]:  # Renamed to fittest_node
        """Returns the node with the best fitness score."""
        if not self.nodes:
            return None
        scores = self.fitness_scores
        op = numpy.argmin if self.lower_is_better else numpy.argmax
        fittest_idx = op(scores)
        return self.nodes[fittest_idx]

    @property
    def solution_nodes(self) -> List[Node]:  # Keep this property
        return self.nodes

    def register_node_in_island(
        self,
        solution_node: Node,
    ):
        """
        Add a solution Node to the island population.
        """
        # IDs are stored within the node if needed elsewhere (e.g., node.id)
        self.logger.info(
            f"Registering Node {solution_node.id} in Island {self.island_id}. Metric: {solution_node.metric.value}",
            LogEvent.SOLVER,
        )
        self.nodes.append(solution_node)

    def remove_lowest(self):
        """
        Removes the node with the worst fitness score in the island.
        """
        if not self.nodes:
            return  # Nothing to remove

        scores = self.fitness_scores
        op = numpy.argmax if self.lower_is_better else numpy.argmin
        lowest_score_index = op(scores)
        weakest_node = self.nodes.pop(lowest_score_index)
        self.logger.info(
            f"Removed weakest node {weakest_node.id} (Score: {scores[lowest_score_index]}) from island {self.island_id}",
            LogEvent.SOLVER,
        )

    def remove_node(self, to_remove_node: Node):  # Renamed from remove_individual
        """
        Remove a specific node from the island.
        """
        initial_size = len(self.nodes)
        self.nodes = [node for node in self.nodes if node.id != to_remove_node.id]
        if len(self.nodes) < initial_size:
            self.logger.info(f"Removed node {to_remove_node.id} from island {self.island_id}", LogEvent.SOLVER)
        else:
            self.logger.warning(
                f"Attempted to remove node {to_remove_node.id} from island {self.island_id}, but it was not found.",
                LogEvent.SOLVER,
            )

    def only_keep_best(self):
        """
        Remove all nodes except the single best one.
        Handles ties by keeping only one of the best.
        """
        best_node = self.fittest_individual  # Renamed property
        if best_node:
            self.logger.info(
                f"Island {self.island_id}: Keeping only best node {best_node.id} (Score: {best_node.metric.value})",
                LogEvent.SOLVER,
            )
            self.nodes = [best_node]
        else:
            self.logger.info(f"Island {self.island_id}: only_keep_best called on empty island.", LogEvent.SOLVER)
            self.nodes = []

    def migrate_node(
        self,
        founder_node: Node,  # Changed type to Node
    ):
        """
        Migrate a node from a founder island to this island.
        """
        self.logger.info(f"Migrating node {founder_node.id} to Island {self.island_id}", LogEvent.SOLVER)
        self.register_node_in_island(founder_node)


class SolutionsDatabase:
    """
    Maintains and updates a Database of all solutions (Nodes).

    Adapted from Fun Search: https://github.com/google-deepmind/funsearch/blob/main
    and from REvolve: https://arxiv.org/pdf/2406.01309
    """

    def __init__(
        self,
        num_islands: int,
        max_size: int,
        lower_is_better: bool,
        logger: CollectiveLogger,
        experience_config: Optional[dict] = None,
    ):
        self.num_islands = num_islands
        self.max_size = max_size
        self.lower_is_better = lower_is_better
        self.logger = logger
        self.experience_config = dict(experience_config or {})
        self.last_parent_selection: Optional[dict[str, Any]] = None
        self._islands: List[Island] = []
        self.global_min_fitness = float("inf")
        self.global_max_fitness = float("-inf")

        # Initialize empty islands.
        self._islands = [
            Island(island_id, [], self.lower_is_better, self.logger) for island_id in range(self.num_islands)
        ]

    def seed_islands_with_nodes(
        self,
        solution_nodes: List[Node],
        island_ids: List[int],
    ):
        """
        Initialize islands with the first generation of Nodes.
        """
        for solution_node, island_id in zip(
            solution_nodes,
            island_ids,
        ):
            if 0 <= island_id < len(self._islands):
                self._islands[island_id].register_node_in_island(
                    solution_node,
                )
            else:
                self.logger.info(f"Invalid island_id {island_id} during seeding. Max index: {len(self._islands) - 1}")
            # Seed initial global fitness range if nodes have scores
            fitness_score = solution_node.metric.value
            if fitness_score is not None and numpy.isfinite(fitness_score):
                self._update_global_fitness_range(fitness_score)

    def _update_global_fitness_range(self, score: float):
        """Updates the global min and max fitness scores seen so far."""
        if numpy.isfinite(score):
            self.global_min_fitness = min(self.global_min_fitness, score)
            self.global_max_fitness = max(self.global_max_fitness, score)
            self.logger.info(
                f"Updated global fitness range: min={self.global_min_fitness}, max={self.global_max_fitness}",
                LogEvent.SOLVER,
            )

    def get_normalized_score(self, score: Optional[float]) -> float:
        """
        Normalizes a raw fitness score to the range [0, 1], where 1.0 is always best.
        Handles None scores by returning 0.0 (worst).
        """
        if score is None or not numpy.isfinite(score):
            return 0.0  # Worst normalized score for None or non-finite scores

        # If global range isn't established or is a single point, return neutral 0.5
        if (
            not numpy.isfinite(self.global_min_fitness)
            or not numpy.isfinite(self.global_max_fitness)
            or self.global_min_fitness == self.global_max_fitness
        ):
            return 0.5

        # Normalize to [0, 1]
        if self.lower_is_better:
            # For lower_is_better, higher values are worse.
            # (global_max - score) / (global_max - global_min)
            # If score is min_fitness, result is 1. If score is max_fitness, result is 0.
            normalized = (self.global_max_fitness - score) / (self.global_max_fitness - self.global_min_fitness)
        else:
            # For higher_is_better, higher values are better.
            # (score - global_min) / (global_max - global_min)
            # If score is min_fitness, result is 0. If score is max_fitness, result is 1.
            normalized = (score - self.global_min_fitness) / (self.global_max_fitness - self.global_min_fitness)

        # Clamp to [0, 1] to handle scores outside the current global range robustly
        return float(numpy.clip(normalized, 0.0, 1.0))

    def add_nodes_to_islands(
        self,
        solution_nodes: List[Node],
        island_ids: List[int],
        migration_prob: float,
    ):
        """
        Add evaluated Nodes to appropriate islands based on fitness improvement.
        Manages island size and triggers migration/reset.
        """
        for solution_node, island_id in zip(
            solution_nodes,
            island_ids,
        ):
            if not (0 <= island_id < len(self._islands)):
                self.logger.error(f"Invalid island_id {island_id} when adding node {solution_node.id}. Skipping.")
                continue

            fitness_score = solution_node.metric.value  # This can be None or a float
            if fitness_score is not None and numpy.isfinite(fitness_score):  # Update global range
                self._update_global_fitness_range(fitness_score)

            current_island = self._islands[island_id]
            island_avg_fitness_score = current_island.average_fitness_score

            # Determine if the new node improves the island
            if current_island.size == 0:
                improvement_condition = True  # Always add to an empty island
            elif fitness_score is None:
                improvement_condition = False  # A solution with None fitness never improves an island
            else:
                improvement_condition = (self.lower_is_better and fitness_score <= island_avg_fitness_score) or (
                    not self.lower_is_better and fitness_score >= island_avg_fitness_score
                )

            # check if individual is adding any value to the island
            if improvement_condition:
                current_island.register_node_in_island(
                    solution_node,
                )
                self.logger.info(
                    f"Node {solution_node.id} added to island {island_id}. New avg score: {current_island.average_fitness_score:.4f}",
                    LogEvent.SOLVER,
                )

            # if island size exceeds max size, discard individual with the lowest score
            if current_island.size > self.max_size:
                self.logger.info(
                    f"Exceeded maximum size ({self.max_size}) on island {island_id}, discarding weakest node(s)",
                    LogEvent.SOLVER,
                )
                while current_island.size > self.max_size:
                    current_island.remove_lowest()

        # Migration / Reset Logic
        if len(self._islands) > 1 and random.random() <= migration_prob:
            self.reset_islands()

    def reset_islands(self):
        """
        Resets the weaker half of islands and seeds them
        with nodes migrated from fitter islands.
        """
        if len(self._islands) < 2:  # Cannot reset if less than 2 islands
            self.logger.warning("Reset islands called with less than 2 islands. Skipping.", LogEvent.SOLVER)
            return

        self.logger.info("============ Resetting Islands ============", LogEvent.SOLVER)

        # Get island scores (best score per island)
        island_scores = []
        for island in self._islands:
            best_score = island.best_fitness_score  # Uses +/- inf for empty/None
            island_scores.append(best_score)

        # Add small noise to break ties during sorting
        noisy_scores = numpy.array(island_scores) + numpy.random.randn(len(self._islands)) * 1e-9

        # Sort islands by score (ascending for lower_is_better, descending otherwise)
        indices_sorted_by_score = numpy.argsort(noisy_scores)
        if not self.lower_is_better:
            indices_sorted_by_score = indices_sorted_by_score[::-1]

        num_islands_to_reset = len(self._islands) // 2
        if num_islands_to_reset == 0:  # Ensure at least one island is kept
            self.logger.info("Not enough islands to perform reset.", LogEvent.SOLVER)
            return

        reset_islands_ids = indices_sorted_by_score[:num_islands_to_reset]
        keep_islands_ids = indices_sorted_by_score[num_islands_to_reset:]

        self.logger.info(f"Resetting islands: {reset_islands_ids}", LogEvent.SOLVER)
        self.logger.info(f"Keeping islands: {keep_islands_ids}", LogEvent.SOLVER)

        for reset_island_id in reset_islands_ids:
            reset_island = self._islands[reset_island_id]
            # Keep only the single best node in the island being reset
            reset_island.only_keep_best()

            # Find a suitable founder island (must have > 1 node to donate)
            possible_founder_ids = [idx for idx in keep_islands_ids if self._islands[idx].size > 1]
            if not possible_founder_ids:
                self.logger.warning(
                    f"No suitable founder island with >1 node found for resetting island {reset_island_id}. Skipping migration.",
                    LogEvent.SOLVER,
                )
                continue  # Skip to next island to reset

            founder_island_id = numpy.random.choice(possible_founder_ids)
            founder_island = self._islands[founder_island_id]

            # Sample a node from the founder island (weighted by fitness, excluding the absolute best)
            candidates = []
            candidate_scores = []
            best_founder_score = founder_island.best_fitness_score
            for node in founder_island.nodes:
                score = node.metric.value
                # Handle None scores - treat as worst possible for sampling
                numeric_score = (
                    score if score is not None else (float("inf") if self.lower_is_better else float("-inf"))
                )
                # Exclude the absolute best node(s) from being migrated
                if numeric_score != best_founder_score:
                    candidates.append(node)
                    # Use the numeric score for weighting the sampling
                    candidate_scores.append(numeric_score)

            if not candidates:
                self.logger.warning(
                    f"Founder island {founder_island_id} has no non-best nodes to migrate. Skipping migration for island {reset_island_id}.",
                    LogEvent.SOLVER,
                )
                continue  # Skip to next island to reset

            # Perform weighted sampling (using normalized utility)
            # Note: utils.normalized expects scores where higher is better for probability
            normalized_candidate_scores = [self.get_normalized_score(s) for s in candidate_scores]
            sampling_weights = utils.normalized(
                normalized_candidate_scores, temp=1.0
            )  # Normalized scores are always higher_is_better
            if sum(sampling_weights) == 0:  # Avoid error if all weights are zero
                # Fallback to uniform sampling if weights are zero
                founder_node_to_migrate = random.choice(candidates)
                self.logger.warning(
                    "Sampling weights were all zero, falling back to uniform selection for migration.",
                    LogEvent.SOLVER,
                )
            else:
                founder_node_to_migrate = random.choices(candidates, weights=sampling_weights, k=1)[0]

            # Migrate the selected node
            self.logger.info(
                f"Migrating node {founder_node_to_migrate.id} from Island {founder_island_id} to Island {reset_island_id}",
                LogEvent.SOLVER,
            )
            reset_island.migrate_node(founder_node_to_migrate)

            # Remove the migrated node from the founder island
            founder_island.remove_node(founder_node_to_migrate)

    def sample_in_context(
        self,
        num_samples: Dict,
        temperature: float,
        crossover_prob: float,
        previous_cards: list[dict[str, Any]] | None = None,
    ) -> Tuple[List[Node], int, str]:
        """
        Samples nodes for the next generation, selecting islands and then nodes based on fitness.
        Returns sampled nodes, the island they came from, and the selected operator ('improve' or 'crossover').
        """
        if not any(island.size > 0 for island in self._islands):
            self.logger.warning(
                "Sample in context called, but all islands are empty. Cannot sample. Back to drafting", LogEvent.SOLVER
            )
            self.last_parent_selection = None
            return [], 0, "draft"

        # Calculate average fitness scores for island sampling
        # Use a default worst score for empty islands to give them zero probability
        island_avg_scores = []
        for island in self._islands:
            if island.size > 0:
                island_avg_scores.append(island.average_fitness_score)
            else:
                island_avg_scores.append(float("inf") if self.lower_is_better else float("-inf"))

        # Normalize scores for sampling probabilities (higher score = higher probability)
        # Since get_normalized_score handles lower_is_better and returns higher_is_better output,
        # we pass lower_is_better=False to utils.normalized
        normalized_island_avg_scores = [self.get_normalized_score(s) for s in island_avg_scores]
        island_sampling_weights = utils.normalized(
            normalized_island_avg_scores,
            temp=temperature,  # Apply temperature to avg scores for island selection
            # Normalized scores are always higher_is_better
        )

        # Ensure weights sum to 1 (handle potential all-zero case)
        if sum(island_sampling_weights) == 0:
            self.logger.warning("Island sampling weights are all zero. Falling back to uniform island selection.")
            island_sampling_weights = [1.0 / len(self._islands)] * len(self._islands)

        self.logger.debug(f"Island sampling weights: {island_sampling_weights}", LogEvent.SOLVER)

        # Keep this draw before island selection so shadow mode preserves the
        # legacy RNG sequence exactly.
        policy_draw = random.random()
        base_operator = "improve" if policy_draw >= crossover_prob else "crossover"
        operator = base_operator
        num_in_context_samples = num_samples.get(operator, 1)  # Default to 1 if operator key missing
        self.last_parent_selection = None

        # Loop until a suitable island and samples are found
        sampled_island_id = -1
        sampled_island = None
        in_context_nodes = []
        attempts = 0
        max_attempts = len(self._islands) * 2  # Heuristic limit to prevent infinite loops

        while attempts < max_attempts:
            attempts += 1
            # STEP 1: Sample an island based on average fitness
            sampled_island_id = random.choices(range(len(self._islands)), weights=island_sampling_weights, k=1)[0]
            sampled_island = self._islands[sampled_island_id]

            # Check if the sampled island has enough nodes for the operator
            if sampled_island.size < num_in_context_samples:
                self.logger.debug(
                    f"Sampled island {sampled_island_id} size {sampled_island.size} < required {num_in_context_samples}. Resampling island.",
                    LogEvent.SOLVER,
                )
                continue  # Resample island

            parent_selection_cfg = dict(self.experience_config.get("parent_selection") or {})
            component_normalization_cfg = dict(parent_selection_cfg.get("component_normalization") or {})
            experience_enabled = bool(self.experience_config.get("enabled", False))
            experience_parent_selection_enabled = experience_enabled and bool(
                parent_selection_cfg.get("enabled", True)
            )
            operation_router_cfg = dict(self.experience_config.get("operation_router") or {})
            operation_router_enabled = experience_enabled and bool(
                operation_router_cfg.get("enabled", False)
            )
            selection_cards = list(previous_cards) if previous_cards is not None else [
                card
                for island in self._islands
                for node in island.nodes
                if isinstance((card := getattr(node, "experience_card", None)), dict)
            ]
            operation_router_trace = None
            if operation_router_enabled:
                crossover_sample_count = max(2, int(num_samples.get("crossover", 2)))
                normalized_router_cfg = operation_router_config(operation_router_cfg)
                operation_draw = (
                    random.random()
                    if normalized_router_cfg["operation_control_enabled"]
                    else policy_draw
                )
                operation_router_trace = build_operation_router_trace(
                    sampled_island.nodes,
                    lower_is_better=self.lower_is_better,
                    previous_cards=selection_cards,
                    parent_selection_config=parent_selection_cfg,
                    router_config=normalized_router_cfg,
                    current_crossover_probability=crossover_prob,
                    base_operation=base_operator,
                    random_value=operation_draw,
                    crossover_eligible=(
                        crossover_prob > 0.0
                        and sampled_island.size >= crossover_sample_count
                    ),
                    temperature=temperature,
                )
                operation_router_trace["base_policy_draw"] = float(policy_draw)
                operator = str(operation_router_trace["actually_executed"])
                num_in_context_samples = int(num_samples.get(operator, 1))

            # STEP 2: Sample nodes within the island (weighted by individual fitness)
            parent_selection_trace: dict[str, Any] = {
                "enabled": False,
                "operator": operator,
                "island_id": sampled_island_id,
                "temperature": float(temperature),
                "num_in_context_samples": int(num_in_context_samples),
                "candidates": [],
                "selected_node_ids": [],
            }
            if experience_parent_selection_enabled:
                normalized_offspring_history = offspring_history_config(
                    dict(parent_selection_cfg.get("offspring_history") or {})
                )
                if operation_router_trace is not None:
                    utility_items = list(
                        operation_router_trace["parent_candidates"][operator]
                    )
                else:
                    utility_items = compute_parent_utilities(
                        sampled_island.nodes,
                        lower_is_better=self.lower_is_better,
                        previous_cards=selection_cards,
                        weights=dict(parent_selection_cfg.get("weights") or {}),
                        component_normalization=component_normalization_cfg,
                        offspring_history=normalized_offspring_history,
                        operator=operator,
                        temperature=temperature,
                    )
                node_sampling_weights = [item["probability"] for item in utility_items]
                parent_selection_trace.update(
                    {
                        "enabled": True,
                        "weights": dict(parent_selection_cfg.get("weights") or {}),
                        "component_normalization": component_normalization_cfg,
                        "offspring_history": normalized_offspring_history,
                        "candidates": utility_items,
                    }
                )
                self.logger.debug(
                    f"Experience parent sampling weights on island {sampled_island_id}: {node_sampling_weights}",
                    LogEvent.SOLVER,
                )
            else:
                island_node_scores = sampled_island.fitness_scores
                normalized_node_scores = [self.get_normalized_score(s) for s in island_node_scores]
                node_sampling_weights = utils.normalized(
                    normalized_node_scores, temperature
                )  # Normalized scores are always higher_is_better

            action_router_active = False
            if operation_router_trace is not None:
                action_alpha = float(operation_router_trace["action_mix_alpha"])
                action_router_draw = None
                if operation_router_trace["action_control_enabled"]:
                    if action_alpha >= 1.0:
                        action_router_active = True
                    elif action_alpha > 0.0:
                        action_router_draw = random.random()
                        action_router_active = action_router_draw < action_alpha
                operation_router_trace["action_router_draw"] = action_router_draw
                operation_router_trace["action_router_applied"] = action_router_active
                operation_router_trace["action_router_propensity"] = float(
                    (
                        action_alpha
                        if action_router_active
                        else 1.0 - action_alpha
                    )
                    if operation_router_trace["action_control_enabled"]
                    else 1.0
                )
                operation_router_trace["action_sampler"] = (
                    "router"
                    if action_router_active
                    else (
                        "offspring_history"
                        if experience_parent_selection_enabled
                        else "fitness"
                    )
                )
            selected_router_action = None
            if action_router_active:
                router_actions = list(operation_router_trace["actions"][operator])
                router_probabilities = [float(action["probability"]) for action in router_actions]
                action_index = int(
                    numpy.random.choice(
                        range(len(router_actions)),
                        p=router_probabilities,
                    )
                )
                selected_router_action = dict(router_actions[action_index])
                nodes_by_id = {str(node.id): node for node in sampled_island.nodes}
                in_context_nodes = [
                    nodes_by_id[str(node_id)]
                    for node_id in selected_router_action["node_ids"]
                ]
            else:
                if sum(node_sampling_weights) == 0:
                    self.logger.warning(
                        f"Node sampling weights on island {sampled_island_id} are zero. Falling back to uniform node selection."
                    )
                    indices = numpy.random.choice(
                        range(sampled_island.size),
                        size=num_in_context_samples,
                        replace=False,
                    )
                else:
                    try:
                        indices = numpy.random.choice(
                            range(sampled_island.size),
                            p=node_sampling_weights,
                            size=num_in_context_samples,
                            replace=False,
                        )
                    except ValueError as e:
                        # This might happen if weights don't sum to 1 due to float precision
                        self.logger.error(
                            f"Error sampling nodes on island {sampled_island_id}: {e}. Weights: {node_sampling_weights}. Falling back to uniform."
                        )
                        indices = numpy.random.choice(
                            range(sampled_island.size), size=num_in_context_samples, replace=False
                        )

                in_context_nodes = [sampled_island.nodes[i] for i in indices]

            parent_selection_trace["selected_node_ids"] = [node.id for node in in_context_nodes]
            if operation_router_trace is not None:
                if selected_router_action is None:
                    selected_ids = [str(node.id) for node in in_context_nodes]
                    matching_actions = [
                        action
                        for action in operation_router_trace["actions"][operator]
                        if (
                            list(action["node_ids"]) == selected_ids
                            if operator == "improve"
                            else set(action["node_ids"]) == set(selected_ids)
                        )
                    ]
                    selected_router_action = (
                        dict(matching_actions[0])
                        if matching_actions
                        else {
                            "operation": operator,
                            "node_ids": selected_ids,
                            "in_router_candidates": False,
                        }
                    )
                selected_router_action.setdefault("in_router_candidates", True)
                selected_router_action["sampler"] = operation_router_trace[
                    "action_sampler"
                ]
                operation_router_trace["selected_action"] = selected_router_action
                # The actual operator candidates already live in the parent
                # trace; avoid persisting a second full copy for both modes.
                operation_router_trace.pop("parent_candidates", None)
                parent_selection_trace["operation_router"] = operation_router_trace
            self.last_parent_selection = parent_selection_trace
            self.logger.info(
                f"{operator.capitalize()} | Sampled island: {sampled_island_id}. Nodes: {[n.id for n in in_context_nodes]}",
                LogEvent.SOLVER,
            )
            return in_context_nodes, sampled_island_id, operator

        # If loop finishes without returning, something went wrong
        self.logger.error(f"Failed to sample context after {max_attempts} attempts. All islands might be too small.")
        raise RuntimeError(
            "Failed to sample context nodes after multiple attempts. Check island sizes or sampling logic."
        )


class Evolutionary(Solver):
    def __init__(self, cfg: EvolutionarySolverConfig, task_info):
        super().__init__(cfg, task_info=task_info)
        self.journal = Journal()
        self.data_preview: str | None = None

        self.task_desc = task_info[TASK_DESCRIPTION]
        self.prompt_context = {
            "task_description": str(task_info.get("task_description") or self.task_desc),
            "data_description": str(task_info.get("data_description") or ""),
            "public_system_prompt": str(task_info.get("public_system_prompt") or ""),
            "public_user_prompt": str(task_info.get("public_user_prompt") or ""),
        }
        self.lower_is_better = task_info.get("lower_is_better", None)
        assert self.lower_is_better is not None  # Ensure lower_is_better is set
        self.prompt_context["lower_is_better"] = bool(self.lower_is_better)

        self.setup_operators()

        self.state = EvolutionaryState()

    def save_checkpoint(self):
        super().save_checkpoint()

        # Write the journal to a jsonl file
        journal_sd = self.journal.node_list()
        journal_path = Path(self.cfg.checkpoint_path) / "journal.jsonl"
        with open(journal_path, "w") as f:
            for node in journal_sd:
                f.write(json.dumps(node) + "\n")
        self.logger.info(f"Checkpoint saved to {journal_path}")

    def load_checkpoint(self):
        super().load_checkpoint()

        journal_path = Path(self.cfg.checkpoint_path) / "journal.jsonl"
        if not journal_path.exists():
            assert self.state.current_step == 0, (
                f"No journal found at {journal_path}, but the state was found. This is unexpected."
            )
            return

        self.logger.info(f"Found journal at {journal_path}. Loading...")
        # Load the journal
        with open(journal_path, "r") as f:
            journal_export = [json.loads(line) for line in f]
        self.journal = Journal.from_export_data({"nodes": journal_export})

    def setup_operators(self):
        """Setup operator LLMs."""

        # First we set up the LLMs
        draft_llm = GenericLLM(self.cfg.operators["draft"])
        improve_llm = GenericLLM(self.cfg.operators["improve"])
        debug_llm = GenericLLM(self.cfg.operators["debug"])
        crossover_llm = GenericLLM(self.cfg.operators["crossover"])
        analyze_llm = GenericLLM(self.cfg.operators["analyze"])
        cross_improve_cfg = dict(getattr(self.cfg, "cross_improve", {}) or {})
        cross_improve_enabled = bool(cross_improve_cfg.get("enabled", False))
        planner_spec = resolve_cross_improve_planner(cross_improve_cfg)
        fallback_to_legacy = bool(
            cross_improve_cfg.get("fallback_to_legacy", True)
        )
        needs_legacy_planner = cross_improve_enabled and (
            planner_spec.mode == "legacy"
            or (planner_spec.mode == "agentic" and fallback_to_legacy)
        )
        if (
            needs_legacy_planner
            and "cross_improve_planner" not in self.cfg.operators
        ):
            raise ValueError(
                "cross_improve.enabled requires the cross_improve_planner operator"
            )
        if (
            cross_improve_enabled
            and planner_spec.mode != "legacy"
            and planner_spec.operator_name not in self.cfg.operators
        ):
            raise ValueError(
                "cross_improve.enabled with planner_mode "
                f"{planner_spec.mode!r} requires the "
                f"{planner_spec.operator_name} operator"
            )
        cross_improve_planner_llm = (
            GenericLLM(self.cfg.operators["cross_improve_planner"])
            if needs_legacy_planner
            else None
        )
        search_brain_llm = (
            GenericLLM(self.cfg.operators["search_brain"])
            if cross_improve_enabled and planner_spec.mode == "agentic"
            else None
        )
        portfolio_search_brain_llm = (
            GenericLLM(self.cfg.operators[planner_spec.operator_name])
            if cross_improve_enabled
            and planner_spec.mode in PORTFOLIO_PLANNER_MODES
            else None
        )
        self.cross_improve_planner_operator = (
            planner_spec.operator_name if cross_improve_enabled else None
        )
        use_task_memory_manager = task_memory_manager_enabled(self.cfg)
        rich_memory_summary_llm = (
            GenericLLM(self.cfg.operators["rich_memory_summary"])
            if prompt_memory_enabled(self.cfg)
            and not use_task_memory_manager
            and "rich_memory_summary" in self.cfg.operators
            else None
        )
        node_card_extract_llm = (
            GenericLLM(self.cfg.operators["node_card_extract_v1"])
            if use_task_memory_manager
            and "node_card_extract_v1" in self.cfg.operators
            else None
        )
        node_card_client_cfg = (
            node_card_extract_llm.cfg.llm.client
            if node_card_extract_llm is not None
            else None
        )
        node_card_model_id = str(
            getattr(node_card_client_cfg, "model_id", "") or ""
        )

        self.task_memory_manager = (
            TaskMemoryManagerV1(
                self.cfg,
                task_description=self.task_desc,
                lower_is_better=bool(self.lower_is_better),
                extract_fn=(
                    partial(
                        node_card_extract_v1_op,
                        node_card_extract_llm,
                        self.cfg,
                        self.task_desc,
                    )
                    if node_card_extract_llm is not None
                    else None
                ),
                model_id=node_card_model_id,
                logger=self.logger,
            )
            if use_task_memory_manager
            else None
        )
        targeted_memory_renderer = (
            self.task_memory_manager.render
            if self.task_memory_manager is not None
            else None
        )

        # Create the memory for operators
        self.memory_op = (
            None
            if cross_improve_enabled
            else create_memory_op(self.cfg.memory)
        )
        self.debug_memory_op = create_memory_op(self.cfg.debug_memory)

        # Then we create the operators
        self.draft_fn = partial(
            draft_op,
            draft_llm,
            self.cfg,
            self.memory_op,
            self.prompt_context,
            targeted_memory_renderer=targeted_memory_renderer,
        )
        self.improve_fn = partial(
            improve_op,
            improve_llm,
            self.cfg,
            self.memory_op,
            self.prompt_context,
            targeted_memory_renderer=targeted_memory_renderer,
        )
        self.debug_fn = partial(
            debug_op,
            debug_llm,
            self.cfg,
            self.debug_memory_op,
            self.prompt_context,
            targeted_memory_renderer=targeted_memory_renderer,
        )
        self.analyze_fn = partial(analyze_op, analyze_llm, self.cfg)
        self.rich_memory_summary_fn = (
            partial(rich_memory_summary_op, rich_memory_summary_llm, self.cfg)
            if rich_memory_summary_llm is not None
            else None
        )
        self.crossover_fn = partial(
            crossover_op,
            crossover_llm,
            self.cfg,
            self.memory_op,
            self.prompt_context,
            targeted_memory_renderer=targeted_memory_renderer,
        )
        legacy_cross_improve_planner_fn = (
            partial(cross_improve_planner_op, cross_improve_planner_llm, self.cfg)
            if cross_improve_planner_llm is not None
            else None
        )
        self.search_brain_fn = (
            partial(agentic_search_brain_op, search_brain_llm, self.cfg)
            if search_brain_llm is not None
            else None
        )
        portfolio_search_brain_fn = (
            partial(
                (
                    evidence_calibrated_portfolio_search_brain_op
                    if planner_spec.mode in {V11_PLANNER_MODE, V14_PLANNER_MODE, V15_PLANNER_MODE}
                    else flexible_portfolio_search_brain_op
                    if planner_spec.mode == V10_PLANNER_MODE
                    else portfolio_search_brain_op
                ),
                portfolio_search_brain_llm,
                self.cfg,
            )
            if portfolio_search_brain_llm is not None
            else None
        )
        self.portfolio_search_brain_fn = portfolio_search_brain_fn
        self.cross_improve_planner_fn = (
            portfolio_search_brain_fn
            if planner_spec.mode in PORTFOLIO_PLANNER_MODES
            else legacy_cross_improve_planner_fn
        )

    def observe_experience_card(self, card: dict[str, Any], node: Node) -> dict[str, Any]:
        node.experience_card = card
        manager = getattr(self, "task_memory_manager", None)
        if manager is None:
            return card
        return manager.observe(card=card, node=node)

    def restore_prompt_memory(
        self,
        cards: list[dict[str, Any]],
        usage_ledger: dict[str, Any] | None = None,
        accounting_cards: list[dict[str, Any]] | None = None,
    ) -> None:
        manager = getattr(self, "task_memory_manager", None)
        if manager is not None:
            manager.restore(
                cards,
                getattr(self.journal, "nodes", []),
                usage_ledger=usage_ledger,
                accounting_cards=accounting_cards,
            )

    def set_prompt_memory_persist_callback(self, callback: Any | None) -> None:
        manager = getattr(self, "task_memory_manager", None)
        if manager is not None:
            manager.set_persist_callback(callback)

    def set_prompt_memory_usage_persist_callback(self, callback: Any | None) -> None:
        manager = getattr(self, "task_memory_manager", None)
        if manager is not None:
            manager.set_usage_persist_callback(callback)

    def prompt_memory_audit_state(self) -> dict[str, Any] | None:
        manager = getattr(self, "task_memory_manager", None)
        if manager is None:
            return None
        return manager.audit_state()

    def _rich_memory_cache_dir(self) -> Path:
        checkpoint_path = Path(str(self.cfg.checkpoint_path))
        return checkpoint_path.parent / "rich_summaries"

    def _rich_memory_cache_path(self, node: Node) -> Path:
        return self._rich_memory_cache_dir() / f"{node.id}.json"

    def _load_cached_rich_summary(self, node: Node) -> dict[str, str] | None:
        cache_path = self._rich_memory_cache_path(node)
        if not cache_path.exists():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        summary = payload.get("rich_summary") if isinstance(payload, dict) else None
        if isinstance(summary, dict) and summary.get("method_overview") and summary.get("parent_comparison_experience"):
            return {
                "method_overview": str(summary["method_overview"]),
                "parent_comparison_experience": str(summary["parent_comparison_experience"]),
            }
        return None

    def _store_rich_summary(self, node: Node, summary: dict[str, str]) -> None:
        node.rich_summary = summary
        card = getattr(node, "experience_card", None)
        if isinstance(card, dict):
            card["rich_summary"] = summary
        cache_path = self._rich_memory_cache_path(node)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "node_id": node.id,
                        "parent_node_ids": [parent.id for parent in list(node.parents or [])],
                        "rich_summary": summary,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            self.logger.warning(f"Failed to write rich memory cache for node {node.id}: {exc}")

    def _normalize_rich_summary(self, response: Any) -> dict[str, str] | None:
        parsed = parse_json_output(response)
        if not isinstance(parsed, dict):
            return None
        method_overview = str(parsed.get("method_overview") or "").strip()
        parent_experience = str(parsed.get("parent_comparison_experience") or "").strip()
        if not method_overview or not parent_experience:
            return None
        return {
            "method_overview": method_overview,
            "parent_comparison_experience": parent_experience,
        }

    def _ensure_node_rich_summary(self, node: Node) -> None:
        if node is None:
            return
        existing = getattr(node, "rich_summary", None)
        if isinstance(existing, dict) and existing.get("method_overview") and existing.get("parent_comparison_experience"):
            card = getattr(node, "experience_card", None)
            if isinstance(card, dict):
                card["rich_summary"] = existing
            return

        card = getattr(node, "experience_card", None)
        if isinstance(card, dict):
            card_summary = card.get("rich_summary")
            if (
                isinstance(card_summary, dict)
                and card_summary.get("method_overview")
                and card_summary.get("parent_comparison_experience")
            ):
                node.rich_summary = card_summary
                return

        cached_summary = self._load_cached_rich_summary(node)
        if cached_summary is not None:
            self._store_rich_summary(node, cached_summary)
            return

        if self.rich_memory_summary_fn is None:
            return

        parent_node = list(node.parents or [None])[0]
        try:
            result = self.rich_memory_summary_fn(self.task_desc, node, parent_node)
            if isinstance(result, tuple) and len(result) == 2:
                response, metrics = result
            else:
                response, metrics = result, {}
            node.operators_used.append("rich_memory_summary")
            node.operators_metrics.append(metrics)
        except Exception as exc:
            self.logger.warning(f"Rich memory summary failed for node {node.id}: {exc}")
            return

        summary = self._normalize_rich_summary(response)
        if summary is None:
            self.logger.warning(f"Rich memory summary returned invalid JSON for node {node.id}")
            return
        self._store_rich_summary(node, summary)

    def _prepare_operator_rich_memory(
        self,
        operator: str,
        parent_nodes: list[Node],
        *,
        current_node: Node | None = None,
    ) -> None:
        if getattr(self, "task_memory_manager", None) is not None:
            return
        if not prompt_memory_enabled(self.cfg):
            return
        sections = collect_operator_memory_nodes(
            operator,
            parent_nodes,
            journal=self.journal,
            lower_is_better=bool(self.lower_is_better),
            current_node=current_node,
            ancestor_k=prompt_memory_operator_k(
                self.cfg,
                operator,
                "ancestor_k",
                3 if str(operator).lower() == "improve" else 2,
            ),
            sibling_k=prompt_memory_operator_k(
                self.cfg,
                operator,
                "sibling_k",
                3 if str(operator).lower() == "improve" else 2,
            ),
            sibling_rank_weights=prompt_memory_sibling_rank_weights(self.cfg),
            max_related_cards=prompt_memory_max_related_cards(self.cfg, operator),
        )
        memory_nodes = []
        for key in [
            "primary",
            "vertical",
            "horizontal",
            "parent_1_vertical",
            "parent_1_horizontal",
            "parent_2_vertical",
            "parent_2_horizontal",
            "debug_related",
        ]:
            memory_nodes.extend(sections.get(key) or [])
        seen_node_ids = set()
        deduped_memory_nodes = []
        for memory_node in memory_nodes:
            node_id = str(getattr(memory_node, "id", "") or "")
            if not node_id or node_id in seen_node_ids:
                continue
            seen_node_ids.add(node_id)
            deduped_memory_nodes.append(memory_node)
        for memory_node in deduped_memory_nodes:
            self._ensure_node_rich_summary(memory_node)

    def _draft(
        self,
        *,
        planner_guidance: str | None = None,
        direction_proposal: dict[str, Any] | None = None,
    ) -> Node:
        """
        Generate a new solution from scratch using the draft LLM operator.

        Uses the draft operator to create a new code solution based on the task description.
        The resulting code is packaged into a new Node object with relevant metadata.

        Returns:
            Node: A new node containing the drafted solution
        """
        operator_fn = (
            partial(self.draft_fn, planner_guidance=planner_guidance)
            if planner_guidance
            else self.draft_fn
        )
        plan, code, metrics = execute_op_plan_code(
            operator_fn,
            self.task_desc,
            self.journal,
            self.state.current_step,
            self.cfg.time_limit_secs - self.state.running_time,
            self.data_preview,
            get_complextiy_level(self.root_node) if self.cfg.use_complexity else None,
            self.root_node,
            max_operator_tries=self.cfg.max_llm_call_retries,
        )
        node = Node(
            plan=plan,
            code=code,
            parents=[self.root_node],
            operators_used=["draft"],
            operators_metrics=[metrics],
            direction_proposal=direction_proposal,
        )
        self.logger.info(f"Draft Node Created - Metrics: {metrics}")
        self.logger.info(f"Draft Code: {code}")
        return node

    def _improve(
        self,
        parent_node: Node,
        *,
        planner_guidance: str | None = None,
        direction_proposal: dict[str, Any] | None = None,
    ) -> Node:
        """
        Improve an existing solution using the improve LLM operator.

        Takes a parent node with a working solution and attempts to enhance it
        using the improve operator.

        Args:
            parent_node: The node containing the solution to improve

        Returns:
            Node: A new node containing the improved solution
        """
        self._prepare_operator_rich_memory("improve", [parent_node])
        operator_fn = (
            partial(self.improve_fn, planner_guidance=planner_guidance)
            if planner_guidance
            else self.improve_fn
        )
        plan, code, metrics = execute_op_plan_code(
            operator_fn,
            self.task_desc,
            self.journal,
            parent_node,
            self.state.current_step,
            self.cfg.time_limit_secs - self.state.running_time,
            get_complextiy_level(parent_node) if self.cfg.use_complexity else None,
            self.data_preview,
            max_operator_tries=self.cfg.max_llm_call_retries,
        )
        node = Node(
            plan=plan,
            code=code,
            parents=[parent_node],
            operators_used=["improve"],
            operators_metrics=[metrics],
            direction_proposal=direction_proposal,
        )
        self.logger.info(f"Improve Node Created - Metrics: {metrics}")
        self.logger.info(f"Improve Code: {code}")
        return node

    def _cross_improve_enabled(self) -> bool:
        return bool(
            dict(getattr(self.cfg, "cross_improve", {}) or {}).get(
                "enabled",
                False,
            )
        )

    def _cross_improve_planner_operator_name(self) -> str:
        configured = getattr(self, "cross_improve_planner_operator", None)
        if configured:
            return str(configured)
        config = dict(getattr(self.cfg, "cross_improve", {}) or {})
        return resolve_cross_improve_planner(config).operator_name

    def _plan_cross_improve_generation(
        self,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        config = dict(getattr(self.cfg, "cross_improve", {}) or {})
        planner_mode = resolve_cross_improve_planner(config).mode
        individuals_per_generation = int(self.cfg.individuals_per_generation)
        if planner_mode in {V10_PLANNER_MODE, V11_PLANNER_MODE, V14_PLANNER_MODE, V15_PLANNER_MODE}:
            expected_count = int(config.get("max_execution_slots", individuals_per_generation))
            if not 1 <= expected_count <= individuals_per_generation:
                raise ValueError(
                    "cross_improve.max_execution_slots must be between 1 and "
                    "solver.individuals_per_generation"
                )
        else:
            expected_count = int(
                config.get("proposals_per_generation", individuals_per_generation)
            )
            if expected_count != individuals_per_generation:
                raise ValueError(
                    "cross_improve.proposals_per_generation must equal "
                    "solver.individuals_per_generation"
                )
        registry = build_direction_registry(
            list(self.journal.nodes),
            lower_is_better=bool(self.lower_is_better),
        )
        remaining_time = self.cfg.time_limit_secs - self.state.running_time
        planner_kwargs = dict(
            task_description=self.task_desc,
            registry=registry,
            expected_count=expected_count,
            remaining_time=remaining_time,
        )
        if planner_mode == "legacy":
            if self.cross_improve_planner_fn is None:
                raise RuntimeError("cross-improve planner is not configured")
            proposals, metrics = self.cross_improve_planner_fn(**planner_kwargs)
            return proposals, {"planner_mode": "legacy", **metrics}
        if planner_mode in PORTFOLIO_PLANNER_MODES:
            planner_fn = getattr(self, "portfolio_search_brain_fn", None)
            if planner_fn is None:
                planner_fn = self.cross_improve_planner_fn
            if planner_fn is None:
                raise RuntimeError("portfolio Search Brain is not configured")
            return planner_fn(**planner_kwargs, journal=self.journal)

        search_brain_fn = getattr(self, "search_brain_fn", None)
        if search_brain_fn is None:
            raise RuntimeError("agentic Search Brain is not configured")
        try:
            return search_brain_fn(
                **planner_kwargs,
                journal=self.journal,
                lower_is_better=bool(self.lower_is_better),
            )
        except AgenticSearchBrainError as error:
            if not bool(config.get("fallback_to_legacy", True)):
                raise
            if self.cross_improve_planner_fn is None:
                raise RuntimeError(
                    "legacy planner fallback is not configured"
                ) from error
            self.logger.warning(
                f"Agentic Search Brain failed; using legacy planner: {error}",
                LogEvent.SOLVER,
            )
            proposals, legacy_metrics = self.cross_improve_planner_fn(
                **planner_kwargs
            )
            agent_usage = dict(error.metrics.get("usage") or {})
            legacy_usage = dict(legacy_metrics.get("usage") or {})
            usage = {}
            for key in set(agent_usage) | set(legacy_usage):
                values = [agent_usage.get(key), legacy_usage.get(key)]
                numeric = [
                    value
                    for value in values
                    if isinstance(value, (int, float))
                    and not isinstance(value, bool)
                ]
                if numeric:
                    usage[key] = sum(numeric)
            return proposals, {
                **legacy_metrics,
                "planner_mode": "legacy_fallback",
                "planner_operator": "cross_improve_planner",
                "agentic_failure_reason": str(error),
                "agentic_metrics": error.metrics,
                "usage": usage,
            }

    def _plan_cross_improve_generation_safely(
        self,
    ) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
        """Keep one malformed/exhausted brain session from terminating the task."""

        try:
            return self._plan_cross_improve_generation()
        except Exception as error:
            self.logger.error(
                "Search Brain planning failed; falling back to the standard "
                f"generation for this cycle: {type(error).__name__}: {error}",
                LogEvent.SOLVER,
            )
            return None, None

    def _generation_size(
        self,
        generation_id: int,
        generation_proposals: list[dict[str, Any]] | None,
    ) -> int:
        """Return fixed initialization/fallback width or the accepted V10 allocation."""

        if generation_id == 0 or generation_proposals is None:
            return int(self.cfg.individuals_per_generation)
        return len(generation_proposals)

    @staticmethod
    def _island_for_parent(
        solution_database: SolutionsDatabase,
        parent_node: Node,
    ) -> int:
        for island in solution_database._islands:
            if parent_node in island.nodes:
                return int(island.island_id)
        return 0

    @staticmethod
    def _proposal_guidance(
        proposal: dict[str, Any],
        preflight_feedback: str = "",
    ) -> str:
        guidance = json.dumps(proposal, ensure_ascii=False, sort_keys=True)
        if preflight_feedback:
            guidance += (
                "\n\nThe previous generated code was rejected before sandbox execution: "
                f"{preflight_feedback}\nCorrect this exact issue while preserving the proposal contract."
            )
        return guidance

    def _create_cross_improve_node(
        self,
        proposal: dict[str, Any],
        solution_database: SolutionsDatabase,
    ) -> tuple[Node | None, int]:
        if is_search_brain_decision(proposal):
            return self._create_search_brain_node(proposal, solution_database)

        config = dict(getattr(self.cfg, "cross_improve", {}) or {})
        max_attempts = 1 + max(0, int(config.get("max_generation_retries", 2)))
        island_id = 0
        preflight_feedback = ""
        for attempt in range(1, max_attempts + 1):
            if proposal["action"] == "cross_improve":
                parent_id = str(proposal["parent_node_id"])
                parent_node = next(
                    node for node in self.journal.nodes if str(node.id) == parent_id
                )
                island_id = self._island_for_parent(
                    solution_database,
                    parent_node,
                )
                candidate = self._improve(
                    parent_node,
                    planner_guidance=self._proposal_guidance(
                        proposal,
                        preflight_feedback,
                    ),
                    direction_proposal=proposal,
                )
            else:
                island_id = random.choice(range(solution_database.num_islands))
                candidate = self._draft(
                    planner_guidance=self._proposal_guidance(
                        proposal,
                        preflight_feedback,
                    ),
                    direction_proposal=proposal,
                )
            try:
                validate_generated_code(
                    candidate.code,
                    proposal,
                    forbidden_code_patterns=list(
                        config.get("forbidden_code_patterns") or []
                    ),
                    unavailable_pretrained_models=list(
                        config.get("unavailable_pretrained_models") or []
                    ),
                    max_static_compute_units=int(
                        config.get("max_static_compute_units", 100)
                    ),
                )
            except ValueError as error:
                preflight_feedback = str(error)
                self.logger.warning(
                    "Cross-improve generated-code preflight rejected "
                    f"attempt {attempt}/{max_attempts}: {error}",
                    LogEvent.SOLVER,
                )
                continue
            return candidate, island_id
        return None, island_id

    def _create_search_brain_node(
        self,
        proposal: dict[str, Any],
        solution_database: SolutionsDatabase,
    ) -> tuple[Node | None, int]:
        config = dict(getattr(self.cfg, "cross_improve", {}) or {})
        registry = build_direction_registry(
            list(self.journal.nodes),
            lower_is_better=bool(self.lower_is_better),
        )
        routed = route_search_brain_decision(
            proposal,
            registry=registry,
            journal=self.journal,
        )
        if routed.skip_generation:
            return None, 0

        island_id = (
            self._island_for_parent(solution_database, routed.nodes[0])
            if routed.nodes
            else random.choice(range(solution_database.num_islands))
        )
        max_attempts = 1 + max(0, int(config.get("max_generation_retries", 2)))
        preflight_feedback = ""
        for attempt in range(1, max_attempts + 1):
            planner_guidance = routed.planner_guidance
            if preflight_feedback:
                planner_guidance += (
                    "\n\nThe previous generated code was rejected before sandbox execution: "
                    f"{preflight_feedback}\n"
                    "Correct this exact issue while preserving the Search Brain decision."
                )

            if routed.operator == "improve":
                candidate = self._improve(
                    routed.nodes[0],
                    planner_guidance=planner_guidance,
                    direction_proposal=routed.decision,
                )
            elif routed.operator == "draft":
                candidate = self._draft(
                    planner_guidance=planner_guidance,
                    direction_proposal=routed.decision,
                )
            else:
                candidate = self._crossover(
                    routed.nodes[0],
                    routed.nodes[1],
                    input_node3=(routed.nodes[2] if len(routed.nodes) == 3 else None),
                    crossover_mode=routed.mode,
                    planner_guidance=planner_guidance,
                    direction_proposal=routed.decision,
                )

            try:
                validation = validate_generated_code(
                    candidate.code,
                    routed.decision,
                    forbidden_code_patterns=list(
                        config.get("forbidden_code_patterns") or []
                    ),
                    unavailable_pretrained_models=list(
                        config.get("unavailable_pretrained_models") or []
                    ),
                    max_static_compute_units=int(
                        config.get("max_static_compute_units", 100)
                    ),
                    allow_family_drift=(
                        attempt == max_attempts
                        and bool(config.get("accept_last_attempt_family_drift", False))
                    ),
                )
            except ValueError as error:
                preflight_feedback = str(error)
                self.logger.warning(
                    "Search Brain generated-code preflight rejected "
                    f"attempt {attempt}/{max_attempts}: {error}",
                    LogEvent.SOLVER,
                )
                continue
            if validation.get("preflight_family_drift"):
                adjusted_proposal = dict(routed.decision)
                adjusted_proposal["preflight_adjustment"] = {
                    "reason": "accepted_family_drift_after_generation_retries",
                    "requested_model_families": validation[
                        "preflight_expected_model_families"
                    ],
                    "actual_model_families": validation[
                        "preflight_actual_model_families"
                    ],
                }
                candidate.direction_proposal = adjusted_proposal
                self.logger.warning(
                    "Search Brain accepted final generated-code attempt after "
                    "family-only drift; deterministic registry will classify the "
                    f"actual code families {validation['preflight_actual_model_families']}",
                    LogEvent.SOLVER,
                )
            return candidate, island_id
        return None, island_id

    def _debug(self, parent_node: Node) -> Node:
        """
        Debug a buggy solution using the debug LLM operator.

        Takes a parent node with a buggy solution and attempts to fix it
        using the debug operator, with access to the execution output/error.

        Args:
            parent_node: The node containing the buggy solution to debug

        Returns:
            Node: A new node containing the debugged solution
        """
        self._prepare_operator_rich_memory("debug", [parent_node], current_node=parent_node)
        repair_cfg = dict(getattr(self.cfg, "repair_prompt", {}) or {})
        check_contract = bool(repair_cfg.get("contract_check", False))
        # One feedback regeneration at most. Each guarded invocation makes one
        # model call, so extraction retries cannot multiply this budget.
        attempts = min(
            max(1, int(self.cfg.max_llm_call_retries)),
            1 + min(1, max(0, int(repair_cfg.get("max_generation_retries", 1)))),
        ) if check_contract else 1
        reports, call_metrics = [], []
        last_valid = None
        feedback = None
        evidence = failure_evidence(parent_node) if check_contract else {}
        for _ in range(attempts):
            operator = partial(self.debug_fn, repair_feedback=feedback) if feedback else self.debug_fn
            wall_started = getattr(self, "_wall_search_started", None)
            remaining = self.cfg.time_limit_secs - self.state.running_time
            if check_contract:
                running = max(
                    self.state.running_time,
                    time.monotonic() - wall_started if wall_started is not None else 0.0,
                )
                remaining = max(0, self.cfg.time_limit_secs - running)
            try:
                plan, code, metrics = execute_op_plan_code(
                    operator, self.task_desc, self.journal, parent_node,
                    self.state.current_step, remaining,
                    self.data_preview,
                    max_operator_tries=1 if check_contract else self.cfg.max_llm_call_retries,
                )
            except Exception as error:
                if check_contract and call_metrics:
                    # A failed API call may have unknown usage. Retain only
                    # known paid generations and keep the original exception.
                    raise RepairGenerationError({
                        "usage": _usage_totals(call_metrics),
                        "repair_contract": {
                            "attempts": reports, "retry_count": len(call_metrics),
                            "model_call_count": len(call_metrics),
                            "final_status": "generation_interrupted", "usage_partial": True,
                            "unresolved_semantic_issues": False,
                        },
                    }) from error
                raise
            call_metrics.append(metrics)
            if not check_contract:
                break
            report = inspect_repair_contract(
                parent_node.code, code, evidence.get("signature") or "",
                error_text=parent_node.term_out or "",
            )
            reports.append(report)
            if report["candidate_valid"]:
                last_valid = (plan, code, metrics, len(reports) - 1)
            if report["status"] not in {"needs_revision", "invalid_candidate"}:
                break
            feedback = "\n".join(
                ["V15 repair preflight feedback: revise the complete program once."]
                + [
                    f"{issue['category']} ({', '.join(issue.get('fields', []))}): {issue['guidance']}"
                    for issue in report["issues"]
                ]
                + ["Keep the original repair goal. This static check does not validate library API signatures."]
            )
            if max(self.state.running_time, time.monotonic() - wall_started if wall_started is not None else 0) >= self.cfg.time_limit_secs:
                break
        if check_contract:
            selected_attempt = len(reports) - 1
            if not reports[-1]["candidate_valid"] and last_valid is not None:
                # Feedback must not erase an earlier executable repair solely
                # because the corrective response had invalid syntax.
                plan, code, metrics, selected_attempt = last_valid
            selected_report = reports[selected_attempt]
            audit = {
                "attempts": reports,
                "retry_count": len(reports) - 1,
                "model_call_count": len(call_metrics),
                "selected_attempt": selected_attempt,
                "used_previous_valid_candidate": selected_attempt != len(reports) - 1,
                "final_status": selected_report["status"],
                "unresolved_semantic_issues": selected_report["status"] == "needs_revision",
            }
            # Keep the final prompt/completion, but charge every generation.
            metrics = {**metrics, "usage": _usage_totals(call_metrics), "repair_contract": audit}
            if not selected_report["candidate_valid"]:
                raise RepairPreflightError(metrics)
            if audit["unresolved_semantic_issues"]:
                self.logger.warning("Debug contract warning unresolved after bounded feedback; retaining repair candidate.")
        node = Node(plan=plan, code=code, parents=[parent_node], operators_used=["debug"], operators_metrics=[metrics])
        self.logger.info(f"Debug Node Created - Metrics: {metrics}")
        self.logger.info(f"Debug Code: {code}")
        return node

    def _analyze(self, node: Node) -> Union[str, dict]:
        """
        Analyze a node's execution results using the analyze LLM operator.

        Processes the task description, code, and execution output to determine
        if the solution is buggy and to extract metrics when available.

        Args:
            node: The node to analyze

        Returns:
            Union[str, dict]: Analysis results, either as a string or dictionary
        """
        analysis, metrics = self.analyze_fn(self.task_desc, node)
        node.operators_used.append("analysis")
        node.operators_metrics.append(metrics)
        self.logger.info(f"Node Analysis Performed - Metrics: {metrics}")
        return analysis

    def _crossover(
        self,
        parent_node1: Node,
        parent_node2: Node,
        *,
        input_node3: Node | None = None,
        crossover_mode: str | None = None,
        planner_guidance: str | None = None,
        direction_proposal: dict[str, Any] | None = None,
    ) -> Node:
        parent_nodes = [parent_node1, parent_node2]
        if input_node3 is not None:
            parent_nodes.append(input_node3)
        self._prepare_operator_rich_memory("crossover", parent_nodes)
        operator_fn = partial(
            self.crossover_fn,
            input_node3=input_node3,
            crossover_mode=crossover_mode,
            planner_guidance=planner_guidance,
        )
        plan, code, metrics = execute_op_plan_code(
            operator_fn,
            self.task_desc,
            self.journal,
            parent_node1,
            parent_node2,
            self.state.current_step,
            self.cfg.time_limit_secs - self.state.running_time,
            self.data_preview,
            max_operator_tries=self.cfg.max_llm_call_retries,
        )
        node = Node(
            plan=plan,
            code=code,
            parents=parent_nodes,
            operators_used=["crossover"],
            operators_metrics=[metrics],
            direction_proposal=direction_proposal,
        )
        self.logger.info(f"Crossover Node Created - Metrics: {metrics}")
        self.logger.info(f"Crossover Code: {code}")
        return node

    def update_data_preview(self, state):
        """
        Generate a data preview to provide context for the LLM operators.

        Creates a small preview of the data (head, shapes, etc.) that can be used
        to help the LLM understand the data structure when generating solutions.

        Args:
            state: The current solver state containing the interpreter
        """
        assert "solver_interpreter" in state, (
            "For generating data previews, the solver needs access to an interpreter."
        )

        if not self.cfg.data_preview:
            self.data_preview = ""
            return

        self.logger.debug("Generating data preview")
        if state["solver_interpreter"].local:
            self.data_preview = data_preview.generate(state["solver_interpreter"].working_dir)
        else:
            import inspect

            path = Path(inspect.getsourcefile(data_preview))
            script = path.read_text()
            code = f"{script}\nprint(generate(Path('.').resolve()))"
            exec_result = state["solver_interpreter"].run(code, include_exec_time=False)
            self.data_preview = "\n".join(exec_result.term_out)
        self.logger.debug("Data preview generated")

    def linear_decay(self, iteration: int):
        """defines a temperature schedule for sampling of islands and individuals"""
        initial_temp = self.cfg.initial_temp
        final_temp = self.cfg.final_temp
        num_generations = self.cfg.num_generations
        return initial_temp - (initial_temp - final_temp) * iteration / num_generations

    def _experience_enabled(self) -> bool:
        experience_cfg = getattr(self.cfg, "experience", {}) or {}
        if hasattr(experience_cfg, "get"):
            return bool(experience_cfg.get("enabled", False))
        return bool(getattr(experience_cfg, "enabled", False))

    def _append_evaluated_node(self, node: Node) -> None:
        """Append an evaluated node and immediately mirror/log it if not already present."""
        node_id = str(getattr(node, "id", "") or "")
        if any(str(getattr(existing, "id", "") or "") == node_id for existing in self.journal.nodes):
            return
        self.journal.append(node)
        self.log_journal()
        self.state.current_step += 1

    def _record_debug_event(self, node: Node, root: Node, event: dict) -> None:
        info = node.metric.info
        events = info.setdefault("debug_gate_events", [])
        record = {
            **event,
            "event_id": f"{root.id}:{node.id}:{len(events)}",
            "node_id": node.id,
            "root_node_id": root.id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        events.append(record)
        if record["event"] == "decision":
            info["debug_gate"] = record
        card = getattr(node, "experience_card", None)
        if isinstance(card, dict):
            card["debug_gate_events"] = list(events)
            card["debug_gate"] = info.get("debug_gate")
        sink = getattr(self, "repair_event_sink", None)
        if sink is not None:
            sink(node, record)

    def debug_cycle(self, state, task, buggy_node: Node):
        if self._experience_enabled():
            self._append_evaluated_node(buggy_node)
        current_debug_node = buggy_node  # Start with the initial buggy node
        debug_path = [current_debug_node]  # Path includes the initial buggy node
        debug_depth = self.cfg.max_debug_depth
        fixed_metric = None
        cycle_started_at = time.monotonic()
        # We set the initial debug cycle time to the execution time of the first buggy node
        total_debug_cycle_time = current_debug_node.exec_time if current_debug_node.exec_time is not None else 0

        debug_gate_cfg = dict(getattr(self.cfg, "debug_gate", {}) or {})
        repair_cfg = dict(getattr(self.cfg, "repair_prompt", {}) or {})
        repair_prompt_enabled = bool(repair_cfg.get("enabled", False))
        emit_events = bool(debug_gate_cfg.get("enabled", False)) or repair_prompt_enabled or bool(repair_cfg.get("contract_check", False))
        outcome = "depth_limit"
        repair_attempts_started = 0
        attempted_node_id = None
        cost_complete = True

        def record_terminal(terminal_outcome: str) -> None:
            if emit_events:
                self._record_debug_event(current_debug_node, buggy_node, {
                    "event": "terminal",
                    "mode": "repair" if repair_prompt_enabled else debug_gate_cfg.get("mode", "enforce"),
                    "outcome": terminal_outcome,
                    "recovered": not current_debug_node.is_buggy,
                    "repair_attempts": len(debug_path) - 1,
                    "repair_attempts_started": repair_attempts_started,
                    "attempted_node_id": attempted_node_id,
                    "cost_complete": cost_complete,
                    "recorded_exec_time_seconds": float(total_debug_cycle_time),
                    "total_exec_time_seconds": float(total_debug_cycle_time) if cost_complete else None,
                })

        search_started = getattr(self, "_wall_search_started", time.monotonic())
        # We run the debug cycle for a number of times
        # or until time runs out, whichever comes first
        for _ in range(debug_depth):
            if bool(debug_gate_cfg.get("enabled", False)):
                # Recompute after every execution: task.step_task may update
                # the solver clock while a repair is running.
                wall_running_time = max(0.0, time.monotonic() - search_started)
                remaining_time = max(
                    0.0,
                    float(self.cfg.time_limit_secs - max(self.state.running_time, wall_running_time)),
                )
                decision = debug_gate_decision(
                    current_debug_node,
                    cycle_time_seconds=max(
                        total_debug_cycle_time, time.monotonic() - cycle_started_at
                    ),
                    remaining_time_seconds=remaining_time,
                    config=debug_gate_cfg,
                )
                self._record_debug_event(
                    current_debug_node, buggy_node, {"event": "decision", **decision}
                )
                if decision["action"] == "abandon":
                    self.logger.info(
                        f"Debug gate stopped node {current_debug_node.id}: {decision['reason']}",
                        LogEvent.SOLVER,
                    )
                    outcome = "gate_abandon"
                    break
            # Create the debugged node
            try:
                fixed_node_attempt = self._debug(current_debug_node)
            except RepairGenerationError as error:
                self._record_debug_event(current_debug_node, buggy_node, {
                    "event": "preflight", "mode": "repair", "accepted": False,
                    "repair_contract": error.metrics["repair_contract"],
                    "usage": error.metrics.get("usage", {}),
                })
                record_terminal("generation_interrupted")
                raise
            except RepairPreflightError as error:
                self._record_debug_event(current_debug_node, buggy_node, {
                    "event": "preflight", "mode": "repair", "accepted": False,
                    "repair_contract": error.metrics["repair_contract"],
                    "usage": error.metrics.get("usage", {}),
                })
                outcome = "preflight_exhausted"
                break
            except Exception:
                record_terminal("generation_interrupted")
                raise
            audit_metric = next(
                (metric for metric in (fixed_node_attempt.operators_metrics or []) if "repair_contract" in metric),
                {},
            )
            if "repair_contract" in audit_metric:
                self._record_debug_event(current_debug_node, buggy_node, {
                    "event": "preflight", "mode": "repair", "accepted": True,
                    "attempted_node_id": fixed_node_attempt.id,
                    "repair_contract": audit_metric["repair_contract"],
                    "usage": audit_metric.get("usage", {}),
                })
            # Evaluate the attempt
            repair_attempts_started += 1
            attempted_node_id = fixed_node_attempt.id
            try:
                state, eval_result = task.step_task(state, extract_code(fixed_node_attempt.code))
            except Exception as e:
                self.logger.error(f"Error during debug execution: {e}", LogEvent.SOLVER)
                cost_complete = False
                outcome = "execution_exception"
                break
            try:
                self.parse_eval_result(node=fixed_node_attempt, eval_result=eval_result)
            except Exception as e:
                self.logger.error(f"Error during debug result parsing: {e}", LogEvent.SOLVER)
                execution = eval_result.get(EXECUTION_OUTPUT) if isinstance(eval_result, dict) else None
                elapsed = getattr(execution, "exec_time", None)
                cost_complete = elapsed is not None
                total_debug_cycle_time += float(elapsed or 0.0)
                outcome = "parse_exception"
                break
            debug_path.append(fixed_node_attempt)
            current_debug_node = fixed_node_attempt
            total_debug_cycle_time += float(current_debug_node.exec_time or 0.0)
            if self._experience_enabled():
                try:
                    self._append_evaluated_node(fixed_node_attempt)
                except Exception:
                    record_terminal("persistence_exception")
                    raise

            # Break if we have a fixed metric - i.e. the solution is no longer buggy
            if not current_debug_node.is_buggy:
                fixed_metric = current_debug_node.metric.value
                self.logger.info(
                    f"Debug cycle successful for node {buggy_node.id}, final node {current_debug_node.id} has metric: {fixed_metric}",
                    LogEvent.SOLVER,
                )
                outcome = "recovered"
                break

            # or if the debug time is reached we break
            if total_debug_cycle_time >= self.cfg.max_debug_time:
                self.logger.info(
                    f"Debug cycle time exceeded: {total_debug_cycle_time} seconds for initial node {buggy_node.id}",
                    LogEvent.SOLVER,
                )
                outcome = "cycle_time_limit"
                break

        record_terminal(outcome)
        # Return state, the full path, and the metric of the final node (or None if not fixed)
        return state, debug_path, fixed_metric

    def parse_eval_result(self, node: Node, eval_result: Dict[str, Any]):
        """
        Parse evaluation results and update the node accordingly.

        Processes the execution output, extracts metrics, determines if the solution
        is buggy, and updates the node with this information. Also applies the analysis
        operator to get additional insights about the solution.

        Args:
            node: The node to update with evaluation results
            eval_result: Dictionary containing evaluation results from task execution
        """
        self.logger.debug(f"Parsing execution results for node {node.id}")

        # Safely ensure we have eval_result
        if isinstance(eval_result, dict):
            assert EXECUTION_OUTPUT in eval_result
        else:
            raise ValueError(f"Unexpected eval_result type: {type(eval_result)}")

        # Absorb the execution output into the node
        node.absorb_exec_result(eval_result[EXECUTION_OUTPUT])

        # Extract potential auxliary evaluation information to store
        # in the node. This is more for logging purposes.
        aux_eval_info = eval_result.get(AUX_EVAL_INFO, {}) or {}
        if not isinstance(aux_eval_info, dict):
            aux_eval_info = {}

        def coerce_float(value):
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                return None
            if not numpy.isfinite(numeric):
                return None
            return numeric

        def deterministic_failure() -> bool:
            failure_statuses = {
                "buggy",
                "code_execution_error",
                "error",
                "failed",
                "failure",
                "invalid",
                "sandbox_error",
                "scoring_failed",
                "submission_missing",
                "timeout",
                "unknown",
            }
            status = str(aux_eval_info.get("status") or "").strip().lower()
            if status in failure_statuses:
                return True
            status_code = aux_eval_info.get("status_code")
            try:
                return status_code is not None and int(status_code) >= 400
            except (TypeError, ValueError):
                return False

        def run_legacy_analyze() -> dict:
            try:
                analyze_response = self._analyze(node)
            except Exception as e:
                self.logger.error(f"Error during analysis operator: {str(e)}")
                analyze_response = {}

            parsed_response = parse_json_output(analyze_response)
            if not isinstance(parsed_response, dict):
                self.logger.warning(f"Parsed response is not a dictionary: {type(parsed_response)}")
                parsed_response = {}

            if len(parsed_response) == 0:
                return {"metric": None, "summary": "", "is_bug": True}

            if "metric" not in parsed_response:
                parsed_response["metric"] = None
            if "summary" not in parsed_response:
                parsed_response["summary"] = ""
            if "is_bug" not in parsed_response:
                parsed_response["is_bug"] = parsed_response["metric"] is None
            return parsed_response

        validation_fitness = coerce_float(eval_result.get(VALIDATION_FITNESS))
        sanitize_prompt_scores = prompt_score_sanitization_enabled(self.cfg)
        experience_enabled = self._experience_enabled()

        if not experience_enabled:
            # Preserve the inference AIRA-Evo path: call analyze for every node,
            # then let deterministic validation fitness override the metric.
            response = run_legacy_analyze()
            if validation_fitness is not None:
                response["metric"] = validation_fitness
                response["is_bug"] = False
        elif validation_fitness is not None:
            response = {
                "metric": validation_fitness,
                "summary": sanitize_execution_output_for_prompt(
                    aux_eval_info.get("feedback") or "Deterministic validation fitness available.",
                    enabled=sanitize_prompt_scores,
                ),
                "is_bug": False,
            }
        elif deterministic_failure() or node.exit_code != 0:
            response = {
                "metric": None,
                "summary": sanitize_execution_output_for_prompt(
                    aux_eval_info.get("feedback") or aux_eval_info.get("clear_run_log") or "",
                    enabled=sanitize_prompt_scores,
                ),
                "is_bug": True,
            }
        else:
            # Fall back to the legacy analyze operator only when sandbox metadata
            # cannot deterministically provide a metric or failure state.
            response = run_legacy_analyze()

        if not isinstance(response["metric"], (float, int)):
            response["metric"] = None

        node.analysis = response["summary"]

        if self.cfg.use_test_score:
            test_score = aux_eval_info.get("score", None)
            aux_eval_info["validation_score"] = response["metric"]
            response["metric"] = test_score
            self.logger.info(f"Using Test score: {test_score}")

        # Determine if solution is valid
        # If the task does not return this key, we assume the solution is valid
        valid_solution = eval_result.get(VALID_SOLUTION, True)
        validity_feedback = eval_result.get(VALID_SOLUTION_FEEDBACK, None)
        if validity_feedback is not None:
            aux_eval_info["validity_feedback"] = validity_feedback
            validity_feedback = f"\n\n submission.csv Grader Feedback: {validity_feedback}"
            node._term_out.append(validity_feedback)
        else:
            aux_eval_info["validity_feedback"] = "submission grader feedback not available"

        node.is_buggy = (
            response["is_bug"] or (not node.exit_code == 0) or (response["metric"] is None) or (not valid_solution)
        )

        if node.is_buggy:
            aux_eval_info["error_signature"] = detect_error_signature(
                str(aux_eval_info.get("status") or ""),
                aux_eval_info.get("status_code"),
                str(aux_eval_info.get("raw_run_log") or ""),
                str(aux_eval_info.get("clear_run_log") or aux_eval_info.get("feedback") or ""),
            ) or str(aux_eval_info.get("status") or "unknown")
            node.metric = WorstMetricValue(info=aux_eval_info)
            self.logger.debug(f"Node {node.id} marked as buggy")
        else:
            node.metric = MetricValue(response["metric"], maximize=not self.lower_is_better, info=aux_eval_info)
            self.logger.debug(f"Node {node.id} metric: {response['metric']}")

    def create_root_node(self):
        self.root_node = Node(
            code="",
            plan="",
            analysis="",
            metric=WorstMetricValue(maximize=not self.lower_is_better),
            is_buggy=True,
        )
        self.root_node.absorb_exec_result(None)
        self.journal.append(self.root_node)
        self.log_journal()
        self.state.current_step += 1

    def search(self, task, state) -> Optional[str]:
        # Keep a wall-clock view in addition to the generation checkpoint
        # clock; task.step_task can consume time before running_time is saved.
        self._wall_search_started = time.monotonic() - float(self.state.running_time)
        if self.journal.nodes:
            self.root_node = self.journal.nodes[0]
            if self.state.current_step != len(self.journal):
                self.logger.warning(
                    f"Checkpoint step {self.state.current_step} does not match journal length {len(self.journal)}. "
                    "Using journal length for resume.",
                    LogEvent.SOLVER,
                )
                self.state.current_step = len(self.journal)
        else:
            self.create_root_node()
        self.logger.info("Starting evolutionary search", LogEvent.SOLVER)

        # database of solutions: load all islands if it > 0, else initialize empty islands
        solution_database = SolutionsDatabase(
            num_islands=self.cfg.num_islands,
            max_size=self.cfg.max_island_size,
            lower_is_better=self.lower_is_better,
            logger=self.logger,
            experience_config=dict(getattr(self.cfg, "experience", {}) or {}),
        )
        self.solution_database = solution_database

        # define a schedule for temperature of sampling
        temp_scheduler = self.linear_decay

        for generation_id in range(self.state.current_generation, self.cfg.num_generations):
            # Measure state time of the generation
            start_time = time.monotonic()

            # fix the temperature for sampling
            temperature = temp_scheduler(iteration=generation_id)
            self.logger.info(
                f"\n========= Generation {generation_id} | temperature: {round(temperature, 2)} ==========",
                LogEvent.SOLVER,
            )

            solution_nodes = []
            island_ids = []
            counter_ids = []
            generation_proposals = None
            planner_metrics = None
            if generation_id > 0 and self._cross_improve_enabled():
                generation_proposals, planner_metrics = (
                    self._plan_cross_improve_generation_safely()
                )
            if generation_id > 0 and generation_proposals == []:
                self.state.running_time += time.monotonic() - start_time
                self.state.current_generation += 1
                self.logger.info(
                    "Search Brain deferred all execution slots; ending search with the current best node",
                    LogEvent.SOLVER,
                )
                self.save_checkpoint()
                break
            generation_size = self._generation_size(generation_id, generation_proposals)
            for counter_id in range(generation_size):
                child_node = None
                if generation_id == 0:  # initially, uniformly populate the islands
                    island_id = random.choice(range(solution_database.num_islands))
                    create_node_fn = self._draft
                    in_context_nodes = []
                elif generation_proposals is not None:
                    child_node, island_id = self._create_cross_improve_node(
                        generation_proposals[counter_id],
                        solution_database,
                    )
                    if child_node is None:
                        proposal = generation_proposals[counter_id]
                        decision = proposal.get("decision", proposal)
                        if (
                            is_search_brain_decision(proposal)
                            and decision.get("operation") == "stop_or_defer"
                        ):
                            self.logger.info(
                                f"Search Brain deferred proposal {counter_id}; skipping code generation",
                                LogEvent.SOLVER,
                            )
                        else:
                            self.logger.error(
                                f"Skipping proposal {counter_id}; generated code failed all preflight attempts",
                                LogEvent.SOLVER,
                            )
                        continue
                    if planner_metrics is not None:
                        child_node.operators_used.append(
                            self._cross_improve_planner_operator_name()
                        )
                        child_node.operators_metrics.append(planner_metrics)
                        planner_metrics = None
                else:  # gen_id > 0: start the evolutionary process
                    journal_experience_cards = [
                        card
                        for journal_node in self.journal.nodes
                        if isinstance(
                            (card := getattr(journal_node, "experience_card", None)),
                            dict,
                        )
                    ]
                    in_context_nodes, island_id, operator = solution_database.sample_in_context(
                        self.cfg.few_shot,
                        temperature,
                        (0 if generation_id < self.cfg.num_generations_till_crossover else self.cfg.crossover_prob),
                        previous_cards=journal_experience_cards,
                    )  # weighted sampling of islands and corresponding individuals
                    if operator == "improve":
                        create_node_fn = self._improve
                    elif operator == "draft":
                        island_id = random.choice(range(solution_database.num_islands))
                        create_node_fn = self._draft
                        in_context_nodes = []
                    else:
                        create_node_fn = self._crossover

                island_ids.append(island_id)

                self.logger.info(
                    f"Creating node for individual {counter_id} in generation {generation_id}", LogEvent.SOLVER
                )

                if child_node is None:
                    child_node = create_node_fn(*in_context_nodes)
                if (
                    generation_id > 0
                    and generation_proposals is None
                    and solution_database.last_parent_selection is not None
                ):
                    child_node.experience_parent_selection = solution_database.last_parent_selection
                state, eval_result = task.step_task(state, extract_code(child_node.code))
                self.parse_eval_result(child_node, eval_result)
                # if the node is buggy, we run a debug cycle
                # and add the fixed node to the generation
                # if the node is not buggy, we add it to the generation
                if not child_node.is_buggy:
                    self._append_evaluated_node(child_node)
                    solution_nodes.append(child_node)
                    counter_ids.append(counter_id)
                else:
                    self.logger.info(f"Node {child_node.id} was buggy, entering debug cycle.", LogEvent.SOLVER)
                    state, debug_path, fixed_metric = self.debug_cycle(state, task, child_node)
                    if not self._experience_enabled():
                        for n in debug_path:
                            self._append_evaluated_node(n)
                    if fixed_metric is not None:
                        fixed_node = debug_path[-1]  # Get the last node (the fixed one)
                        self.logger.info(
                            f"Node {child_node.id} was fixed by node {fixed_node.id}, adding fixed node to generation.",
                            LogEvent.SOLVER,
                        )
                        # Add only the final fixed node to the generation
                        solution_nodes.append(fixed_node)
                        counter_ids.append(counter_id)
                    else:
                        self.logger.info(
                            f"Node {child_node.id} could not be fixed by debug cycle, discarding individual {counter_id}.",
                            LogEvent.SOLVER,
                        )

            # store individuals solutions only if it improves overall island fitness
            # for initialization, we don't use this step
            if generation_id > 0:
                solution_database.add_nodes_to_islands(
                    solution_nodes,
                    island_ids,
                    (0 if generation_id < self.cfg.num_generations_till_migration else self.cfg.migration_prob),
                )
            else:  # initialization step (generation = 0)
                solution_database.seed_islands_with_nodes(
                    solution_nodes,
                    island_ids,
                )

            self.state.running_time += time.monotonic() - start_time
            self.logger.info(
                f"Step {self.state.current_step} | Generation {self.state.current_generation}: Time taken for generation: {self.state.running_time:.3f} seconds"
            )

            # Update the state with the current generation
            self.state.current_generation += 1

            self.logger.info(f"Step {self.state.current_step}: Saving checkpoint")
            self.save_checkpoint()

            if self.state.running_time >= self.cfg.time_limit_secs or self.state.current_step >= self.cfg.step_limit:
                self.logger.info("Maximum runtime reached, stopping search")
                break

        best_node = self.journal.get_best_node()
        return state, best_node.code if best_node is not None else None

    def log_journal(self):
        # Get the current best node in the tree.
        best_node = self.journal.get_best_node()
        best_node_step = 0 if best_node is None else best_node.step

        self.logger.log(
            self.journal.get_node_data(self.state.current_step) | {"current_best_node": best_node_step},
            "JOURNAL",
            step=self.state.current_step,
        )

    def __call__(self, task, state):
        # Possibly generate data preview first
        if not self.journal.nodes or self.data_preview is None:
            self.update_data_preview(state)

        state, solution = self.search(task, state)

        # Export results at the end of the search process
        export_search_results(self.cfg, self.journal, self.logger, "EVO")

        # Get the best node for returning
        best_node = self.journal.get_best_node()

        # Return the best node
        if best_node:
            return state, best_node.code, best_node
        else:
            self.logger.info("No suitable code found after all generations.", LogEvent.SOLVER)
            return state, None, None
