from __future__ import annotations

import math
import json
import time
from dataclasses import dataclass, field
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

from sted_robotwin.data_types import CandidateAction, Observation, SearchTarget
from sted_robotwin.envs.base import EnvAdapter

class CandidateGenerator(Protocol):
    def generate(self, observation: Observation, num_candidates: int | None = None) -> list[CandidateAction]:
        ...

@dataclass
class MCTSConfig:
    num_simulations: int = 64
    max_depth: int = 100
    gamma: float = 0.99
    cpuct: float = 1.5
    expansion_candidates: int = 16
    leaf_value: float = 0.0
    success_reward: float = 1.0
    progress_interval: int = 16
    root_min_visits_per_candidate: int = 0
    stop_on_first_success: bool = True

@dataclass
class _Edge:
    candidate: CandidateAction
    prior: float
    visit_count: int = 0
    value_sum: float = 0.0
    child: "_Node | None" = None

    @property
    def q_value(self) -> float:
        return 0.0 if self.visit_count == 0 else self.value_sum / float(self.visit_count)

@dataclass
class _Node:
    observation: Observation
    state: Any
    node_id: int
    depth: int = 0
    parent_node_id: int | None = None
    parent_edge_index: int | None = None
    incoming_reward: float = 0.0
    terminal: bool = False
    visit_count: int = 0
    edges: list[_Edge] = field(default_factory=list)

    @property
    def expanded(self) -> bool:
        return bool(self.edges)

@dataclass
class AnchorChild:

    state: Any
    observation: Observation
    mcts_q: float
    visit_count: int
    prior: float
    q_score: float
    terminal: bool
    reward: float
    candidate: CandidateAction
    candidate_index: int
    node_id: int

class MCTSTeacher:

    def __init__(self, env: EnvAdapter, candidate_generator: CandidateGenerator, config: MCTSConfig) -> None:
        self.env = env
        self.candidate_generator = candidate_generator
        self.config = config
        self.last_root: Any = None

    def search(self, observation: Observation | None = None) -> SearchTarget:
        return self.search_all_targets(observation)[0]

    def search_all_targets(
        self, observation: Observation | None = None, *,
        sim_trace_path: str | Path | None = None,
        trace_context: dict[str, Any] | None = None,
    ) -> list[SearchTarget]:
        root = self._build_root(observation)
        _, simulation_stats = self._run_simulations(
            root, int(self.config.num_simulations),
            sim_trace_path=sim_trace_path, trace_context=trace_context,
        )
        self.last_root = root
        self.env.set_state(root.state)
        nodes = self._collect_visited_nodes(root)
        targets = [self._target_from_node(node, num_tree_nodes=len(nodes)) for node in nodes]
        if targets:
            targets[0].metadata.update(simulation_stats)
        return targets

    def search_anchor(
        self,
        observation: Observation | None = None,
        num_simulations: int | None = None,
        trace_context: dict[str, Any] | None = None,
        sim_trace_path: str | Path | None = None,
    ) -> tuple[SearchTarget, list[AnchorChild]]:
        root = self._build_root(observation)
        next_node_id, simulation_stats = self._run_simulations(
            root,
            int(self.config.num_simulations if num_simulations is None else num_simulations),
            trace_context=trace_context,
            sim_trace_path=sim_trace_path,
        )
        self.env.set_state(root.state)
        target = self._target_from_node(root, num_tree_nodes=next_node_id)
        target.metadata.update(simulation_stats)
        return target, self._extract_children(root)

    def _build_root(self, observation: Observation | None = None) -> _Node:
        root_observation = observation or self.env.current_observation()
        root_state = self.env.get_state()
        root = _Node(observation=root_observation, state=root_state, node_id=0, terminal=False)
        self._expand(root)
        return root

    def _run_simulations(
        self,
        root: _Node,
        num_simulations: int,
        trace_context: dict[str, Any] | None = None,
        sim_trace_path: str | Path | None = None,
    ) -> tuple[int, dict[str, Any]]:
        next_node_id = 1
        start_time = time.monotonic()
        progress_interval = int(getattr(self.config, "progress_interval", 0) or 0)
        sim_end_depths: list[int] = []
        sim_path_lengths: list[int] = []
        sim_end_reasons: list[str] = []
        sim_terminal_flags: list[bool] = []
        trace_path = Path(sim_trace_path) if sim_trace_path is not None else None
        trace_context = dict(trace_context or {})
        for sim_index in range(num_simulations):
            node = root
            node.visit_count += 1
            path: list[tuple[_Node, _Edge, float]] = []
            end_reason = "max_depth"
            root_edge_index: int | None = None
            root_candidate_id: str | None = None
            root_edge_prior: float | None = None
            root_edge_visit_before: int | None = None
            root_selection_scores: dict[str, Any] | None = None

            for depth in range(int(self.config.max_depth)):
                if node.terminal:
                    end_reason = "terminal"
                    break
                if not node.expanded:
                    self._expand(node)

                edge = self._select_edge(node)
                if node is root and root_edge_index is None:
                    root_edge_index = next(index for index, item in enumerate(node.edges) if item is edge)
                    root_candidate_id = edge.candidate.candidate_id
                    root_edge_prior = float(edge.prior)
                    root_edge_visit_before = int(edge.visit_count)
                    if trace_path is not None:
                        root_selection_scores = self._edge_selection_snapshot(node, edge)
                if edge.child is not None:
                    child = edge.child
                    path.append((node, edge, float(child.incoming_reward)))
                    node = child
                    node.visit_count += 1
                    if child.terminal:
                        end_reason = "terminal"
                        break
                    continue

                self.env.set_state(node.state, refresh=False)
                transition = self.env.step_chunk(edge.candidate.actions)
                path.append((node, edge, float(transition.reward)))

                parent_edge_index = next(index for index, item in enumerate(node.edges) if item is edge)
                child = _Node(
                    observation=transition.observation,
                    state=self.env.get_state(),
                    node_id=next_node_id,
                    depth=int(node.depth) + 1,
                    parent_node_id=int(node.node_id),
                    parent_edge_index=int(parent_edge_index),
                    incoming_reward=float(transition.reward),
                    terminal=bool(transition.done),
                )
                edge.child = child
                next_node_id += 1
                node = child
                node.visit_count += 1
                if transition.done:
                    node.terminal = True
                    end_reason = "terminal"
                    break

            self._backup(path, float(self.config.leaf_value))
            sim_end_depths.append(int(node.depth))
            sim_path_lengths.append(len(path))
            sim_end_reasons.append(end_reason)
            sim_terminal_flags.append(bool(node.terminal))
            stop_after_simulation = bool(getattr(self.config, "stop_on_first_success", True)) and (
                end_reason == "terminal"
                and bool(node.terminal)
                and float(node.incoming_reward) > 0.0
            )
            if trace_path is not None:
                root_visit_counts = [int(edge.visit_count) for edge in root.edges]
                root_min_visits = int(getattr(self.config, "root_min_visits_per_candidate", 0) or 0)
                root_edge_visit_after = None
                if root_edge_index is not None and 0 <= root_edge_index < len(root.edges):
                    root_edge_visit_after = int(root.edges[root_edge_index].visit_count)
                _append_jsonl_record(
                    trace_path,
                    {
                        **trace_context,
                        "event": "mcts_sim",
                        "sim_index": int(sim_index),
                        "sim_number": int(sim_index) + 1,
                        "num_simulations": int(num_simulations),
                        "max_depth": int(self.config.max_depth),
                        "end_depth": int(node.depth),
                        "path_length": int(len(path)),
                        "end_reason": end_reason,
                        "terminal": bool(node.terminal),
                        "reward": float(node.incoming_reward),
                        "success": bool(node.terminal and node.incoming_reward > 0),
                        "leaf_node_id": int(node.node_id),
                        "num_tree_nodes": int(next_node_id),
                        "elapsed_s": float(time.monotonic() - start_time),
                        "root_edge_index": root_edge_index,
                        "root_candidate_id": root_candidate_id,
                        "root_edge_prior": root_edge_prior,
                        "root_edge_visit_before": root_edge_visit_before,
                        "root_edge_visit_after": root_edge_visit_after,
                        "root_visit_counts": root_visit_counts,
                        "root_visited_candidate_count": int(sum(count > 0 for count in root_visit_counts)),
                        "root_min_visits_per_candidate": root_min_visits,
                        "root_min_visit_satisfied": bool(
                            root_min_visits <= 0
                            or all(count >= root_min_visits for count in root_visit_counts)
                        ),
                        "root_selection_scores": root_selection_scores or {},
                    },
                )
            if stop_after_simulation:
                break
            if progress_interval > 0 and (
                sim_index == 0
                or (sim_index + 1) % progress_interval == 0
                or sim_index + 1 == num_simulations
            ):
                print(
                    "[mcts-progress] "
                    f"sim={sim_index + 1}/{num_simulations} "
                    f"nodes={next_node_id} elapsed_s={time.monotonic() - start_time:.1f}",
                    flush=True,
                )

        depth_counts = Counter(sim_end_depths)
        reason_counts = Counter(sim_end_reasons)
        root_visit_counts = [int(edge.visit_count) for edge in root.edges]
        root_min_visits = int(getattr(self.config, "root_min_visits_per_candidate", 0) or 0)
        stats = {
            "simulation_count": len(sim_end_depths),
            "requested_simulation_count": int(num_simulations),
            "sim_end_depths": [int(value) for value in sim_end_depths],
            "sim_path_lengths": [int(value) for value in sim_path_lengths],
            "sim_end_reasons": list(sim_end_reasons),
            "sim_terminal_flags": [bool(value) for value in sim_terminal_flags],
            "sim_end_depth_histogram": {str(key): int(value) for key, value in sorted(depth_counts.items())},
            "sim_end_reason_counts": {str(key): int(value) for key, value in sorted(reason_counts.items())},
            "sim_terminal_count": int(sum(sim_terminal_flags)),
            "sim_max_end_depth": int(max(sim_end_depths) if sim_end_depths else 0),
            "sim_mean_end_depth": float(sum(sim_end_depths) / len(sim_end_depths)) if sim_end_depths else 0.0,
            "root_min_visits_per_candidate": root_min_visits,
            "root_visited_candidate_count": int(sum(count > 0 for count in root_visit_counts)),
            "root_min_visit_satisfied": bool(
                root_min_visits <= 0 or all(count >= root_min_visits for count in root_visit_counts)
            ),
        }
        return next_node_id, stats

    def _edge_selection_snapshot(self, node: _Node, selected_edge: _Edge) -> dict[str, Any]:
        root_min_visits = int(getattr(self.config, "root_min_visits_per_candidate", 0) or 0)
        parent_visits = max(1, int(node.visit_count))
        under_min = [
            edge
            for edge in node.edges
            if int(node.node_id) == 0 and root_min_visits > 0 and int(edge.visit_count) < root_min_visits
        ]
        min_under_visits = min((int(edge.visit_count) for edge in under_min), default=None)
        forced_root_min = bool(under_min)
        edges = []
        for index, edge in enumerate(node.edges):
            exploration = (
                float(self.config.cpuct)
                * float(edge.prior)
                * math.sqrt(parent_visits)
                / float(1 + edge.visit_count)
            )
            puct_score = float(edge.q_value) + float(exploration)
            metadata = getattr(edge.candidate, "metadata", {}) or {}
            edge_under_min = bool(
                int(node.node_id) == 0 and root_min_visits > 0 and int(edge.visit_count) < root_min_visits
            )
            edges.append(
                {
                    "candidate_index": int(index),
                    "candidate_id": edge.candidate.candidate_id,
                    "selected": edge is selected_edge,
                    "prior": float(edge.prior),
                    "visit_count": int(edge.visit_count),
                    "q_value": float(edge.q_value),
                    "q_theta": float(metadata.get("q_score", 0.0) or 0.0),
                    "puct_exploration": float(exploration),
                    "puct_score": float(puct_score),
                    "under_root_min": edge_under_min,
                    "eligible_root_min": bool(edge_under_min and int(edge.visit_count) == min_under_visits),
                    "source": edge.candidate.source,
                }
            )
        return {
            "node_id": int(node.node_id),
            "node_depth": int(node.depth),
            "selection_mode": "root_min_visit" if forced_root_min else "puct",
            "parent_visits": int(parent_visits),
            "cpuct": float(self.config.cpuct),
            "root_min_visits_per_candidate": int(root_min_visits),
            "edges": edges,
        }

    def _target_from_node(self, node: _Node, num_tree_nodes: int) -> SearchTarget:
        import numpy as np

        q_values = np.asarray([edge.q_value for edge in node.edges], dtype=np.float32)
        visit_counts = np.asarray([edge.visit_count for edge in node.edges], dtype=np.int64)
        priors = np.asarray([edge.prior for edge in node.edges], dtype=np.float32)
        if visit_counts.sum() > 0:
            best_index = int(np.argmax(visit_counts))
        else:
            best_index = int(np.argmax(q_values)) if len(q_values) else 0

        return SearchTarget(
            observation=node.observation,
            candidates=[edge.candidate for edge in node.edges],
            q_values=q_values,
            visit_counts=visit_counts,
            priors=priors,
            best_index=best_index,
            state=node.state if not node.terminal else None,
            metadata={
                "teacher": "mcts",
                "num_simulations": int(self.config.num_simulations),
                "max_depth": int(self.config.max_depth),
                "root_visits": int(node.visit_count) if node.node_id == 0 else None,
                "node_id": int(node.node_id),
                "depth": int(node.depth),
                "node_visits": int(node.visit_count),
                "parent_node_id": node.parent_node_id,
                "parent_edge_index": node.parent_edge_index,
                "incoming_reward": float(node.incoming_reward),
                "terminal": bool(node.terminal),
                "num_tree_nodes": int(num_tree_nodes),
            },
        )

    def _collect_visited_nodes(self, root: _Node) -> list[_Node]:
        nodes: list[_Node] = []
        stack = [root]
        seen: set[int] = set()
        while stack:
            node = stack.pop()
            if int(node.node_id) in seen:
                continue
            seen.add(int(node.node_id))
            if node.visit_count > 0 and not node.terminal and not node.expanded:
                self._expand(node)
            if node.visit_count > 0 and node.expanded:
                nodes.append(node)
            for edge in reversed(node.edges):
                if edge.child is not None:
                    stack.append(edge.child)
        return sorted(nodes, key=lambda item: int(item.node_id))

    def _extract_children(self, root: _Node) -> list[AnchorChild]:
        children: list[AnchorChild] = []
        for index, edge in enumerate(root.edges):
            child = edge.child
            if child is None:
                continue
            metadata = getattr(edge.candidate, "metadata", {}) or {}
            children.append(
                AnchorChild(
                    state=child.state,
                    observation=child.observation,
                    mcts_q=float(edge.q_value),
                    visit_count=int(edge.visit_count),
                    prior=float(edge.prior),
                    q_score=float(metadata.get("q_score", 0.0) or 0.0),
                    terminal=bool(child.terminal),
                    reward=float(child.incoming_reward),
                    candidate=edge.candidate,
                    candidate_index=int(index),
                    node_id=int(child.node_id),
                )
            )
        return children

    def _expand(self, node: _Node) -> None:
        candidates = self.candidate_generator.generate(node.observation, self.config.expansion_candidates)
        total_prior = sum(max(float(candidate.prior), 0.0) for candidate in candidates)
        if total_prior <= 0:
            total_prior = float(len(candidates))
            priors = [1.0 / total_prior for _ in candidates]
        else:
            priors = [max(float(candidate.prior), 0.0) / total_prior for candidate in candidates]
        node.edges = [_Edge(candidate=candidate, prior=prior) for candidate, prior in zip(candidates, priors)]

    def _select_edge(self, node: _Node) -> _Edge:
        root_min_visits = int(getattr(self.config, "root_min_visits_per_candidate", 0) or 0)
        if int(node.node_id) == 0 and root_min_visits > 0:
            under_visited = [
                (index, edge)
                for index, edge in enumerate(node.edges)
                if int(edge.visit_count) < root_min_visits
            ]
            if under_visited:
                min_visits = min(int(edge.visit_count) for _, edge in under_visited)
                eligible = [(index, edge) for index, edge in under_visited if int(edge.visit_count) == min_visits]
                return max(eligible, key=lambda item: (float(item[1].prior), -int(item[0])))[1]

        parent_visits = max(1, node.visit_count)
        best_score = -math.inf
        best_edge = node.edges[0]
        for edge in node.edges:
            exploration = (
                float(self.config.cpuct)
                * edge.prior
                * math.sqrt(parent_visits)
                / float(1 + edge.visit_count)
            )
            score = edge.q_value + exploration
            if score > best_score:
                best_score = score
                best_edge = edge
        return best_edge

    def _backup(self, path: list[tuple[_Node, _Edge, float]], leaf_value: float) -> None:
        value = float(leaf_value)
        for node, edge, reward in reversed(path):
            horizon = max(int(getattr(edge.candidate, "horizon", 1)), 1)
            value = float(reward) + float(self.config.gamma) ** horizon * value
            edge.visit_count += 1
            edge.value_sum += value

def _append_jsonl_record(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        f.flush()
