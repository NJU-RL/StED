from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass
class Observation:

    images: dict[str, Any] = field(default_factory=dict)
    language: str = ""
    proprio: Any | None = None
    step_index: int = 0
    task_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def image_list(self) -> list[Any]:

        image_order = self.metadata.get("image_order")
        if image_order:
            return [self.images[key] for key in image_order if key in self.images]
        return [self.images[key] for key in sorted(self.images.keys())]

@dataclass
class CandidateAction:

    actions: Any
    prior: float = 1.0
    source: str = "vla"
    candidate_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def horizon(self) -> int:
        return int(getattr(self.actions, "shape", [len(self.actions)])[0])

@dataclass
class Transition:

    observation: Observation
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)

@dataclass
class SearchTarget:

    observation: Observation
    candidates: list[CandidateAction]
    q_values: Any
    visit_counts: Any
    priors: Any
    best_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    state: Any = None

    @property
    def best_candidate(self) -> CandidateAction:
        return self.candidates[int(self.best_index)]
