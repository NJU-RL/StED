from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from sted_robotwin.data_types import Observation, Transition

@dataclass
class ReplaySnapshot:

    seed: int
    action_history: list[Any] = field(default_factory=list)
    step_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

class EnvAdapter(ABC):

    name: str = "env"

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        ...

    @abstractmethod
    def current_observation(self) -> Observation:
        ...

    @abstractmethod
    def step_chunk(self, actions: Any) -> Transition:
        ...

    @abstractmethod
    def get_state(self) -> Any:
        ...

    @abstractmethod
    def set_state(self, state: Any, *, refresh: bool = True) -> Observation:
        ...

    def close(self) -> None:
        pass
