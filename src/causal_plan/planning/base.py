"""Base planner interface for causal and non-causal planning agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np

from causal_plan.types import InterventionSpec, ModelUpdateReport, PlanResult


class BasePlanner(ABC):
    """Abstract receding-horizon planner interface."""

    def __init__(
        self,
        state_names: List[str],
        action_names: List[str],
        action_low: np.ndarray,
        action_high: np.ndarray,
        is_discrete: bool = False,
        n_discrete_actions: int = 0,
        horizon: int = 5,
        discount: float = 0.95,
        seed: int = 42,
    ) -> None:
        self.state_names = list(state_names)
        self.action_names = list(action_names)
        self.action_low = np.asarray(action_low, dtype=np.float64)
        self.action_high = np.asarray(action_high, dtype=np.float64)
        self.is_discrete = is_discrete
        self.n_discrete_actions = n_discrete_actions
        self.horizon = horizon
        self.discount = discount
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def plan(
        self,
        state: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
        abducted_exogenous: Optional[Dict[str, float]] = None,
        exogenous_persistence: float = 0.0,
    ) -> PlanResult:
        """Select the next action and emit a structured PlanResult."""

    def observe_transition(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> Optional[ModelUpdateReport]:
        """Optional hook to update internal dynamics/causal models online."""
        return None
