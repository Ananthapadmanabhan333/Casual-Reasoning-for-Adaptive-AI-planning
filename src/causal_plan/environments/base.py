"""Base Gymnasium-compatible causal simulation environment with ground-truth SCM metadata."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from causal_plan.types import InterventionSpec, ShiftSpec


class CausalEnvironment(gym.Env, ABC):
    """Abstract base class for factored causal planning environments.

    Every concrete environment exposes:
    - Standard Gymnasium ``reset()`` and ``step()`` interfaces.
    - Explicit variable namespaces (observable state, actions, exogenous factors).
    - Dynamic mid-episode interventions (``do()`` clamping or soft shifts).
    - Unexpected environmental changes (parametric drift/jumps, structural edge edits,
      actuator faults, and spurious reversals).
    - Simulator-side logging of exact exogenous realizations ``u_t*`` and a
      ``twin_world_step()`` oracle for non-circular counterfactual verification.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, seed: Optional[int] = None, max_steps: int = 100) -> None:
        super().__init__()
        self._base_seed = seed
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.current_step: int = 0
        self.active_interventions: Dict[str, InterventionSpec] = {}
        self.shift_history: List[ShiftSpec] = []
        self._last_exogenous: Dict[str, float] = {}
        self._active_shifted_variables: set[str] = set()

    @property
    @abstractmethod
    def state_names(self) -> List[str]:
        """Ordered list of observable state variable names."""

    @property
    @abstractmethod
    def action_names(self) -> List[str]:
        """Ordered list of action variable names."""

    @property
    @abstractmethod
    def exogenous_names(self) -> List[str]:
        """Ordered list of exogenous/noise variable names."""

    @abstractmethod
    def get_ground_truth_graph(self) -> List[Tuple[str, str]]:
        """Return exact active temporal causal edges ``(source, target)``.

        Sources are drawn from ``state_names`` + ``action_names`` (at time t);
        targets are drawn from ``state_names`` (at time t+1).
        """

    @abstractmethod
    def state_to_dict(self, obs: np.ndarray) -> Dict[str, float]:
        """Convert vector observation into a named dictionary."""

    @abstractmethod
    def dict_to_state(self, state_dict: Dict[str, float]) -> np.ndarray:
        """Convert named dictionary into vector observation."""

    @abstractmethod
    def reward_and_cost(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> Tuple[float, float, bool]:
        """Compute ``(reward, cost, safety_violated)`` for a transition."""

    @abstractmethod
    def twin_world_step(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        exogenous: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
    ) -> Tuple[Dict[str, float], float, float, bool]:
        """Evaluate an alternative action under identical exogenous noise ``u*``."""

    def apply_intervention(self, spec: InterventionSpec) -> None:
        """Register an active external intervention on a state or action variable."""
        self.active_interventions[spec.variable] = spec

    def clear_interventions(self) -> None:
        """Remove all active external interventions."""
        self.active_interventions.clear()

    def inject_shift(self, spec: ShiftSpec) -> None:
        """Inject an environmental parameter, structural, or actuator shift."""
        self.shift_history.append(spec)
        self._active_shifted_variables.add(spec.target_variable)
        self._apply_shift_impl(spec)

    @abstractmethod
    def _apply_shift_impl(self, spec: ShiftSpec) -> None:
        """Environment-specific mechanics for applying a ``ShiftSpec``."""

    def get_last_exogenous(self) -> Dict[str, float]:
        """Return ground-truth exogenous noise from the last step (for evaluation only)."""
        return dict(self._last_exogenous)

    def get_shifted_variables(self) -> List[str]:
        """Return sorted list of state variables whose mechanisms have shifted."""
        return sorted(self._active_shifted_variables)
