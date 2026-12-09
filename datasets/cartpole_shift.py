"""Gymnasium CartPole-v1 wrapper with causal structure, interventions, and physical distribution shifts."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from causal_plan.environments.base import CausalEnvironment
from causal_plan.types import InterventionSpec, ShiftSpec


class CartPoleShiftEnv(CausalEnvironment):
    """Wraps Farama Gymnasium CartPole-v1 with mid-episode physical shifts and interventions.

    Observable state variables:
      - ``cart_pos``: Horizontal cart position x
      - ``cart_vel``: Cart velocity x_dot
      - ``pole_angle``: Pole angle theta (radians)
      - ``pole_ang_vel``: Pole angular velocity theta_dot

    Discrete action:
      - ``force_dir`` in {0 (push left), 1 (push right)}

    Supports:
      - ``parametric_jump`` on ``pole_ang_vel`` -> shifts gravity (e.g., 9.8 -> 19.6)
      - ``parametric_jump`` on ``pole_angle`` -> shifts pole half-length (0.5 -> 1.1)
      - ``actuator_fault`` on ``cart_vel`` -> inverts force direction (0 <-> 1)
      - External hard/soft ``do()`` state interventions on any kinematic variable.
    """

    STATES = ["cart_pos", "cart_vel", "pole_angle", "pole_ang_vel"]

    def __init__(self, seed: Optional[int] = None, max_steps: int = 80) -> None:
        super().__init__(seed=seed, max_steps=max_steps)
        self._gym_env = gym.make("CartPole-v1")
        self.observation_space = self._gym_env.observation_space
        self.action_space = self._gym_env.action_space
        self._invert_action = False
        self._default_gravity = float(self._gym_env.unwrapped.gravity)
        self._default_length = float(self._gym_env.unwrapped.length)
        self._state: Dict[str, float] = {}

    @property
    def state_names(self) -> List[str]:
        return list(self.STATES)

    @property
    def action_names(self) -> List[str]:
        return ["force_dir"]

    @property
    def exogenous_names(self) -> List[str]:
        return [f"u_{k}" for k in self.STATES]

    def get_ground_truth_graph(self) -> List[Tuple[str, str]]:
        return [
            ("cart_pos", "cart_pos"),
            ("cart_vel", "cart_pos"),
            ("cart_vel", "cart_vel"),
            ("pole_angle", "cart_vel"),
            ("pole_ang_vel", "cart_vel"),
            ("force_dir", "cart_vel"),
            ("pole_angle", "pole_angle"),
            ("pole_ang_vel", "pole_angle"),
            ("pole_angle", "pole_ang_vel"),
            ("pole_ang_vel", "pole_ang_vel"),
            ("force_dir", "pole_ang_vel"),
        ]

    def state_to_dict(self, obs: np.ndarray) -> Dict[str, float]:
        return {k: float(obs[i]) for i, k in enumerate(self.STATES)}

    def dict_to_state(self, state_dict: Dict[str, float]) -> np.ndarray:
        return np.array([float(state_dict[k]) for k in self.STATES], dtype=np.float32)

    def _apply_shift_impl(self, spec: ShiftSpec) -> None:
        raw = self._gym_env.unwrapped
        if spec.shift_type == "actuator_fault":
            self._invert_action = True
            self._active_shifted_variables.add("cart_vel")
            self._active_shifted_variables.add("pole_ang_vel")
        elif spec.shift_type in ("parametric_jump", "parametric_drift"):
            if spec.target_variable in ("pole_ang_vel", "gravity"):
                raw.gravity = max(2.0, float(raw.gravity) + spec.magnitude)
            elif spec.target_variable in ("pole_angle", "length"):
                raw.length = max(0.15, float(raw.length) + spec.magnitude)
                raw.polemass_length = raw.masspole * raw.length

    def reward_and_cost(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> Tuple[float, float, bool]:
        angle = abs(next_state["pole_angle"])
        pos = abs(next_state["cart_pos"])
        violated = bool(angle > 0.2095 or pos > 2.4)
        # Smooth shaped balancing reward aligned with CartPole survival objective
        cost = 2.0 * (angle**2) + 0.1 * (pos**2) + (2.0 if violated else 0.0)
        reward = (1.0 - cost) if not violated else -2.0
        return float(reward), float(cost), violated

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if options and options.get("reset_parameters", False):
            raw = self._gym_env.unwrapped
            raw.gravity = self._default_gravity
            raw.length = self._default_length
            raw.polemass_length = raw.masspole * raw.length
            self._invert_action = False
            self.shift_history.clear()
            self._active_shifted_variables.clear()

        self.current_step = 0
        obs, info = self._gym_env.reset(seed=seed)
        self._state = self.state_to_dict(obs)
        return np.asarray(obs, dtype=np.float32), {
            **info,
            "state_dict": dict(self._state),
            "ground_truth_graph": self.get_ground_truth_graph(),
        }

    def step(
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        act = int(np.clip(round(float(np.asarray(action).item())), 0, 1))
        if "force_dir" in self.active_interventions:
            act = int(np.clip(round(self.active_interventions["force_dir"].value), 0, 1))
        exec_act = (1 - act) if self._invert_action else act

        obs, _, terminated, _, info = self._gym_env.step(exec_act)
        nxt = self.state_to_dict(obs)

        # Apply external state interventions if active
        intervened = False
        for var, spec in self.active_interventions.items():
            if var in nxt:
                intervened = True
                if spec.intervention_type == "hard":
                    nxt[var] = float(spec.value)
                elif spec.intervention_type == "soft_shift":
                    nxt[var] = float(nxt[var] + spec.value)
                elif spec.intervention_type == "scale":
                    nxt[var] = float(nxt[var] * spec.value)
        if intervened:
            self._gym_env.unwrapped.state = tuple(nxt[k] for k in self.STATES)
            obs = self.dict_to_state(nxt)

        reward, cost, violated = self.reward_and_cost(self._state, np.array([act]), nxt)
        self._last_exogenous = {f"u_{k}": 0.0 for k in self.STATES}
        self._state = nxt
        truncated = self.current_step >= self.max_steps
        return np.asarray(obs, dtype=np.float32), reward, bool(terminated), truncated, {
            **info,
            "state_dict": dict(nxt),
            "cost": cost,
            "safety_violated": violated,
            "ground_truth_graph": self.get_ground_truth_graph(),
        }

    def twin_world_step(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        exogenous: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
    ) -> Tuple[Dict[str, float], float, float, bool]:
        # Deterministic CartPole physics rollback & replay
        raw = self._gym_env.unwrapped
        saved = tuple(raw.state) if raw.state is not None else None
        raw.state = tuple(state[k] for k in self.STATES)
        act = int(np.clip(round(float(np.asarray(action).item())), 0, 1))
        exec_act = (1 - act) if self._invert_action else act
        obs, _, _, _, _ = self._gym_env.step(exec_act)
        nxt = self.state_to_dict(obs)
        for spec in (interventions or []):
            if spec.variable in nxt and spec.intervention_type == "hard":
                nxt[spec.variable] = float(spec.value)
        if saved is not None:
            raw.state = saved
        reward, cost, violated = self.reward_and_cost(state, np.array([act]), nxt)
        return nxt, reward, cost, violated
