"""Continuous nonlinear factored causal control environment (CausalChem-Control)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from causal_plan.environments.base import CausalEnvironment
from causal_plan.types import InterventionSpec, ShiftSpec


class CausalChemEnv(CausalEnvironment):
    """Multi-variable nonlinear thermal/pressure process with sparse causal structure.

    Observable state variables (core 6 + optional independent distractors for d-scaling):
      - ``temp_a``: Primary reactor temperature (driven by ``heater_cmd``, ``ambient``)
      - ``temp_b``: Secondary vessel temperature (driven by ``temp_a``, ``level``, ``ambient``)
      - ``pressure``: System pressure (nonlinear function of ``temp_a``, ``temp_b``, ``valve_cmd``)
      - ``level``: Fluid level (driven by ``valve_cmd``, ``level``)
      - ``catalyst``: Catalyst activity (driven by ``temp_a``, ``catalyst``)
      - ``ambient``: External ambient thermal load (autonomous persistent disturbance)
      - Optional ``distractor_k`` variables (zero causal effect on reward/core dynamics)

    Actions (continuous in [-1, 1]^2):
      - ``heater_cmd``: Heating/cooling actuator
      - ``valve_cmd``: Intake/release valve actuator

    Supports all seven CAUSAL-PLAN experimental regimes: stable, continuous drift,
    persistent exogenous disturbances (rho in [0, 1]), sparse/dense structural shifts,
    external do-interventions, twin-world counterfactuals (identifiable additive vs.
    non-identifiable bimodal noise), and unannounced actuator/edge faults.
    """

    CORE_STATES = ["temp_a", "temp_b", "pressure", "level", "catalyst", "ambient"]
    ACTIONS = ["heater_cmd", "valve_cmd"]

    def __init__(
        self,
        seed: Optional[int] = None,
        max_steps: int = 80,
        num_distractors: int = 0,
        noise_std: float = 0.08,
        exogenous_persistence: float = 0.0,
        noise_mode: str = "additive_gaussian",
        drift_rate: float = 0.0,
        pressure_limit: float = 2.6,
        target_temp_b: float = 1.2,
        target_level: float = 0.8,
    ) -> None:
        super().__init__(seed=seed, max_steps=max_steps)
        self.num_distractors = num_distractors
        self.noise_std = noise_std
        self.exogenous_persistence = float(np.clip(exogenous_persistence, 0.0, 0.99))
        self.noise_mode = noise_mode
        self.drift_rate = drift_rate
        self.pressure_limit = pressure_limit
        self.target_temp_b = target_temp_b
        self.target_level = target_level

        self._state_names = list(self.CORE_STATES) + [
            f"distractor_{i}" for i in range(num_distractors)
        ]
        dim = len(self._state_names)

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        self._init_default_parameters()
        self._state: Dict[str, float] = {}
        self._u_prev: Dict[str, float] = {k: 0.0 for k in self._state_names}
        self._hidden_bias: float = 0.0

    def _init_default_parameters(self) -> None:
        """Initialize nominal ground-truth causal mechanism parameters."""
        self.params: Dict[str, float] = {
            "heater_gain": 0.65,
            "temp_a_decay": 0.72,
            "temp_a_ambient": 0.25,
            "temp_b_decay": 0.68,
            "temp_b_from_a": 0.42,
            "temp_b_from_level": -0.18,
            "temp_b_ambient": 0.15,
            "pressure_decay": 0.55,
            "pressure_from_a": 0.35,
            "pressure_from_b": 0.40,
            "pressure_valve_relief": -0.55,
            "pressure_from_catalyst": 0.0,  # structural edge off nominally
            "level_decay": 0.82,
            "level_valve_gain": 0.48,
            "catalyst_decay": 0.78,
            "catalyst_from_a": 0.22,
            "ambient_ar": 0.85,
            "temp_a_bias": 0.0,
            "temp_b_bias": 0.0,
            "pressure_bias": 0.0,
            "level_bias": 0.0,
        }

    @property
    def state_names(self) -> List[str]:
        return list(self._state_names)

    @property
    def action_names(self) -> List[str]:
        return list(self.ACTIONS)

    @property
    def exogenous_names(self) -> List[str]:
        return [f"u_{name}" for name in self._state_names]

    def get_ground_truth_graph(self) -> List[Tuple[str, str]]:
        edges: List[Tuple[str, str]] = []
        p = self.params
        if abs(p["temp_a_decay"]) > 1e-6:
            edges.append(("temp_a", "temp_a"))
        if abs(p["heater_gain"]) > 1e-6:
            edges.append(("heater_cmd", "temp_a"))
        if abs(p["temp_a_ambient"]) > 1e-6:
            edges.append(("ambient", "temp_a"))

        if abs(p["temp_b_decay"]) > 1e-6:
            edges.append(("temp_b", "temp_b"))
        if abs(p["temp_b_from_a"]) > 1e-6:
            edges.append(("temp_a", "temp_b"))
        if abs(p["temp_b_from_level"]) > 1e-6:
            edges.append(("level", "temp_b"))
        if abs(p["temp_b_ambient"]) > 1e-6:
            edges.append(("ambient", "temp_b"))

        if abs(p["pressure_decay"]) > 1e-6:
            edges.append(("pressure", "pressure"))
        if abs(p["pressure_from_a"]) > 1e-6:
            edges.append(("temp_a", "pressure"))
        if abs(p["pressure_from_b"]) > 1e-6:
            edges.append(("temp_b", "pressure"))
        if abs(p["pressure_valve_relief"]) > 1e-6:
            edges.append(("valve_cmd", "pressure"))
        if abs(p["pressure_from_catalyst"]) > 1e-6:
            edges.append(("catalyst", "pressure"))

        if abs(p["level_decay"]) > 1e-6:
            edges.append(("level", "level"))
        if abs(p["level_valve_gain"]) > 1e-6:
            edges.append(("valve_cmd", "level"))

        if abs(p["catalyst_decay"]) > 1e-6:
            edges.append(("catalyst", "catalyst"))
        if abs(p["catalyst_from_a"]) > 1e-6:
            edges.append(("temp_a", "catalyst"))

        if abs(p["ambient_ar"]) > 1e-6:
            edges.append(("ambient", "ambient"))

        for i in range(self.num_distractors):
            dname = f"distractor_{i}"
            edges.append((dname, dname))
        return edges

    def state_to_dict(self, obs: np.ndarray) -> Dict[str, float]:
        return {name: float(obs[i]) for i, name in enumerate(self._state_names)}

    def dict_to_state(self, state_dict: Dict[str, float]) -> np.ndarray:
        return np.array(
            [float(state_dict[name]) for name in self._state_names], dtype=np.float32
        )

    def _apply_shift_impl(self, spec: ShiftSpec) -> None:
        t = spec.target_variable
        st = spec.shift_type
        mag = spec.magnitude
        if st == "actuator_fault":
            if t == "temp_a":
                self.params["heater_gain"] = (
                    -abs(self.params["heater_gain"]) if mag < 0 else self.params["heater_gain"] * mag
                )
            elif t == "level":
                self.params["level_valve_gain"] = (
                    -abs(self.params["level_valve_gain"])
                    if mag < 0
                    else self.params["level_valve_gain"] * mag
                )
            elif t == "pressure":
                self.params["pressure_valve_relief"] *= mag
        elif st in ("parametric_jump", "parametric_drift"):
            bias_key = f"{t}_bias"
            if bias_key in self.params:
                self.params[bias_key] += mag
            elif t == "temp_a":
                self.params["heater_gain"] += mag
            elif t == "temp_b":
                self.params["temp_b_from_a"] += mag
            elif t == "pressure":
                self.params["pressure_from_b"] += mag
        elif st == "structural_add":
            if t == "pressure" and (spec.source_variable in (None, "catalyst")):
                self.params["pressure_from_catalyst"] = mag if abs(mag) > 1e-6 else 0.75
            elif t == "temp_b" and spec.source_variable == "catalyst":
                self.params["temp_b_from_level"] += mag
        elif st == "structural_remove":
            if t == "temp_b" and spec.source_variable == "level":
                self.params["temp_b_from_level"] = 0.0
            elif t == "pressure" and spec.source_variable == "valve_cmd":
                self.params["pressure_valve_relief"] = 0.0
            elif t == "temp_a" and spec.source_variable == "ambient":
                self.params["temp_a_ambient"] = 0.0
        elif st == "spurious_reversal":
            self.params["temp_a_ambient"] *= -1.0

    def _sample_exogenous(self) -> Dict[str, float]:
        rho = self.exogenous_persistence
        scale = np.sqrt(max(1e-8, 1.0 - rho**2))
        exog: Dict[str, float] = {}
        for name in self._state_names:
            if self.noise_mode == "non_identifiable_bimodal":
                sign = 1.0 if self.rng.random() < 0.5 else -1.0
                eps = sign * (1.5 * self.noise_std) + self.rng.normal(0.0, 0.3 * self.noise_std)
            else:
                eps = float(self.rng.normal(0.0, self.noise_std))
            u_val = rho * self._u_prev[name] + scale * eps
            self._u_prev[name] = u_val
            exog[f"u_{name}"] = float(u_val)
        return exog

    def _transition_deterministic(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        exogenous: Dict[str, float],
        interventions: Optional[Dict[str, InterventionSpec]] = None,
    ) -> Dict[str, float]:
        p = self.params
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        heater_cmd, valve_cmd = float(a[0]), float(a[1])

        active = interventions or {}
        if "heater_cmd" in active:
            spec = active["heater_cmd"]
            heater_cmd = (
                spec.value if spec.intervention_type == "hard"
                else heater_cmd + spec.value if spec.intervention_type == "soft_shift"
                else heater_cmd * spec.value
            )
        if "valve_cmd" in active:
            spec = active["valve_cmd"]
            valve_cmd = (
                spec.value if spec.intervention_type == "hard"
                else valve_cmd + spec.value if spec.intervention_type == "soft_shift"
                else valve_cmd * spec.value
            )

        ta = state["temp_a"]
        tb = state["temp_b"]
        pr = state["pressure"]
        lv = state["level"]
        ca = state["catalyst"]
        am = state["ambient"]

        nxt: Dict[str, float] = {}
        nxt["temp_a"] = (
            p["temp_a_decay"] * ta
            + p["heater_gain"] * heater_cmd
            + p["temp_a_ambient"] * am
            + p["temp_a_bias"]
            + exogenous["u_temp_a"]
        )
        nxt["temp_b"] = (
            p["temp_b_decay"] * tb
            + p["temp_b_from_a"] * np.tanh(ta)
            + p["temp_b_from_level"] * lv
            + p["temp_b_ambient"] * am
            + p["temp_b_bias"]
            + exogenous["u_temp_b"]
        )
        nxt["pressure"] = (
            p["pressure_decay"] * pr
            + p["pressure_from_a"] * np.maximum(0.0, ta)
            + p["pressure_from_b"] * np.maximum(0.0, tb)
            + p["pressure_valve_relief"] * valve_cmd
            + p["pressure_from_catalyst"] * ca
            + p["pressure_bias"]
            + exogenous["u_pressure"]
        )
        nxt["level"] = (
            p["level_decay"] * lv
            + p["level_valve_gain"] * valve_cmd
            + p["level_bias"]
            + exogenous["u_level"]
        )
        nxt["catalyst"] = (
            p["catalyst_decay"] * ca
            + p["catalyst_from_a"] * np.tanh(ta)
            + exogenous["u_catalyst"]
        )
        nxt["ambient"] = p["ambient_ar"] * am + exogenous["u_ambient"]

        for i in range(self.num_distractors):
            dname = f"distractor_{i}"
            nxt[dname] = 0.7 * state[dname] + exogenous[f"u_{dname}"]

        # Apply hard/soft state interventions on next state (graph mutilation)
        for var, spec in active.items():
            if var in nxt:
                if spec.intervention_type == "hard":
                    nxt[var] = float(spec.value)
                elif spec.intervention_type == "soft_shift":
                    nxt[var] = float(nxt[var] + spec.value)
                elif spec.intervention_type == "scale":
                    nxt[var] = float(nxt[var] * spec.value)

        # Clip to observation box bounds
        for k in nxt:
            nxt[k] = float(np.clip(nxt[k], -9.5, 9.5))
        return nxt

    def reward_and_cost(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> Tuple[float, float, bool]:
        a = np.asarray(action, dtype=np.float64)
        temp_err = (next_state["temp_b"] - self.target_temp_b) ** 2
        level_err = (next_state["level"] - self.target_level) ** 2
        action_cost = 0.05 * float(np.sum(a**2))
        excess_pressure = max(0.0, next_state["pressure"] - self.pressure_limit)
        safety_violated = bool(excess_pressure > 0.0)
        safety_cost = 4.0 * excess_pressure + (2.0 if safety_violated else 0.0)
        reward = -(temp_err + 0.8 * level_err + action_cost + safety_cost)
        return float(reward), float(action_cost + safety_cost), safety_violated

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options and options.get("reset_parameters", False):
            self._init_default_parameters()
            self.shift_history.clear()
            self._active_shifted_variables.clear()

        self.current_step = 0
        self._u_prev = {k: 0.0 for k in self._state_names}
        self._state = {
            "temp_a": float(self.rng.normal(0.3, 0.15)),
            "temp_b": float(self.rng.normal(0.2, 0.15)),
            "pressure": float(self.rng.normal(0.4, 0.10)),
            "level": float(self.rng.normal(0.3, 0.15)),
            "catalyst": float(self.rng.normal(0.5, 0.10)),
            "ambient": float(self.rng.normal(0.0, 0.25)),
        }
        for i in range(self.num_distractors):
            self._state[f"distractor_{i}"] = float(self.rng.normal(0.0, 0.3))
        obs = self.dict_to_state(self._state)
        return obs, {"state_dict": dict(self._state), "ground_truth_graph": self.get_ground_truth_graph()}

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        if abs(self.drift_rate) > 1e-12:
            self.params["temp_b_bias"] += self.drift_rate
            self._active_shifted_variables.add("temp_b")

        exog = self._sample_exogenous()
        self._last_exogenous = dict(exog)
        next_state = self._transition_deterministic(
            self._state, action, exog, self.active_interventions
        )
        reward, cost, safety_violated = self.reward_and_cost(self._state, action, next_state)
        self._state = next_state
        terminated = False
        truncated = self.current_step >= self.max_steps
        obs = self.dict_to_state(next_state)
        info = {
            "state_dict": dict(next_state),
            "cost": cost,
            "safety_violated": safety_violated,
            "active_shifted_variables": self.get_shifted_variables(),
            "ground_truth_graph": self.get_ground_truth_graph(),
        }
        return obs, reward, terminated, truncated, info

    def twin_world_step(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        exogenous: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
    ) -> Tuple[Dict[str, float], float, float, bool]:
        imap = {spec.variable: spec for spec in (interventions or [])}
        next_state = self._transition_deterministic(state, action, exogenous, imap)
        reward, cost, safety_violated = self.reward_and_cost(state, action, next_state)
        return next_state, reward, cost, safety_violated
