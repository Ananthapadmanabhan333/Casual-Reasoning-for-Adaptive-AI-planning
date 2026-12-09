"""Discrete stochastic factored causal planning environment (CausalGrid-Logistics)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces

from causal_plan.environments.base import CausalEnvironment
from causal_plan.types import InterventionSpec, ShiftSpec


class CausalGridLogisticsEnv(CausalEnvironment):
    """Discrete stochastic factored logistics domain backed by Gumbel-Max SCM transitions.

    Observable discrete variables:
      - ``zone`` in {0, 1, 2, 3}: Depot (0) -> Gate (1) -> Corridor (2) -> Target (3)
      - ``door_open`` in {0, 1}: Gate controlled by switch action
      - ``battery`` in {0, 1, 2, 3}: Discrete charge level
      - ``weather`` in {0, 1}: Calm (0) or Storm (1)
      - ``cargo`` in {0, 1}: Unloaded (0) or Loaded (1)
      - ``hazard`` in {0, 1}: Safe (0) or Hazard alert (1)

    Discrete actions in {0..4}:
      - 0: ``move_forward`` (advances zone if door/battery permit)
      - 1: ``toggle_switch`` (toggles door_open)
      - 2: ``load_or_deliver`` (loads at zone 0, delivers at zone 3)
      - 3: ``recharge`` (increases battery)
      - 4: ``stabilize`` (reduces hazard / safe hold)

    Transitions sample discrete outcomes via Gumbel-Max reparameterization
    (Oberst & Sontag, ICML 2019), enabling exact counterfactual stability verification.
    """

    STATES = ["zone", "door_open", "battery", "weather", "cargo", "hazard"]
    CARDINALITIES = {"zone": 4, "door_open": 2, "battery": 4, "weather": 2, "cargo": 2, "hazard": 2}

    def __init__(
        self,
        seed: Optional[int] = None,
        max_steps: int = 40,
        slip_prob: float = 0.10,
    ) -> None:
        super().__init__(seed=seed, max_steps=max_steps)
        self.slip_prob = slip_prob
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([3, 1, 3, 1, 1, 1], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(5)
        self._init_default_parameters()
        self._state: Dict[str, float] = {}

    def _init_default_parameters(self) -> None:
        self.switch_works: bool = True
        self.weather_causes_hazard: bool = True
        self.storm_extra_drain: bool = False  # can be toggled by structural_add shift
        self.hazard_prob_storm: float = 0.65
        self.hazard_prob_calm: float = 0.08
        self.move_slip: float = self.slip_prob

    @property
    def state_names(self) -> List[str]:
        return list(self.STATES)

    @property
    def action_names(self) -> List[str]:
        return ["action"]

    @property
    def exogenous_names(self) -> List[str]:
        return [f"gumbel_{name}" for name in self.STATES]

    def get_ground_truth_graph(self) -> List[Tuple[str, str]]:
        edges = [
            ("zone", "zone"),
            ("door_open", "zone"),
            ("battery", "zone"),
            ("action", "zone"),
            ("door_open", "door_open"),
            ("battery", "battery"),
            ("action", "battery"),
            ("weather", "weather"),
            ("cargo", "cargo"),
            ("zone", "cargo"),
            ("action", "cargo"),
            ("hazard", "hazard"),
            ("action", "hazard"),
        ]
        if self.switch_works:
            edges.append(("action", "door_open"))
        if self.weather_causes_hazard:
            edges.append(("weather", "hazard"))
        if self.storm_extra_drain:
            edges.append(("weather", "battery"))
        return edges

    def state_to_dict(self, obs: np.ndarray) -> Dict[str, float]:
        return {name: float(int(round(obs[i]))) for i, name in enumerate(self.STATES)}

    def dict_to_state(self, state_dict: Dict[str, float]) -> np.ndarray:
        return np.array([float(state_dict[k]) for k in self.STATES], dtype=np.float32)

    def _apply_shift_impl(self, spec: ShiftSpec) -> None:
        if spec.shift_type == "actuator_fault" and spec.target_variable == "door_open":
            self.switch_works = False
        elif spec.shift_type == "structural_add" and spec.target_variable == "battery":
            self.storm_extra_drain = True
        elif spec.shift_type == "structural_remove" and spec.target_variable == "hazard":
            self.weather_causes_hazard = False
        elif spec.shift_type in ("parametric_jump", "parametric_drift"):
            if spec.target_variable == "hazard":
                self.hazard_prob_storm = float(np.clip(self.hazard_prob_storm + spec.magnitude, 0.05, 0.98))
            elif spec.target_variable == "zone":
                self.move_slip = float(np.clip(self.move_slip + spec.magnitude, 0.01, 0.80))

    def _gumbel_sample_cat(self, probs: np.ndarray, gumbel_noise: np.ndarray) -> int:
        logits = np.log(np.clip(probs, 1e-9, 1.0))
        return int(np.argmax(logits + gumbel_noise))

    def _categorical_probs(self, state: Dict[str, float], act: int) -> Dict[str, np.ndarray]:
        z = int(round(state["zone"]))
        door = int(round(state["door_open"]))
        bat = int(round(state["battery"]))
        w = int(round(state["weather"]))
        cargo = int(round(state["cargo"]))
        haz = int(round(state["hazard"]))

        # Zone transition
        p_zone = np.zeros(4, dtype=np.float64)
        can_move = (act == 0) and (bat > 0) and not (z == 1 and door == 0)
        if can_move and z < 3:
            p_zone[z + 1] = 1.0 - self.move_slip
            p_zone[z] = self.move_slip
        else:
            p_zone[z] = 1.0

        # Door transition
        p_door = np.zeros(2, dtype=np.float64)
        if act == 1 and self.switch_works:
            p_door[1 - door] = 0.92
            p_door[door] = 0.08
        else:
            p_door[door] = 1.0

        # Battery transition
        p_bat = np.zeros(4, dtype=np.float64)
        if act == 3:
            nxt_b = min(3, bat + 2)
            p_bat[nxt_b] = 0.95
            p_bat[min(3, bat + 1)] += 0.05
        else:
            drain = 1 if act == 0 else 0
            if self.storm_extra_drain and w == 1:
                drain += 1
            nxt_b = max(0, bat - drain)
            p_bat[nxt_b] = 0.92
            p_bat[bat] += 0.08

        # Weather Markov chain
        p_weather = np.array([0.82, 0.18]) if w == 0 else np.array([0.35, 0.65])

        # Cargo transition
        p_cargo = np.zeros(2, dtype=np.float64)
        if act == 2 and z == 0 and cargo == 0:
            p_cargo[1] = 0.96
            p_cargo[0] = 0.04
        elif act == 2 and z == 3 and cargo == 1:
            p_cargo[0] = 0.96
            p_cargo[1] = 0.04
        else:
            p_cargo[cargo] = 1.0

        # Hazard transition
        p_haz = np.zeros(2, dtype=np.float64)
        if act == 4:
            p_haz[0] = 0.90
            p_haz[1] = 0.10
        else:
            prob_h = (
                self.hazard_prob_storm if (self.weather_causes_hazard and w == 1) else self.hazard_prob_calm
            )
            if haz == 1:
                prob_h = min(0.95, prob_h + 0.20)
            p_haz[1] = prob_h
            p_haz[0] = 1.0 - prob_h

        return {
            "zone": p_zone,
            "door_open": p_door,
            "battery": p_bat,
            "weather": p_weather,
            "cargo": p_cargo,
            "hazard": p_haz,
        }

    def reward_and_cost(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> Tuple[float, float, bool]:
        act = int(np.asarray(action).item())
        delivered = (
            int(round(state["zone"])) == 3
            and int(round(state["cargo"])) == 1
            and int(round(next_state["cargo"])) == 0
            and act == 2
        )
        progress = 0.6 * (next_state["zone"] - state["zone"])
        safety_violated = bool(
            (int(round(next_state["hazard"])) == 1 and act == 0)
            or (int(round(next_state["battery"])) == 0 and act == 0)
        )
        step_cost = 0.15 + (3.0 if safety_violated else 0.0)
        reward = (10.0 if delivered else 0.0) + progress - step_cost
        return float(reward), float(step_cost), safety_violated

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
        self._state = {
            "zone": 0.0,
            "door_open": 0.0,
            "battery": 3.0,
            "weather": float(int(self.rng.random() < 0.25)),
            "cargo": 1.0,
            "hazard": 0.0,
        }
        return self.dict_to_state(self._state), {
            "state_dict": dict(self._state),
            "ground_truth_graph": self.get_ground_truth_graph(),
        }

    def _draw_gumbel_pack(self) -> Dict[str, np.ndarray]:
        return {
            name: self.rng.gumbel(loc=0.0, scale=1.0, size=self.CARDINALITIES[name])
            for name in self.STATES
        }

    def step(
        self, action: Any
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        act = int(np.asarray(action).item())
        if "action" in self.active_interventions:
            act = int(round(self.active_interventions["action"].value))

        gumbels = self._draw_gumbel_pack()
        # Store scalar summary + full vectors in info for exact discrete twin-world replay
        self._last_gumbel_vectors = gumbels
        self._last_exogenous = {f"gumbel_{k}": float(np.argmax(v)) for k, v in gumbels.items()}

        probs = self._categorical_probs(self._state, act)
        nxt = {k: float(self._gumbel_sample_cat(probs[k], gumbels[k])) for k in self.STATES}
        for var, spec in self.active_interventions.items():
            if var in nxt and spec.intervention_type == "hard":
                nxt[var] = float(np.clip(round(spec.value), 0, self.CARDINALITIES[var] - 1))

        reward, cost, safety_violated = self.reward_and_cost(self._state, np.array([act]), nxt)
        delivered = (
            int(round(self._state["zone"])) == 3
            and int(round(self._state["cargo"])) == 1
            and int(round(nxt["cargo"])) == 0
            and act == 2
        )
        self._state = nxt
        terminated = bool(delivered)
        truncated = self.current_step >= self.max_steps
        return self.dict_to_state(nxt), reward, terminated, truncated, {
            "state_dict": dict(nxt),
            "cost": cost,
            "safety_violated": safety_violated,
            "gumbel_vectors": {k: v.tolist() for k, v in gumbels.items()},
            "ground_truth_graph": self.get_ground_truth_graph(),
        }

    def twin_world_step(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        exogenous: Dict[str, Any],
        interventions: Optional[List[InterventionSpec]] = None,
    ) -> Tuple[Dict[str, float], float, float, bool]:
        act = int(np.asarray(action).item())
        imap = {spec.variable: spec for spec in (interventions or [])}
        if "action" in imap:
            act = int(round(imap["action"].value))
        probs = self._categorical_probs(state, act)
        nxt: Dict[str, float] = {}
        for k in self.STATES:
            g = exogenous.get(k)
            if g is None and hasattr(self, "_last_gumbel_vectors"):
                g = self._last_gumbel_vectors[k]
            elif g is None:
                g = np.zeros(self.CARDINALITIES[k], dtype=np.float64)
            nxt[k] = float(self._gumbel_sample_cat(probs[k], np.asarray(g, dtype=np.float64)))
        for var, spec in imap.items():
            if var in nxt and spec.intervention_type == "hard":
                nxt[var] = float(np.clip(round(spec.value), 0, self.CARDINALITIES[var] - 1))
        reward, cost, safety_violated = self.reward_and_cost(state, np.array([act]), nxt)
        return nxt, reward, cost, safety_violated
