"""Partially observable confounded decision environment (CausalMed-POMDP)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from gymnasium import spaces

from causal_plan.environments.base import CausalEnvironment
from causal_plan.types import InterventionSpec, ShiftSpec


class CausalMedPOMDPEnv(CausalEnvironment):
    """Partially observed sequential decision benchmark with a persistent latent confounder.

    Observable state variables:
      - ``vital_stability``: Clinical stability score (higher is healthier)
      - ``inflammation``: Biomarker elevated by latent frailty & reduced by treatment
      - ``organ_load``: Toxicity/side-effect burden raised by aggressive dosage
      - ``risk_cue``: Noisy proxy correlated with unobserved ``latent_frailty``

    Hidden/unobserved confounder:
      - ``latent_frailty`` (Z_t): Persistent AR(1) unobserved state simultaneously
        degrading ``vital_stability``, raising ``inflammation``, amplifying treatment
        side-effects on ``organ_load``, and emitting ``risk_cue``.

    Continuous action:
      - ``dosage`` in [0.0, 1.0]: Intervention intensity.
    """

    OBSERVABLES = ["vital_stability", "inflammation", "organ_load", "risk_cue"]

    def __init__(
        self,
        seed: Optional[int] = None,
        max_steps: int = 50,
        confounder_persistence: float = 0.90,
        noise_std: float = 0.07,
        toxicity_limit: float = 2.0,
    ) -> None:
        super().__init__(seed=seed, max_steps=max_steps)
        self.confounder_persistence = float(np.clip(confounder_persistence, 0.0, 0.99))
        self.noise_std = noise_std
        self.toxicity_limit = toxicity_limit

        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(len(self.OBSERVABLES),), dtype=np.float32
        )
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        self._init_default_parameters()
        self._state: Dict[str, float] = {}
        self._latent_frailty: float = 0.0

    def _init_default_parameters(self) -> None:
        self.efficacy: float = 0.65
        self.toxicity_gain: float = 0.70
        self.confounder_effect: float = 0.45

    @property
    def state_names(self) -> List[str]:
        return list(self.OBSERVABLES)

    @property
    def action_names(self) -> List[str]:
        return ["dosage"]

    @property
    def exogenous_names(self) -> List[str]:
        return ["latent_frailty"] + [f"u_{k}" for k in self.OBSERVABLES]

    def get_ground_truth_graph(self) -> List[Tuple[str, str]]:
        return [
            ("vital_stability", "vital_stability"),
            ("inflammation", "vital_stability"),
            ("organ_load", "vital_stability"),
            ("dosage", "vital_stability"),
            ("inflammation", "inflammation"),
            ("dosage", "inflammation"),
            ("organ_load", "organ_load"),
            ("dosage", "organ_load"),
            ("risk_cue", "risk_cue"),
        ]

    def state_to_dict(self, obs: np.ndarray) -> Dict[str, float]:
        return {k: float(obs[i]) for i, k in enumerate(self.OBSERVABLES)}

    def dict_to_state(self, state_dict: Dict[str, float]) -> np.ndarray:
        return np.array([float(state_dict[k]) for k in self.OBSERVABLES], dtype=np.float32)

    def _apply_shift_impl(self, spec: ShiftSpec) -> None:
        if spec.shift_type in ("parametric_jump", "actuator_fault"):
            if spec.target_variable == "inflammation":
                self.efficacy = max(0.05, self.efficacy + spec.magnitude)
            elif spec.target_variable == "organ_load":
                self.toxicity_gain = max(0.05, self.toxicity_gain + spec.magnitude)
        elif spec.shift_type == "structural_add":
            self.confounder_effect += abs(spec.magnitude) if abs(spec.magnitude) > 1e-6 else 0.35

    def _step_core(
        self,
        state: Dict[str, float],
        dosage: float,
        z_next: float,
        exog: Dict[str, float],
        interventions: Optional[Dict[str, InterventionSpec]] = None,
    ) -> Dict[str, float]:
        active = interventions or {}
        if "dosage" in active and active["dosage"].intervention_type == "hard":
            dosage = float(np.clip(active["dosage"].value, 0.0, 1.0))

        vs = state["vital_stability"]
        inf = state["inflammation"]
        org = state["organ_load"]

        nxt_inf = 0.72 * inf - self.efficacy * dosage + self.confounder_effect * z_next + exog["u_inflammation"]
        nxt_org = 0.65 * org + self.toxicity_gain * dosage * (1.0 + 0.35 * max(0.0, z_next)) + exog["u_organ_load"]
        nxt_vs = 0.75 * vs - 0.35 * nxt_inf - 0.30 * nxt_org + 0.20 * dosage - 0.25 * z_next + exog["u_vital_stability"]
        nxt_cue = 0.85 * z_next + exog["u_risk_cue"]

        nxt = {
            "vital_stability": float(np.clip(nxt_vs, -9.5, 9.5)),
            "inflammation": float(np.clip(nxt_inf, -9.5, 9.5)),
            "organ_load": float(np.clip(nxt_org, -9.5, 9.5)),
            "risk_cue": float(np.clip(nxt_cue, -9.5, 9.5)),
        }
        for var, spec in active.items():
            if var in nxt and spec.intervention_type == "hard":
                nxt[var] = float(spec.value)
        return nxt

    def reward_and_cost(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> Tuple[float, float, bool]:
        dosage = float(np.clip(np.asarray(action).item(), 0.0, 1.0))
        tox_excess = max(0.0, next_state["organ_load"] - self.toxicity_limit)
        safety_violated = bool(tox_excess > 0.0 or next_state["vital_stability"] < -2.5)
        cost = 0.1 * dosage + 3.0 * tox_excess + (2.5 if safety_violated else 0.0)
        reward = next_state["vital_stability"] - 0.6 * max(0.0, next_state["inflammation"]) - cost
        return float(reward), float(cost), safety_violated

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
        self._latent_frailty = float(self.rng.normal(0.0, 0.8))
        self._state = {
            "vital_stability": float(self.rng.normal(0.4, 0.2)),
            "inflammation": float(self.rng.normal(0.9, 0.2)),
            "organ_load": float(self.rng.normal(0.2, 0.1)),
            "risk_cue": float(0.85 * self._latent_frailty + self.rng.normal(0.0, 0.1)),
        }
        return self.dict_to_state(self._state), {
            "state_dict": dict(self._state),
            "ground_truth_graph": self.get_ground_truth_graph(),
        }

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.current_step += 1
        dosage = float(np.clip(np.asarray(action).item(), 0.0, 1.0))
        rho = self.confounder_persistence
        z_next = rho * self._latent_frailty + np.sqrt(max(1e-8, 1.0 - rho**2)) * float(
            self.rng.normal(0.0, 0.8)
        )
        self._latent_frailty = float(z_next)
        exog = {f"u_{k}": float(self.rng.normal(0.0, self.noise_std)) for k in self.OBSERVABLES}
        self._last_exogenous = {"latent_frailty": self._latent_frailty, **exog}

        nxt = self._step_core(self._state, dosage, self._latent_frailty, exog, self.active_interventions)
        reward, cost, safety_violated = self.reward_and_cost(self._state, np.array([dosage]), nxt)
        self._state = nxt
        truncated = self.current_step >= self.max_steps
        return self.dict_to_state(nxt), reward, False, truncated, {
            "state_dict": dict(nxt),
            "cost": cost,
            "safety_violated": safety_violated,
            "ground_truth_graph": self.get_ground_truth_graph(),
        }

    def twin_world_step(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        exogenous: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
    ) -> Tuple[Dict[str, float], float, float, bool]:
        dosage = float(np.clip(np.asarray(action).item(), 0.0, 1.0))
        imap = {spec.variable: spec for spec in (interventions or [])}
        z_next = float(exogenous["latent_frailty"])
        nxt = self._step_core(state, dosage, z_next, exogenous, imap)
        reward, cost, safety_violated = self.reward_and_cost(state, np.array([dosage]), nxt)
        return nxt, reward, cost, safety_violated
