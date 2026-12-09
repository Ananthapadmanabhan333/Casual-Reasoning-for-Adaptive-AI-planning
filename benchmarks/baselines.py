"""Fair baseline systems (1-5) including Model-Free RL, MBRL, Fixed-Model, Causal-Static, and Full CAUSAL-PLAN."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from causal_plan.adaptation import CausalModelUpdater
from causal_plan.causal_models import StructuralCausalModel
from causal_plan.discovery import CausalDiscoveryEngine
from causal_plan.environments.base import CausalEnvironment
from causal_plan.planning import AdaptiveCausalPlanner, BasePlanner, MonolithicMBRLPlanner
from causal_plan.types import CausalDecisionTrace, InterventionSpec, ModelUpdateReport, PlanResult


class ModelFreeRLBaseline(BasePlanner):
    """Conventional model-free RL baseline (online Fitted-Q / Linear-Quadratic Q-learning).

    Learns Q(s, a) directly from observed rewards WITHOUT any transition dynamics model
    or causal graph. Supports both continuous and discrete action spaces fairly using the
    exact same warmup transitions and online steps as model-based planners.
    """

    def __init__(
        self,
        state_names: List[str],
        action_names: List[str],
        action_low: np.ndarray,
        action_high: np.ndarray,
        is_discrete: bool = False,
        n_discrete_actions: int = 0,
        lr: float = 0.04,
        discount: float = 0.92,
        n_action_samples: int = 40,
        seed: int = 42,
    ) -> None:
        super().__init__(
            state_names=state_names,
            action_names=action_names,
            action_low=action_low,
            action_high=action_high,
            is_discrete=is_discrete,
            n_discrete_actions=n_discrete_actions,
            horizon=1,
            discount=discount,
            seed=seed,
        )
        self.lr = lr
        self.n_action_samples = n_action_samples
        self._s_dim = len(state_names)
        self._a_dim = len(action_names)
        self._feat_dim = self._compute_feat_dim()
        self.w = np.zeros(self._feat_dim, dtype=np.float64)
        self._last_reward: float = 0.0

    def _compute_feat_dim(self) -> int:
        if self.is_discrete:
            return self.n_discrete_actions * (self._s_dim + 1)
        # [1, s, a, s*a_0, a^2, s^2]
        return 1 + self._s_dim + self._a_dim + self._s_dim * self._a_dim + self._a_dim + self._s_dim

    def _features(self, state: Dict[str, float], action: np.ndarray) -> np.ndarray:
        s = np.clip(np.array([state[k] for k in self.state_names], dtype=np.float64), -5.0, 5.0)
        if self.is_discrete:
            act = int(np.clip(round(float(np.asarray(action).item())), 0, self.n_discrete_actions - 1))
            phi = np.zeros(self._feat_dim, dtype=np.float64)
            block = self._s_dim + 1
            phi[act * block] = 1.0
            phi[act * block + 1 : (act + 1) * block] = s
            return phi
        a = np.atleast_1d(np.asarray(action, dtype=np.float64))
        cross = np.outer(s, a).reshape(-1)
        return np.concatenate([[1.0], s, a, cross, a**2, s**2])

    def _q_value(self, state: Dict[str, float], action: np.ndarray) -> float:
        return float(np.dot(self.w, self._features(state, action)))

    def _best_action_and_q(self, state: Dict[str, float]) -> Tuple[np.ndarray, float, np.ndarray, float]:
        if self.is_discrete:
            qs = np.array([self._q_value(state, np.array([a])) for a in range(self.n_discrete_actions)])
            order = np.argsort(qs)[::-1]
            return (
                np.array([float(order[0])]),
                float(qs[order[0]]),
                np.array([float(order[min(1, len(order) - 1)])]),
                float(qs[order[min(1, len(order) - 1)]]),
            )
        cands = self.rng.uniform(self.action_low, self.action_high, size=(self.n_action_samples, self._a_dim))
        qs = np.array([self._q_value(state, cands[i]) for i in range(self.n_action_samples)])
        order = np.argsort(qs)[::-1]
        return cands[order[0]], float(qs[order[0]]), cands[order[1]], float(qs[order[1]])

    def fit_offline_q(
        self,
        transitions_ctx: List[Dict[str, float]],
        transitions_next: List[Dict[str, float]],
        rewards: List[float],
        n_iters: int = 8,
    ) -> None:
        """Fitted Q-Iteration on warmup transitions (no transition model constructed)."""
        if not transitions_ctx:
            return
        n = len(transitions_ctx)
        Phi = np.zeros((n, self._feat_dim), dtype=np.float64)
        for i, ctx in enumerate(transitions_ctx):
            a_vec = np.array([ctx[k] for k in self.action_names], dtype=np.float64)
            Phi[i] = self._features(ctx, a_vec)

        reg = 1.0 * np.eye(self._feat_dim, dtype=np.float64)
        A = Phi.T @ Phi + reg
        y = np.asarray(rewards, dtype=np.float64)
        self.w = np.linalg.solve(A, Phi.T @ y)

        for _ in range(n_iters):
            targets = np.zeros(n, dtype=np.float64)
            for i in range(n):
                _, q_next, _, _ = self._best_action_and_q(transitions_next[i])
                targets[i] = rewards[i] + self.discount * np.clip(q_next, -25.0, 25.0)
            self.w = np.linalg.solve(A, Phi.T @ targets)

    def plan(
        self,
        state: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
        abducted_exogenous: Optional[Dict[str, float]] = None,
        exogenous_persistence: float = 0.0,
    ) -> PlanResult:
        t0 = time.perf_counter()
        best_a, best_q, alt_a, alt_q = self._best_action_and_q(state)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace = CausalDecisionTrace(
            chosen_action=best_a.tolist(),
            alternative_action=alt_a.tolist(),
            expected_return_chosen=best_q,
            expected_return_alt=alt_q,
            cvar_return_chosen=best_q,
            planning_mode="nominal_rung2",
            explanation_summary="Model-free Fitted-Q / TD(0) RL baseline (no world model or causal graph).",
        )
        return PlanResult(
            action=best_a.tolist(),
            expected_return=best_q,
            cvar_return=best_q,
            safety_violation_prob=0.0,
            planning_time_ms=elapsed_ms,
            trace=trace,
        )

    def observe_transition_with_reward(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        reward: float,
        next_state: Dict[str, float],
    ) -> None:
        """Online semi-gradient TD(0) Q-learning update."""
        phi = self._features(state, action)
        _, q_next, _, _ = self._best_action_and_q(next_state)
        td_target = reward + self.discount * np.clip(q_next, -25.0, 25.0)
        td_err = float(np.clip(td_target - np.dot(self.w, phi), -10.0, 10.0))
        norm = max(1.0, float(np.dot(phi, phi)))
        self.w = self.w + (self.lr / norm) * td_err * phi


def build_planner_system(
    system_id: str,
    env: CausalEnvironment,
    warmup_ctx: List[Dict[str, float]],
    warmup_nxt: List[Dict[str, float]],
    warmup_rewards: List[float],
    discovered_parents: Dict[str, List[str]],
    edge_conf: Dict[Tuple[str, str], float],
    horizon: int = 4,
    n_candidates: int = 24,
    cem_iters: int = 2,
    n_particles: int = 6,
    risk_weight: float = 0.35,
    cvar_alpha: float = 0.25,
    seed: int = 42,
) -> Tuple[BasePlanner, Optional[StructuralCausalModel]]:
    """Construct one of the 5 benchmarked systems (or 6 ablation variants) with strict fairness parity."""
    is_discrete = isinstance(env.action_space, gym.spaces.Discrete)
    if is_discrete:
        n_disc = int(env.action_space.n)  # type: ignore[attr-defined]
        a_low = np.array([0.0], dtype=np.float64)
        a_high = np.array([float(n_disc - 1)], dtype=np.float64)
    else:
        n_disc = 0
        a_low = np.asarray(env.action_space.low, dtype=np.float64)  # type: ignore[attr-defined]
        a_high = np.asarray(env.action_space.high, dtype=np.float64)  # type: ignore[attr-defined]

    if system_id == "model_free_rl":
        mf = ModelFreeRLBaseline(
            state_names=env.state_names,
            action_names=env.action_names,
            action_low=a_low,
            action_high=a_high,
            is_discrete=is_discrete,
            n_discrete_actions=n_disc,
            seed=seed,
        )
        mf.fit_offline_q(warmup_ctx, warmup_nxt, warmup_rewards)
        return mf, None

    if system_id in ("model_based_online", "fixed_transition_model", "abl_no_scm"):
        retrain_int = 0 if system_id == "fixed_transition_model" else 10
        mb = MonolithicMBRLPlanner(
            state_names=env.state_names,
            action_names=env.action_names,
            action_low=a_low,
            action_high=a_high,
            reward_fn=env.reward_and_cost,
            is_discrete=is_discrete,
            n_discrete_actions=n_disc,
            horizon=horizon,
            n_candidates=n_candidates,
            cem_iters=cem_iters,
            n_ensemble=n_particles,
            retrain_interval=retrain_int,
            seed=seed,
        )
        mb.fit_transitions(warmup_ctx, warmup_nxt)
        return mb, None

    # Build factored SCM (sparse discovered parents unless ablating causal discovery)
    all_sources = list(env.state_names) + list(env.action_names)
    if system_id == "abl_no_discovery":
        parents_use = {v: list(all_sources) for v in env.state_names}
    else:
        parents_use = {v: list(discovered_parents.get(v, [v])) for v in env.state_names}

    eq_type = "discrete_gumbel" if (is_discrete and hasattr(env, "CARDINALITIES")) else "bayesian_linear"
    cards = getattr(env, "CARDINALITIES", None)

    scm = StructuralCausalModel.from_temporal_data(
        state_names=env.state_names,
        action_names=env.action_names,
        parents_map=parents_use,
        transitions_ctx=warmup_ctx,
        transitions_next=warmup_nxt,
        equation_type=eq_type,
        edge_confidences=edge_conf if system_id != "abl_no_discovery" else None,
        prefer_gpu=True,
        cardinalities=cards,
    )

    enable_adaptation = system_id not in ("causal_guided_static", "abl_no_model_update")
    enable_cf = system_id not in ("causal_guided_static", "abl_no_counterfactual")
    eff_horizon = 1 if system_id == "abl_no_adaptive_planner" else horizon
    eff_cands = 12 if system_id == "abl_no_adaptive_planner" else n_candidates
    eff_cem = 1 if system_id == "abl_no_adaptive_planner" else cem_iters
    eff_particles = 1 if system_id == "abl_no_uncertainty" else n_particles
    eff_risk = 0.0 if system_id == "abl_no_uncertainty" else risk_weight

    updater = CausalModelUpdater(
        state_names=env.state_names,
        action_names=env.action_names,
        equation_type=eq_type,
        cardinalities=cards,
        post_shift_min_samples=6,
        cusum_shift_threshold=7.5,
    )
    updater.seed_buffers(warmup_ctx, warmup_nxt)

    planner = AdaptiveCausalPlanner(
        scm=scm,
        reward_fn=env.reward_and_cost,
        action_low=a_low,
        action_high=a_high,
        updater=updater,
        is_discrete=is_discrete,
        n_discrete_actions=n_disc,
        horizon=eff_horizon,
        n_candidates=eff_cands,
        cem_iters=eff_cem,
        n_posterior_particles=eff_particles,
        cvar_alpha=cvar_alpha,
        risk_weight=eff_risk,
        enable_adaptation=enable_adaptation,
        enable_counterfactual_recovery=enable_cf,
        localize_updates=(system_id != "abl_no_discovery"),
        seed=seed,
    )
    return planner, scm
