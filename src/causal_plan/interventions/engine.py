"""Intervention Engine: do-calculus execution, observational vs. interventional separation, and rollouts."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from causal_plan.causal_models.scm import StructuralCausalModel
from causal_plan.types import InterventionSpec


class InterventionEngine:
    """Evaluates hard/soft interventions and quantifies confounding divergence vs. conditioning."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def evaluate_intervention(
        self,
        scm: StructuralCausalModel,
        interventions: List[InterventionSpec],
        target: str,
        n_samples: int = 1000,
    ) -> Dict[str, Any]:
        """Estimate E[target | do(interventions)] and spread via graph-mutilated sampling."""
        samples = scm.sample_interventional(interventions, n_samples=n_samples, seed=self.seed)
        y = samples[target]
        return {
            "target": target,
            "interventions": [spec.model_dump() for spec in interventions],
            "mean": float(np.mean(y)),
            "std": float(np.std(y)),
            "q05": float(np.quantile(y, 0.05)),
            "q95": float(np.quantile(y, 0.95)),
            "n_samples": n_samples,
        }

    def estimate_ate(
        self,
        scm: StructuralCausalModel,
        treatment: str,
        outcome: str,
        treat_val: float = 1.0,
        control_val: float = 0.0,
        n_samples: int = 2000,
    ) -> Dict[str, float]:
        """Compute Average Treatment Effect: E[Y | do(T=t1)] - E[Y | do(T=t0)]."""
        y1 = scm.sample_interventional(
            [InterventionSpec(variable=treatment, value=treat_val)],
            n_samples=n_samples,
            seed=self.seed,
        )[outcome]
        y0 = scm.sample_interventional(
            [InterventionSpec(variable=treatment, value=control_val)],
            n_samples=n_samples,
            seed=self.seed + 1,
        )[outcome]
        ate = float(np.mean(y1) - np.mean(y0))
        se = float(np.sqrt(np.var(y1) / n_samples + np.var(y0) / n_samples))
        return {
            "ate": ate,
            "standard_error": se,
            "mean_treated": float(np.mean(y1)),
            "mean_control": float(np.mean(y0)),
        }

    def compare_observation_vs_intervention(
        self,
        scm: StructuralCausalModel,
        variable: str,
        value: float,
        target: str,
        n_samples: int = 4000,
        bandwidth: float = 0.25,
    ) -> Dict[str, float]:
        """Explicitly contrast Rung-1 conditioning P(Y | X=x) vs. Rung-2 intervention P(Y | do(X=x))."""
        obs_mean, obs_std = scm.condition_observational(
            evidence={variable: value},
            target=target,
            n_samples=n_samples,
            bandwidth=bandwidth,
            seed=self.seed,
        )
        int_samples = scm.sample_interventional(
            [InterventionSpec(variable=variable, value=value)],
            n_samples=n_samples,
            seed=self.seed + 7,
        )[target]
        int_mean = float(np.mean(int_samples))
        int_std = float(np.std(int_samples))
        return {
            "observational_mean": obs_mean,
            "observational_std": obs_std,
            "interventional_mean": int_mean,
            "interventional_std": int_std,
            "confounding_divergence": float(obs_mean - int_mean),
        }

    def rollout_interventional(
        self,
        scm: StructuralCausalModel,
        initial_state: Dict[str, float],
        action_sequence: List[np.ndarray],
        reward_fn: Callable[[Dict[str, float], np.ndarray, Dict[str, float]], Tuple[float, float, bool]],
        n_particles: int = 16,
        discount: float = 0.95,
        interventions: Optional[List[InterventionSpec]] = None,
        exogenous_schedule: Optional[List[Dict[str, float]]] = None,
    ) -> Dict[str, Any]:
        """Roll out a sequence of action interventions across posterior SCM ensemble members."""
        rng = np.random.default_rng(self.seed)
        returns = np.zeros(n_particles, dtype=np.float64)
        violations = np.zeros(n_particles, dtype=np.float64)
        final_states: List[Dict[str, float]] = []

        for p_idx in range(n_particles):
            curr = dict(initial_state)
            disc = 1.0
            for h_idx, act in enumerate(action_sequence):
                a_vec = np.atleast_1d(np.asarray(act, dtype=np.float64))
                a_dict = {name: float(a_vec[i]) for i, name in enumerate(scm.action_names)}
                exog_step = (
                    exogenous_schedule[h_idx]
                    if (exogenous_schedule is not None and h_idx < len(exogenous_schedule))
                    else None
                )
                nxt = scm.predict_next_state(
                    curr,
                    a_dict,
                    exogenous=exog_step,
                    interventions=interventions,
                    member_idx=p_idx,
                    rng=rng if exog_step is None else None,
                )
                rew, _, viol = reward_fn(curr, a_vec, nxt)
                returns[p_idx] += disc * rew
                if viol:
                    violations[p_idx] = 1.0
                disc *= discount
                curr = nxt
            final_states.append(curr)

        return {
            "returns": returns,
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "safety_violation_prob": float(np.mean(violations)),
            "final_states": final_states,
        }
