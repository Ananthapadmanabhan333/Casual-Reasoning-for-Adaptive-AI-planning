"""Counterfactual Reasoning Engine implementing Pearl's 6-step workflow with identifiability guards."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from causal_plan.causal_models.equations import DiscreteGumbelMaxEquation
from causal_plan.causal_models.scm import StructuralCausalModel
from causal_plan.types import CounterfactualResult, InterventionSpec


class CounterfactualEngine:
    """Executes Pearl's abduction-action-prediction counterfactual workflow with explicit uncertainty.

    Workflow:
      1. Observe an outcome (state, action, realized next state).
      2. Abduct latent exogenous noise U | evidence (additive inversion or Gumbel-Max posterior).
      3. Construct alternative intervention(s).
      4. Predict alternative outcome across posterior SCM ensemble + abducted U samples.
      5. Compare actual vs. counterfactual outcomes (and rewards if reward_fn supplied).
      6. Explicitly report identifiability status, structural assumptions, and warnings.
    """

    def __init__(self, n_posterior_draws: int = 24, seed: int = 42) -> None:
        self.n_posterior_draws = n_posterior_draws
        self.seed = seed

    def evaluate_transition_counterfactual(
        self,
        scm: StructuralCausalModel,
        observed_state: Dict[str, float],
        actual_action: Dict[str, float],
        actual_next_state: Dict[str, float],
        counterfactual_interventions: List[InterventionSpec],
        reward_fn: Optional[
            Callable[[Dict[str, float], np.ndarray, Dict[str, float]], Tuple[float, float, bool]]
        ] = None,
        identifiability_override: Optional[str] = None,
    ) -> CounterfactualResult:
        """Evaluate a one-step counterfactual on a temporal transition SCM."""
        rng = np.random.default_rng(self.seed)
        actual_ctx = {**observed_state, **actual_action}

        # Build counterfactual context by applying action/state interventions
        cf_action = dict(actual_action)
        state_interventions: Dict[str, InterventionSpec] = {}
        for spec in counterfactual_interventions:
            if spec.variable in scm.action_names:
                if spec.intervention_type == "hard":
                    cf_action[spec.variable] = float(spec.value)
                elif spec.intervention_type == "soft_shift":
                    cf_action[spec.variable] = float(cf_action[spec.variable] + spec.value)
                elif spec.intervention_type == "scale":
                    cf_action[spec.variable] = float(cf_action[spec.variable] * spec.value)
            else:
                state_interventions[spec.variable] = spec
        cf_ctx = {**observed_state, **cf_action}

        abducted_u: Dict[str, float] = {}
        abduction_unc: Dict[str, float] = {}
        cf_outcome: Dict[str, float] = {}
        cf_std: Dict[str, float] = {}
        outcome_delta: Dict[str, float] = {}
        assumptions: List[str] = [
            "Structural Invariance: causal mechanisms f_i remain invariant between the factual and counterfactual worlds.",
            "No Unmodeled Structural Shift: discrepancies reflect exogenous state U rather than an unadapted mechanism shift.",
        ]
        warnings: List[str] = []
        any_non_identifiable = identifiability_override == "non_identifiable_fallback"
        any_partial = identifiability_override == "partially_identifiable"

        for var in scm.state_names:
            eq = scm.equations[var]
            obs_val = float(actual_next_state[var])

            # Step 2: Abduction
            if isinstance(eq, DiscreteGumbelMaxEquation):
                if "Gumbel-Max Counterfactual Stability" not in " ".join(assumptions):
                    assumptions.append(
                        "Gumbel-Max Counterfactual Stability (Oberst & Sontag, ICML 2019): "
                        "discrete transitions are parameterized via monotonic Gumbel-Max noise."
                    )
                g_post = eq.abduct_gumbel_posterior(
                    actual_ctx,
                    observed_class=int(round(obs_val)),
                    n_samples=self.n_posterior_draws,
                    rng=rng,
                )
                abducted_u[f"u_{var}"] = float(np.mean(np.argmax(g_post, axis=1)))
                abduction_unc[f"u_{var}"] = float(np.std(np.argmax(g_post, axis=1)))

                # Step 3-4: Action & Prediction under abducted Gumbel draws
                if var in state_interventions and state_interventions[var].intervention_type == "hard":
                    cf_vals = np.full(self.n_posterior_draws, float(state_interventions[var].value))
                else:
                    cf_probs, epi = eq.predict_probs(cf_ctx)
                    cf_logits = np.log(np.clip(cf_probs, 1e-9, 1.0))
                    cf_vals = np.argmax(cf_logits[None, :] + g_post, axis=1).astype(np.float64)
                    if epi > 0.35:
                        any_partial = True
                        warnings.append(
                            f"High Dirichlet epistemic uncertainty ({epi:.2f}) on discrete node '{var}'."
                        )
            else:
                if "Additive Exogenous Noise" not in " ".join(assumptions):
                    assumptions.append(
                        "Additive Exogenous Noise Invertibility: S_{t+1}^(i) = f_i(Pa(i)) + U_i permits point/posterior abduction."
                    )
                u_hat, u_epi, status = eq.abduct(actual_ctx, obs_val)
                abducted_u[f"u_{var}"] = u_hat
                abduction_unc[f"u_{var}"] = u_epi
                if status == "non_identifiable_fallback":
                    any_non_identifiable = True

                # Check epistemic confidence ratio
                _, ale, epi = eq.predict_single(cf_ctx)
                if epi > max(0.5, 2.0 * ale):
                    any_partial = True
                    warnings.append(
                        f"Elevated epistemic uncertainty (epi={epi:.2f} > ale={ale:.2f}) on '{var}'; "
                        "counterfactual estimate should be treated as an uncertain interval."
                    )

                # Step 4: Prediction across posterior SCM ensemble members
                if var in state_interventions and state_interventions[var].intervention_type == "hard":
                    cf_vals = np.full(self.n_posterior_draws, float(state_interventions[var].value))
                else:
                    X_act = eq._extract_parent_vec(actual_ctx)
                    X_cf = eq._extract_parent_vec(cf_ctx)
                    draws = np.zeros(self.n_posterior_draws, dtype=np.float64)
                    for m in range(self.n_posterior_draws):
                        f_act_m = float(eq.predict_member(X_act, member_idx=m)[0])
                        f_cf_m = float(eq.predict_member(X_cf, member_idx=m)[0])
                        if any_non_identifiable:
                            # Graceful fallback: shrink abducted noise toward prior N(0, ale^2)
                            u_m = 0.25 * (obs_val - f_act_m) + float(rng.normal(0.0, ale))
                        else:
                            u_m = obs_val - f_act_m
                        val_m = f_cf_m + u_m
                        if var in state_interventions:
                            sp = state_interventions[var]
                            if sp.intervention_type == "soft_shift":
                                val_m += float(sp.value)
                            elif sp.intervention_type == "scale":
                                val_m *= float(sp.value)
                        draws[m] = float(np.clip(val_m, -9.5, 9.5))
                    cf_vals = draws

            cf_mean = float(np.mean(cf_vals))
            cf_s = float(np.std(cf_vals))
            cf_outcome[var] = cf_mean
            cf_std[var] = cf_s
            outcome_delta[var] = float(cf_mean - obs_val)

        if any_non_identifiable:
            ident_status = "non_identifiable_fallback"
            warnings.append(
                "Counterfactual identifiability assumptions are violated or unverified; "
                "applied conservative epistemic fallback blending abducted noise toward the prior."
            )
        elif any_partial:
            ident_status = "partially_identifiable"
        else:
            ident_status = "identifiable"

        rew_actual: Optional[float] = None
        rew_alt: Optional[float] = None
        rew_imp: Optional[float] = None
        if reward_fn is not None:
            a_act_vec = np.array([actual_action[k] for k in scm.action_names], dtype=np.float64)
            a_cf_vec = np.array([cf_action[k] for k in scm.action_names], dtype=np.float64)
            rew_actual, _, _ = reward_fn(observed_state, a_act_vec, actual_next_state)
            rew_alt, _, _ = reward_fn(observed_state, a_cf_vec, cf_outcome)
            rew_imp = float(rew_alt - rew_actual)

        return CounterfactualResult(
            observed_context=dict(observed_state),
            actual_action=dict(actual_action),
            actual_outcome=dict(actual_next_state),
            abducted_exogenous=abducted_u,
            abduction_uncertainty=abduction_unc,
            counterfactual_interventions=list(counterfactual_interventions),
            counterfactual_outcome=cf_outcome,
            counterfactual_std=cf_std,
            outcome_delta=outcome_delta,
            counterfactual_reward_actual=rew_actual,
            counterfactual_reward_alt=rew_alt,
            reward_improvement=rew_imp,
            identifiability_status=ident_status,  # type: ignore[arg-type]
            assumptions=assumptions,
            warnings=warnings,
        )

    def evaluate_static_counterfactual(
        self,
        scm: StructuralCausalModel,
        observed_values: Dict[str, float],
        counterfactual_interventions: List[InterventionSpec],
    ) -> CounterfactualResult:
        """Execute Pearl's 6-step counterfactual workflow on a static (non-temporal) SCM."""
        if scm.is_temporal:
            raise RuntimeError("Use evaluate_transition_counterfactual() for temporal SCMs.")

        # Step 2: Abduction of exogenous noise u_v for each endogenous variable v
        abducted_u: Dict[str, float] = {}
        abduction_unc: Dict[str, float] = {}
        for node in scm.topological_order():
            if node in scm.exogenous_vars and node in observed_values:
                abducted_u[node] = float(observed_values[node])
                abduction_unc[node] = 0.0
            elif node in scm.equations and node in observed_values:
                u_hat, u_epi, _ = scm.equations[node].abduct(observed_values, observed_values[node])
                abducted_u[f"u_{node}"] = u_hat
                abduction_unc[f"u_{node}"] = u_epi

        # Step 3-4: Action & Prediction across ensemble members
        samples: List[Dict[str, float]] = []
        for m in range(self.n_posterior_draws):
            out = scm.evaluate_static(
                exogenous=abducted_u,
                interventions=counterfactual_interventions,
                member_idx=m,
            )
            samples.append(out)

        cf_outcome: Dict[str, float] = {}
        cf_std: Dict[str, float] = {}
        delta: Dict[str, float] = {}
        for node in observed_values:
            vals = np.array([s[node] for s in samples if node in s], dtype=np.float64)
            if len(vals) == 0:
                continue
            cf_outcome[node] = float(np.mean(vals))
            cf_std[node] = float(np.std(vals))
            delta[node] = float(cf_outcome[node] - observed_values[node])

        return CounterfactualResult(
            observed_context=dict(observed_values),
            actual_action={},
            actual_outcome=dict(observed_values),
            abducted_exogenous=abducted_u,
            abduction_uncertainty=abduction_unc,
            counterfactual_interventions=list(counterfactual_interventions),
            counterfactual_outcome=cf_outcome,
            counterfactual_std=cf_std,
            outcome_delta=delta,
            identifiability_status="identifiable",
            assumptions=[
                "Additive Exogenous Noise Invertibility on static SCM equations.",
                "Causal Sufficiency & Structural Invariance under counterfactual intervention.",
            ],
            warnings=[],
        )
