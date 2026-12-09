"""AdaptiveCausalPlanner (CAUSAL-PLAN): Risk-sensitive factored SCM planning with Rung-3 recovery."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from causal_plan.adaptation.updater import CausalModelUpdater
from causal_plan.causal_models.equations import BayesianLinearEquation
from causal_plan.causal_models.scm import StructuralCausalModel
from causal_plan.planning.base import BasePlanner
from causal_plan.types import (
    CausalDecisionTrace,
    InterventionSpec,
    ModelUpdateReport,
    PlanResult,
)


class AdaptiveCausalPlanner(BasePlanner):
    """CAUSAL-PLAN Adaptive Planner over a factored Structural Causal Model.

    Key scientific capabilities:
      1. Factored SCM receding-horizon planning (CEM-MPC for continuous actions;
         multi-step lookahead search for discrete actions).
      2. Structured Causal Ambiguity Sets: CVaR risk-sensitive objective evaluated across
         per-mechanism epistemic posteriors (hedging automatically concentrates on
         uncertain or newly shifted mechanisms while keeping invariant mechanisms sharp).
      3. Surprise-Triggered Rung-3 Counterfactual Recovery: when an anomaly signals a
         persistent latent disturbance, rollouts condition on abducted exogenous state
         propagated forward with persistence rho.
      4. Intrinsic Contrastive Causal Traces: extracts per-variable causal pathway
         attributions directly from SCM interventional rollouts comparing chosen vs.
         alternative actions.
    """

    def __init__(
        self,
        scm: StructuralCausalModel,
        reward_fn: Callable[[Dict[str, float], np.ndarray, Dict[str, float]], Tuple[float, float, bool]],
        action_low: np.ndarray,
        action_high: np.ndarray,
        updater: Optional[CausalModelUpdater] = None,
        is_discrete: bool = False,
        n_discrete_actions: int = 0,
        horizon: int = 5,
        n_candidates: int = 48,
        cem_iters: int = 3,
        n_posterior_particles: int = 8,
        cvar_alpha: float = 0.25,
        risk_weight: float = 0.35,
        safety_penalty: float = 2.0,
        enable_adaptation: bool = True,
        enable_counterfactual_recovery: bool = True,
        localize_updates: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__(
            state_names=scm.state_names,
            action_names=scm.action_names,
            action_low=action_low,
            action_high=action_high,
            is_discrete=is_discrete,
            n_discrete_actions=n_discrete_actions,
            horizon=horizon,
            seed=seed,
        )
        self.scm = scm
        self.reward_fn = reward_fn
        self.updater = updater
        self.n_candidates = n_candidates
        self.cem_iters = cem_iters
        self.n_posterior_particles = n_posterior_particles
        self.cvar_alpha = float(np.clip(cvar_alpha, 0.05, 1.0))
        self.risk_weight = float(np.clip(risk_weight, 0.0, 1.0))
        self.safety_penalty = safety_penalty
        self.enable_adaptation = enable_adaptation
        self.enable_counterfactual_recovery = enable_counterfactual_recovery
        self.localize_updates = localize_updates

        self._last_update_report: Optional[ModelUpdateReport] = None
        self._pending_abducted_u: Optional[Dict[str, float]] = None

    def _can_vectorize_linear(self) -> bool:
        return all(
            isinstance(self.scm.equations.get(v), BayesianLinearEquation)
            for v in self.state_names
        )

    def _pack_sparse_linear_tensors(self) -> Tuple[np.ndarray, np.ndarray]:
        """Pack sparse per-node Bayesian linear posterior samples into (P, d+m, d) and (P, d)."""
        src_names = self.state_names + self.action_names
        src_idx = {name: i for i, name in enumerate(src_names)}
        d = len(self.state_names)
        dm = len(src_names)
        n_p = self.n_posterior_particles
        W = np.zeros((n_p, dm, d), dtype=np.float64)
        B = np.zeros((n_p, d), dtype=np.float64)
        for v_i, var in enumerate(self.state_names):
            eq: BayesianLinearEquation = self.scm.equations[var]  # type: ignore[assignment]
            n_samp = len(eq._w_samples)
            for p in range(n_p):
                w_row = eq._w_samples[p % n_samp]
                B[p, v_i] = w_row[0]
                for p_idx, pname in enumerate(eq.parents):
                    W[p, src_idx[pname], v_i] = w_row[p_idx + 1]
        return W, B

    def _evaluate_batch_linear(
        self,
        state: Dict[str, float],
        action_seqs: np.ndarray,
        interventions: Optional[List[InterventionSpec]],
        abducted_exogenous: Optional[Dict[str, float]],
        exogenous_persistence: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized rollout of C action sequences across P posterior SCM members simultaneously."""
        C, H, m = action_seqs.shape
        d = len(self.state_names)
        n_p = self.n_posterior_particles
        W, B = self._pack_sparse_linear_tensors()

        s0 = np.array([state[k] for k in self.state_names], dtype=np.float64)
        S = np.broadcast_to(s0[None, None, :], (C, n_p, d)).copy()
        returns = np.zeros((C, n_p), dtype=np.float64)
        viols = np.zeros((C, n_p), dtype=np.float64)

        imap = {spec.variable: spec for spec in (interventions or [])}
        u_vec = (
            np.array([abducted_exogenous.get(f"u_{k}", 0.0) for k in self.state_names], dtype=np.float64)
            if (abducted_exogenous is not None and self.enable_counterfactual_recovery)
            else None
        )

        disc = 1.0
        for h in range(H):
            A_h = np.broadcast_to(action_seqs[:, h : h + 1, :], (C, n_p, m)).copy()
            for a_i, aname in enumerate(self.action_names):
                if aname in imap:
                    sp = imap[aname]
                    if sp.intervention_type == "hard":
                        A_h[:, :, a_i] = float(sp.value)
                    elif sp.intervention_type == "soft_shift":
                        A_h[:, :, a_i] += float(sp.value)
                    elif sp.intervention_type == "scale":
                        A_h[:, :, a_i] *= float(sp.value)

            SA = np.concatenate([S, A_h], axis=-1)
            S_nxt = np.einsum("cpd,pdv->cpv", SA, W) + B[None, :, :]
            if u_vec is not None:
                S_nxt += (exogenous_persistence ** (h + 1)) * u_vec[None, None, :]
            for v_i, vname in enumerate(self.state_names):
                if vname in imap:
                    sp = imap[vname]
                    if sp.intervention_type == "hard":
                        S_nxt[:, :, v_i] = float(sp.value)
                    elif sp.intervention_type == "soft_shift":
                        S_nxt[:, :, v_i] += float(sp.value)
                    elif sp.intervention_type == "scale":
                        S_nxt[:, :, v_i] *= float(sp.value)
            S_nxt = np.clip(S_nxt, -9.5, 9.5)

            # Evaluate reward_fn per (c, p) efficiently
            for c_i in range(C):
                a_vec = action_seqs[c_i, h]
                for p_i in range(n_p):
                    s_cur = {k: float(S[c_i, p_i, j]) for j, k in enumerate(self.state_names)}
                    s_nx = {k: float(S_nxt[c_i, p_i, j]) for j, k in enumerate(self.state_names)}
                    rew, _, vl = self.reward_fn(s_cur, a_vec, s_nx)
                    returns[c_i, p_i] += disc * rew
                    if vl:
                        viols[c_i, p_i] = 1.0
            disc *= self.discount
            S = S_nxt

        means = np.mean(returns, axis=1)
        k_tail = max(1, int(np.ceil(self.cvar_alpha * n_p)))
        sorted_r = np.sort(returns, axis=1)
        cvars = np.mean(sorted_r[:, :k_tail], axis=1)
        viol_probs = np.mean(viols, axis=1)
        scores = (1.0 - self.risk_weight) * means + self.risk_weight * cvars - self.safety_penalty * viol_probs
        mean_ends = np.mean(S, axis=1)  # (C, d)
        return scores, means, cvars, viol_probs, mean_ends

    def _evaluate_plan(
        self,
        state: Dict[str, float],
        action_seq: np.ndarray,
        interventions: Optional[List[InterventionSpec]],
        abducted_exogenous: Optional[Dict[str, float]],
        exogenous_persistence: float,
    ) -> Tuple[float, float, float, float, Dict[str, float]]:
        """Score a candidate action sequence across posterior SCM samples (structured ambiguity set)."""
        n_p = self.n_posterior_particles
        returns = np.zeros(n_p, dtype=np.float64)
        viols = np.zeros(n_p, dtype=np.float64)
        end_states: Dict[str, List[float]] = {k: [] for k in self.state_names}

        for m in range(n_p):
            curr = dict(state)
            disc = 1.0
            for h in range(len(action_seq)):
                a_vec = np.atleast_1d(action_seq[h])
                a_dict = {name: float(a_vec[i]) for i, name in enumerate(self.action_names)}
                exog_h: Optional[Dict[str, float]] = None
                if abducted_exogenous is not None and self.enable_counterfactual_recovery:
                    decay = exogenous_persistence ** (h + 1)
                    exog_h = {k: float(v * decay) for k, v in abducted_exogenous.items()}
                nxt = self.scm.predict_next_state(
                    curr,
                    a_dict,
                    exogenous=exog_h,
                    interventions=interventions,
                    member_idx=m,
                    rng=None,
                )
                rew, _, viol = self.reward_fn(curr, a_vec, nxt)
                returns[m] += disc * rew
                if viol:
                    viols[m] = 1.0
                disc *= self.discount
                curr = nxt
            for k in self.state_names:
                end_states[k].append(curr[k])

        mean_ret = float(np.mean(returns))
        k_tail = max(1, int(np.ceil(self.cvar_alpha * n_p)))
        cvar_ret = float(np.mean(np.sort(returns)[:k_tail]))
        viol_prob = float(np.mean(viols))
        score = (
            (1.0 - self.risk_weight) * mean_ret
            + self.risk_weight * cvar_ret
            - self.safety_penalty * viol_prob
        )
        mean_end = {k: float(np.mean(v)) for k, v in end_states.items()}
        return score, mean_ret, cvar_ret, viol_prob, mean_end

    def _compute_pathway_attributions(
        self,
        state: Dict[str, float],
        chosen_end: Dict[str, float],
        alt_end: Dict[str, float],
    ) -> Dict[str, float]:
        """Quantify which state variables drove the divergence between chosen and alternative plans."""
        diffs = {k: abs(chosen_end.get(k, 0.0) - alt_end.get(k, 0.0)) for k in self.state_names}
        total = sum(diffs.values())
        if total <= 1e-9:
            return {k: 0.0 for k in self.state_names}
        return {k: round(float(v / total), 4) for k, v in diffs.items()}

    def plan(
        self,
        state: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
        abducted_exogenous: Optional[Dict[str, float]] = None,
        exogenous_persistence: float = 0.0,
    ) -> PlanResult:
        t0 = time.perf_counter()
        active_abducted = abducted_exogenous if abducted_exogenous is not None else self._pending_abducted_u
        planning_mode = (
            "counterfactual_rung3"
            if (active_abducted is not None and self.enable_counterfactual_recovery)
            else "nominal_rung2"
        )

        if self.is_discrete:
            n_trials = max(4, self.n_candidates // max(1, self.n_discrete_actions))
            if self._can_vectorize_linear():
                seqs_list = []
                a0_index = []
                for a0 in range(self.n_discrete_actions):
                    for trial in range(n_trials):
                        seq = np.zeros((self.horizon, 1), dtype=np.float64)
                        seq[0, 0] = float(a0)
                        if trial == 0:
                            seq[1:, 0] = float(a0)
                        else:
                            seq[1:, 0] = self.rng.integers(0, self.n_discrete_actions, size=self.horizon - 1)
                        seqs_list.append(seq)
                        a0_index.append(a0)
                all_seqs = np.stack(seqs_list, axis=0)
                scores, means, cvars, viols, end_mat = self._evaluate_batch_linear(
                    state, all_seqs, interventions, active_abducted, exogenous_persistence
                )
                cand_results = []
                for a0 in range(self.n_discrete_actions):
                    idxs = [i for i, a in enumerate(a0_index) if a == a0]
                    best_i = max(idxs, key=lambda i: float(scores[i]))
                    end_d = {k: float(end_mat[best_i, j]) for j, k in enumerate(self.state_names)}
                    cand_results.append(
                        (a0, (float(scores[best_i]), float(means[best_i]), float(cvars[best_i]), float(viols[best_i]), end_d, all_seqs[best_i]))
                    )
            else:
                cand_results = []
                for a0 in range(self.n_discrete_actions):
                    best_for_a0 = None
                    for trial in range(n_trials):
                        seq = np.zeros((self.horizon, 1), dtype=np.float64)
                        seq[0, 0] = float(a0)
                        if trial == 0:
                            seq[1:, 0] = float(a0)
                        else:
                            seq[1:, 0] = self.rng.integers(0, self.n_discrete_actions, size=self.horizon - 1)
                        res = self._evaluate_plan(
                            state, seq, interventions, active_abducted, exogenous_persistence
                        )
                        if best_for_a0 is None or res[0] > best_for_a0[0]:
                            best_for_a0 = (*res, seq)
                    cand_results.append((a0, best_for_a0))

            cand_results.sort(key=lambda item: item[1][0], reverse=True)
            best_a0, best_pack = cand_results[0]
            alt_a0, alt_pack = cand_results[min(1, len(cand_results) - 1)]
            best_score, best_mean, best_cvar, best_viol, best_end, _ = best_pack
            alt_mean, alt_end = alt_pack[1], alt_pack[4]
            chosen = [float(best_a0)]
            alt = [float(alt_a0)]
        else:
            dim = len(self.action_names)
            mean = np.zeros((self.horizon, dim), dtype=np.float64)
            std = np.ones((self.horizon, dim), dtype=np.float64) * 0.65
            best_score = -1e18
            best_mean = 0.0
            best_cvar = 0.0
            best_viol = 0.0
            best_seq = np.zeros((self.horizon, dim), dtype=np.float64)
            best_end: Dict[str, float] = dict(state)
            alt_seq = np.zeros((self.horizon, dim), dtype=np.float64)
            alt_mean = 0.0
            alt_end: Dict[str, float] = dict(state)

            use_vec = self._can_vectorize_linear()
            for _ in range(self.cem_iters):
                samples = self.rng.normal(
                    mean[None, :, :], std[None, :, :], size=(self.n_candidates, self.horizon, dim)
                )
                samples = np.clip(samples, self.action_low, self.action_high)
                if use_vec:
                    scores, means, cvars, viols, end_mat = self._evaluate_batch_linear(
                        state, samples, interventions, active_abducted, exogenous_persistence
                    )
                    ends = [
                        {k: float(end_mat[idx, j]) for j, k in enumerate(self.state_names)}
                        for idx in range(self.n_candidates)
                    ]
                else:
                    scores = np.zeros(self.n_candidates, dtype=np.float64)
                    means = np.zeros(self.n_candidates, dtype=np.float64)
                    cvars = np.zeros(self.n_candidates, dtype=np.float64)
                    viols = np.zeros(self.n_candidates, dtype=np.float64)
                    ends = []
                    for idx in range(self.n_candidates):
                        sc, mr, cv, vp, end_s = self._evaluate_plan(
                            state, samples[idx], interventions, active_abducted, exogenous_persistence
                        )
                        scores[idx], means[idx], cvars[idx], viols[idx] = sc, mr, cv, vp
                        ends.append(end_s)

                order = np.argsort(scores)[::-1]
                n_elite = max(4, self.n_candidates // 5)
                elite = samples[order[:n_elite]]
                mean = np.mean(elite, axis=0)
                std = np.maximum(np.std(elite, axis=0), 0.08)

                if scores[order[0]] > best_score:
                    best_score = float(scores[order[0]])
                    best_mean = float(means[order[0]])
                    best_cvar = float(cvars[order[0]])
                    best_viol = float(viols[order[0]])
                    best_seq = samples[order[0]]
                    best_end = ends[int(order[0])]
                    alt_idx = int(order[min(len(order) - 1, max(1, self.n_candidates // 2))])
                    alt_seq = samples[alt_idx]
                    alt_mean = float(means[alt_idx])
                    alt_end = ends[alt_idx]

            chosen = best_seq[0].tolist()
            alt = alt_seq[0].tolist()

        # Clear one-step abducted disturbance after using it unless re-triggered
        self._pending_abducted_u = None

        pathway_attr = self._compute_pathway_attributions(state, best_end, alt_end)
        top_var = max(pathway_attr.items(), key=lambda kv: kv[1])[0] if pathway_attr else "none"
        shift_attr = (
            dict(self._last_update_report.cusum_statistics)
            if self._last_update_report is not None
            else {}
        )
        explanation = (
            f"Mode={planning_mode}: selected action {[round(x, 3) for x in chosen]} over "
            f"alternative {[round(x, 3) for x in alt]} (E[G]={best_mean:.3f} vs {alt_mean:.3f}, "
            f"CVaR={best_cvar:.3f}, P(viol)={best_viol:.2f}); primary causal pathway='{top_var}' "
            f"(attribution={pathway_attr.get(top_var, 0.0):.2f})."
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace = CausalDecisionTrace(
            chosen_action=chosen,
            alternative_action=alt,
            expected_return_chosen=best_mean,
            expected_return_alt=alt_mean,
            cvar_return_chosen=best_cvar,
            planning_mode=planning_mode,  # type: ignore[arg-type]
            causal_pathway_attributions=pathway_attr,
            active_shift_attributions=shift_attr,
            explanation_summary=explanation,
        )
        return PlanResult(
            action=chosen,
            expected_return=best_mean,
            cvar_return=best_cvar,
            safety_violation_prob=best_viol,
            planning_time_ms=elapsed_ms,
            trace=trace,
        )

    def observe_transition(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> Optional[ModelUpdateReport]:
        """Monitor causal surprise, update shifted SCM mechanisms, and arm Rung-3 recovery."""
        if not self.enable_adaptation or self.updater is None:
            return None
        a_vec = np.atleast_1d(np.asarray(action, dtype=np.float64))
        a_dict = {name: float(a_vec[i]) for i, name in enumerate(self.action_names)}
        report = self.updater.process_transition(
            self.scm,
            state=state,
            action=a_dict,
            next_state=next_state,
            localize=self.localize_updates,
        )
        self._last_update_report = report

        # If anomaly attributed to exogenous disturbance, arm abducted exogenous state for next plan
        if report.trigger_counterfactual and self.enable_counterfactual_recovery:
            ctx = {**state, **a_dict}
            abducted = {}
            for var in self.state_names:
                u_hat, _, status = self.scm.equations[var].abduct(ctx, next_state[var])
                abducted[f"u_{var}"] = u_hat if status == "identifiable" else 0.0
            self._pending_abducted_u = abducted
        return report
