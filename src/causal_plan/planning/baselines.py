"""Non-causal and unstructured robust planning baselines for rigorous comparison."""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from causal_plan.planning.base import BasePlanner
from causal_plan.types import CausalDecisionTrace, InterventionSpec, PlanResult


class MonolithicMBRLPlanner(BasePlanner):
    """Non-causal PETS-style monolithic probabilistic ensemble MPC baseline.

    Learns an entangled multi-output transition ensemble f(s_t, a_t) -> s_{t+1}
    WITHOUT causal graph factorization or localized mechanism updates.
    """

    def __init__(
        self,
        state_names: List[str],
        action_names: List[str],
        action_low: np.ndarray,
        action_high: np.ndarray,
        reward_fn: Callable[[Dict[str, float], np.ndarray, Dict[str, float]], Tuple[float, float, bool]],
        is_discrete: bool = False,
        n_discrete_actions: int = 0,
        horizon: int = 5,
        n_candidates: int = 48,
        cem_iters: int = 3,
        n_ensemble: int = 5,
        retrain_interval: int = 0,
        window_size: int = 120,
        robust_perturbation_std: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__(
            state_names=state_names,
            action_names=action_names,
            action_low=action_low,
            action_high=action_high,
            is_discrete=is_discrete,
            n_discrete_actions=n_discrete_actions,
            horizon=horizon,
            seed=seed,
        )
        self.reward_fn = reward_fn
        self.n_candidates = n_candidates
        self.cem_iters = cem_iters
        self.n_ensemble = n_ensemble
        self.retrain_interval = retrain_interval
        self.robust_perturbation_std = robust_perturbation_std

        self._buffer_x: Deque[np.ndarray] = deque(maxlen=window_size)
        self._buffer_y: Deque[np.ndarray] = deque(maxlen=window_size)
        self._weights: List[np.ndarray] = []
        self._noise_std = np.full(len(state_names), 0.1, dtype=np.float64)
        self._step_count = 0

    def _encode_sa(self, state: Dict[str, float], action: np.ndarray) -> np.ndarray:
        s_vec = np.array([state[k] for k in self.state_names], dtype=np.float64)
        a_vec = np.atleast_1d(np.asarray(action, dtype=np.float64))
        return np.concatenate([[1.0], s_vec, a_vec])

    def fit_transitions(
        self,
        transitions_ctx: List[Dict[str, float]],
        transitions_next: List[Dict[str, float]],
    ) -> None:
        """Fit monolithic joint ridge ensemble across all state variables simultaneously."""
        self._buffer_x.clear()
        self._buffer_y.clear()
        for ctx, nxt in zip(transitions_ctx, transitions_next):
            s_vec = np.array([ctx[k] for k in self.state_names], dtype=np.float64)
            a_vec = np.array([ctx[k] for k in self.action_names], dtype=np.float64)
            self._buffer_x.append(np.concatenate([[1.0], s_vec, a_vec]))
            self._buffer_y.append(np.array([nxt[k] for k in self.state_names], dtype=np.float64))
        self._refit_ensemble()

    def _refit_ensemble(self) -> None:
        if len(self._buffer_x) < 6:
            return
        X = np.vstack(list(self._buffer_x))
        Y = np.vstack(list(self._buffer_y))
        n, k = X.shape
        reg = 0.5 * np.eye(k, dtype=np.float64)
        self._weights = []
        resids = []
        for _ in range(self.n_ensemble):
            idx = self.rng.integers(0, n, size=n)
            Xb, Yb = X[idx], Y[idx]
            W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Yb)
            self._weights.append(W)
            resids.append(Y - X @ W)
        mean_resid = np.mean(resids, axis=0)
        self._noise_std = np.maximum(np.std(mean_resid, axis=0), 1e-3)

    def _predict_next(self, state: Dict[str, float], action: np.ndarray, member_idx: int) -> Dict[str, float]:
        if not self._weights:
            return dict(state)
        phi = self._encode_sa(state, action)
        pred = phi @ self._weights[member_idx % len(self._weights)]
        if self.robust_perturbation_std > 0.0:
            # Unstructured (s,a)-rectangular perturbation across ALL variables simultaneously
            pred = pred + self.rng.normal(0.0, self.robust_perturbation_std, size=pred.shape)
        pred = np.clip(pred, -9.5, 9.5)
        return {k: float(pred[i]) for i, k in enumerate(self.state_names)}

    def _score_sequence(self, state: Dict[str, float], seq: np.ndarray) -> Tuple[float, float, float]:
        returns = np.zeros(self.n_ensemble, dtype=np.float64)
        viols = 0.0
        for m in range(self.n_ensemble):
            curr = dict(state)
            disc = 1.0
            for h in range(len(seq)):
                act = seq[h]
                nxt = self._predict_next(curr, act, member_idx=m)
                rew, _, viol = self.reward_fn(curr, act, nxt)
                returns[m] += disc * rew
                if viol:
                    viols += 1.0 / self.n_ensemble
                    break
                disc *= self.discount
                curr = nxt
        mean_ret = float(np.mean(returns))
        cvar = float(np.min(returns)) if self.robust_perturbation_std > 0 else float(np.quantile(returns, 0.2))
        score = 0.5 * mean_ret + 0.5 * cvar if self.robust_perturbation_std > 0 else mean_ret
        return score, mean_ret, float(min(1.0, viols))

    def _score_batch_continuous(
        self, state: Dict[str, float], action_seqs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized rollout of C continuous action sequences across M monolithic ensemble members."""
        C, H, m = action_seqs.shape
        d = len(self.state_names)
        n_m = len(self._weights)
        if n_m == 0:
            zeros = np.zeros(C, dtype=np.float64)
            return zeros, zeros, zeros

        W_stack = np.stack(self._weights, axis=0)  # (M, 1 + d + m, d)
        B = W_stack[:, 0, :]  # (M, d)
        W = W_stack[:, 1:, :]  # (M, d + m, d)

        s0 = np.array([state[k] for k in self.state_names], dtype=np.float64)
        S = np.broadcast_to(s0[None, None, :], (C, n_m, d)).copy()
        returns = np.zeros((C, n_m), dtype=np.float64)
        viols = np.zeros((C, n_m), dtype=np.float64)
        disc = 1.0

        for h in range(H):
            A_h = np.broadcast_to(action_seqs[:, h : h + 1, :], (C, n_m, m))
            SA = np.concatenate([S, A_h], axis=-1)
            S_nxt = np.einsum("cmd,mdv->cmv", SA, W) + B[None, :, :]
            if self.robust_perturbation_std > 0.0:
                S_nxt = S_nxt + self.rng.normal(0.0, self.robust_perturbation_std, size=S_nxt.shape)
            S_nxt = np.clip(S_nxt, -9.5, 9.5)
            for c_i in range(C):
                a_vec = action_seqs[c_i, h]
                for m_i in range(n_m):
                    s_cur = {k: float(S[c_i, m_i, j]) for j, k in enumerate(self.state_names)}
                    s_nx = {k: float(S_nxt[c_i, m_i, j]) for j, k in enumerate(self.state_names)}
                    rew, _, vl = self.reward_fn(s_cur, a_vec, s_nx)
                    returns[c_i, m_i] += disc * rew
                    if vl:
                        viols[c_i, m_i] = 1.0
            disc *= self.discount
            S = S_nxt

        means = np.mean(returns, axis=1)
        cvars = (
            np.min(returns, axis=1)
            if self.robust_perturbation_std > 0.0
            else np.quantile(returns, 0.2, axis=1)
        )
        scores = 0.5 * means + 0.5 * cvars if self.robust_perturbation_std > 0.0 else means
        viol_probs = np.mean(viols, axis=1)
        return scores, means, viol_probs

    def plan(
        self,
        state: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
        abducted_exogenous: Optional[Dict[str, float]] = None,
        exogenous_persistence: float = 0.0,
    ) -> PlanResult:
        t0 = time.perf_counter()
        if self.is_discrete:
            best_score = -1e18
            second_score = -1e18
            best_act = 0
            second_act = 0
            best_mean = 0.0
            best_viol = 0.0
            for a0 in range(self.n_discrete_actions):
                seq = np.full((self.horizon, 1), float(a0), dtype=np.float64)
                sc, mr, vp = self._score_sequence(state, seq)
                if sc > best_score:
                    second_score, second_act = best_score, best_act
                    best_score, best_act, best_mean, best_viol = sc, a0, mr, vp
                elif sc > second_score:
                    second_score, second_act = sc, a0
            chosen = [float(best_act)]
            alt = [float(second_act)]
        else:
            dim = len(self.action_names)
            mean = np.zeros((self.horizon, dim), dtype=np.float64)
            std = np.ones((self.horizon, dim), dtype=np.float64) * 0.6
            best_seq = np.zeros((self.horizon, dim), dtype=np.float64)
            second_seq = np.zeros((self.horizon, dim), dtype=np.float64)
            best_score, second_score, best_mean, best_viol = -1e18, -1e18, 0.0, 0.0

            for _ in range(self.cem_iters):
                samples = self.rng.normal(mean[None, :, :], std[None, :, :], size=(self.n_candidates, self.horizon, dim))
                samples = np.clip(samples, self.action_low, self.action_high)
                scores, means, viols = self._score_batch_continuous(state, samples)
                order = np.argsort(scores)[::-1]
                elite = samples[order[: max(4, self.n_candidates // 5)]]
                mean = np.mean(elite, axis=0)
                std = np.maximum(np.std(elite, axis=0), 0.08)
                if scores[order[0]] > best_score:
                    best_score = float(scores[order[0]])
                    best_mean = float(means[order[0]])
                    best_viol = float(viols[order[0]])
                    best_seq = samples[order[0]]
                    second_idx = order[min(len(order) - 1, max(1, self.n_candidates // 2))]
                    second_score = float(scores[second_idx])
                    second_seq = samples[second_idx]
            chosen = best_seq[0].tolist()
            alt = second_seq[0].tolist()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace = CausalDecisionTrace(
            chosen_action=chosen,
            alternative_action=alt,
            expected_return_chosen=best_mean,
            expected_return_alt=second_score,
            cvar_return_chosen=best_score,
            planning_mode="nominal_rung2",
            explanation_summary=(
                "Monolithic MBRL baseline (no causal factorization or mechanism-level shift attribution)."
            ),
        )
        return PlanResult(
            action=chosen,
            expected_return=best_mean,
            cvar_return=best_score,
            safety_violation_prob=best_viol,
            planning_time_ms=elapsed_ms,
            trace=trace,
        )

    def observe_transition(
        self,
        state: Dict[str, float],
        action: np.ndarray,
        next_state: Dict[str, float],
    ) -> None:
        self._step_count += 1
        self._buffer_x.append(self._encode_sa(state, action))
        self._buffer_y.append(np.array([next_state[k] for k in self.state_names], dtype=np.float64))
        if self.retrain_interval > 0 and (self._step_count % self.retrain_interval == 0):
            self._refit_ensemble()
        return None
