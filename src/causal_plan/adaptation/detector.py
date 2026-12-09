"""Per-mechanism Causal Surprise Monitor (CUSUM / Page-Hinkley sequential change-point detection)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np

from causal_plan.causal_models.scm import StructuralCausalModel


class CausalSurpriseDetector:
    """Monitors per-variable negative log-predictive density to localize mechanism shifts.

    Distinguishes:
      - Nominal aleatoric fluctuations (low surprise, CUSUM near 0).
      - Single-step anomalies / persistent exogenous disturbances (high instant z-score).
      - Persistent mechanism drift or structural shifts (CUSUM statistic exceeding threshold).
    """

    def __init__(
        self,
        state_names: List[str],
        anomaly_z_threshold: float = 3.0,
        cusum_slack: float = 1.5,
        cusum_shift_threshold: float = 9.0,
        baseline_window: int = 30,
    ) -> None:
        self.state_names = list(state_names)
        self.anomaly_z_threshold = anomaly_z_threshold
        self.cusum_slack = cusum_slack
        self.cusum_shift_threshold = cusum_shift_threshold
        self.baseline_window = baseline_window

        self.cusum: Dict[str, float] = {k: 0.0 for k in self.state_names}
        self._nll_history: Dict[str, Deque[float]] = {
            k: deque(maxlen=baseline_window) for k in self.state_names
        }
        self.last_residuals: Dict[str, float] = {k: 0.0 for k in self.state_names}

    def observe(
        self,
        scm: StructuralCausalModel,
        state: Dict[str, float],
        action: Dict[str, float],
        next_state: Dict[str, float],
    ) -> Tuple[Dict[str, float], Dict[str, float], List[str], List[str]]:
        """Score a transition and return ``(nll_map, cusum_map, anomaly_vars, shifted_vars)``."""
        ctx = {**state, **action}
        nll_map: Dict[str, float] = {}
        anomaly_vars: List[str] = []
        shifted_vars: List[str] = []

        for var in self.state_names:
            eq = scm.equations[var]
            obs_val = float(next_state[var])
            mean, ale, epi = eq.predict_single(ctx)
            total_std = float(np.sqrt(max(ale**2 + epi**2, 1e-6)))
            resid = obs_val - mean
            z_score = abs(resid) / total_std
            self.last_residuals[var] = float(resid)

            nll = float(min(eq.nll(ctx, obs_val), 50.0))
            nll_map[var] = nll

            hist = self._nll_history[var]
            baseline_nll = float(np.median(hist)) if len(hist) >= 5 else 1.5
            excess = max(0.0, (nll - baseline_nll) - self.cusum_slack)
            # Decay CUSUM gently when observations match the model cleanly
            if nll <= baseline_nll + 0.5 * self.cusum_slack:
                self.cusum[var] = max(0.0, 0.7 * self.cusum[var])
                hist.append(nll)
            else:
                self.cusum[var] = float(self.cusum[var] + excess)
                if len(hist) < 5:
                    hist.append(nll)

            if z_score >= self.anomaly_z_threshold:
                anomaly_vars.append(var)
            if self.cusum[var] >= self.cusum_shift_threshold:
                shifted_vars.append(var)

        return nll_map, dict(self.cusum), anomaly_vars, shifted_vars

    def reset_variable(self, var: str) -> None:
        """Reset CUSUM accumulator and surprise baseline after surgical node revision."""
        self.cusum[var] = 0.0
        self._nll_history[var].clear()
