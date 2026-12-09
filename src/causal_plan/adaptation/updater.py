"""Online Causal Model Updater: blame attribution, surgical O(k) parameter refit, and local graph revision."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from causal_plan.adaptation.detector import CausalSurpriseDetector
from causal_plan.causal_models.scm import StructuralCausalModel
from causal_plan.discovery.base import local_bic_score
from causal_plan.types import ModelUpdateReport


class CausalModelUpdater:
    """Updates factored SCM beliefs online when observations contradict existing mechanisms.

    Implements the CAUSAL-PLAN ICM adaptation loop:
      - Monitors per-variable causal surprise via ``CausalSurpriseDetector``.
      - Attributes discrepancies to ``nominal``, ``exogenous_disturbance``,
        ``parametric_shift``, or ``structural_shift``.
      - Performs surgical per-node updates on flagged mechanisms ONLY (preserving
        all invariant causal mechanisms untouched).
      - Runs localized parent-set BIC structure revision when post-shift residuals
        indicate an added/removed causal edge.
    """

    def __init__(
        self,
        state_names: List[str],
        action_names: List[str],
        equation_type: str = "bayesian_linear",
        prefer_gpu: bool = True,
        cardinalities: Optional[Dict[str, int]] = None,
        window_size: int = 120,
        post_shift_min_samples: int = 8,
        structural_bic_tol: float = 4.0,
        max_parents: int = 6,
        anomaly_z_threshold: float = 3.0,
        cusum_shift_threshold: float = 9.0,
    ) -> None:
        self.state_names = list(state_names)
        self.action_names = list(action_names)
        self.source_names = list(state_names) + list(action_names)
        self.equation_type = equation_type
        self.prefer_gpu = prefer_gpu
        self.cardinalities = cardinalities
        self.post_shift_min_samples = post_shift_min_samples
        self.structural_bic_tol = structural_bic_tol
        self.max_parents = max_parents

        self.detector = CausalSurpriseDetector(
            state_names=state_names,
            anomaly_z_threshold=anomaly_z_threshold,
            cusum_shift_threshold=cusum_shift_threshold,
        )
        self._buffers_ctx: Dict[str, Deque[Dict[str, float]]] = {
            k: deque(maxlen=window_size) for k in self.state_names
        }
        self._buffers_nxt: Dict[str, Deque[Dict[str, float]]] = {
            k: deque(maxlen=window_size) for k in self.state_names
        }
        self._post_shift_ctx: Dict[str, List[Dict[str, float]]] = {k: [] for k in self.state_names}
        self._post_shift_nxt: Dict[str, List[Dict[str, float]]] = {k: [] for k in self.state_names}
        self._in_shift_recovery: Dict[str, bool] = {k: False for k in self.state_names}
        self._step: int = 0

    def seed_buffers(
        self,
        transitions_ctx: List[Dict[str, float]],
        transitions_next: List[Dict[str, float]],
    ) -> None:
        """Populate initial per-node replay buffers from pre-shift warmup transitions."""
        for ctx, nxt in zip(transitions_ctx, transitions_next):
            for var in self.state_names:
                self._buffers_ctx[var].append(ctx)
                self._buffers_nxt[var].append(nxt)

    def _local_parent_revision(
        self,
        var: str,
        current_parents: List[str],
        ctxs: List[Dict[str, float]],
        nxts: List[Dict[str, float]],
    ) -> Tuple[List[str], bool]:
        """Run localized forward-backward BIC search strictly for flagged node ``var``."""
        if len(ctxs) < max(self.post_shift_min_samples + 4, 12):
            return current_parents, False

        X_all = np.array(
            [[ctx[s] for s in self.source_names] for ctx in ctxs], dtype=np.float64
        )
        y = np.array([[nxt[var]] for nxt in nxts], dtype=np.float64)
        combined = np.hstack([X_all, y])
        p = len(self.source_names)
        target_col = p

        curr_idx = [self.source_names.index(s) for s in current_parents if s in self.source_names]
        curr_bic = local_bic_score(combined, target_col, curr_idx)

        selected = list(curr_idx)
        best_bic = curr_bic
        changed = False

        # Try adding a missing causal parent
        while len(selected) < self.max_parents:
            best_add: Optional[int] = None
            best_gain = self.structural_bic_tol
            for s_idx in range(p):
                if s_idx in selected:
                    continue
                sc = local_bic_score(combined, target_col, selected + [s_idx])
                if sc - best_bic > best_gain:
                    best_gain = sc - best_bic
                    best_add = s_idx
            if best_add is None:
                break
            selected.append(best_add)
            best_bic += best_gain
            changed = True

        # Try pruning a broken/spurious parent edge (require strong BIC evidence & adequate samples)
        if len(ctxs) >= max(self.post_shift_min_samples + 10, 16):
            while len(selected) > 0:
                best_drop: Optional[int] = None
                drop_bic = best_bic
                for s_idx in selected:
                    cand = [c for c in selected if c != s_idx]
                    sc = local_bic_score(combined, target_col, cand)
                    if sc - drop_bic > self.structural_bic_tol:
                        drop_bic = sc
                        best_drop = s_idx
                if best_drop is None:
                    break
                selected.remove(best_drop)
                best_bic = drop_bic
                changed = True

        new_parents = [self.source_names[i] for i in selected]
        return new_parents, changed

    def process_transition(
        self,
        scm: StructuralCausalModel,
        state: Dict[str, float],
        action: Dict[str, float],
        next_state: Dict[str, float],
        localize: bool = True,
    ) -> ModelUpdateReport:
        """Process one observed transition and surgically update the SCM if needed."""
        self._step += 1
        ctx = {**state, **action}
        nll_map, cusum_map, anomaly_vars, shifted_vars = self.detector.observe(
            scm, state, action, next_state
        )

        # Record transition into per-node buffers
        for var in self.state_names:
            self._buffers_ctx[var].append(ctx)
            self._buffers_nxt[var].append(next_state)
            if self._in_shift_recovery[var]:
                self._post_shift_ctx[var].append(ctx)
                self._post_shift_nxt[var].append(next_state)

        flagged = sorted(set(shifted_vars))
        revised_nodes: List[str] = []
        graph_changed = False
        trigger_replan = False
        trigger_counterfactual = False
        blame = "nominal"
        details_parts: List[str] = []

        # Newly detected shift(s) -> enter recovery window & inflate localized epistemic variance
        for var in flagged:
            if not self._in_shift_recovery[var]:
                self._in_shift_recovery[var] = True
                # Seed post-shift window strictly with the current anomalous transition (avoid pre-shift mixing!)
                self._post_shift_ctx[var] = [ctx]
                self._post_shift_nxt[var] = [next_state]
                scm.equations[var].inflate_uncertainty(factor=2.5)
                trigger_replan = True
                blame = "parametric_shift"
                details_parts.append(f"Shift localized on '{var}' (CUSUM={cusum_map[var]:.2f}); epistemic variance inflated.")

        # Perform surgical updates on recovering nodes once enough post-shift samples exist
        nodes_to_update = (
            [v for v in self.state_names if self._in_shift_recovery[v]]
            if localize
            else (list(self.state_names) if any(self._in_shift_recovery.values()) else [])
        )

        for var in nodes_to_update:
            ctxs = self._post_shift_ctx[var] if self._in_shift_ctx_ready(var) else list(self._buffers_ctx[var])[-20:]
            nxts = self._post_shift_nxt[var] if self._in_shift_ctx_ready(var) else list(self._buffers_nxt[var])[-20:]
            if len(ctxs) < self.post_shift_min_samples:
                continue

            old_parents = scm.parents(var)
            new_parents, struct_changed = self._local_parent_revision(var, old_parents, ctxs, nxts)
            scm.refit_node(
                target=var,
                transitions_ctx=ctxs,
                transitions_next=nxts,
                new_parents=new_parents if struct_changed else None,
                equation_type=self.equation_type,
                prefer_gpu=self.prefer_gpu,
                cardinalities=self.cardinalities,
            )
            revised_nodes.append(var)
            trigger_replan = True
            if struct_changed:
                graph_changed = True
                blame = "structural_shift"
                details_parts.append(f"Revised parents of '{var}': {old_parents} -> {new_parents}.")
            elif blame != "structural_shift":
                blame = "parametric_shift"
                details_parts.append(f"Surgically refitted mechanism '{var}' on {len(ctxs)} post-shift transitions.")

            # Close recovery once stabilized with >= 24 post-shift samples
            if len(self._post_shift_ctx[var]) >= max(24, self.post_shift_min_samples * 3):
                self._in_shift_recovery[var] = False
                self._post_shift_ctx[var].clear()
                self._post_shift_nxt[var].clear()
                self.detector.reset_variable(var)

        # If no confirmed mechanism shift yet, but sharp single-step anomaly occurred -> Rung-3 counterfactual trigger
        if not flagged and not revised_nodes and anomaly_vars:
            blame = "exogenous_disturbance"
            trigger_counterfactual = True
            trigger_replan = True
            details_parts.append(
                f"Single-step anomaly on {anomaly_vars} below CUSUM shift threshold; triggering Rung-3 counterfactual recovery."
            )

        return ModelUpdateReport(
            step=self._step,
            per_variable_surprise=nll_map,
            cusum_statistics=cusum_map,
            flagged_variables=sorted(set(flagged + anomaly_vars)),
            blame_hypothesis=blame,  # type: ignore[arg-type]
            revised_nodes=revised_nodes,
            graph_changed=graph_changed,
            trigger_replan=trigger_replan,
            trigger_counterfactual=trigger_counterfactual,
            details=" ".join(details_parts) if details_parts else "Nominal transition consistent with SCM.",
        )

    def _in_shift_ctx_ready(self, var: str) -> bool:
        return len(self._post_shift_ctx[var]) >= self.post_shift_min_samples
