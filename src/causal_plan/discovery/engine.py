"""Unified CausalDiscoveryEngine with stability analysis, missing-data handling, and temporal discovery."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from causal_plan.discovery.base import handle_missing_data, local_bic_score
from causal_plan.discovery.ges import GES_ASSUMPTIONS, run_ges_discovery
from causal_plan.discovery.notears import NOTEARS_ASSUMPTIONS, run_notears_discovery
from causal_plan.discovery.pc import PC_ASSUMPTIONS, run_pc_discovery
from causal_plan.types import DiscoveryEdge, DiscoveryReport


class CausalDiscoveryEngine:
    """Unified interface for constraint-based, score-based, continuous, and temporal discovery."""

    def __init__(self, prefer_gpu: bool = True, seed: int = 42) -> None:
        self.prefer_gpu = prefer_gpu
        self.seed = seed

    def _run_single(
        self,
        data: np.ndarray,
        method: str,
        alpha: float = 0.05,
        max_parents: int = 4,
        notears_lambda1: float = 0.08,
        notears_threshold: float = 0.15,
        tier_order: Optional[List[int]] = None,
    ) -> Tuple[np.ndarray, Dict[Tuple[int, int], str], List[str], List[str]]:
        m = method.lower()
        if m == "pc":
            adj, etypes, warns = run_pc_discovery(
                data, alpha=alpha, tier_order=tier_order
            )
            return adj, etypes, list(PC_ASSUMPTIONS), warns
        if m == "ges":
            adj, etypes, warns = run_ges_discovery(
                data, max_parents=max_parents, tier_order=tier_order
            )
            return adj, etypes, list(GES_ASSUMPTIONS), warns
        if m == "notears":
            adj, etypes, warns = run_notears_discovery(
                data,
                lambda1=notears_lambda1,
                w_threshold=notears_threshold,
                tier_order=tier_order,
                prefer_gpu=self.prefer_gpu,
            )
            return adj, etypes, list(NOTEARS_ASSUMPTIONS), warns
        raise ValueError(f"Unsupported discovery method '{method}'. Choose from: pc, ges, notears.")

    def discover(
        self,
        data: np.ndarray,
        node_names: List[str],
        method: str = "notears",
        n_bootstrap: int = 0,
        min_confidence: float = 0.5,
        missing_strategy: str = "median",
        alpha: float = 0.05,
        max_parents: int = 4,
        notears_lambda1: float = 0.08,
        notears_threshold: float = 0.15,
        tier_order: Optional[List[int]] = None,
    ) -> DiscoveryReport:
        """Estimate a causal graph from observational data with optional bootstrap stability."""
        clean_data, missing_frac, warnings = handle_missing_data(data, strategy=missing_strategy)
        n, d = clean_data.shape
        if len(node_names) != d:
            raise ValueError(f"node_names length ({len(node_names)}) != data columns ({d}).")

        adj, etypes, assumptions, method_warnings = self._run_single(
            clean_data,
            method=method,
            alpha=alpha,
            max_parents=max_parents,
            notears_lambda1=notears_lambda1,
            notears_threshold=notears_threshold,
            tier_order=tier_order,
        )
        warnings.extend(method_warnings)

        stability_matrix: Optional[np.ndarray] = None
        if n_bootstrap > 0:
            rng = np.random.default_rng(self.seed)
            counts = np.zeros((d, d), dtype=np.float64)
            weight_acc = np.zeros((d, d), dtype=np.float64)
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                b_adj, _, _, _ = self._run_single(
                    clean_data[idx],
                    method=method,
                    alpha=alpha,
                    max_parents=max_parents,
                    notears_lambda1=notears_lambda1,
                    notears_threshold=notears_threshold,
                    tier_order=tier_order,
                )
                present = (np.abs(b_adj) > 1e-8).astype(np.float64)
                counts += present
                weight_acc += b_adj
            stability_matrix = counts / float(n_bootstrap)
            # Filter edges below min_confidence when bootstrapping is enabled
            adj = np.where(stability_matrix >= min_confidence, weight_acc / np.maximum(counts, 1.0), 0.0)
            assumptions.append(
                f"Bootstrap Edge Stability: {n_bootstrap} resamples with retention threshold >= {min_confidence:.2f}."
            )

        edges: List[DiscoveryEdge] = []
        for i in range(d):
            for j in range(d):
                if i == j or abs(adj[i, j]) <= 1e-8:
                    continue
                etype = etypes.get((i, j), "directed")
                if etype == "undirected" and i > j:
                    continue
                conf = float(stability_matrix[i, j]) if stability_matrix is not None else 1.0
                edges.append(
                    DiscoveryEdge(
                        source=node_names[i],
                        target=node_names[j],
                        weight=float(adj[i, j]),
                        confidence=conf,
                        edge_type=etype,  # type: ignore[arg-type]
                    )
                )

        return DiscoveryReport(
            method=method.lower(),
            nodes=list(node_names),
            edges=edges,
            adjacency_matrix=adj.tolist(),
            stability_matrix=stability_matrix.tolist() if stability_matrix is not None else None,
            missing_data_strategy=missing_strategy if missing_frac > 0 else "none",
            missing_fraction=missing_frac,
            assumptions=assumptions,
            warnings=warnings,
        )

    def discover_temporal_parents(
        self,
        X_prev: np.ndarray,
        Y_next: np.ndarray,
        source_names: List[str],
        target_names: List[str],
        max_parents: int = 4,
        n_bootstrap: int = 8,
        min_confidence: float = 0.5,
        bic_improvement_tol: float = 2.0,
    ) -> Tuple[Dict[str, List[str]], Dict[Tuple[str, str], float], DiscoveryReport]:
        """Discover sparse temporal transition parents (S_t, A_t) -> S_{t+1} via greedy BIC + bootstrap.

        Exploiting the temporal arrow t -> t+1 guarantees acyclicity across transitions and
        avoids static varsortability ambiguities.
        """
        X_clean, miss_x, warns_x = handle_missing_data(X_prev, strategy="median")
        Y_clean, miss_y, warns_y = handle_missing_data(Y_next, strategy="median")
        n, p = X_clean.shape
        q = Y_clean.shape[1]
        combined = np.hstack([X_clean, Y_clean])

        def _fit_parents_for_sample(arr: np.ndarray) -> np.ndarray:
            mat = np.zeros((p, q), dtype=np.float64)
            for t_idx in range(q):
                target_col = p + t_idx
                selected: List[int] = []
                curr_score = local_bic_score(arr, target_col, selected)
                # Forward greedy selection
                while len(selected) < max_parents:
                    best_gain = bic_improvement_tol
                    best_src: Optional[int] = None
                    for s_idx in range(p):
                        if s_idx in selected:
                            continue
                        sc = local_bic_score(arr, target_col, selected + [s_idx])
                        if sc - curr_score > best_gain:
                            best_gain = sc - curr_score
                            best_src = s_idx
                    if best_src is None:
                        break
                    selected.append(best_src)
                    curr_score += best_gain
                # Backward pruning
                while len(selected) > 0:
                    best_drop: Optional[int] = None
                    best_score = curr_score
                    for s_idx in selected:
                        cand = [c for c in selected if c != s_idx]
                        sc = local_bic_score(arr, target_col, cand)
                        if sc > best_score:
                            best_score = sc
                            best_drop = s_idx
                    if best_drop is None:
                        break
                    selected.remove(best_drop)
                    curr_score = best_score
                for s_idx in selected:
                    mat[s_idx, t_idx] = 1.0
            return mat

        rng = np.random.default_rng(self.seed)
        if n_bootstrap > 0 and n >= 12:
            acc = np.zeros((p, q), dtype=np.float64)
            for _ in range(n_bootstrap):
                idx = rng.integers(0, n, size=n)
                acc += _fit_parents_for_sample(combined[idx])
            conf_mat = acc / float(n_bootstrap)
        else:
            conf_mat = _fit_parents_for_sample(combined)

        parents_map: Dict[str, List[str]] = {t: [] for t in target_names}
        edge_conf: Dict[Tuple[str, str], float] = {}
        edges: List[DiscoveryEdge] = []

        for t_idx, t_name in enumerate(target_names):
            for s_idx, s_name in enumerate(source_names):
                conf = float(conf_mat[s_idx, t_idx])
                if conf >= min_confidence:
                    parents_map[t_name].append(s_name)
                    edge_conf[(s_name, t_name)] = conf
                    edges.append(
                        DiscoveryEdge(
                            source=s_name,
                            target=t_name,
                            weight=conf,
                            confidence=conf,
                            edge_type="directed",
                        )
                    )

        report = DiscoveryReport(
            method="temporal_bic",
            nodes=list(source_names) + [f"{t}_next" for t in target_names],
            edges=edges,
            adjacency_matrix=conf_mat.tolist(),
            stability_matrix=conf_mat.tolist(),
            missing_data_strategy="median" if (miss_x + miss_y) > 0 else "none",
            missing_fraction=float(0.5 * (miss_x + miss_y)),
            assumptions=[
                "Temporal Precedence: causes at time t strictly precede effects at time t+1 (eliminating cyclic transition ambiguity).",
                "Markovian Transition Sufficiency: observed states and actions capture direct transition parents.",
                "Local BIC Score Consistency with bootstrap edge-stability filtering.",
            ],
            warnings=warns_x + warns_y,
        )
        return parents_map, edge_conf, report

    def compare_methods(
        self,
        data: np.ndarray,
        node_names: List[str],
        methods: Tuple[str, ...] = ("pc", "ges", "notears"),
        n_bootstrap: int = 0,
    ) -> Dict[str, Any]:
        """Run and compare multiple discovery algorithms on the same dataset."""
        reports: Dict[str, DiscoveryReport] = {}
        edge_sets: Dict[str, set[Tuple[str, str]]] = {}
        for m in methods:
            rep = self.discover(data, node_names, method=m, n_bootstrap=n_bootstrap)
            reports[m] = rep
            edge_sets[m] = {(e.source, e.target) for e in rep.edges}

        all_edges = set().union(*edge_sets.values()) if edge_sets else set()
        consensus = [
            {"source": u, "target": v, "support": sum((u, v) in s for s in edge_sets.values()) / len(methods)}
            for (u, v) in sorted(all_edges)
        ]
        return {
            "reports": reports,
            "consensus_edges": consensus,
            "method_edge_counts": {m: len(s) for m, s in edge_sets.items()},
        }
