"""Constraint-based PC causal discovery (causal-learn backend + native Fisher-Z engine)."""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from causal_plan.discovery.base import fisher_z_pvalue, partial_correlation


PC_ASSUMPTIONS: List[str] = [
    "Causal Markov Condition: every variable is conditionally independent of its non-descendants given its parents.",
    "Causal Faithfulness: all observed conditional independencies are entailed by d-separation in the true DAG.",
    "Causal Sufficiency: no unobserved common confounders exist among measured variables.",
    "Linear-Gaussian Conditional Independence: Fisher-Z test detects conditional dependencies accurately.",
]


def _native_pc(
    data: np.ndarray,
    alpha: float = 0.05,
    max_cond_size: int = 3,
    tier_order: Optional[List[int]] = None,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], str]]:
    """Clean native PC algorithm with skeleton discovery, v-structures, and Meek R1."""
    n, d = data.shape
    adj: List[Set[int]] = [set(range(d)) - {i} for i in range(d)]
    sep_sets: Dict[Tuple[int, int], Set[int]] = {}

    # 1. Skeleton discovery via conditional independence testing
    for cond_size in range(max_cond_size + 1):
        changed = False
        for i in range(d):
            for j in list(adj[i]):
                if j <= i or j not in adj[i]:
                    continue
                neighbors = sorted(adj[i] - {j})
                if len(neighbors) < cond_size:
                    continue
                for cond in combinations(neighbors, cond_size):
                    r = partial_correlation(data, i, j, list(cond))
                    pval = fisher_z_pvalue(r, n, cond_size)
                    if pval > alpha:
                        adj[i].discard(j)
                        adj[j].discard(i)
                        sep_sets[(i, j)] = set(cond)
                        sep_sets[(j, i)] = set(cond)
                        changed = True
                        break
        if not changed and cond_size >= 1:
            break

    # 2. Edge orientation: start with undirected edges from skeleton
    directed = np.zeros((d, d), dtype=np.float64)
    edge_types: Dict[Tuple[int, int], str] = {}

    if tier_order is not None:
        # Temporal/tiered ordering directly breaks Markov equivalence across tiers
        for i in range(d):
            for j in adj[i]:
                if tier_order[i] < tier_order[j]:
                    directed[i, j] = 1.0
                    edge_types[(i, j)] = "directed"
                elif tier_order[i] == tier_order[j] and i < j:
                    directed[i, j] = 1.0
                    directed[j, i] = 1.0
                    edge_types[(i, j)] = "undirected"
    else:
        for i in range(d):
            for j in adj[i]:
                directed[i, j] = 1.0
        # Orient v-structures (colliders): i - k - j with i non-adjacent to j and k not in sep(i, j)
        for k in range(d):
            nbrs = sorted(adj[k])
            for idx_a in range(len(nbrs)):
                for idx_b in range(idx_a + 1, len(nbrs)):
                    i, j = nbrs[idx_a], nbrs[idx_b]
                    if j in adj[i]:
                        continue
                    sep = sep_sets.get((i, j), set())
                    if k not in sep:
                        directed[k, i] = 0.0
                        directed[k, j] = 0.0
        # Meek Rule R1: if i -> k and k - j (undirected) and i not adjacent to j, orient k -> j
        for _ in range(d):
            updated = False
            for k in range(d):
                for i in range(d):
                    if directed[i, k] > 0 and directed[k, i] == 0:
                        for j in range(d):
                            if (
                                j != i
                                and directed[k, j] > 0
                                and directed[j, k] > 0
                                and directed[i, j] == 0
                                and directed[j, i] == 0
                            ):
                                directed[j, k] = 0.0
                                updated = True
            if not updated:
                break

        for i in range(d):
            for j in range(d):
                if directed[i, j] > 0:
                    if directed[j, i] > 0:
                        if i < j:
                            edge_types[(i, j)] = "undirected"
                    else:
                        edge_types[(i, j)] = "directed"

    return directed, edge_types


def run_pc_discovery(
    data: np.ndarray,
    alpha: float = 0.05,
    max_cond_size: int = 3,
    tier_order: Optional[List[int]] = None,
    use_causal_learn: bool = True,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], str], List[str]]:
    """Run PC algorithm, preferring causal-learn when unconstrained and stable."""
    warnings: List[str] = []
    if use_causal_learn and tier_order is None:
        try:
            from causallearn.search.ConstraintBased.PC import pc as cl_pc

            cg = cl_pc(data, alpha=alpha, indep_test="fisherz", show_progress=False)
            gmat = cg.G.graph  # causal-learn encoding: g[j,i]=1 & g[i,j]=-1 => i -> j
            d = gmat.shape[0]
            adj = np.zeros((d, d), dtype=np.float64)
            edge_types: Dict[Tuple[int, int], str] = {}
            for i in range(d):
                for j in range(d):
                    if i == j:
                        continue
                    if gmat[j, i] == 1 and gmat[i, j] == -1:
                        adj[i, j] = 1.0
                        edge_types[(i, j)] = "directed"
                    elif gmat[i, j] == -1 and gmat[j, i] == -1:
                        adj[i, j] = 1.0
                        if i < j:
                            edge_types[(i, j)] = "undirected"
                    elif gmat[i, j] == 1 and gmat[j, i] == 1:
                        adj[i, j] = 1.0
                        if i < j:
                            edge_types[(i, j)] = "bidirected"
            return adj, edge_types, warnings
        except Exception as exc:
            warnings.append(f"causal-learn PC unavailable or failed ({exc}); used native Fisher-Z PC.")

    adj, edge_types = _native_pc(
        data, alpha=alpha, max_cond_size=max_cond_size, tier_order=tier_order
    )
    return adj, edge_types, warnings
