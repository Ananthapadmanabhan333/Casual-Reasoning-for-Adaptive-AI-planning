"""Score-based GES causal discovery (causal-learn backend + native BIC greedy search)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from causal_plan.discovery.base import local_bic_score


GES_ASSUMPTIONS: List[str] = [
    "Causal Markov Condition and Faithfulness.",
    "Causal Sufficiency (no latent confounders unless extended to FCI/RFCI).",
    "Score Consistency: local Gaussian BIC score accurately reflects conditional likelihood.",
    "Markov Equivalence: observational GES identifies a CPDAG up to score-equivalent DAGs.",
]


def _native_ges(
    data: np.ndarray,
    max_parents: int = 4,
    tier_order: Optional[List[int]] = None,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], str]]:
    """Native forward-addition + backward-deletion BIC greedy DAG search."""
    _, d = data.shape
    adj = np.zeros((d, d), dtype=np.float64)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(d))

    # Cache per-node BIC scores
    node_scores = [local_bic_score(data, j, []) for j in range(d)]

    # Forward phase: greedily add highest BIC-improving edge without creating a cycle
    while True:
        best_gain = 1e-6
        best_edge: Optional[Tuple[int, int]] = None
        for u in range(d):
            for v in range(d):
                if u == v or adj[u, v] > 0:
                    continue
                if tier_order is not None and tier_order[u] > tier_order[v]:
                    continue
                parents = list(graph.predecessors(v))
                if len(parents) >= max_parents:
                    continue
                # Fast cycle check: adding u -> v creates a cycle iff u is reachable from v
                if nx.has_path(graph, v, u):
                    continue
                new_score = local_bic_score(data, v, parents + [u])
                gain = new_score - node_scores[v]
                if gain > best_gain:
                    best_gain = gain
                    best_edge = (u, v)
        if best_edge is None:
            break
        u, v = best_edge
        adj[u, v] = 1.0
        graph.add_edge(u, v)
        node_scores[v] = local_bic_score(data, v, list(graph.predecessors(v)))

    # Backward phase: greedily remove edges that improve BIC
    while True:
        best_gain = 1e-6
        best_edge = None
        for u, v in list(graph.edges()):
            parents = [p for p in graph.predecessors(v) if p != u]
            new_score = local_bic_score(data, v, parents)
            gain = new_score - node_scores[v]
            if gain > best_gain:
                best_gain = gain
                best_edge = (u, v)
        if best_edge is None:
            break
        u, v = best_edge
        adj[u, v] = 0.0
        graph.remove_edge(u, v)
        node_scores[v] = local_bic_score(data, v, list(graph.predecessors(v)))

    edge_types = {(u, v): "directed" for u, v in graph.edges()}
    return adj, edge_types


def run_ges_discovery(
    data: np.ndarray,
    max_parents: int = 4,
    tier_order: Optional[List[int]] = None,
    use_causal_learn: bool = True,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], str], List[str]]:
    """Run GES discovery, preferring causal-learn when unconstrained."""
    warnings: List[str] = []
    if use_causal_learn and tier_order is None:
        try:
            from causallearn.search.ScoreBased.GES import ges as cl_ges

            record = cl_ges(data, score_func="local_score_BIC", maxP=max_parents)
            gmat = record["G"].graph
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
            return adj, edge_types, warnings
        except Exception as exc:
            warnings.append(f"causal-learn GES unavailable or failed ({exc}); used native BIC GES.")

    adj, edge_types = _native_ges(data, max_parents=max_parents, tier_order=tier_order)
    return adj, edge_types, warnings
