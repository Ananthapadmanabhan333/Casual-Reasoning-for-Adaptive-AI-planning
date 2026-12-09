"""Continuous NOTEARS causal discovery in PyTorch with GPU/CPU execution."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

from causal_plan.device import get_device


NOTEARS_ASSUMPTIONS: List[str] = [
    "Linear Structural Equation Model (SEM) with additive noise.",
    "Causal Sufficiency (no unobserved confounders).",
    "Equal-variance / standardized scaling caveat: continuous DAG losses are sensitive to "
    "varsortability (Seng et al., ICLR 2024); feature standardization is applied by default "
    "and results must be interpreted cautiously without interventional verification.",
]


def _enforce_dag(W: np.ndarray, threshold: float) -> np.ndarray:
    """Threshold weights and break any residual cycle by pruning weakest cycle edge."""
    W_clean = np.where(np.abs(W) >= threshold, W, 0.0)
    np.fill_diagonal(W_clean, 0.0)
    G = nx.DiGraph()
    d = W_clean.shape[0]
    G.add_nodes_from(range(d))
    for i in range(d):
        for j in range(d):
            if abs(W_clean[i, j]) > 0.0:
                G.add_edge(i, j, weight=abs(W_clean[i, j]))
    while not nx.is_directed_acyclic_graph(G):
        cycle = nx.find_cycle(G)
        weakest = min(cycle, key=lambda e: G[e[0]][e[1]]["weight"])
        G.remove_edge(*weakest)
        W_clean[weakest[0], weakest[1]] = 0.0
    return W_clean


def run_notears_discovery(
    data: np.ndarray,
    lambda1: float = 0.08,
    w_threshold: float = 0.15,
    max_outer_iter: int = 25,
    inner_steps: int = 80,
    lr: float = 0.03,
    h_tol: float = 1e-7,
    rho_max: float = 1e8,
    standardize: bool = True,
    tier_order: Optional[List[int]] = None,
    prefer_gpu: bool = True,
) -> Tuple[np.ndarray, Dict[Tuple[int, int], str], List[str]]:
    """Run augmented-Lagrangian NOTEARS (Zheng et al., NeurIPS 2018) on GPU or CPU."""
    warnings: List[str] = []
    X_np = np.asarray(data, dtype=np.float64)
    n, d = X_np.shape

    if standardize:
        mean = X_np.mean(axis=0, keepdims=True)
        std = X_np.std(axis=0, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        X_np = (X_np - mean) / std
    else:
        X_np = X_np - X_np.mean(axis=0, keepdims=True)
        warnings.append(
            "NOTEARS executed without standardization; edge orientation may reflect variance ordering (varsortability)."
        )

    device = get_device(prefer_gpu=prefer_gpu)
    X_t = torch.tensor(X_np, dtype=torch.float32, device=device)

    # Optional mask enforcing temporal/tiered acyclicity (zero out forbidden backward edges)
    mask_np = np.ones((d, d), dtype=np.float32) - np.eye(d, dtype=np.float32)
    if tier_order is not None:
        for i in range(d):
            for j in range(d):
                if tier_order[i] > tier_order[j]:
                    mask_np[i, j] = 0.0
    mask_t = torch.tensor(mask_np, dtype=torch.float32, device=device)

    W_param = torch.zeros((d, d), dtype=torch.float32, device=device, requires_grad=True)
    rho = 1.0
    alpha = 0.0
    h_prev = float("inf")

    for _ in range(max_outer_iter):
        optimizer = torch.optim.Adam([W_param], lr=lr)
        for _ in range(inner_steps):
            optimizer.zero_grad()
            W_eff = W_param * mask_t
            residual = X_t - X_t @ W_eff
            mse_loss = 0.5 / max(1, n) * torch.sum(residual**2)
            l1_loss = lambda1 * torch.sum(torch.abs(W_eff))
            h_val = torch.trace(torch.linalg.matrix_exp(W_eff * W_eff)) - float(d)
            loss = mse_loss + l1_loss + 0.5 * rho * (h_val**2) + alpha * h_val
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            W_eff = W_param * mask_t
            h_curr = float((torch.trace(torch.linalg.matrix_exp(W_eff * W_eff)) - float(d)).item())

        if h_curr <= h_tol or rho >= rho_max:
            break
        alpha += rho * h_curr
        if h_curr > 0.25 * h_prev:
            rho = min(rho * 10.0, rho_max)
        h_prev = h_curr

    W_est = (W_param.detach() * mask_t).cpu().numpy().astype(np.float64)
    W_dag = _enforce_dag(W_est, threshold=w_threshold)
    edge_types: Dict[Tuple[int, int], str] = {}
    for i in range(d):
        for j in range(d):
            if abs(W_dag[i, j]) > 0.0:
                edge_types[(i, j)] = "directed"

    return W_dag, edge_types, warnings
