"""Deterministic synthetic SCM & causal inference benchmark dataset generators."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from causal_plan.causal_models import ExplicitFunctionEquation, StructuralCausalModel


def generate_linear_er_dag(
    n_samples: int = 500,
    d: int = 6,
    edge_prob: float = 0.35,
    noise_std: float = 0.35,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a topologically ordered linear-Gaussian Erdős–Rényi SCM dataset."""
    rng = np.random.default_rng(seed)
    nodes = [f"V{i}" for i in range(d)]
    W = np.zeros((d, d), dtype=np.float64)
    edges: List[Tuple[str, str]] = []

    for i in range(d):
        for j in range(i + 1, d):
            if rng.random() < edge_prob:
                sign = 1.0 if rng.random() < 0.5 else -1.0
                weight = sign * float(rng.uniform(0.55, 1.25))
                W[i, j] = weight
                edges.append((nodes[i], nodes[j]))

    # Guarantee at least d // 2 edges so graph is non-trivial
    if len(edges) < max(2, d // 2):
        for i in range(min(d - 1, max(2, d // 2))):
            if abs(W[i, i + 1]) < 1e-8:
                W[i, i + 1] = 0.85
                edges.append((nodes[i], nodes[i + 1]))

    X = np.zeros((n_samples, d), dtype=np.float64)
    for j in range(d):
        eps = rng.normal(0.0, noise_std, size=n_samples)
        X[:, j] = X @ W[:, j] + eps

    return {
        "name": f"linear_er_d{d}",
        "data": X,
        "nodes": nodes,
        "true_edges": sorted(set(edges)),
        "weight_matrix": W,
        "assumptions": [
            "Linear Gaussian Structural Equation Model.",
            "Causal Sufficiency (no unobserved confounders).",
            "Acyclic topological ordering V0 -> ... -> V_{d-1}.",
        ],
    }


def generate_nonlinear_anm_dag(
    n_samples: int = 500,
    noise_std: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate a 5-node nonlinear Additive Noise Model (ANM) DAG dataset."""
    rng = np.random.default_rng(seed)
    nodes = ["X0", "X1", "X2", "X3", "X4"]
    x0 = rng.normal(0.0, 1.0, size=n_samples)
    x1 = rng.normal(0.0, 1.0, size=n_samples)
    x2 = 1.2 * np.tanh(x0) - 0.9 * np.sin(x1) + rng.normal(0.0, noise_std, size=n_samples)
    x3 = 0.9 * x2 + 0.35 * (x2**2) * 0.2 + rng.normal(0.0, noise_std, size=n_samples)
    x4 = -1.1 * np.tanh(x2) + 0.85 * x3 + rng.normal(0.0, noise_std, size=n_samples)
    X = np.column_stack([x0, x1, x2, x3, x4])
    true_edges = [("X0", "X2"), ("X1", "X2"), ("X2", "X3"), ("X2", "X4"), ("X3", "X4")]
    return {
        "name": "nonlinear_anm_d5",
        "data": X,
        "nodes": nodes,
        "true_edges": true_edges,
        "assumptions": [
            "Nonlinear Additive Noise Model (ANM) with smooth tanh/sin mechanisms.",
            "Causal Sufficiency.",
        ],
    }


def generate_asia_topology_dataset(
    n_samples: int = 800,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate an 8-node binary diagnostic dataset following the Lauritzen-Spiegelhalter ASIA DAG."""
    rng = np.random.default_rng(seed)
    nodes = ["asia", "smoke", "tub", "lung", "bronc", "either", "xray", "dysp"]
    true_edges = [
        ("asia", "tub"),
        ("smoke", "lung"),
        ("smoke", "bronc"),
        ("tub", "either"),
        ("lung", "either"),
        ("either", "xray"),
        ("either", "dysp"),
        ("bronc", "dysp"),
    ]
    asia = (rng.random(n_samples) < 0.20).astype(np.float64)
    smoke = (rng.random(n_samples) < 0.50).astype(np.float64)
    tub = (rng.random(n_samples) < np.where(asia > 0.5, 0.55, 0.08)).astype(np.float64)
    lung = (rng.random(n_samples) < np.where(smoke > 0.5, 0.45, 0.05)).astype(np.float64)
    bronc = (rng.random(n_samples) < np.where(smoke > 0.5, 0.65, 0.20)).astype(np.float64)
    either = np.maximum(tub, lung)
    # Slight stochastic observation noise so conditional independence tests stay well-conditioned
    either_obs = np.where(rng.random(n_samples) < 0.96, either, 1.0 - either)
    xray = (rng.random(n_samples) < np.where(either_obs > 0.5, 0.92, 0.08)).astype(np.float64)
    p_dysp = np.where(
        (either_obs > 0.5) & (bronc > 0.5),
        0.92,
        np.where((either_obs > 0.5) | (bronc > 0.5), 0.72, 0.10),
    )
    dysp = (rng.random(n_samples) < p_dysp).astype(np.float64)
    X = np.column_stack([asia, smoke, tub, lung, bronc, either_obs, xray, dysp])
    return {
        "name": "asia_8node_discrete",
        "data": X,
        "nodes": nodes,
        "true_edges": true_edges,
        "assumptions": [
            "Discrete 8-node Bayesian network following the ASIA diagnostic DAG topology.",
            "Causal Sufficiency (all 8 nodes observed).",
        ],
    }


def build_confounded_ate_benchmark(
    true_slope: float = 0.75,
    confounder_x: float = 1.8,
    confounder_y: float = 2.2,
    mediator_effect: float = 0.4,
) -> Tuple[StructuralCausalModel, float]:
    """Construct a confounded SCM with mediator M and exact analytical ATE(T=1 vs T=0).

    U ~ N(0, 1)
    T = confounder_x * U + e_T
    M = 0.8 * T + e_M
    Y = true_slope * T + mediator_effect * M + confounder_y * U + e_Y

    Exact total causal effect (ATE for delta T = 1):
      ATE* = true_slope + 0.8 * mediator_effect
    """
    scm = StructuralCausalModel(name="confounded_ate_benchmark", is_temporal=False)
    scm.add_exogenous("U", mean=0.0, std=1.0)
    scm.add_endogenous(
        "T",
        ExplicitFunctionEquation("T", ["U"], lambda c, u: confounder_x * c["U"] + u, noise_std=0.4),
    )
    scm.add_endogenous(
        "M",
        ExplicitFunctionEquation("M", ["T"], lambda c, u: 0.8 * c["T"] + u, noise_std=0.25),
    )
    scm.add_endogenous(
        "Y",
        ExplicitFunctionEquation(
            "Y",
            ["T", "M", "U"],
            lambda c, u: true_slope * c["T"] + mediator_effect * c["M"] + confounder_y * c["U"] + u,
            noise_std=0.25,
        ),
    )
    true_ate = float(true_slope + 0.8 * mediator_effect)
    return scm, true_ate
