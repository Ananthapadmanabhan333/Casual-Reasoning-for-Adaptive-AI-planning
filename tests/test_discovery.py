"""Unit tests for PC, GES, NOTEARS (GPU/CPU), bootstrap stability, missing data, and temporal discovery."""

from __future__ import annotations

import numpy as np

from causal_plan.discovery.engine import CausalDiscoveryEngine
from causal_plan.environments import CausalChemEnv


def _generate_chain_collider_data(n: int = 500, seed: int = 123) -> np.ndarray:
    """Ground-truth DAG: X0 -> X2, X1 -> X2, X2 -> X3 (4 variables)."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = 0.85 * x0 - 0.80 * x1 + rng.normal(0.0, 0.25, size=n)
    x3 = 0.90 * x2 + rng.normal(0.0, 0.25, size=n)
    return np.column_stack([x0, x1, x2, x3])


def test_pc_ges_notears_recover_ground_truth_structure() -> None:
    data = _generate_chain_collider_data(n=500, seed=123)
    nodes = ["X0", "X1", "X2", "X3"]
    true_skeleton = {frozenset(("X0", "X2")), frozenset(("X1", "X2")), frozenset(("X2", "X3"))}

    engine = CausalDiscoveryEngine(prefer_gpu=True, seed=42)
    comparison = engine.compare_methods(data, nodes, methods=("pc", "ges", "notears"))

    for method in ("pc", "ges", "notears"):
        rep = comparison["reports"][method]
        assert len(rep.assumptions) >= 3
        assert "NOT proven causal ground truth" in rep.provenance_statement
        est_skeleton = {frozenset((e.source, e.target)) for e in rep.edges}
        # Every method must recover at least 2 of the 3 true edges on clean linear data
        assert len(est_skeleton & true_skeleton) >= 2, f"{method} recovered only {est_skeleton}"


def test_notears_cpu_and_gpu_consistency() -> None:
    data = _generate_chain_collider_data(n=350, seed=55)
    nodes = ["X0", "X1", "X2", "X3"]
    rep_cpu = CausalDiscoveryEngine(prefer_gpu=False, seed=42).discover(data, nodes, method="notears")
    rep_gpu = CausalDiscoveryEngine(prefer_gpu=True, seed=42).discover(data, nodes, method="notears")
    edges_cpu = {(e.source, e.target) for e in rep_cpu.edges}
    edges_gpu = {(e.source, e.target) for e in rep_gpu.edges}
    assert len(edges_cpu) >= 2
    assert len(edges_gpu) >= 2
    assert len(edges_cpu & edges_gpu) >= 2


def test_missing_data_and_bootstrap_edge_stability() -> None:
    data = _generate_chain_collider_data(n=400, seed=77)
    rng = np.random.default_rng(77)
    mask = rng.random(data.shape) < 0.08
    data_missing = data.copy()
    data_missing[mask] = np.nan

    engine = CausalDiscoveryEngine(prefer_gpu=False, seed=42)
    rep = engine.discover(
        data_missing,
        ["X0", "X1", "X2", "X3"],
        method="ges",
        n_bootstrap=6,
        min_confidence=0.5,
        missing_strategy="knn",
    )
    assert rep.missing_data_strategy == "knn"
    assert 0.04 <= rep.missing_fraction <= 0.15
    assert rep.stability_matrix is not None
    assert len(rep.edges) >= 2
    assert all(0.5 <= e.confidence <= 1.0 for e in rep.edges)


def test_temporal_parent_discovery_on_causal_chem() -> None:
    env = CausalChemEnv(seed=9, max_steps=150)
    obs, _ = env.reset(seed=9)
    rng = np.random.default_rng(9)
    xs, ys = [], []
    for _ in range(150):
        act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        next_obs, _, _, trunc, _ = env.step(act)
        xs.append(np.concatenate([obs, act]))
        ys.append(next_obs)
        obs = env.reset()[0] if trunc else next_obs

    engine = CausalDiscoveryEngine(prefer_gpu=False, seed=9)
    parents_map, edge_conf, rep = engine.discover_temporal_parents(
        X_prev=np.vstack(xs),
        Y_next=np.vstack(ys),
        source_names=env.state_names + env.action_names,
        target_names=env.state_names,
        n_bootstrap=6,
        min_confidence=0.5,
    )
    assert "heater_cmd" in parents_map["temp_a"]
    assert "valve_cmd" in parents_map["level"]
    assert "temp_a" in parents_map["temp_b"]
    assert rep.method == "temporal_bic"
    assert len(edge_conf) > 0
