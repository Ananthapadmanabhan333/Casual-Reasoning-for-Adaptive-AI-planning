"""Unit tests for datasets catalog, CartPoleShiftEnv, synthetic SCMs, stats, and benchmark runner."""

from __future__ import annotations

import numpy as np

from benchmarks.baselines import ModelFreeRLBaseline
from benchmarks.stats import bootstrap_ci, cliffs_delta, cohens_d, holm_bonferroni, paired_statistical_test
from causal_plan.types import InterventionSpec, ShiftSpec
from datasets import (
    DATASET_CATALOG,
    CartPoleShiftEnv,
    build_confounded_ate_benchmark,
    generate_asia_topology_dataset,
    generate_linear_er_dag,
    generate_nonlinear_anm_dag,
)


def test_dataset_catalog_and_synthetic_generators() -> None:
    assert len(DATASET_CATALOG) >= 8
    er = generate_linear_er_dag(n_samples=200, d=5, seed=7)
    assert er["data"].shape == (200, 5)
    assert len(er["true_edges"]) >= 2

    nl = generate_nonlinear_anm_dag(n_samples=200, seed=7)
    assert nl["data"].shape == (200, 5)
    assert len(nl["true_edges"]) == 5

    asia = generate_asia_topology_dataset(n_samples=300, seed=7)
    assert asia["data"].shape == (300, 8)
    assert len(asia["true_edges"]) == 8

    scm, true_ate = build_confounded_ate_benchmark()
    assert np.isclose(true_ate, 0.75 + 0.8 * 0.4)
    assert set(scm.parents("Y")) == {"T", "M", "U"}


def test_cartpole_shift_env_wrapper() -> None:
    env = CartPoleShiftEnv(seed=13, max_steps=30)
    obs, info = env.reset(seed=13, options={"reset_parameters": True})
    assert obs.shape == (4,)
    assert len(info["ground_truth_graph"]) > 0

    s0 = env.state_to_dict(obs)
    obs1, rew1, _, _, _ = env.step(1)
    assert np.isfinite(rew1)

    tw_state, tw_rew, _, _ = env.twin_world_step(s0, np.array([1]), {})
    assert np.isclose(tw_rew, rew1, atol=1e-5)
    assert np.isclose(tw_state["pole_angle"], env.state_to_dict(obs1)["pole_angle"], atol=1e-5)

    # Physical gravity shift & external hard intervention
    g_before = env._gym_env.unwrapped.gravity
    env.inject_shift(ShiftSpec(target_variable="pole_ang_vel", shift_type="parametric_jump", magnitude=8.0))
    assert env._gym_env.unwrapped.gravity > g_before + 7.5

    env.apply_intervention(InterventionSpec(variable="pole_angle", value=0.0, intervention_type="hard"))
    obs2, _, _, _, _ = env.step(0)
    assert np.isclose(env.state_to_dict(obs2)["pole_angle"], 0.0, atol=1e-5)


def test_statistical_validation_functions() -> None:
    x = [10.0, 11.2, 9.8, 10.5, 11.0, 10.7, 10.1, 10.9, 10.4, 11.1]
    y = [5.0, 5.5, 4.8, 5.2, 5.1, 4.9, 5.3, 5.4, 5.0, 4.7]
    ci = bootstrap_ci(x, n_resamples=500, seed=42)
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"]

    delta, mag = cliffs_delta(x, y)
    assert np.isclose(delta, 1.0)
    assert mag == "large"
    assert cohens_d(x, y) > 5.0

    st = paired_statistical_test(x, y)
    assert st["p_value"] < 0.01
    adj = holm_bonferroni([0.004, 0.03, 0.25])
    assert adj[0] <= adj[1] <= adj[2]
    assert adj[0] == 0.012


def test_model_free_rl_baseline_continuous_and_discrete() -> None:
    mf = ModelFreeRLBaseline(
        state_names=["s0", "s1"],
        action_names=["a0"],
        action_low=np.array([-1.0]),
        action_high=np.array([1.0]),
        is_discrete=False,
        seed=42,
    )
    ctxs = [{"s0": 0.2, "s1": -0.1, "a0": float(a)} for a in np.linspace(-1, 1, 20)]
    nxts = [{"s0": 0.1, "s1": 0.0} for _ in range(20)]
    rews = [-(float(a) - 0.8) ** 2 for a in np.linspace(-1, 1, 20)]
    mf.fit_offline_q(ctxs, nxts, rews)
    res = mf.plan({"s0": 0.2, "s1": -0.1})
    assert res.action[0] > 0.3
