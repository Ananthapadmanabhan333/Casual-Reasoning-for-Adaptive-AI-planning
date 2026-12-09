"""Unit tests for online causal surprise detection, surgical model updating, and adaptive planning."""

from __future__ import annotations

import numpy as np

from causal_plan.adaptation import CausalModelUpdater
from causal_plan.causal_models import StructuralCausalModel
from causal_plan.environments import CausalChemEnv
from causal_plan.planning import AdaptiveCausalPlanner, MonolithicMBRLPlanner
from causal_plan.types import ShiftSpec


def _fit_initial_scm_and_buffers(env: CausalChemEnv, n_steps: int = 120, seed: int = 12):
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    ctxs, nxts = [], []
    for _ in range(n_steps):
        act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        s = env.state_to_dict(obs)
        next_obs, _, _, trunc, _ = env.step(act)
        ctxs.append({**s, "heater_cmd": float(act[0]), "valve_cmd": float(act[1])})
        nxts.append(env.state_to_dict(next_obs))
        obs = env.reset()[0] if trunc else next_obs

    parents_map = {k: [] for k in env.state_names}
    for src, dst in env.get_ground_truth_graph():
        parents_map[dst].append(src)
    scm = StructuralCausalModel.from_temporal_data(
        state_names=env.state_names,
        action_names=env.action_names,
        parents_map=parents_map,
        transitions_ctx=ctxs,
        transitions_next=nxts,
        equation_type="bayesian_linear",
    )
    return scm, ctxs, nxts


def test_sparse_shift_localization_and_surgical_scm_update() -> None:
    env = CausalChemEnv(seed=12, max_steps=150, noise_std=0.05)
    scm, ctxs, nxts = _fit_initial_scm_and_buffers(env, n_steps=120, seed=12)

    # Record untouched invariant mechanism weights before shift
    level_weights_before = scm.equations["level"].mean_w.copy()  # type: ignore[attr-defined]

    updater = CausalModelUpdater(
        state_names=env.state_names,
        action_names=env.action_names,
        post_shift_min_samples=6,
        cusum_shift_threshold=7.0,
    )
    updater.seed_buffers(ctxs, nxts)

    # Inject a strong actuator fault ONLY on temp_a (heater_gain inverted!)
    obs, _ = env.reset(seed=44)
    env.inject_shift(ShiftSpec(target_variable="temp_a", shift_type="actuator_fault", magnitude=-1.0))

    rng = np.random.default_rng(44)
    flagged_temp_a = False
    revised_temp_a = False
    for _ in range(25):
        s = env.state_to_dict(obs)
        act = rng.uniform(0.4, 1.0, size=2).astype(np.float32)
        next_obs, _, _, trunc, _ = env.step(act)
        nxt = env.state_to_dict(next_obs)
        rep = updater.process_transition(
            scm, s, {"heater_cmd": float(act[0]), "valve_cmd": float(act[1])}, nxt, localize=True
        )
        if "temp_a" in rep.flagged_variables:
            flagged_temp_a = True
        if "temp_a" in rep.revised_nodes:
            revised_temp_a = True
        obs = env.reset()[0] if trunc else next_obs

    assert flagged_temp_a, "Surprise detector failed to localize shifted variable temp_a."
    assert revised_temp_a, "Updater failed to surgically refit shifted variable temp_a."
    # Invariant node 'level' must remain untouched under localized ICM update
    level_weights_after = scm.equations["level"].mean_w  # type: ignore[attr-defined]
    assert np.allclose(level_weights_before, level_weights_after, atol=1e-9)

    # Heater coefficient in temp_a equation should now be negative (matching inverted gain)
    heater_idx = scm.equations["temp_a"].parents.index("heater_cmd") + 1
    assert scm.equations["temp_a"].mean_w[heater_idx] < 0.0  # type: ignore[attr-defined]


def test_adaptive_causal_planner_and_baseline_execution_and_trace() -> None:
    env = CausalChemEnv(seed=15, max_steps=40, noise_std=0.05)
    scm, ctxs, nxts = _fit_initial_scm_and_buffers(env, n_steps=120, seed=15)
    updater = CausalModelUpdater(state_names=env.state_names, action_names=env.action_names)
    updater.seed_buffers(ctxs, nxts)

    causal_planner = AdaptiveCausalPlanner(
        scm=scm,
        reward_fn=env.reward_and_cost,
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        updater=updater,
        horizon=4,
        n_candidates=24,
        cem_iters=2,
        seed=15,
    )
    baseline = MonolithicMBRLPlanner(
        state_names=env.state_names,
        action_names=env.action_names,
        action_low=env.action_space.low,
        action_high=env.action_space.high,
        reward_fn=env.reward_and_cost,
        horizon=4,
        n_candidates=24,
        cem_iters=2,
        seed=15,
    )
    baseline.fit_transitions(ctxs, nxts)

    obs, _ = env.reset(seed=101)
    s = env.state_to_dict(obs)

    res_causal = causal_planner.plan(s)
    res_base = baseline.plan(s)
    assert len(res_causal.action) == 2
    assert len(res_base.action) == 2
    assert res_causal.trace.planning_mode == "nominal_rung2"
    assert len(res_causal.trace.causal_pathway_attributions) == len(env.state_names)

    # Trigger Rung-3 counterfactual recovery mode explicitly with abducted exogenous disturbance
    res_cf = causal_planner.plan(
        s,
        abducted_exogenous={f"u_{k}": 0.4 if k == "pressure" else 0.0 for k in env.state_names},
        exogenous_persistence=0.9,
    )
    assert res_cf.trace.planning_mode == "counterfactual_rung3"
    assert "counterfactual_rung3" in res_cf.trace.explanation_summary


def test_structural_edge_addition_triggers_causal_graph_revision() -> None:
    env = CausalChemEnv(seed=27, max_steps=160, noise_std=0.04)
    scm, ctxs, nxts = _fit_initial_scm_and_buffers(env, n_steps=120, seed=27)
    assert "catalyst" not in scm.parents("pressure")

    updater = CausalModelUpdater(
        state_names=env.state_names,
        action_names=env.action_names,
        post_shift_min_samples=6,
        cusum_shift_threshold=7.0,
        structural_bic_tol=3.0,
    )
    updater.seed_buffers(ctxs, nxts)

    # Inject a strong new causal edge catalyst -> pressure
    obs, _ = env.reset(seed=73)
    env.inject_shift(
        ShiftSpec(
            target_variable="pressure",
            source_variable="catalyst",
            shift_type="structural_add",
            magnitude=1.4,
        )
    )
    rng = np.random.default_rng(73)
    saw_graph_change = False
    for step_idx in range(32):
        # Vary catalyst independently via external state resets/perturbations so edge is identifiable
        if step_idx % 4 == 0:
            env._state["catalyst"] = float(rng.uniform(-1.5, 2.5))
            obs = env.dict_to_state(env._state)
        s = env.state_to_dict(obs)
        act = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        next_obs, _, _, trunc, _ = env.step(act)
        nxt = env.state_to_dict(next_obs)
        rep = updater.process_transition(
            scm, s, {"heater_cmd": float(act[0]), "valve_cmd": float(act[1])}, nxt, localize=True
        )
        if rep.graph_changed:
            saw_graph_change = True
        obs = env.reset()[0] if trunc else next_obs

    assert saw_graph_change, "Updater failed to revise causal graph after structural_add shift."
    assert "catalyst" in scm.parents("pressure")
