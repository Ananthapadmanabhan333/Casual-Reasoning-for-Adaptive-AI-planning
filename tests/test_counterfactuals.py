"""Unit tests for the 6-step Counterfactual Reasoning Engine (continuous, discrete Gumbel-Max, fallback)."""

from __future__ import annotations

import numpy as np

from causal_plan.causal_models import ExplicitFunctionEquation, StructuralCausalModel
from causal_plan.counterfactuals import CounterfactualEngine
from causal_plan.environments import CausalChemEnv, CausalGridLogisticsEnv
from causal_plan.evaluation.metrics import twin_world_counterfactual_error
from causal_plan.types import InterventionSpec


def test_static_scm_counterfactual_exact_abduction() -> None:
    # X = U_x, Y = 2*X + U_y. Observe X=1.0, Y=5.0 -> abducted U_y = 3.0.
    # Counterfactual do(X=4.0) => Y_cf = 2*4.0 + 3.0 = 11.0.
    scm = StructuralCausalModel(name="static_cf", is_temporal=False)
    scm.add_endogenous("X", ExplicitFunctionEquation("X", [], lambda ctx, u: u, noise_std=1.0))
    scm.add_endogenous("Y", ExplicitFunctionEquation("Y", ["X"], lambda ctx, u: 2.0 * ctx["X"] + u, noise_std=0.5))

    cf = CounterfactualEngine(n_posterior_draws=16)
    res = cf.evaluate_static_counterfactual(
        scm=scm,
        observed_values={"X": 1.0, "Y": 5.0},
        counterfactual_interventions=[InterventionSpec(variable="X", value=4.0, intervention_type="hard")],
    )
    assert np.isclose(res.abducted_exogenous["u_Y"], 3.0, atol=1e-5)
    assert np.isclose(res.counterfactual_outcome["Y"], 11.0, atol=1e-5)
    assert np.isclose(res.outcome_delta["Y"], 6.0, atol=1e-5)
    assert res.identifiability_status == "identifiable"
    assert len(res.assumptions) >= 2


def test_continuous_temporal_counterfactual_matches_twin_world_oracle() -> None:
    env = CausalChemEnv(seed=31, max_steps=160, noise_std=0.06)
    obs, _ = env.reset(seed=31)
    rng = np.random.default_rng(31)
    ctxs, nxts = [], []
    for _ in range(160):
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

    # Execute a factual step with an extreme action, then evaluate counterfactual alternative
    obs_f, _ = env.reset(seed=99)
    s_f = env.state_to_dict(obs_f)
    a_factual = np.array([-0.8, -0.5], dtype=np.float32)
    next_obs_f, _, _, _, _ = env.step(a_factual)
    s_next_f = env.state_to_dict(next_obs_f)
    true_u = env.get_last_exogenous()

    a_alt = np.array([0.8, 0.5], dtype=np.float32)
    oracle_cf_state, _, _, _ = env.twin_world_step(s_f, a_alt, true_u)

    cf_eng = CounterfactualEngine(n_posterior_draws=24, seed=42)
    cf_res = cf_eng.evaluate_transition_counterfactual(
        scm=scm,
        observed_state=s_f,
        actual_action={"heater_cmd": float(a_factual[0]), "valve_cmd": float(a_factual[1])},
        actual_next_state=s_next_f,
        counterfactual_interventions=[
            InterventionSpec(variable="heater_cmd", value=0.8),
            InterventionSpec(variable="valve_cmd", value=0.5),
        ],
        reward_fn=env.reward_and_cost,
    )
    err = twin_world_counterfactual_error(cf_res.counterfactual_outcome, oracle_cf_state)
    assert err < 0.20
    assert cf_res.reward_improvement is not None
    assert cf_res.identifiability_status in ("identifiable", "partially_identifiable")

    # Non-identifiable fallback explicitly reports warning and conservative status
    cf_fallback = cf_eng.evaluate_transition_counterfactual(
        scm=scm,
        observed_state=s_f,
        actual_action={"heater_cmd": float(a_factual[0]), "valve_cmd": float(a_factual[1])},
        actual_next_state=s_next_f,
        counterfactual_interventions=[InterventionSpec(variable="heater_cmd", value=0.8)],
        identifiability_override="non_identifiable_fallback",
    )
    assert cf_fallback.identifiability_status == "non_identifiable_fallback"
    assert len(cf_fallback.warnings) >= 1


def test_discrete_gumbel_max_counterfactual_workflow() -> None:
    env = CausalGridLogisticsEnv(seed=21, max_steps=120)
    obs, _ = env.reset(seed=21)
    rng = np.random.default_rng(21)
    ctxs, nxts = [], []
    for _ in range(150):
        act = int(rng.integers(0, 5))
        s = env.state_to_dict(obs)
        next_obs, _, term, trunc, _ = env.step(act)
        ctxs.append({**s, "action": float(act)})
        nxts.append(env.state_to_dict(next_obs))
        obs = env.reset()[0] if (term or trunc) else next_obs

    parents_map = {k: [] for k in env.state_names}
    for src, dst in env.get_ground_truth_graph():
        parents_map[dst].append(src)
    scm = StructuralCausalModel.from_temporal_data(
        state_names=env.state_names,
        action_names=env.action_names,
        parents_map=parents_map,
        transitions_ctx=ctxs,
        transitions_next=nxts,
        equation_type="discrete_gumbel",
        cardinalities=env.CARDINALITIES,
    )

    obs0, _ = env.reset(seed=5)
    s0 = env.state_to_dict(obs0)
    obs1, _, _, _, _ = env.step(4)  # stabilize (door stays 0)
    s1 = env.state_to_dict(obs1)

    cf_eng = CounterfactualEngine(n_posterior_draws=32, seed=5)
    cf_res = cf_eng.evaluate_transition_counterfactual(
        scm=scm,
        observed_state=s0,
        actual_action={"action": 4.0},
        actual_next_state=s1,
        counterfactual_interventions=[InterventionSpec(variable="action", value=1.0)],  # toggle_switch
        reward_fn=env.reward_and_cost,
    )
    # Counterfactually toggling switch should open door_open near 1.0
    assert cf_res.counterfactual_outcome["door_open"] > 0.6
    assert any("Gumbel-Max" in a for a in cf_res.assumptions)
