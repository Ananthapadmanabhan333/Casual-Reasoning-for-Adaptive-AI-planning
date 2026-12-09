"""Unit tests for device inspection and modular Gymnasium causal simulation environments."""

from __future__ import annotations

import numpy as np

from causal_plan.device import get_device, inspect_environment
from causal_plan.environments import (
    CausalChemEnv,
    CausalGridLogisticsEnv,
    CausalMedPOMDPEnv,
)
from causal_plan.types import InterventionSpec, ShiftSpec


def test_environment_inspection_and_gpu_cpu_fallback() -> None:
    report = inspect_environment(".")
    assert "python_version" in report
    assert "pytorch_version" in report
    assert report["storage_free_gb"] > 0
    assert str(get_device(prefer_gpu=False)) == "cpu"
    dev = get_device(prefer_gpu=True)
    assert dev.type in ("cuda", "cpu")


def test_causal_chem_env_transitions_interventions_shifts_and_twin_world() -> None:
    env = CausalChemEnv(seed=7, max_steps=30, exogenous_persistence=0.8)
    obs, info = env.reset(seed=7)
    assert env.observation_space.contains(obs)
    assert len(info["ground_truth_graph"]) > 0

    state0 = env.state_to_dict(obs)
    action = np.array([0.6, -0.2], dtype=np.float32)
    obs1, rew1, term, trunc, info1 = env.step(action)
    assert env.observation_space.contains(obs1)
    assert not term and not trunc
    assert np.isfinite(rew1)

    # Exact twin-world reproducibility under logged exogenous noise u*
    exog = env.get_last_exogenous()
    tw_state, tw_rew, _, _ = env.twin_world_step(state0, action, exog)
    obs1_dict = env.state_to_dict(obs1)
    for k in env.state_names:
        assert np.isclose(tw_state[k], obs1_dict[k], atol=1e-5)
    assert np.isclose(tw_rew, rew1, atol=1e-5)

    # External hard do-intervention clamps variable directly
    env.apply_intervention(InterventionSpec(variable="temp_a", value=3.5, intervention_type="hard"))
    obs2, _, _, _, _ = env.step(np.array([-1.0, 0.0], dtype=np.float32))
    assert np.isclose(env.state_to_dict(obs2)["temp_a"], 3.5, atol=1e-5)
    env.clear_interventions()

    # Structural shift adds new edge (catalyst -> pressure)
    edges_before = set(env.get_ground_truth_graph())
    assert ("catalyst", "pressure") not in edges_before
    env.inject_shift(
        ShiftSpec(
            target_variable="pressure",
            source_variable="catalyst",
            shift_type="structural_add",
            magnitude=0.8,
        )
    )
    edges_after = set(env.get_ground_truth_graph())
    assert ("catalyst", "pressure") in edges_after
    assert "pressure" in env.get_shifted_variables()


def test_causal_grid_env_gumbel_max_and_structural_fault() -> None:
    env = CausalGridLogisticsEnv(seed=11, max_steps=20)
    obs, _ = env.reset(seed=11)
    assert env.observation_space.contains(obs)
    state0 = env.state_to_dict(obs)

    obs1, rew, _, _, info = env.step(1)  # toggle_switch
    assert env.observation_space.contains(obs1)
    assert np.isfinite(rew)
    tw_next, tw_rew, _, _ = env.twin_world_step(
        state0, np.array([1]), info["gumbel_vectors"]
    )
    assert tw_next == env.state_to_dict(obs1)
    assert np.isclose(tw_rew, rew, atol=1e-6)

    # Actuator fault breaks switch -> door_open edge
    assert ("action", "door_open") in env.get_ground_truth_graph()
    env.inject_shift(ShiftSpec(target_variable="door_open", shift_type="actuator_fault", magnitude=0.0))
    assert ("action", "door_open") not in env.get_ground_truth_graph()


def test_causal_med_pomdp_env_confounded_dynamics() -> None:
    env = CausalMedPOMDPEnv(seed=19, max_steps=15, confounder_persistence=0.9)
    obs, _ = env.reset(seed=19)
    assert env.observation_space.contains(obs)
    state0 = env.state_to_dict(obs)
    obs1, rew, _, _, _ = env.step(np.array([0.7], dtype=np.float32))
    assert env.observation_space.contains(obs1)
    exog = env.get_last_exogenous()
    assert "latent_frailty" in exog
    tw_state, tw_rew, _, _ = env.twin_world_step(state0, np.array([0.7]), exog)
    assert np.isclose(tw_rew, rew, atol=1e-5)
    assert np.isclose(tw_state["vital_stability"], env.state_to_dict(obs1)["vital_stability"], atol=1e-5)
