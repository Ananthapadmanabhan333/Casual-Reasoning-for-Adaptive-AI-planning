"""End-to-end pipeline integration tests and FastAPI endpoint tests."""

from __future__ import annotations

import numpy as np

from causal_plan.api.app import (
    DiscoverRequest,
    InterventionRequest,
    LinearEquationSpec,
    PipelineRunRequest,
    StaticCounterfactualRequest,
    app,
    counterfactual,
    discover,
    health,
    intervene,
    run_pipeline,
)
from causal_plan.environments import (
    CausalChemEnv,
    CausalGridLogisticsEnv,
    CausalMedPOMDPEnv,
)
from causal_plan.pipeline import CausalPlanPipeline
from causal_plan.types import InterventionSpec, ShiftSpec


def test_end_to_end_pipeline_continuous_with_shift_and_intervention() -> None:
    env = CausalChemEnv(seed=7, max_steps=35, noise_std=0.05)
    pipe = CausalPlanPipeline(env=env, horizon=4, n_candidates=24, cem_iters=2, seed=7)
    disc_report = pipe.initialize(warmup_steps=100, n_bootstrap=4)
    assert len(disc_report.edges) > 0

    shift = ShiftSpec(
        target_variable="temp_a",
        shift_type="actuator_fault",
        magnitude=-1.0,
        onset_step=8,
        description="Mid-episode heater inversion fault",
    )
    iv_sched = {
        15: [InterventionSpec(variable="ambient", value=0.5, intervention_type="hard")]
    }
    res_causal = pipe.run_episode(
        n_steps=28,
        scheduled_shifts=[shift],
        scheduled_interventions=iv_sched,
        use_baseline=False,
    )
    res_baseline = pipe.run_episode(
        n_steps=28,
        scheduled_shifts=[shift],
        scheduled_interventions=iv_sched,
        use_baseline=True,
    )

    assert res_causal["steps_executed"] == 28
    assert res_baseline["steps_executed"] == 28
    assert np.isfinite(res_causal["total_return"])
    assert np.isfinite(res_baseline["total_return"])
    # At least one counterfactual check must be produced along the episode
    assert any(r.counterfactual_check is not None for r in res_causal["records"])
    assert "temp_a" in res_causal["revised_nodes"] or res_causal["shift_localization"]["recall"] > 0.0


def test_end_to_end_pipeline_discrete_and_pomdp() -> None:
    grid_pipe = CausalPlanPipeline(
        env=CausalGridLogisticsEnv(seed=5, max_steps=18),
        horizon=3,
        n_candidates=15,
        seed=5,
    )
    grid_pipe.initialize(warmup_steps=80, n_bootstrap=4)
    grid_ep = grid_pipe.run_episode(n_steps=12, use_baseline=False)
    assert grid_ep["steps_executed"] >= 1
    assert np.isfinite(grid_ep["total_return"])

    med_pipe = CausalPlanPipeline(
        env=CausalMedPOMDPEnv(seed=8, max_steps=20),
        horizon=3,
        n_candidates=18,
        cem_iters=2,
        seed=8,
    )
    med_pipe.initialize(warmup_steps=80, n_bootstrap=4)
    med_ep = med_pipe.run_episode(n_steps=14, use_baseline=False, exogenous_persistence=0.85)
    assert med_ep["steps_executed"] == 14
    assert np.isfinite(med_ep["total_return"])


def test_fastapi_endpoints_end_to_end() -> None:
    # Verify OpenAPI route registration and schema generation
    schema = app.openapi()
    paths = set(schema["paths"].keys())
    assert {"/health", "/discover", "/intervene", "/counterfactual", "/pipeline/run"}.issubset(paths)

    # /health
    r_health = health()
    assert r_health["status"] == "ok"
    assert "pytorch_version" in r_health["environment"]

    # /discover
    rng = np.random.default_rng(1)
    x = rng.normal(size=120)
    y = 0.9 * x + rng.normal(scale=0.2, size=120)
    z = -0.8 * y + rng.normal(scale=0.2, size=120)
    r_disc = discover(
        DiscoverRequest(
            data=np.column_stack([x, y, z]).tolist(),
            node_names=["X", "Y", "Z"],
            method="notears",
            n_bootstrap=3,
        )
    )
    assert len(r_disc.edges) >= 1

    # /intervene (confounded SCM)
    eqs = [
        LinearEquationSpec(target="U", parents={}, intercept=0.0, noise_std=1.0),
        LinearEquationSpec(target="X", parents={"U": 2.0}, intercept=0.0, noise_std=0.25),
        LinearEquationSpec(target="Y", parents={"X": 0.5, "U": 2.5}, intercept=0.0, noise_std=0.2),
    ]
    r_int = intervene(
        InterventionRequest(equations=eqs, variable="X", value=2.0, target="Y", n_samples=1500)
    )
    assert abs(r_int["interventional_mean"] - 1.0) < 0.25
    assert r_int["confounding_divergence"] > 1.0

    # /counterfactual
    r_cf = counterfactual(
        StaticCounterfactualRequest(
            equations=[
                LinearEquationSpec(target="X", parents={}, intercept=0.0, noise_std=1.0),
                LinearEquationSpec(target="Y", parents={"X": 2.0}, intercept=0.0, noise_std=0.2),
            ],
            observed_values={"X": 1.0, "Y": 5.0},
            interventions=[InterventionSpec(variable="X", value=4.0, intervention_type="hard")],
        )
    )
    assert abs(r_cf.counterfactual_outcome["Y"] - 11.0) < 1e-4

    # /pipeline/run
    r_pipe = run_pipeline(
        PipelineRunRequest(
            environment="causal_chem",
            warmup_steps=60,
            episode_steps=15,
            horizon=3,
            scheduled_shifts=[
                ShiftSpec(
                    target_variable="temp_a",
                    shift_type="parametric_jump",
                    magnitude=1.5,
                    onset_step=6,
                )
            ],
        )
    )
    assert r_pipe["steps_executed"] == 15
    assert r_pipe["discovered_edge_count"] > 0
    assert r_pipe["last_trace"] is not None
