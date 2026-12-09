"""Integration tests for all expanded CAUSAL-PLAN Interactive Research Platform API endpoints."""

from __future__ import annotations

from causal_plan.api.app import (
    DiscoverRequest,
    EnvironmentCounterfactualRequest,
    InterventionRequest,
    LinearEquationSpec,
    PipelineRunRequest,
    ScmInspectRequest,
    app,
    counterfactual_environment,
    counterfactual_presets,
    discovery_presets,
    experiments_ablations,
    experiments_discovery,
    experiments_history,
    experiments_manifest,
    experiments_sensitivity,
    experiments_summary,
    get_doc,
    health,
    inspect_scm,
    intervene,
    list_docs,
    run_discovery_lab,
    run_pipeline,
    scm_presets,
)
from causal_plan.types import ShiftSpec


def test_platform_api_openapi_and_health() -> None:
    schema = app.openapi()
    paths = set(schema["paths"].keys())
    expected = {
        "/api/health",
        "/api/discovery/presets",
        "/api/discovery/run",
        "/api/scm/presets",
        "/api/scm/inspect",
        "/api/scm/intervene",
        "/api/counterfactual/presets",
        "/api/counterfactual/environment",
        "/api/planning/run",
        "/api/experiments/summary",
        "/api/experiments/ablations",
        "/api/experiments/discovery",
        "/api/experiments/sensitivity",
        "/api/experiments/history",
        "/api/docs",
        "/api/docs/{slug}",
    }
    assert expected.issubset(paths)

    h = health()
    assert h["status"] == "ok"
    assert h["docs_count"] >= 10
    assert h["artifacts_available"]["main_benchmarks_summary.json"] is True


def test_discovery_presets_and_csv_upload() -> None:
    assert len(discovery_presets()) == 4
    res_preset = run_discovery_lab(DiscoverRequest(preset="linear_er_d6", method="ges", n_bootstrap=3))
    assert res_preset["data_origin"] == "simulated_interactive"
    assert res_preset["ground_truth_metrics"] is not None
    assert res_preset["ground_truth_metrics"]["f1"] > 0.4

    csv_text = "A,B,C\n" + "\n".join(
        f"{i * 0.1:.2f},{i * 0.2 + (i % 3) * 0.05:.3f},{i * 0.4 - (i % 2) * 0.04:.3f}"
        for i in range(1, 65)
    )
    res_csv = run_discovery_lab(DiscoverRequest(csv_text=csv_text, method="pc", n_bootstrap=0))
    assert res_csv["dataset"] == "uploaded_csv"
    assert res_csv["n_samples"] == 64


def test_scm_inspect_and_mutilated_intervention() -> None:
    presets = scm_presets()
    assert len(presets) >= 3
    eqs = [LinearEquationSpec(**e) for e in presets[0]["equations"]]
    ins = inspect_scm(ScmInspectRequest(equations=eqs, n_samples=500))
    assert ins["topological_order"][0] == "U"
    assert len(ins["edges"]) >= 4

    iv = intervene(
        InterventionRequest(
            equations=eqs, variable="T", value=1.5, target="Y", intervention_type="hard", n_samples=1200
        )
    )
    assert ["U", "T"] in iv["mutilated_edges"]
    assert abs(iv["confounding_divergence"]) > 0.8
    assert len(iv["obs_histogram"]) == 16
    assert len(iv["int_histogram"]) == 16


def test_environment_counterfactuals_and_planning_comparison() -> None:
    assert len(counterfactual_presets()) == 3
    cf_chem = counterfactual_environment(
        EnvironmentCounterfactualRequest(
            scenario="chem_overpressure_anomaly",
            alternative_actions={"heater_cmd": -0.7, "valve_cmd": 0.9},
        )
    )
    assert cf_chem["twin_world_mae"] < 0.25
    assert cf_chem["result"]["identifiability_status"] in ("identifiable", "partially_identifiable")

    cf_grid = counterfactual_environment(
        EnvironmentCounterfactualRequest(
            scenario="grid_door_gumbel",
            alternative_actions={"action": 1.0},
        )
    )
    assert cf_grid["result"]["counterfactual_outcome"]["door_open"] > 0.5

    plan = run_pipeline(
        PipelineRunRequest(
            environment="causal_chem",
            warmup_steps=60,
            episode_steps=16,
            horizon=3,
            scheduled_shifts=[
                ShiftSpec(target_variable="temp_a", shift_type="actuator_fault", magnitude=-1.0, onset_step=6)
            ],
            compare_baseline=True,
            seed=42,
        )
    )
    assert plan["causal_run"]["steps_executed"] == 16
    assert plan["baseline_run"] is not None
    assert len(plan["causal_run"]["trajectory"]) == 16


def test_empirical_experiments_and_docs_endpoints() -> None:
    s = experiments_summary()
    assert s["data_origin"] == "empirical_10seed_benchmark"
    assert "B1_sparse_shift_chem" in s["summary"]

    a = experiments_ablations()
    assert a["data_origin"] == "empirical_10seed_ablation"
    assert "D_changing_causal_graph" in a["summary"]

    d = experiments_discovery()
    assert len(d["discovery"]) > 0
    assert len(d["interventions"]) > 0

    se = experiments_sensitivity()
    assert len(se["rows"]) > 0

    man = experiments_manifest()
    assert "hardware" in man and "dataset_catalog" in man

    hist = experiments_history()
    assert isinstance(hist["runs"], list)

    docs = list_docs()
    slugs = {item["slug"] for item in docs["documents"]}
    assert "research_proposal" in slugs
    assert "evaluation_results" in slugs
    doc_body = get_doc("evaluation_results")
    assert "CAUSAL-PLAN" in doc_body["content"]
