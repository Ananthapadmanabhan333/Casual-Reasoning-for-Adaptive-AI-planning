"""FastAPI backend for the CAUSAL-PLAN Interactive Causal AI Research Platform."""

from __future__ import annotations

import csv
import io
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from causal_plan.causal_models.equations import ExplicitFunctionEquation
from causal_plan.causal_models.scm import StructuralCausalModel
from causal_plan.counterfactuals.engine import CounterfactualEngine
from causal_plan.device import inspect_environment
from causal_plan.discovery.engine import CausalDiscoveryEngine
from causal_plan.environments import (
    CausalChemEnv,
    CausalGridLogisticsEnv,
    CausalMedPOMDPEnv,
)
from causal_plan.evaluation.metrics import edge_f1_score, structural_hamming_distance
from causal_plan.interventions.engine import InterventionEngine
from causal_plan.pipeline import CausalPlanPipeline
from causal_plan.types import CounterfactualResult, DiscoveryReport, InterventionSpec, ShiftSpec
from datasets.cartpole_shift import CartPoleShiftEnv
from datasets.synthetic_scms import (
    generate_asia_topology_dataset,
    generate_linear_er_dag,
    generate_nonlinear_anm_dag,
)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DOCS_DIR = os.path.join(REPO_ROOT, "docs")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
HISTORY_PATH = os.path.join(RESULTS_DIR, "platform_history.json")

app = FastAPI(
    title="CAUSAL-PLAN Research Platform API",
    version="0.2.0",
    description=(
        "Backend API connecting the CAUSAL-PLAN Interactive Research Platform directly to "
        "real causal discovery, SCM, intervention, counterfactual, adaptive planning, and "
        "empirical benchmark artifacts."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Pydantic Schemas
# ============================================================================


class DiscoverRequest(BaseModel):
    data: Optional[List[List[float]]] = None
    node_names: Optional[List[str]] = None
    csv_text: Optional[str] = None
    preset: Optional[Literal["linear_er_d6", "nonlinear_anm_d5", "asia_8node_discrete", "causal_chem_rollout"]] = None
    method: Literal["pc", "ges", "notears"] = "pc"
    n_bootstrap: int = Field(default=0, ge=0, le=30)
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    missing_strategy: Literal["median", "mean", "knn", "complete_case"] = "median"
    seed: int = 42


class LinearEquationSpec(BaseModel):
    target: str
    parents: Dict[str, float] = Field(default_factory=dict)
    intercept: float = 0.0
    noise_std: float = Field(default=0.15, ge=0.001, le=5.0)


class ScmInspectRequest(BaseModel):
    equations: List[LinearEquationSpec]
    n_samples: int = Field(default=800, ge=100, le=5000)
    seed: int = 42


class InterventionRequest(BaseModel):
    equations: List[LinearEquationSpec]
    variable: str
    value: float
    target: str
    intervention_type: Literal["hard", "soft_shift", "scale"] = "hard"
    n_samples: int = Field(default=1500, ge=100, le=10000)
    seed: int = 42


class StaticCounterfactualRequest(BaseModel):
    equations: List[LinearEquationSpec]
    observed_values: Dict[str, float]
    interventions: List[InterventionSpec]
    identifiability_override: Optional[Literal["identifiable", "partially_identifiable", "non_identifiable_fallback"]] = None


class EnvironmentCounterfactualRequest(BaseModel):
    scenario: Literal["chem_overpressure_anomaly", "grid_door_gumbel"] = "chem_overpressure_anomaly"
    alternative_actions: Dict[str, float]
    identifiability_override: Optional[Literal["identifiable", "partially_identifiable", "non_identifiable_fallback"]] = None
    seed: int = 42


class PipelineRunRequest(BaseModel):
    environment: Literal["causal_chem", "cartpole_shift", "causal_grid", "causal_med"] = "causal_chem"
    warmup_steps: int = Field(default=90, ge=30, le=300)
    episode_steps: int = Field(default=28, ge=8, le=80)
    horizon: int = Field(default=4, ge=1, le=10)
    scheduled_shifts: List[ShiftSpec] = Field(default_factory=list)
    scheduled_interventions: Dict[str, List[InterventionSpec]] = Field(default_factory=dict)
    use_baseline: bool = False
    compare_baseline: bool = True
    exogenous_persistence: float = Field(default=0.0, ge=0.0, le=0.95)
    seed: int = 42


# ============================================================================
# Helpers: History, Presets, Linear SCM Builder
# ============================================================================


def _append_history(entry: Dict[str, Any]) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    history: List[Dict[str, Any]] = []
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = []
    history.insert(0, entry)
    history = history[:50]
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def _read_json_artifact(filename: str) -> Dict[str, Any]:
    path = os.path.join(RESULTS_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(
            status_code=404,
            detail=f"Artifact '{filename}' not found. Run scripts/run_experiments.py or scripts/run_ablations.py first.",
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_linear_scm(eq_specs: List[LinearEquationSpec]) -> StructuralCausalModel:
    scm = StructuralCausalModel(name="interactive_linear_scm", is_temporal=False)
    for spec in eq_specs:
        parents = list(spec.parents.keys())
        weights = dict(spec.parents)
        intercept = float(spec.intercept)

        def _make_fn(w: Dict[str, float], b: float):
            def _fn(ctx: Dict[str, float], u: float) -> float:
                return float(b + sum(coef * ctx[p] for p, coef in w.items()) + u)
            return _fn

        eq = ExplicitFunctionEquation(
            target=spec.target,
            parents=parents,
            fn=_make_fn(weights, intercept),
            noise_std=spec.noise_std,
        )
        scm.add_endogenous(spec.target, eq)
    return scm


def _parse_csv_text(csv_text: str) -> tuple[np.ndarray, List[str]]:
    reader = csv.reader(io.StringIO(csv_text.strip()))
    rows = [r for r in reader if r and any(c.strip() != "" for c in r)]
    if len(rows) < 6:
        raise ValueError("CSV must contain a header row and at least 5 data rows.")
    header = [h.strip() for h in rows[0]]
    data_rows: List[List[float]] = []
    for row in rows[1:]:
        if len(row) != len(header):
            continue
        parsed = []
        for cell in row:
            c = cell.strip()
            if c == "" or c.lower() in ("nan", "na", "null", "none"):
                parsed.append(float("nan"))
            else:
                parsed.append(float(c))
        data_rows.append(parsed)
    if len(data_rows) < 5:
        raise ValueError("Insufficient valid numeric rows in uploaded CSV.")
    return np.asarray(data_rows, dtype=np.float64), header


def _make_histogram(values: np.ndarray, bins: int = 16) -> List[Dict[str, float]]:
    counts, edges = np.histogram(values, bins=bins, density=True)
    return [
        {
            "bin_center": round(float(0.5 * (edges[i] + edges[i + 1])), 4),
            "density": round(float(counts[i]), 4),
        }
        for i in range(len(counts))
    ]


# ============================================================================
# Section A: Health & System Status
# ============================================================================


@app.get("/health")
@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Return service status, GPU/PyTorch hardware diagnostics, and empirical artifact availability."""
    artifact_files = [
        "main_benchmarks_summary.json",
        "ablation_study_summary.json",
        "discovery_and_interventions.json",
        "sensitivity_analysis.json",
        "environment_manifest.json",
    ]
    artifacts = {
        fn: os.path.exists(os.path.join(RESULTS_DIR, fn)) for fn in artifact_files
    }
    doc_files = (
        sorted(fn for fn in os.listdir(DOCS_DIR) if fn.endswith(".md"))
        if os.path.exists(DOCS_DIR)
        else []
    )
    return {
        "status": "ok",
        "api_version": app.version,
        "environment": inspect_environment(REPO_ROOT),
        "artifacts_available": artifacts,
        "docs_count": len(doc_files),
    }


# ============================================================================
# Section B: Causal Discovery Lab
# ============================================================================


@app.get("/api/discovery/presets")
def discovery_presets() -> List[Dict[str, Any]]:
    return [
        {
            "id": "linear_er_d6",
            "name": "Linear Gaussian ER DAG (6 nodes)",
            "description": "Synthetic 6-variable linear-Gaussian Erdős–Rényi SCM with exact known ground-truth DAG.",
            "n_samples": 400,
            "data_origin": "simulated",
        },
        {
            "id": "nonlinear_anm_d5",
            "name": "Nonlinear Additive Noise DAG (5 nodes)",
            "description": "5-variable tanh/sin nonlinear ANM testing discovery behavior under nonlinearity.",
            "n_samples": 400,
            "data_origin": "simulated",
        },
        {
            "id": "asia_8node_discrete",
            "name": "ASIA Diagnostic Topology (8 nodes)",
            "description": "8-variable discrete diagnostic DAG inspired by the Lauritzen–Spiegelhalter ASIA network.",
            "n_samples": 600,
            "data_origin": "simulated",
        },
        {
            "id": "causal_chem_rollout",
            "name": "CausalChem-Control Observational Rollout (6 states)",
            "description": "Observational state matrix sampled from the live CausalChem-Control Gymnasium simulator.",
            "n_samples": 300,
            "data_origin": "simulated",
        },
    ]


@app.post("/discover", response_model=DiscoveryReport)
def discover(req: DiscoverRequest) -> DiscoveryReport:
    """Backward-compatible discovery endpoint returning a DiscoveryReport."""
    res = run_discovery_lab(req)
    return DiscoveryReport(**res["report"])


@app.post("/api/discovery/run")
def run_discovery_lab(req: DiscoverRequest) -> Dict[str, Any]:
    """Run PC, GES, or NOTEARS on preset, uploaded CSV, or raw matrix with stability & metrics."""
    t0 = time.perf_counter()
    try:
        true_edges: Optional[List[List[str]]] = None
        dataset_label = "custom_matrix"

        if req.csv_text:
            arr, nodes = _parse_csv_text(req.csv_text)
            dataset_label = "uploaded_csv"
        elif req.preset:
            dataset_label = req.preset
            if req.preset == "linear_er_d6":
                ds = generate_linear_er_dag(n_samples=400, d=6, edge_prob=0.35, seed=req.seed)
                arr, nodes = ds["data"], ds["nodes"]
                true_edges = [[u, v] for u, v in ds["true_edges"]]
            elif req.preset == "nonlinear_anm_d5":
                ds = generate_nonlinear_anm_dag(n_samples=400, seed=req.seed)
                arr, nodes = ds["data"], ds["nodes"]
                true_edges = [[u, v] for u, v in ds["true_edges"]]
            elif req.preset == "asia_8node_discrete":
                ds = generate_asia_topology_dataset(n_samples=600, seed=req.seed)
                arr, nodes = ds["data"], ds["nodes"]
                true_edges = [[u, v] for u, v in ds["true_edges"]]
            else:
                env = CausalChemEnv(seed=req.seed, max_steps=300)
                obs, _ = env.reset(seed=req.seed)
                rng = np.random.default_rng(req.seed)
                rows = [obs]
                for _ in range(299):
                    obs, _, _, trunc, _ = env.step(rng.uniform(-1, 1, size=2).astype(np.float32))
                    if trunc:
                        obs, _ = env.reset()
                    rows.append(obs)
                arr = np.vstack(rows).astype(np.float64)
                nodes = env.state_names
                true_edges = [
                    [u, v] for u, v in env.get_ground_truth_graph() if u in nodes and v in nodes and u != v
                ]
        elif req.data is not None and req.node_names is not None:
            arr = np.asarray(req.data, dtype=np.float64)
            nodes = list(req.node_names)
        else:
            raise ValueError("Provide either 'preset', 'csv_text', or both 'data' and 'node_names'.")

        engine = CausalDiscoveryEngine(prefer_gpu=True, seed=req.seed)
        report = engine.discover(
            data=arr,
            node_names=nodes,
            method=req.method,
            n_bootstrap=req.n_bootstrap,
            min_confidence=req.min_confidence,
            missing_strategy=req.missing_strategy,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        eval_metrics: Optional[Dict[str, Any]] = None
        if true_edges is not None:
            est = [(e.source, e.target) for e in report.edges]
            gt = [(u, v) for u, v in true_edges]
            ef1 = edge_f1_score(est, gt)
            shd = structural_hamming_distance(est, gt)
            eval_metrics = {"shd": shd, **ef1}

        _append_history(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "module": "causal_discovery",
                "data_origin": "simulated_interactive",
                "summary": f"{req.method.upper()} on {dataset_label} ({len(nodes)} nodes, {len(report.edges)} edges)",
                "runtime_ms": round(elapsed_ms, 1),
                "metrics": eval_metrics or {"edge_count": len(report.edges)},
            }
        )
        return {
            "data_origin": "simulated_interactive",
            "dataset": dataset_label,
            "n_samples": int(arr.shape[0]),
            "runtime_ms": round(elapsed_ms, 1),
            "report": report.model_dump(),
            "true_edges": true_edges,
            "ground_truth_metrics": eval_metrics,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ============================================================================
# Section C: Structural Causal Model & Interventions
# ============================================================================


@app.get("/api/scm/presets")
def scm_presets() -> List[Dict[str, Any]]:
    return [
        {
            "id": "confounded_mediator",
            "name": "Confounded Treatment–Mediator–Outcome SCM",
            "description": (
                "Confounder U drives both treatment T and outcome Y while T affects Y directly (0.75) "
                "and via mediator M (0.8 * 0.4 = 0.32). True ATE* = 1.07; naive conditioning is heavily biased."
            ),
            "default_intervention": {"variable": "T", "value": 1.5, "target": "Y"},
            "equations": [
                {"target": "U", "parents": {}, "intercept": 0.0, "noise_std": 1.0},
                {"target": "T", "parents": {"U": 1.8}, "intercept": 0.0, "noise_std": 0.35},
                {"target": "M", "parents": {"T": 0.8}, "intercept": 0.0, "noise_std": 0.25},
                {"target": "Y", "parents": {"T": 0.75, "M": 0.4, "U": 2.2}, "intercept": 0.0, "noise_std": 0.25},
            ],
        },
        {
            "id": "thermal_pressure_scm",
            "name": "Reactor Thermal–Pressure Causal Subsystem",
            "description": (
                "Static slice of CausalChem coupling ambient load, heater control, reactor temperatures, "
                "valve relief, and system pressure."
            ),
            "default_intervention": {"variable": "valve_cmd", "value": 1.0, "target": "pressure"},
            "equations": [
                {"target": "ambient", "parents": {}, "intercept": 0.2, "noise_std": 0.4},
                {"target": "heater_cmd", "parents": {"ambient": -0.5}, "intercept": 0.4, "noise_std": 0.3},
                {"target": "valve_cmd", "parents": {"ambient": 0.3}, "intercept": 0.0, "noise_std": 0.3},
                {"target": "temp_a", "parents": {"heater_cmd": 0.85, "ambient": 0.35}, "intercept": 0.2, "noise_std": 0.12},
                {"target": "temp_b", "parents": {"temp_a": 0.65, "ambient": 0.2}, "intercept": 0.1, "noise_std": 0.12},
                {"target": "pressure", "parents": {"temp_a": 0.45, "temp_b": 0.55, "valve_cmd": -0.75}, "intercept": 0.5, "noise_std": 0.15},
            ],
        },
        {
            "id": "clinical_confounded_dosage",
            "name": "Confounded Clinical Dosage & Toxicity SCM",
            "description": (
                "Unobserved frailty Z elevates inflammation, triggers higher dosage in observational data, "
                "and increases organ toxicity—creating Simpson-like confounding bias."
            ),
            "default_intervention": {"variable": "dosage", "value": 0.8, "target": "vital_stability"},
            "equations": [
                {"target": "frailty", "parents": {}, "intercept": 0.0, "noise_std": 0.8},
                {"target": "dosage", "parents": {"frailty": 0.7}, "intercept": 0.4, "noise_std": 0.2},
                {"target": "inflammation", "parents": {"frailty": 0.9, "dosage": -0.8}, "intercept": 0.8, "noise_std": 0.15},
                {"target": "organ_load", "parents": {"frailty": 0.4, "dosage": 0.65}, "intercept": 0.2, "noise_std": 0.15},
                {"target": "vital_stability", "parents": {"inflammation": -0.6, "organ_load": -0.45, "frailty": -0.35}, "intercept": 1.2, "noise_std": 0.18},
            ],
        },
    ]


@app.post("/api/scm/inspect")
def inspect_scm(req: ScmInspectRequest) -> Dict[str, Any]:
    """Build an SCM, verify acyclicity, compute dependencies and observational summary."""
    try:
        scm = _build_linear_scm(req.equations)
        samples = scm.sample_observational(n_samples=req.n_samples, seed=req.seed)
        order = scm.topological_order()
        nodes_meta = []
        for node in order:
            vals = samples[node]
            eq_spec = next((e for e in req.equations if e.target == node), None)
            nodes_meta.append(
                {
                    "name": node,
                    "parents": scm.parents(node),
                    "children": scm.children(node),
                    "ancestors": sorted(scm.ancestors(node)),
                    "descendants": sorted(scm.descendants(node)),
                    "markov_blanket": sorted(scm.markov_blanket(node)),
                    "obs_mean": round(float(np.mean(vals)), 4),
                    "obs_std": round(float(np.std(vals)), 4),
                    "equation_str": _format_equation(eq_spec) if eq_spec else f"{node} ~ Exogenous",
                }
            )
        edges = [
            {"source": u, "target": v, "weight": next((e.parents.get(u, 1.0) for e in req.equations if e.target == v), 1.0)}
            for u, v in scm.get_edges()
        ]
        return {
            "data_origin": "simulated_interactive",
            "topological_order": order,
            "nodes": nodes_meta,
            "edges": edges,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _format_equation(spec: LinearEquationSpec) -> str:
    terms = []
    if abs(spec.intercept) > 1e-6:
        terms.append(f"{spec.intercept:.2f}")
    for p, w in spec.parents.items():
        sign = "+" if (w >= 0 and terms) else ""
        terms.append(f"{sign}{w:.2f}·{p}")
    rhs = " ".join(terms) if terms else "0"
    return f"{spec.target} ← {rhs} + U (σ={spec.noise_std:.2f})"


@app.post("/intervene")
@app.post("/api/scm/intervene")
def intervene(req: InterventionRequest) -> Dict[str, Any]:
    """Compare Rung-1 conditioning P(Y|X=x) vs. Rung-2 graph-mutilated intervention P(Y|do(X=x))."""
    try:
        scm = _build_linear_scm(req.equations)
        eng = InterventionEngine(seed=req.seed)

        iv_spec = InterventionSpec(
            variable=req.variable, value=req.value, intervention_type=req.intervention_type
        )
        obs_samples = scm.sample_observational(n_samples=req.n_samples, seed=req.seed)
        int_samples = scm.sample_interventional([iv_spec], n_samples=req.n_samples, seed=req.seed + 7)

        if req.intervention_type == "hard":
            comp = eng.compare_observation_vs_intervention(
                scm=scm,
                variable=req.variable,
                value=req.value,
                target=req.target,
                n_samples=req.n_samples,
            )
            ate = eng.estimate_ate(
                scm=scm,
                treatment=req.variable,
                outcome=req.target,
                treat_val=req.value,
                control_val=0.0,
                n_samples=req.n_samples,
            )
            mutilated_edges = [[p, req.variable] for p in scm.parents(req.variable)]
        else:
            y_obs = obs_samples[req.target]
            y_int = int_samples[req.target]
            comp = {
                "observational_mean": float(np.mean(y_obs)),
                "observational_std": float(np.std(y_obs)),
                "interventional_mean": float(np.mean(y_int)),
                "interventional_std": float(np.std(y_int)),
                "confounding_divergence": float(np.mean(y_obs) - np.mean(y_int)),
            }
            ate = {
                "ate": float(np.mean(y_int) - np.mean(y_obs)),
                "standard_error": float(np.sqrt(np.var(y_int) / req.n_samples + np.var(y_obs) / req.n_samples)),
                "mean_treated": float(np.mean(y_int)),
                "mean_control": float(np.mean(y_obs)),
            }
            mutilated_edges = []

        # Per-node shift summary across all downstream variables
        node_effects = [
            {
                "node": node,
                "obs_mean": round(float(np.mean(obs_samples[node])), 4),
                "int_mean": round(float(np.mean(int_samples[node])), 4),
                "delta": round(float(np.mean(int_samples[node]) - np.mean(obs_samples[node])), 4),
            }
            for node in scm.topological_order()
        ]

        _append_history(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "module": "intervention",
                "data_origin": "simulated_interactive",
                "summary": f"do({req.variable}={req.value:.2f}, {req.intervention_type}) -> {req.target}",
                "metrics": {
                    "observational_mean": round(comp["observational_mean"], 4),
                    "interventional_mean": round(comp["interventional_mean"], 4),
                    "confounding_divergence": round(comp["confounding_divergence"], 4),
                },
            }
        )
        return {
            "data_origin": "simulated_interactive",
            "variable": req.variable,
            "value": req.value,
            "intervention_type": req.intervention_type,
            "target": req.target,
            **comp,
            "ate": ate,
            "mutilated_edges": mutilated_edges,
            "node_effects": node_effects,
            "obs_histogram": _make_histogram(obs_samples[req.target]),
            "int_histogram": _make_histogram(int_samples[req.target]),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ============================================================================
# Section D: Counterfactual Lab
# ============================================================================


@app.get("/api/counterfactual/presets")
def counterfactual_presets() -> List[Dict[str, Any]]:
    return [
        {
            "id": "static_confounded",
            "mode": "static",
            "name": "Confounded Policy Counterfactual (Static SCM)",
            "description": "Observe high treatment T=2.0 with adverse outcome Y=5.5; abduct latent confounder U & noise, then evaluate counterfactual do(T=0.0).",
            "equations": [
                {"target": "U", "parents": {}, "intercept": 0.0, "noise_std": 1.0},
                {"target": "T", "parents": {"U": 1.5}, "intercept": 0.0, "noise_std": 0.3},
                {"target": "Y", "parents": {"T": 0.8, "U": 2.0}, "intercept": 0.0, "noise_std": 0.25},
            ],
            "observed_values": {"U": 1.2, "T": 2.0, "Y": 5.5},
            "default_intervention": {"variable": "T", "value": 0.0},
        },
        {
            "id": "chem_overpressure_anomaly",
            "mode": "environment",
            "name": "CausalChem Over-Pressure Anomaly (Twin-World Verified)",
            "description": "Observe an unexpected pressure surge under heater_cmd=+0.8, valve_cmd=-0.6; abduct exogenous disturbances and evaluate counterfactual relief actions against exact twin-world oracle.",
            "actual_action": {"heater_cmd": 0.8, "valve_cmd": -0.6},
            "default_alternative": {"heater_cmd": -0.7, "valve_cmd": 0.9},
        },
        {
            "id": "grid_door_gumbel",
            "mode": "environment",
            "name": "CausalGrid Discrete Gumbel-Max Counterfactual",
            "description": "Discrete stochastic logistics transition under Gumbel-Max stability (Oberst & Sontag, ICML 2019); test counterfactual action (0=move, 1=toggle_switch, 2=load/deliver, 3=recharge, 4=stabilize).",
            "actual_action": {"action": 4.0},
            "default_alternative": {"action": 1.0},
        },
    ]


@app.post("/counterfactual", response_model=CounterfactualResult)
def counterfactual(req: StaticCounterfactualRequest) -> CounterfactualResult:
    """Backward-compatible static counterfactual endpoint."""
    try:
        scm = _build_linear_scm(req.equations)
        cf_eng = CounterfactualEngine(n_posterior_draws=20)
        res = cf_eng.evaluate_static_counterfactual(
            scm=scm,
            observed_values=req.observed_values,
            counterfactual_interventions=req.interventions,
        )
        if req.identifiability_override == "non_identifiable_fallback":
            res.identifiability_status = "non_identifiable_fallback"
            res.warnings.append(
                "Identifiability fallback requested: counterfactual point estimates are speculative under unverified noise assumptions."
            )
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/counterfactual/environment")
def counterfactual_environment(req: EnvironmentCounterfactualRequest) -> Dict[str, Any]:
    """Run real 6-step counterfactual evaluation on CausalChem or CausalGrid with twin-world oracle comparison."""
    try:
        if req.scenario == "chem_overpressure_anomaly":
            env = CausalChemEnv(seed=req.seed, max_steps=150, noise_std=0.08)
            obs, _ = env.reset(seed=req.seed)
            rng = np.random.default_rng(req.seed)
            ctxs, nxts = [], []
            for _ in range(130):
                a = rng.uniform(-1, 1, size=2).astype(np.float32)
                s = env.state_to_dict(obs)
                nobs, _, _, trunc, _ = env.step(a)
                ctxs.append({**s, "heater_cmd": float(a[0]), "valve_cmd": float(a[1])})
                nxts.append(env.state_to_dict(nobs))
                obs = env.reset()[0] if trunc else nobs
            pmap = {k: [] for k in env.state_names}
            for u, v in env.get_ground_truth_graph():
                pmap[v].append(u)
            scm = StructuralCausalModel.from_temporal_data(
                env.state_names, env.action_names, pmap, ctxs, nxts, equation_type="bayesian_linear"
            )
            obs_f, _ = env.reset(seed=req.seed + 50)
            s_f = env.state_to_dict(obs_f)
            a_fact = np.array([0.8, -0.6], dtype=np.float32)
            nobs_f, _, _, _, _ = env.step(a_fact)
            s_next_f = env.state_to_dict(nobs_f)
            true_u = env.get_last_exogenous()

            h_alt = float(np.clip(req.alternative_actions.get("heater_cmd", -0.7), -1.0, 1.0))
            v_alt = float(np.clip(req.alternative_actions.get("valve_cmd", 0.9), -1.0, 1.0))
            oracle_state, oracle_rew, _, _ = env.twin_world_step(
                s_f, np.array([h_alt, v_alt]), true_u
            )
            cf_res = CounterfactualEngine(n_posterior_draws=24, seed=req.seed).evaluate_transition_counterfactual(
                scm=scm,
                observed_state=s_f,
                actual_action={"heater_cmd": 0.8, "valve_cmd": -0.6},
                actual_next_state=s_next_f,
                counterfactual_interventions=[
                    InterventionSpec(variable="heater_cmd", value=h_alt),
                    InterventionSpec(variable="valve_cmd", value=v_alt),
                ],
                reward_fn=env.reward_and_cost,
                identifiability_override=req.identifiability_override,
            )
        else:
            env_g = CausalGridLogisticsEnv(seed=req.seed, max_steps=140)
            obs, _ = env_g.reset(seed=req.seed)
            rng = np.random.default_rng(req.seed)
            ctxs, nxts = [], []
            for _ in range(140):
                a = int(rng.integers(0, 5))
                s = env_g.state_to_dict(obs)
                nobs, _, term, trunc, _ = env_g.step(a)
                ctxs.append({**s, "action": float(a)})
                nxts.append(env_g.state_to_dict(nobs))
                obs = env_g.reset()[0] if (term or trunc) else nobs
            pmap = {k: [] for k in env_g.state_names}
            for u, v in env_g.get_ground_truth_graph():
                pmap[v].append(u)
            scm = StructuralCausalModel.from_temporal_data(
                env_g.state_names,
                env_g.action_names,
                pmap,
                ctxs,
                nxts,
                equation_type="discrete_gumbel",
                cardinalities=env_g.CARDINALITIES,
            )
            obs_f, _ = env_g.reset(seed=req.seed + 50)
            s_f = env_g.state_to_dict(obs_f)
            nobs_f, _, _, _, info_f = env_g.step(4)
            s_next_f = env_g.state_to_dict(nobs_f)
            a_alt = int(np.clip(round(req.alternative_actions.get("action", 1.0)), 0, 4))
            oracle_state, oracle_rew, _, _ = env_g.twin_world_step(
                s_f, np.array([a_alt]), info_f["gumbel_vectors"]
            )
            cf_res = CounterfactualEngine(n_posterior_draws=32, seed=req.seed).evaluate_transition_counterfactual(
                scm=scm,
                observed_state=s_f,
                actual_action={"action": 4.0},
                actual_next_state=s_next_f,
                counterfactual_interventions=[InterventionSpec(variable="action", value=float(a_alt))],
                reward_fn=env_g.reward_and_cost,
                identifiability_override=req.identifiability_override,
            )

        mae = float(
            np.mean([abs(cf_res.counterfactual_outcome[k] - oracle_state[k]) for k in oracle_state])
        )
        _append_history(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "module": "counterfactual",
                "data_origin": "simulated_interactive",
                "summary": f"{req.scenario} ({cf_res.identifiability_status})",
                "metrics": {
                    "twin_world_mae": round(mae, 4),
                    "reward_improvement": round(cf_res.reward_improvement or 0.0, 4),
                },
            }
        )
        return {
            "data_origin": "simulated_interactive",
            "scenario": req.scenario,
            "result": cf_res.model_dump(),
            "twin_world_oracle_outcome": oracle_state,
            "twin_world_oracle_reward": round(float(oracle_rew), 4),
            "twin_world_mae": round(mae, 4),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ============================================================================
# Section E: Adaptive Planning Lab (Live Closed-Loop Execution)
# ============================================================================


def _make_env(env_name: str, seed: int, max_steps: int):
    if env_name == "causal_chem":
        return CausalChemEnv(seed=seed, max_steps=max_steps, noise_std=0.06)
    if env_name == "cartpole_shift":
        return CartPoleShiftEnv(seed=seed, max_steps=max_steps)
    if env_name == "causal_grid":
        return CausalGridLogisticsEnv(seed=seed, max_steps=max_steps)
    return CausalMedPOMDPEnv(seed=seed, max_steps=max_steps)


def _serialize_episode(ep: Dict[str, Any]) -> Dict[str, Any]:
    trajectory = []
    for r in ep["records"]:
        trajectory.append(
            {
                "step": r.step,
                "observation": r.observation,
                "action": r.action,
                "next_observation": r.next_observation,
                "reward": round(r.reward, 4),
                "cost": round(r.cost, 4),
                "safety_violated": r.safety_violated,
                "planning_time_ms": round(r.plan_result.planning_time_ms, 2),
                "expected_return": round(r.plan_result.expected_return, 4),
                "cvar_return": round(r.plan_result.cvar_return, 4),
                "blame_hypothesis": r.update_report.blame_hypothesis,
                "flagged_variables": r.update_report.flagged_variables,
                "revised_nodes": r.update_report.revised_nodes,
                "graph_changed": r.update_report.graph_changed,
                "cusum_statistics": {k: round(v, 3) for k, v in r.update_report.cusum_statistics.items()},
                "per_variable_surprise": {k: round(v, 3) for k, v in r.update_report.per_variable_surprise.items()},
                "trace": r.plan_result.trace.model_dump(),
                "counterfactual_check": r.counterfactual_check.model_dump() if r.counterfactual_check else None,
                "active_shifts": r.active_shifts,
            }
        )
    return {
        "planner": ep["planner"],
        "steps_executed": ep["steps_executed"],
        "total_return": round(ep["total_return"], 4),
        "mean_step_reward": round(ep["mean_step_reward"], 4),
        "cvar10_step_reward": round(ep["cvar10_step_reward"], 4),
        "total_cost": round(ep["total_cost"], 4),
        "safety_violations": ep["safety_violations"],
        "mean_planning_time_ms": round(ep["mean_planning_time_ms"], 2),
        "shd_final": ep["shd_final"],
        "edge_f1": ep["edge_f1"],
        "shift_localization": ep["shift_localization"],
        "revised_nodes": ep["revised_nodes"],
        "trajectory": trajectory,
    }


@app.post("/pipeline/run")
@app.post("/api/planning/run")
def run_pipeline(req: PipelineRunRequest) -> Dict[str, Any]:
    """Execute live adaptive causal planning (and optional baseline comparison) on real environments."""
    try:
        env = _make_env(req.environment, req.seed, req.episode_steps)
        pipe = CausalPlanPipeline(
            env=env,
            horizon=req.horizon,
            n_candidates=24,
            cem_iters=2,
            seed=req.seed,
        )
        disc_report = pipe.initialize(warmup_steps=req.warmup_steps, n_bootstrap=4)
        initial_edges = [[u, v] for u, v in pipe.scm.get_edges()] if pipe.scm else []

        iv_map: Dict[int, List[InterventionSpec]] = {
            int(k): v for k, v in req.scheduled_interventions.items()
        }
        ep_main = pipe.run_episode(
            n_steps=req.episode_steps,
            scheduled_shifts=req.scheduled_shifts,
            scheduled_interventions=iv_map,
            use_baseline=req.use_baseline,
            exogenous_persistence=req.exogenous_persistence,
            seed=req.seed + 100,
        )
        final_edges = [[u, v] for u, v in pipe.scm.get_edges()] if pipe.scm else []
        gt_edges = [[u, v] for u, v in env.get_ground_truth_graph()]

        baseline_serialized = None
        if req.compare_baseline and not req.use_baseline:
            ep_base = pipe.run_episode(
                n_steps=req.episode_steps,
                scheduled_shifts=req.scheduled_shifts,
                scheduled_interventions=iv_map,
                use_baseline=True,
                exogenous_persistence=req.exogenous_persistence,
                seed=req.seed + 100,
            )
            baseline_serialized = _serialize_episode(ep_base)

        main_serialized = _serialize_episode(ep_main)
        _append_history(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "module": "adaptive_planning",
                "data_origin": "simulated_interactive",
                "summary": (
                    f"{req.environment} ({req.episode_steps} steps, {len(req.scheduled_shifts)} shifts)"
                ),
                "metrics": {
                    "causal_return": main_serialized["total_return"],
                    "baseline_return": baseline_serialized["total_return"] if baseline_serialized else None,
                    "revised_nodes": main_serialized["revised_nodes"],
                    "safety_violations": main_serialized["safety_violations"],
                },
            }
        )

        return {
            "data_origin": "simulated_interactive",
            "environment": req.environment,
            "state_names": env.state_names,
            "action_names": env.action_names,
            "planner": main_serialized["planner"],
            "discovered_edge_count": len(disc_report.edges),
            "initial_edges": initial_edges,
            "final_edges": final_edges,
            "ground_truth_edges": gt_edges,
            "steps_executed": main_serialized["steps_executed"],
            "total_return": main_serialized["total_return"],
            "mean_step_reward": main_serialized["mean_step_reward"],
            "cvar10_step_reward": main_serialized["cvar10_step_reward"],
            "safety_violations": main_serialized["safety_violations"],
            "mean_planning_time_ms": main_serialized["mean_planning_time_ms"],
            "shd_final": main_serialized["shd_final"],
            "shift_localization": main_serialized["shift_localization"],
            "revised_nodes": main_serialized["revised_nodes"],
            "last_trace": main_serialized["trajectory"][-1]["trace"] if main_serialized["trajectory"] else None,
            "causal_run": main_serialized,
            "baseline_run": baseline_serialized,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ============================================================================
# Section F: Experiment Laboratory (Real Saved 10-Seed Benchmarks & History)
# ============================================================================


@app.get("/api/experiments/summary")
def experiments_summary() -> Dict[str, Any]:
    data = _read_json_artifact("main_benchmarks_summary.json")
    return {"data_origin": "empirical_10seed_benchmark", **data}


@app.get("/api/experiments/ablations")
def experiments_ablations() -> Dict[str, Any]:
    data = _read_json_artifact("ablation_study_summary.json")
    return {"data_origin": "empirical_10seed_ablation", **data}


@app.get("/api/experiments/discovery")
def experiments_discovery() -> Dict[str, Any]:
    data = _read_json_artifact("discovery_and_interventions.json")
    return {"data_origin": "empirical_10seed_benchmark", **data}


@app.get("/api/experiments/sensitivity")
def experiments_sensitivity() -> Dict[str, Any]:
    data = _read_json_artifact("sensitivity_analysis.json")
    return {"data_origin": "empirical_6seed_sensitivity", **data}


@app.get("/api/experiments/manifest")
def experiments_manifest() -> Dict[str, Any]:
    return _read_json_artifact("environment_manifest.json")


@app.get("/api/experiments/history")
def experiments_history() -> Dict[str, Any]:
    if not os.path.exists(HISTORY_PATH):
        return {"data_origin": "interactive_session_history", "runs": []}
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        runs = json.load(f)
    return {"data_origin": "interactive_session_history", "runs": runs}


@app.delete("/api/experiments/history")
def clear_experiments_history() -> Dict[str, str]:
    if os.path.exists(HISTORY_PATH):
        os.remove(HISTORY_PATH)
    return {"status": "cleared"}


# ============================================================================
# Section G: Research Documentation Loader
# ============================================================================


@app.get("/api/docs")
def list_docs() -> Dict[str, Any]:
    if not os.path.exists(DOCS_DIR):
        return {"documents": []}
    docs = []
    for fn in sorted(os.listdir(DOCS_DIR)):
        if not fn.endswith(".md"):
            continue
        full = os.path.join(DOCS_DIR, fn)
        title = fn.replace(".md", "").replace("_", " ").title()
        try:
            with open(full, "r", encoding="utf-8") as f:
                first_line = f.readline().strip()
                if first_line.startswith("#"):
                    title = first_line.lstrip("#").strip()
        except Exception:
            pass
        docs.append({"slug": fn[:-3], "filename": fn, "title": title, "bytes": os.path.getsize(full)})
    return {"documents": docs}


@app.get("/api/docs/{slug}")
def get_doc(slug: str) -> Dict[str, Any]:
    safe_slug = os.path.basename(slug)
    path = os.path.join(DOCS_DIR, f"{safe_slug}.md")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Document '{safe_slug}' not found.")
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()
    return {"slug": safe_slug, "filename": f"{safe_slug}.md", "content": content}
