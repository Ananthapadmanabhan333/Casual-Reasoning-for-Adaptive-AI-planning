"""End-to-end live demonstration of the CAUSAL-PLAN core causal intelligence & adaptive planning engine."""

from __future__ import annotations

import json

import numpy as np

from causal_plan.causal_models import ExplicitFunctionEquation, StructuralCausalModel
from causal_plan.counterfactuals import CounterfactualEngine
from causal_plan.device import inspect_environment
from causal_plan.discovery import CausalDiscoveryEngine
from causal_plan.environments import CausalChemEnv, CausalGridLogisticsEnv, CausalMedPOMDPEnv
from causal_plan.interventions import InterventionEngine
from causal_plan.pipeline import CausalPlanPipeline
from causal_plan.types import InterventionSpec, ShiftSpec


def main() -> None:
    print("=" * 72)
    print("CAUSAL-PLAN — Core Causal Intelligence & Adaptive Planning Demo")
    print("=" * 72)

    # 1. Hardware & PyTorch Inspection
    env_info = inspect_environment(".")
    print("\n[1] Environment Inspection:")
    print(json.dumps(env_info, indent=2))

    # 2. Causal Discovery Comparison (PC vs GES vs PyTorch NOTEARS)
    rng = np.random.default_rng(42)
    n = 400
    x0 = rng.normal(0.0, 1.0, size=n)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = 0.85 * x0 - 0.80 * x1 + rng.normal(0.0, 0.25, size=n)
    x3 = 0.90 * x2 + rng.normal(0.0, 0.25, size=n)
    synth = np.column_stack([x0, x1, x2, x3])

    disc = CausalDiscoveryEngine(prefer_gpu=True, seed=42)
    comp = disc.compare_methods(synth, ["X0", "X1", "X2", "X3"], methods=("pc", "ges", "notears"))
    print("\n[2] Causal Discovery Comparison (True DAG: X0->X2, X1->X2, X2->X3):")
    for method, rep in comp["reports"].items():
        edges_str = [(e.source, e.target, e.edge_type) for e in rep.edges]
        print(f"  - {method.upper():7s}: {edges_str}")

    # 3. Observational Conditioning vs. Do-Intervention (Confounded SCM)
    scm = StructuralCausalModel(name="confounded_demo", is_temporal=False)
    scm.add_exogenous("U", mean=0.0, std=1.0)
    scm.add_endogenous("X", ExplicitFunctionEquation("X", ["U"], lambda c, u: 2.0 * c["U"] + u, 0.3))
    scm.add_endogenous(
        "Y",
        ExplicitFunctionEquation("Y", ["X", "U"], lambda c, u: 0.5 * c["X"] + 2.5 * c["U"] + u, 0.2),
    )
    iv_comp = InterventionEngine(seed=42).compare_observation_vs_intervention(scm, "X", 2.0, "Y")
    print("\n[3] Observational Conditioning vs. Interventional do(X=2) (True causal effect = 1.0):")
    print(
        f"  - E[Y | X=2]      = {iv_comp['observational_mean']:.3f} (confounded)\n"
        f"  - E[Y | do(X=2)]  = {iv_comp['interventional_mean']:.3f} (causal)\n"
        f"  - Confounding gap = {iv_comp['confounding_divergence']:.3f}"
    )

    # 4. End-to-End Adaptive Planning Under Sparse Actuator Fault (CAUSAL-PLAN vs Monolithic Baseline)
    shift = ShiftSpec(
        target_variable="temp_a",
        shift_type="actuator_fault",
        magnitude=-1.0,
        onset_step=10,
        description="Sudden heater gain inversion at step 10",
    )
    chem_env = CausalChemEnv(seed=42, max_steps=45, noise_std=0.06)
    pipe = CausalPlanPipeline(env=chem_env, horizon=5, n_candidates=32, cem_iters=3, seed=42)
    disc_rep = pipe.initialize(warmup_steps=140, n_bootstrap=6)

    res_causal = pipe.run_episode(n_steps=40, scheduled_shifts=[shift], use_baseline=False, seed=1001)
    res_base = pipe.run_episode(n_steps=40, scheduled_shifts=[shift], use_baseline=True, seed=1001)

    print("\n[4] End-to-End Adaptive Planning Under Mid-Episode Actuator Fault (CausalChem-Control):")
    print(f"  - Initial temporal discovery edges: {len(disc_rep.edges)}")
    print(
        f"  - CAUSAL-PLAN        | Return={res_causal['total_return']:.2f} | "
        f"CVaR10={res_causal['cvar10_step_reward']:.2f} | "
        f"Violations={res_causal['safety_violations']} | "
        f"Revised={res_causal['revised_nodes']} | "
        f"LocF1={res_causal['shift_localization']['f1']:.2f} | "
        f"Latency={res_causal['mean_planning_time_ms']:.1f}ms/step"
    )
    print(
        f"  - Monolithic Baseline| Return={res_base['total_return']:.2f} | "
        f"CVaR10={res_base['cvar10_step_reward']:.2f} | "
        f"Violations={res_base['safety_violations']} | "
        f"Latency={res_base['mean_planning_time_ms']:.1f}ms/step"
    )

    # Print sample counterfactual audit & decision trace
    cf_records = [r for r in res_causal["records"] if r.counterfactual_check is not None]
    if cf_records:
        cf = cf_records[-1].counterfactual_check
        print("\n[5] Sample Counterfactual Audit (6-step Pearl Workflow):")
        print(f"  - Identifiability : {cf.identifiability_status}")
        print(f"  - Reward Actual   : {cf.counterfactual_reward_actual:.3f}")
        print(f"  - Reward Alt (CF) : {cf.counterfactual_reward_alt:.3f}")
        print(f"  - Assumptions     : {cf.assumptions[0]}")
    print("\n[6] Last Intrinsic Causal Decision Trace:")
    print(f"  - {res_causal['records'][-1].plan_result.trace.explanation_summary}")


if __name__ == "__main__":
    main()
