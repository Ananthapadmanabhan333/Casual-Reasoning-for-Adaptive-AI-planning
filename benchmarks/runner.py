"""Core experimental laboratory runner: multi-seed execution, memory/compute profiling, and artifact management."""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np

from benchmarks.baselines import ModelFreeRLBaseline, build_planner_system
from benchmarks.scenarios import ScenarioConfig, build_scenarios
from benchmarks.stats import bootstrap_ci, holm_bonferroni, paired_statistical_test
from causal_plan.counterfactuals import CounterfactualEngine
from causal_plan.device import inspect_environment
from causal_plan.discovery import CausalDiscoveryEngine
from causal_plan.environments import CausalChemEnv
from causal_plan.evaluation.metrics import (
    cvar,
    edge_f1_score,
    localization_f1,
    recovery_time_tau90,
    structural_hamming_distance,
    twin_world_counterfactual_error,
)
from causal_plan.interventions import InterventionEngine
from causal_plan.types import InterventionSpec, ShiftSpec
from datasets.catalog import get_catalog_dicts
from datasets.synthetic_scms import (
    build_confounded_ate_benchmark,
    generate_asia_topology_dataset,
    generate_linear_er_dag,
    generate_nonlinear_anm_dag,
)


BASELINE_SYSTEMS: Tuple[str, ...] = (
    "model_free_rl",
    "model_based_online",
    "fixed_transition_model",
    "causal_guided_static",
    "causal_plan_full",
)

ABLATION_SYSTEMS: Tuple[str, ...] = (
    "causal_plan_full",
    "abl_no_discovery",
    "abl_no_scm",
    "abl_no_counterfactual",
    "abl_no_adaptive_planner",
    "abl_no_uncertainty",
    "abl_no_model_update",
)


def collect_software_manifest() -> Dict[str, Any]:
    """Record exact hardware and installed software versions for full reproducibility."""
    import causallearn
    import dowhy
    import fastapi
    import networkx
    import pandas
    import pydantic
    import scipy
    import sklearn
    import torch

    return {
        "hardware": inspect_environment("."),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__,
            "networkx": networkx.__version__,
            "gymnasium": gym.__version__,
            "causal_learn": getattr(causallearn, "__version__", "installed"),
            "dowhy": getattr(dowhy, "__version__", "installed"),
            "fastapi": fastapi.__version__,
            "pydantic": pydantic.__version__,
        },
    }


def _collect_shared_warmup(
    env: Any, n_steps: int, seed: int
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], List[float]]:
    """Collect shared deterministic warmup data so ALL compared systems start from identical experience."""
    rng = np.random.default_rng(seed)
    is_discrete = isinstance(env.action_space, gym.spaces.Discrete)
    obs, _ = env.reset(seed=seed, options={"reset_parameters": True})
    state = env.state_to_dict(obs)
    ctxs: List[Dict[str, float]] = []
    nxts: List[Dict[str, float]] = []
    rews: List[float] = []

    for _ in range(n_steps):
        if is_discrete:
            act = int(rng.integers(0, env.action_space.n))
            a_dict = {env.action_names[0]: float(act)}
            env_act: Any = act
        else:
            act_vec = rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32)
            a_dict = {name: float(act_vec[i]) for i, name in enumerate(env.action_names)}
            env_act = act_vec
        next_obs, rew, term, trunc, _ = env.step(env_act)
        next_state = env.state_to_dict(next_obs)
        ctxs.append({**state, **a_dict})
        nxts.append(next_state)
        rews.append(float(rew))
        if term or trunc:
            obs, _ = env.reset()
            state = env.state_to_dict(obs)
        else:
            state = next_state
    return ctxs, nxts, rews


def _run_single_episode(
    scenario: ScenarioConfig,
    system_id: str,
    seed: int,
    warmup_ctx: List[Dict[str, float]],
    warmup_nxt: List[Dict[str, float]],
    warmup_rewards: List[float],
    discovered_parents: Dict[str, List[str]],
    edge_conf: Dict[Tuple[str, str], float],
    risk_weight: float = 0.35,
    save_checkpoint_dir: Optional[str] = None,
    profile_memory: bool = True,
) -> Dict[str, Any]:
    """Run one reproducible seed of a system on a scenario, logging all 12 metrics."""
    env = scenario.env_factory(seed)
    is_discrete = isinstance(env.action_space, gym.spaces.Discrete)

    if profile_memory:
        tracemalloc.start()
    t_build0 = time.perf_counter()
    planner, scm = build_planner_system(
        system_id=system_id,
        env=env,
        warmup_ctx=warmup_ctx,
        warmup_nxt=warmup_nxt,
        warmup_rewards=warmup_rewards,
        discovered_parents=discovered_parents,
        edge_conf=edge_conf,
        horizon=4,
        n_candidates=24,
        cem_iters=2,
        n_particles=6,
        risk_weight=risk_weight,
        seed=seed,
    )
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    obs, _ = env.reset(seed=seed + 500, options={"reset_parameters": True})
    env.clear_interventions()
    state = env.state_to_dict(obs)

    cf_engine = CounterfactualEngine(n_posterior_draws=12, seed=seed)
    rewards: List[float] = []
    costs: List[float] = []
    step_times_ms: List[float] = []
    cf_errors: List[float] = []
    cf_samples_logged: List[Dict[str, Any]] = []
    safety_violations = 0
    flagged_all: set[str] = set()
    revised_all: set[str] = set()

    t_ep0 = time.perf_counter()
    for step_idx in range(1, scenario.episode_steps + 1):
        for sh in scenario.scheduled_shifts:
            if sh.onset_step == step_idx:
                env.inject_shift(sh)

        env.clear_interventions()
        step_ivs = scenario.scheduled_interventions.get(step_idx, [])
        for iv in step_ivs:
            env.apply_intervention(iv)

        # Only causal planners receive explicit external intervention structure
        iv_arg = step_ivs if scm is not None else None
        plan_res = planner.plan(
            state=state,
            interventions=iv_arg,
            exogenous_persistence=scenario.exogenous_persistence,
        )
        step_times_ms.append(float(plan_res.planning_time_ms))

        env_action: Any = (
            int(round(plan_res.action[0]))
            if is_discrete
            else np.asarray(plan_res.action, dtype=np.float32)
        )
        next_obs, rew, term, trunc, info = env.step(env_action)
        next_state = env.state_to_dict(next_obs)
        rewards.append(float(rew))
        costs.append(float(info.get("cost", 0.0)))
        if info.get("safety_violated", False):
            safety_violations += 1

        # Evaluate twin-world counterfactual prediction error on sampled steps when SCM exists
        if scm is not None and (step_idx in (5, 15, 25) or step_idx == scenario.episode_steps):
            alt_a = np.asarray(plan_res.trace.alternative_action, dtype=np.float64)
            true_exog = info.get("gumbel_vectors", env.get_last_exogenous())
            try:
                oracle_cf, _, _, _ = env.twin_world_step(state, alt_a, true_exog)
                act_dict = {n: float(plan_res.action[i]) for i, n in enumerate(env.action_names)}
                alt_ivs = [
                    InterventionSpec(variable=n, value=float(alt_a[i]), intervention_type="hard")
                    for i, n in enumerate(env.action_names)
                ]
                cf_res = cf_engine.evaluate_transition_counterfactual(
                    scm=scm,
                    observed_state=state,
                    actual_action=act_dict,
                    actual_next_state=next_state,
                    counterfactual_interventions=alt_ivs,
                    reward_fn=env.reward_and_cost,
                )
                err = twin_world_counterfactual_error(cf_res.counterfactual_outcome, oracle_cf)
                cf_errors.append(err)
                if len(cf_samples_logged) < 2:
                    cf_samples_logged.append(
                        {
                            "step": step_idx,
                            "identifiability": cf_res.identifiability_status,
                            "twin_world_mae": err,
                            "reward_improvement": cf_res.reward_improvement,
                        }
                    )
            except Exception:
                pass

        # Online model/policy update
        if isinstance(planner, ModelFreeRLBaseline):
            planner.observe_transition_with_reward(
                state, np.asarray(plan_res.action, dtype=np.float64), float(rew), next_state
            )
        else:
            upd = planner.observe_transition(
                state, np.asarray(plan_res.action, dtype=np.float64), next_state
            )
            if upd is not None:
                flagged_all.update(upd.flagged_variables)
                revised_all.update(upd.revised_nodes)

        state = next_state
        if term or trunc:
            break

    total_wall_ms = (time.perf_counter() - t_ep0) * 1000.0
    if profile_memory:
        _, peak_mem_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    else:
        peak_mem_bytes = 0

    # Compute post-shift adaptation metrics
    onset = scenario.shift_onset_step
    if onset > 0 and len(rewards) > onset:
        pre_rewards = rewards[: onset - 1]
        post_rewards = rewards[onset - 1 :]
        pre_mean = float(np.mean(pre_rewards)) if pre_rewards else 0.0
        post_mean = float(np.mean(post_rewards))
        # Target recovery threshold: 90% back toward pre-shift mean reward
        tau90 = recovery_time_tau90(post_rewards, oracle_return=pre_mean, window=4)
        recovery_ratio = float(
            (post_mean - min(post_rewards)) / max(abs(pre_mean - min(post_rewards)), 1e-6)
        )
    else:
        pre_mean = float(np.mean(rewards)) if rewards else 0.0
        post_mean = pre_mean
        tau90 = 0
        recovery_ratio = 1.0

    goal_achieved = bool(scenario.goal_fn(state, rewards, safety_violations))
    planning_success = bool(safety_violations == 0 and len(rewards) >= min(scenario.episode_steps, 15))
    shd = (
        structural_hamming_distance(scm.get_edges(), env.get_ground_truth_graph())
        if scm is not None
        else -1
    )
    loc = localization_f1(flagged_all, env.get_shifted_variables())

    # Optional model checkpoint & causal graph persistence (seed 0 representative)
    if save_checkpoint_dir is not None and scm is not None:
        os.makedirs(save_checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(save_checkpoint_dir, f"{scenario.scenario_id}__{system_id}__seed{seed}.json")
        ckpt = {
            "scenario_id": scenario.scenario_id,
            "system_id": system_id,
            "seed": seed,
            "edges": scm.get_edges(),
            "ground_truth_edges": env.get_ground_truth_graph(),
            "shd": shd,
            "revised_nodes": sorted(revised_all),
            "cf_samples": cf_samples_logged,
        }
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(ckpt, f, indent=2)

    return {
        "scenario_id": scenario.scenario_id,
        "category": scenario.category,
        "system_id": system_id,
        "seed": seed,
        "steps_executed": len(rewards),
        "cumulative_reward": float(np.sum(rewards)),
        "mean_step_reward": float(np.mean(rewards)) if rewards else 0.0,
        "cvar10_reward": cvar(rewards, alpha=0.10),
        "avg_decision_cost": float(np.mean(costs)) if costs else 0.0,
        "safety_violations": int(safety_violations),
        "goal_achieved": float(goal_achieved),
        "planning_success": float(planning_success),
        "pre_shift_mean_reward": pre_mean,
        "post_shift_mean_reward": post_mean,
        "adaptation_time_tau90": float(tau90) if tau90 is not None else float(len(rewards)),
        "recovery_ratio": recovery_ratio,
        "cf_prediction_mae": float(np.mean(cf_errors)) if cf_errors else float("nan"),
        "shd_final": int(shd),
        "localization_f1": float(loc["f1"]),
        "mean_step_ms": float(np.mean(step_times_ms)) if step_times_ms else 0.0,
        "build_time_ms": float(build_ms),
        "total_wall_ms": float(total_wall_ms),
        "peak_memory_kb": float(peak_mem_bytes / 1024.0),
        "revised_node_count": len(revised_all),
    }


def run_discovery_and_intervention_benchmarks(
    seeds: Sequence[int],
    results_dir: str,
) -> Dict[str, Any]:
    """Run multi-seed causal discovery accuracy & confounded ATE intervention error benchmarks."""
    disc_rows: List[Dict[str, Any]] = []
    int_rows: List[Dict[str, Any]] = []

    datasets_spec = [
        ("linear_er_d6", lambda s: generate_linear_er_dag(n_samples=450, d=6, edge_prob=0.35, seed=s)),
        ("nonlinear_anm_d5", lambda s: generate_nonlinear_anm_dag(n_samples=450, seed=s)),
        ("asia_8node_discrete", lambda s: generate_asia_topology_dataset(n_samples=700, seed=s)),
    ]

    for ds_name, ds_fn in datasets_spec:
        for seed in seeds:
            ds = ds_fn(seed)
            eng = CausalDiscoveryEngine(prefer_gpu=True, seed=seed)
            for method in ("pc", "ges", "notears"):
                t0 = time.perf_counter()
                rep = eng.discover(ds["data"], ds["nodes"], method=method, n_bootstrap=0)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                est_dir = {(e.source, e.target) for e in rep.edges}
                true_dir = set(ds["true_edges"])
                est_skel = {frozenset((u, v)) for (u, v) in est_dir}
                true_skel = {frozenset((u, v)) for (u, v) in true_dir}
                dir_metrics = edge_f1_score(est_dir, true_dir)
                skel_tp = len(est_skel & true_skel)
                skel_p = skel_tp / len(est_skel) if est_skel else 0.0
                skel_r = skel_tp / len(true_skel) if true_skel else 1.0
                skel_f1 = (2 * skel_p * skel_r / (skel_p + skel_r)) if (skel_p + skel_r) > 0 else 0.0
                shd = structural_hamming_distance(est_dir, true_dir)
                disc_rows.append(
                    {
                        "dataset": ds_name,
                        "method": method,
                        "seed": seed,
                        "shd": shd,
                        "directed_f1": dir_metrics["f1"],
                        "directed_precision": dir_metrics["precision"],
                        "directed_recall": dir_metrics["recall"],
                        "skeleton_f1": float(skel_f1),
                        "runtime_ms": float(dt_ms),
                    }
                )

    # Intervention Effect (ATE) Estimation Error Benchmark on Confounded SCM
    scm_conf, true_ate = build_confounded_ate_benchmark()
    for seed in seeds:
        ie = InterventionEngine(seed=seed)
        ate_est = ie.estimate_ate(scm_conf, treatment="T", outcome="Y", treat_val=1.0, control_val=0.0, n_samples=2000)
        comp = ie.compare_observation_vs_intervention(scm_conf, "T", 1.0, "Y", n_samples=2500)
        obs_slope_naive = comp["observational_mean"]  # E[Y|T=1] - E[Y|T=0] (~0)
        int_rows.append(
            {
                "seed": seed,
                "true_ate": true_ate,
                "estimated_ate_do": ate_est["ate"],
                "ate_abs_error": abs(ate_est["ate"] - true_ate),
                "naive_observational_est": obs_slope_naive,
                "naive_abs_error": abs(obs_slope_naive - true_ate),
                "confounding_bias_removed": abs(obs_slope_naive - true_ate) - abs(ate_est["ate"] - true_ate),
            }
        )

    # Counterfactual Identifiability Stress Test (Additive vs Non-Identifiable Bimodal Noise)
    cf_stress_rows: List[Dict[str, Any]] = []
    for noise_mode in ("additive_gaussian", "non_identifiable_bimodal"):
        for rho in (0.0, 0.85):
            for seed in seeds[:5]:
                env = CausalChemEnv(
                    seed=seed, max_steps=130, noise_std=0.18, exogenous_persistence=rho, noise_mode=noise_mode
                )
                ctxs, nxts, _ = _collect_shared_warmup(env, n_steps=110, seed=seed)
                parents_map = {k: [] for k in env.state_names}
                for u, v in env.get_ground_truth_graph():
                    parents_map[v].append(u)
                from causal_plan.causal_models import StructuralCausalModel

                scm = StructuralCausalModel.from_temporal_data(
                    state_names=env.state_names,
                    action_names=env.action_names,
                    parents_map=parents_map,
                    transitions_ctx=ctxs,
                    transitions_next=nxts,
                )
                obs, _ = env.reset(seed=seed + 77)
                s0 = env.state_to_dict(obs)
                a_fact = np.array([-0.7, -0.4], dtype=np.float32)
                obs1, _, _, _, _ = env.step(a_fact)
                s1 = env.state_to_dict(obs1)
                true_u = env.get_last_exogenous()

                a_alt = np.array([0.8, 0.5], dtype=np.float32)
                oracle_cf, _, _, _ = env.twin_world_step(s0, a_alt, true_u)
                cf_eng = CounterfactualEngine(n_posterior_draws=20, seed=seed)
                override = "non_identifiable_fallback" if noise_mode == "non_identifiable_bimodal" else None
                cf_res = cf_eng.evaluate_transition_counterfactual(
                    scm=scm,
                    observed_state=s0,
                    actual_action={"heater_cmd": float(a_fact[0]), "valve_cmd": float(a_fact[1])},
                    actual_next_state=s1,
                    counterfactual_interventions=[
                        InterventionSpec(variable="heater_cmd", value=0.8),
                        InterventionSpec(variable="valve_cmd", value=0.5),
                    ],
                    identifiability_override=override,
                )
                cf_stress_rows.append(
                    {
                        "noise_mode": noise_mode,
                        "persistence_rho": rho,
                        "seed": seed,
                        "identifiability_status": cf_res.identifiability_status,
                        "twin_world_mae": twin_world_counterfactual_error(cf_res.counterfactual_outcome, oracle_cf),
                        "mean_epistemic_std": float(np.mean(list(cf_res.counterfactual_std.values()))),
                    }
                )

    out = {
        "discovery": disc_rows,
        "interventions": int_rows,
        "counterfactual_stress": cf_stress_rows,
    }
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "discovery_and_interventions.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def run_sensitivity_analysis(seeds: Sequence[int], results_dir: str) -> Dict[str, Any]:
    """Sweep shift sparsity k/d, exogenous persistence rho, and CVaR risk weight lambda."""
    rows: List[Dict[str, Any]] = []

    # 1. Sparsity sweep k in {0, 1, 2, 4} on CausalChem-Control
    shift_sets = {
        0: [],
        1: [ShiftSpec(target_variable="temp_a", shift_type="actuator_fault", magnitude=-1.0, onset_step=10)],
        2: [
            ShiftSpec(target_variable="temp_a", shift_type="actuator_fault", magnitude=-1.0, onset_step=10),
            ShiftSpec(target_variable="level", shift_type="actuator_fault", magnitude=-1.0, onset_step=10),
        ],
        4: [
            ShiftSpec(target_variable="temp_a", shift_type="actuator_fault", magnitude=-1.0, onset_step=10),
            ShiftSpec(target_variable="level", shift_type="actuator_fault", magnitude=-1.0, onset_step=10),
            ShiftSpec(target_variable="temp_b", shift_type="parametric_jump", magnitude=0.9, onset_step=10),
            ShiftSpec(target_variable="pressure", shift_type="parametric_jump", magnitude=0.7, onset_step=10),
        ],
    }

    for k, sh_list in shift_sets.items():
        sc = ScenarioConfig(
            scenario_id=f"sens_sparsity_k{k}",
            category="Sensitivity: Sparsity",
            description=f"Sparsity sweep k={k}/6 shifted mechanisms",
            env_factory=lambda s: CausalChemEnv(seed=s, max_steps=35, noise_std=0.06),
            warmup_steps=100,
            episode_steps=35,
            scheduled_shifts=sh_list,
            shift_onset_step=10 if k > 0 else 0,
        )
        for seed in seeds:
            env_w = sc.env_factory(seed)
            ctxs, nxts, rews = _collect_shared_warmup(env_w, sc.warmup_steps, seed)
            disc = CausalDiscoveryEngine(prefer_gpu=True, seed=seed)
            src = env_w.state_names + env_w.action_names
            X = np.array([[c[n] for n in src] for c in ctxs], dtype=np.float64)
            Y = np.array([[n[v] for v in env_w.state_names] for n in nxts], dtype=np.float64)
            pmap, econf, _ = disc.discover_temporal_parents(X, Y, src, env_w.state_names, n_bootstrap=4)
            for sys_id in ("model_based_online", "causal_plan_full"):
                res = _run_single_episode(sc, sys_id, seed, ctxs, nxts, rews, pmap, econf, profile_memory=False)
                rows.append({"sweep": "sparsity", "param_value": k / 6.0, "system_id": sys_id, **res})

    # 2. Risk-weight sweep lambda in {0.0, 0.25, 0.5, 0.8} under safety-critical failure
    fail_sc = [s for s in build_scenarios() if s.scenario_id == "G_replanning_after_failure"][0]
    for lam in (0.0, 0.25, 0.50, 0.80):
        for seed in seeds:
            env_w = fail_sc.env_factory(seed)
            ctxs, nxts, rews = _collect_shared_warmup(env_w, fail_sc.warmup_steps, seed)
            disc = CausalDiscoveryEngine(prefer_gpu=True, seed=seed)
            src = env_w.state_names + env_w.action_names
            X = np.array([[c[n] for n in src] for c in ctxs], dtype=np.float64)
            Y = np.array([[n[v] for v in env_w.state_names] for n in nxts], dtype=np.float64)
            pmap, econf, _ = disc.discover_temporal_parents(X, Y, src, env_w.state_names, n_bootstrap=4)
            res = _run_single_episode(
                fail_sc,
                "causal_plan_full",
                seed,
                ctxs,
                nxts,
                rews,
                pmap,
                econf,
                risk_weight=lam,
                profile_memory=False,
            )
            rows.append({"sweep": "cvar_risk_weight", "param_value": lam, "system_id": "causal_plan_full", **res})

    out = {"rows": rows}
    with open(os.path.join(results_dir, "sensitivity_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def aggregate_and_test(
    raw_rows: List[Dict[str, Any]],
    reference_system: str = "causal_plan_full",
) -> Dict[str, Any]:
    """Aggregate per-seed raw records into 95% bootstrap CIs and Holm-Bonferroni paired tests."""
    by_sc_sys: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    scenarios = sorted({r["scenario_id"] for r in raw_rows})
    systems = sorted({r["system_id"] for r in raw_rows})

    for r in raw_rows:
        by_sc_sys.setdefault((r["scenario_id"], r["system_id"]), []).append(r)

    summary: Dict[str, Dict[str, Any]] = {}
    comparisons: List[Dict[str, Any]] = []

    for sc_id in scenarios:
        summary[sc_id] = {}
        for sys_id in systems:
            rows = sorted(by_sc_sys.get((sc_id, sys_id), []), key=lambda x: x["seed"])
            if not rows:
                continue
            cf_vals = [r["cf_prediction_mae"] for r in rows if np.isfinite(r["cf_prediction_mae"])]
            summary[sc_id][sys_id] = {
                "cumulative_reward": bootstrap_ci([r["cumulative_reward"] for r in rows]),
                "post_shift_mean_reward": bootstrap_ci([r["post_shift_mean_reward"] for r in rows]),
                "cvar10_reward": bootstrap_ci([r["cvar10_reward"] for r in rows]),
                "avg_decision_cost": bootstrap_ci([r["avg_decision_cost"] for r in rows]),
                "goal_achievement_rate": float(np.mean([r["goal_achieved"] for r in rows])),
                "planning_success_rate": float(np.mean([r["planning_success"] for r in rows])),
                "mean_safety_violations": float(np.mean([r["safety_violations"] for r in rows])),
                "adaptation_time_tau90": bootstrap_ci([r["adaptation_time_tau90"] for r in rows]),
                "recovery_ratio": bootstrap_ci([r["recovery_ratio"] for r in rows]),
                "cf_prediction_mae": bootstrap_ci(cf_vals) if cf_vals else None,
                "mean_shd": float(np.mean([r["shd_final"] for r in rows])),
                "localization_f1": float(np.mean([r["localization_f1"] for r in rows])),
                "mean_step_ms": bootstrap_ci([r["mean_step_ms"] for r in rows]),
                "peak_memory_kb": bootstrap_ci([r["peak_memory_kb"] for r in rows if r["peak_memory_kb"] > 0] or [0.0]),
            }

        # Paired statistical comparison: reference_system vs every other system
        ref_rows = sorted(by_sc_sys.get((sc_id, reference_system), []), key=lambda x: x["seed"])
        if not ref_rows:
            continue
        ref_vals = [r["cumulative_reward"] for r in ref_rows]
        sc_comps = []
        for sys_id in systems:
            if sys_id == reference_system:
                continue
            other_rows = sorted(by_sc_sys.get((sc_id, sys_id), []), key=lambda x: x["seed"])
            if not other_rows:
                continue
            other_vals = [r["cumulative_reward"] for r in other_rows]
            st = paired_statistical_test(ref_vals, other_vals)
            sc_comps.append(
                {
                    "scenario_id": sc_id,
                    "reference": reference_system,
                    "compared_to": sys_id,
                    **st,
                }
            )
        adj_p = holm_bonferroni([c["p_value"] for c in sc_comps])
        for c, ap in zip(sc_comps, adj_p):
            c["p_holm"] = float(ap)
            c["significant_005"] = bool(ap < 0.05)
        comparisons.extend(sc_comps)

    return {"summary": summary, "statistical_comparisons": comparisons}


def write_csv(rows: List[Dict[str, Any]], path: str) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def run_benchmark_suite(
    seeds: Sequence[int],
    systems: Sequence[str],
    scenario_filter: Optional[Sequence[str]],
    results_dir: str,
    run_name: str,
    save_checkpoints: bool = True,
) -> Dict[str, Any]:
    """Execute full multi-seed benchmark across selected scenarios and systems, persisting all artifacts."""
    os.makedirs(results_dir, exist_ok=True)
    ckpt_dir = os.path.join(results_dir, "checkpoints") if save_checkpoints else None
    all_scenarios = build_scenarios()
    scenarios = (
        [s for s in all_scenarios if s.scenario_id in set(scenario_filter)]
        if scenario_filter
        else all_scenarios
    )

    raw_rows: List[Dict[str, Any]] = []
    discovered_graphs_archive: Dict[str, Any] = {}

    for sc in scenarios:
        for seed in seeds:
            env_w = sc.env_factory(seed)
            ctxs, nxts, rews = _collect_shared_warmup(env_w, sc.warmup_steps, seed)
            disc = CausalDiscoveryEngine(prefer_gpu=True, seed=seed)
            src = env_w.state_names + env_w.action_names
            X = np.array([[c[n] for n in src] for c in ctxs], dtype=np.float64)
            Y = np.array([[n[v] for v in env_w.state_names] for n in nxts], dtype=np.float64)
            pmap, econf, rep = disc.discover_temporal_parents(
                X, Y, src, env_w.state_names, n_bootstrap=4, min_confidence=0.45
            )
            for v in env_w.state_names:
                if not pmap[v]:
                    pmap[v] = [v]

            if seed == seeds[0]:
                discovered_graphs_archive[sc.scenario_id] = {
                    "discovered_parents": pmap,
                    "ground_truth_edges": env_w.get_ground_truth_graph(),
                    "assumptions": rep.assumptions,
                }

            for sys_id in systems:
                row = _run_single_episode(
                    scenario=sc,
                    system_id=sys_id,
                    seed=seed,
                    warmup_ctx=ctxs,
                    warmup_nxt=nxts,
                    warmup_rewards=rews,
                    discovered_parents=pmap,
                    edge_conf=econf,
                    save_checkpoint_dir=(ckpt_dir if seed == seeds[0] else None),
                    profile_memory=(seed in seeds[:2]),
                )
                raw_rows.append(row)
        print(f"  [done] {run_name} :: {sc.scenario_id} ({len(seeds)} seeds)", flush=True)

    agg = aggregate_and_test(raw_rows, reference_system="causal_plan_full")
    manifest = collect_software_manifest()

    # Persist artifacts cleanly
    write_csv(raw_rows, os.path.join(results_dir, f"{run_name}_raw.csv"))
    with open(os.path.join(results_dir, f"{run_name}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_name": run_name,
                "seeds": list(seeds),
                "systems": list(systems),
                "scenarios": [s.scenario_id for s in scenarios],
                "summary": agg["summary"],
                "statistical_comparisons": agg["statistical_comparisons"],
            },
            f,
            indent=2,
        )
    with open(os.path.join(results_dir, f"{run_name}_causal_graphs.json"), "w", encoding="utf-8") as f:
        json.dump(discovered_graphs_archive, f, indent=2)
    with open(os.path.join(results_dir, "environment_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({**manifest, "dataset_catalog": get_catalog_dicts()}, f, indent=2)

    return {
        "raw_rows": raw_rows,
        "summary": agg["summary"],
        "statistical_comparisons": agg["statistical_comparisons"],
        "manifest": manifest,
    }
