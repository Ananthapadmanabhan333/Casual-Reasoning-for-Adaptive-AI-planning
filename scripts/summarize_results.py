"""Summarize raw experimental artifacts from results/ into clean statistical tables."""

from __future__ import annotations

import json
import os
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(REPO_ROOT, "results")


def main() -> None:
    with open(os.path.join(RES, "main_benchmarks_summary.json"), encoding="utf-8") as f:
        main_data = json.load(f)
    with open(os.path.join(RES, "ablation_study_summary.json"), encoding="utf-8") as f:
        abl = json.load(f)
    with open(os.path.join(RES, "discovery_and_interventions.json"), encoding="utf-8") as f:
        di = json.load(f)
    with open(os.path.join(RES, "sensitivity_analysis.json"), encoding="utf-8") as f:
        sens = json.load(f)

    print("=== MAIN BENCHMARK METRICS (10 SEEDS) ===")
    for sc, sm in main_data["summary"].items():
        print(f"\n-- {sc} --")
        for sys_id in [
            "model_free_rl",
            "fixed_transition_model",
            "model_based_online",
            "causal_guided_static",
            "causal_plan_full",
        ]:
            m = sm[sys_id]
            cr = m["cumulative_reward"]
            cf = m["cf_prediction_mae"]["mean"] if m["cf_prediction_mae"] else float("nan")
            print(
                f"  {sys_id:22s} | Rew={cr['mean']:7.2f} [{cr['ci_low']:7.2f},{cr['ci_high']:7.2f}] | "
                f"Post={m['post_shift_mean_reward']['mean']:6.2f} | CVaR10={m['cvar10_reward']['mean']:6.2f} | "
                f"Cost={m['avg_decision_cost']['mean']:5.2f} | Goal={m['goal_achievement_rate']:.2f} | "
                f"Succ={m['planning_success_rate']:.2f} | Viol={m['mean_safety_violations']:4.1f} | "
                f"tau90={m['adaptation_time_tau90']['mean']:4.1f} | Recov={m['recovery_ratio']['mean']:.2f} | "
                f"CF_MAE={cf:.3f} | SHD={m['mean_shd']:4.1f} | LocF1={m['localization_f1']:.2f} | "
                f"ms={m['mean_step_ms']['mean']:5.1f} | KB={m['peak_memory_kb']['mean']:6.0f}"
            )

    print("\n=== MAIN STATISTICAL COMPARISONS (causal_plan_full vs key baselines) ===")
    for c in main_data["statistical_comparisons"]:
        if c["compared_to"] in ("model_based_online", "causal_guided_static", "model_free_rl", "fixed_transition_model"):
            print(
                f"  {c['scenario_id']:33s} vs {c['compared_to']:22s} | "
                f"diff={c['mean_diff']:+7.2f} | p={c['p_value']:.4f} | p_holm={c['p_holm']:.4f} | "
                f"delta={c['cliffs_delta']:+.2f} ({c['effect_magnitude']:10s}) | d={c['cohens_d']:+.2f} | sig={c['significant_005']}"
            )

    print("\n=== ABLATION STATISTICAL COMPARISONS ===")
    for c in abl["statistical_comparisons"]:
        print(
            f"  {c['scenario_id']:33s} vs {c['compared_to']:23s} | "
            f"diff={c['mean_diff']:+7.2f} | p_holm={c['p_holm']:.4f} | "
            f"delta={c['cliffs_delta']:+.2f} ({c['effect_magnitude']:10s}) | sig={c['significant_005']}"
        )

    print("\n=== CAUSAL DISCOVERY BENCHMARK (10 SEEDS) ===")
    for ds in ["linear_er_d6", "nonlinear_anm_d5", "asia_8node_discrete"]:
        for m in ["pc", "ges", "notears"]:
            rows = [r for r in di["discovery"] if r["dataset"] == ds and r["method"] == m]
            print(
                f"  {ds:20s} | {m:7s} | "
                f"SHD={np.mean([r['shd'] for r in rows]):4.2f}+-{np.std([r['shd'] for r in rows]):4.2f} | "
                f"DirF1={np.mean([r['directed_f1'] for r in rows]):.3f} | "
                f"SkelF1={np.mean([r['skeleton_f1'] for r in rows]):.3f} | "
                f"ms={np.mean([r['runtime_ms'] for r in rows]):6.1f}"
            )

    print("\n=== CONFOUNDED ATE BENCHMARK (10 SEEDS) ===")
    iv = di["interventions"]
    print(
        f"  True ATE={iv[0]['true_ate']:.3f} | "
        f"Est do-ATE={np.mean([r['estimated_ate_do'] for r in iv]):.3f} (MAE={np.mean([r['ate_abs_error'] for r in iv]):.4f}) | "
        f"Naive Obs={np.mean([r['naive_observational_est'] for r in iv]):.3f} (MAE={np.mean([r['naive_abs_error'] for r in iv]):.4f}) | "
        f"BiasRemoved={np.mean([r['confounding_bias_removed'] for r in iv]):.3f}"
    )

    print("\n=== COUNTERFACTUAL IDENTIFIABILITY STRESS TEST ===")
    for nm in ["additive_gaussian", "non_identifiable_bimodal"]:
        for rho in [0.0, 0.85]:
            rows = [r for r in di["counterfactual_stress"] if r["noise_mode"] == nm and r["persistence_rho"] == rho]
            print(
                f"  {nm:25s} | rho={rho:.2f} | status={rows[0]['identifiability_status']:25s} | "
                f"TW_MAE={np.mean([r['twin_world_mae'] for r in rows]):.4f} | "
                f"epi_std={np.mean([r['mean_epistemic_std'] for r in rows]):.4f}"
            )

    print("\n=== SENSITIVITY ANALYSIS (6 SEEDS) ===")
    for sw in ["sparsity", "cvar_risk_weight"]:
        vals = sorted({r["param_value"] for r in sens["rows"] if r["sweep"] == sw})
        for v in vals:
            for sys_id in sorted({r["system_id"] for r in sens["rows"] if r["sweep"] == sw and r["param_value"] == v}):
                rows = [r for r in sens["rows"] if r["sweep"] == sw and r["param_value"] == v and r["system_id"] == sys_id]
                print(
                    f"  {sw:16s} | val={v:.2f} | {sys_id:20s} | "
                    f"Rew={np.mean([r['cumulative_reward'] for r in rows]):7.2f} | "
                    f"CVaR10={np.mean([r['cvar10_reward'] for r in rows]):6.2f} | "
                    f"Viol={np.mean([r['safety_violations'] for r in rows]):4.1f}"
                )

    ckpt_count = len(os.listdir(os.path.join(RES, "checkpoints")))
    print(f"\n=== SAVED ARTIFACTS ===\n  Checkpoints saved: {ckpt_count}")
    for fn in sorted(os.listdir(RES)):
        p = os.path.join(RES, fn)
        if os.path.isfile(p):
            print(f"  {fn:40s} ({os.path.getsize(p):,} bytes)")


if __name__ == "__main__":
    main()
