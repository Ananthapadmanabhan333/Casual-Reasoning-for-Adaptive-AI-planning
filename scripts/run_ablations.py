"""Reproducible CLI runner for CAUSAL-PLAN 6-component ablation studies."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from benchmarks.runner import run_benchmark_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CAUSAL-PLAN component ablation studies.")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(REPO_ROOT, "experiments", "ablation_config.json"),
        help="Path to JSON ablation configuration file.",
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=0,
        help="Optional cap on number of seeds (0 = use full config).",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seeds = cfg["seeds"]
    if args.max_seeds > 0:
        seeds = seeds[: args.max_seeds]

    results_dir = os.path.join(REPO_ROOT, cfg.get("results_dir", "results"))
    os.makedirs(results_dir, exist_ok=True)
    t0 = time.perf_counter()

    print(f"[CAUSAL-PLAN] Starting ablation suite ({len(seeds)} seeds, {len(cfg['scenarios'])} scenarios, {len(cfg['systems'])} variants)...")
    res = run_benchmark_suite(
        seeds=seeds,
        systems=cfg["systems"],
        scenario_filter=cfg["scenarios"],
        results_dir=results_dir,
        run_name=cfg["experiment_name"],
        save_checkpoints=False,
    )
    print(f"[CAUSAL-PLAN] Ablation suite complete in {time.perf_counter() - t0:.1f}s.\n")

    for sc_id, sys_map in res["summary"].items():
        full_mean = sys_map["causal_plan_full"]["cumulative_reward"]["mean"]
        print(f"Scenario: {sc_id} (Full CAUSAL-PLAN = {full_mean:.2f})")
        for sys_id, metrics in sys_map.items():
            if sys_id == "causal_plan_full":
                continue
            m = metrics["cumulative_reward"]["mean"]
            delta = m - full_mean
            print(
                f"  - {sys_id:25s}: mean={m:7.2f} (delta={delta:+7.2f}) | "
                f"CVaR10={metrics['cvar10_reward']['mean']:6.2f} | "
                f"Viol={metrics['mean_safety_violations']:.2f} | "
                f"Latency={metrics['mean_step_ms']['mean']:5.1f}ms"
            )


if __name__ == "__main__":
    main()
