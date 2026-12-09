"""Reproducible CLI runner for CAUSAL-PLAN main experiments, discovery/ATE benchmarks, and sensitivity sweeps."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Ensure repo root is importable when invoked as python scripts/run_experiments.py
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from benchmarks.runner import (
    run_benchmark_suite,
    run_discovery_and_intervention_benchmarks,
    run_sensitivity_analysis,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CAUSAL-PLAN experimental benchmark laboratory.")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(REPO_ROOT, "experiments", "main_benchmark_config.json"),
        help="Path to JSON experiment configuration file.",
    )
    parser.add_argument(
        "--max-seeds",
        type=int,
        default=0,
        help="Optional cap on number of seeds for quick smoke tests (0 = use full config).",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    seeds = cfg["seeds"]
    sens_seeds = cfg.get("sensitivity_seeds", seeds[:6])
    if args.max_seeds > 0:
        seeds = seeds[: args.max_seeds]
        sens_seeds = sens_seeds[: args.max_seeds]

    results_dir = os.path.join(REPO_ROOT, cfg.get("results_dir", "results"))
    os.makedirs(results_dir, exist_ok=True)
    t0 = time.perf_counter()

    print(
        f"[CAUSAL-PLAN] Starting main benchmark suite ({len(seeds)} seeds, "
        f"{len(cfg['scenarios'])} scenarios, {len(cfg['systems'])} systems)...",
        flush=True,
    )
    main_res = run_benchmark_suite(
        seeds=seeds,
        systems=cfg["systems"],
        scenario_filter=cfg["scenarios"],
        results_dir=results_dir,
        run_name=cfg["experiment_name"],
        save_checkpoints=True,
    )
    print(f"[CAUSAL-PLAN] Main scenarios complete in {time.perf_counter() - t0:.1f}s.")

    if cfg.get("run_discovery_and_interventions", True):
        t1 = time.perf_counter()
        print("[CAUSAL-PLAN] Running causal discovery, ATE intervention, and counterfactual stress benchmarks...")
        run_discovery_and_intervention_benchmarks(seeds=seeds, results_dir=results_dir)
        print(f"[CAUSAL-PLAN] Discovery & intervention benchmarks complete in {time.perf_counter() - t1:.1f}s.")

    if cfg.get("run_sensitivity", True):
        t2 = time.perf_counter()
        print(f"[CAUSAL-PLAN] Running sensitivity analysis ({len(sens_seeds)} seeds)...")
        run_sensitivity_analysis(seeds=sens_seeds, results_dir=results_dir)
        print(f"[CAUSAL-PLAN] Sensitivity analysis complete in {time.perf_counter() - t2:.1f}s.")

    print(f"\n[CAUSAL-PLAN] Summary of Cumulative Reward (Mean across {len(seeds)} seeds):")
    for sc_id, sys_map in main_res["summary"].items():
        parts = [
            f"{sys_id}={metrics['cumulative_reward']['mean']:.2f}"
            for sys_id, metrics in sys_map.items()
        ]
        print(f"  {sc_id:34s} | " + " | ".join(parts))

    print(f"\n[CAUSAL-PLAN] All raw artifacts saved under: {results_dir}")


if __name__ == "__main__":
    main()
