"""CAUSAL-PLAN experimental laboratory and benchmarking package."""

from benchmarks.baselines import ModelFreeRLBaseline, build_planner_system
from benchmarks.runner import (
    ABLATION_SYSTEMS,
    BASELINE_SYSTEMS,
    run_benchmark_suite,
    run_discovery_and_intervention_benchmarks,
    run_sensitivity_analysis,
)
from benchmarks.scenarios import ScenarioConfig, build_scenarios
from benchmarks.stats import bootstrap_ci, cliffs_delta, cohens_d, holm_bonferroni, paired_statistical_test

__all__ = [
    "ModelFreeRLBaseline",
    "build_planner_system",
    "ScenarioConfig",
    "build_scenarios",
    "BASELINE_SYSTEMS",
    "ABLATION_SYSTEMS",
    "run_benchmark_suite",
    "run_discovery_and_intervention_benchmarks",
    "run_sensitivity_analysis",
    "bootstrap_ci",
    "cliffs_delta",
    "cohens_d",
    "holm_bonferroni",
    "paired_statistical_test",
]
