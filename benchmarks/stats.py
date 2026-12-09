"""Statistical validation utilities: bootstrap CIs, nonparametric tests, effect sizes, Holm-Bonferroni."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean, std, median, and percentile bootstrap 95% confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": v, "std": 0.0, "median": v, "ci_low": v, "ci_high": v, "n": 1}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "median": float(np.median(arr)),
        "ci_low": lo,
        "ci_high": hi,
        "n": int(arr.size),
    }


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> Tuple[float, str]:
    """Compute Cliff's delta nonparametric effect size in [-1, 1] and magnitude category."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size == 0 or ay.size == 0:
        return 0.0, "negligible"
    diff = ax[:, None] - ay[None, :]
    greater = float(np.sum(diff > 0))
    less = float(np.sum(diff < 0))
    delta = (greater - less) / float(ax.size * ay.size)
    ad = abs(delta)
    if ad < 0.147:
        mag = "negligible"
    elif ad < 0.33:
        mag = "small"
    elif ad < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return float(delta), mag


def cohens_d(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Cohen's d standardized mean difference."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size < 2 or ay.size < 2:
        return 0.0
    vx = float(np.var(ax, ddof=1))
    vy = float(np.var(ay, ddof=1))
    pooled = np.sqrt(max(((ax.size - 1) * vx + (ay.size - 1) * vy) / max(1, ax.size + ay.size - 2), 1e-12))
    return float((np.mean(ax) - np.mean(ay)) / pooled)


def paired_statistical_test(
    treatment: Sequence[float],
    baseline: Sequence[float],
    seed: int = 42,
) -> Dict[str, Any]:
    """Run paired Wilcoxon signed-rank test (or Mann-Whitney fallback), effect sizes, and diff CI."""
    tx = np.asarray(treatment, dtype=np.float64)
    bx = np.asarray(baseline, dtype=np.float64)
    delta, mag = cliffs_delta(tx, bx)
    d_val = cohens_d(tx, bx)

    if tx.size == bx.size and tx.size >= 4:
        diffs = tx - bx
        diff_ci = bootstrap_ci(diffs, seed=seed)
        if np.allclose(diffs, 0.0, atol=1e-12):
            p_val = 1.0
            test_name = "wilcoxon_zero_diff"
        else:
            try:
                _, p_val = wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
                p_val = float(p_val)
                test_name = "wilcoxon_signed_rank"
            except Exception:
                _, p_val = mannwhitneyu(tx, bx, alternative="two-sided")
                p_val = float(p_val)
                test_name = "mann_whitney_u"
    else:
        diff_ci = {"mean": float(np.mean(tx) - np.mean(bx)), "ci_low": 0.0, "ci_high": 0.0}
        if tx.size >= 2 and bx.size >= 2:
            _, p_val = mannwhitneyu(tx, bx, alternative="two-sided")
            p_val = float(p_val)
            test_name = "mann_whitney_u"
        else:
            p_val = 1.0
            test_name = "insufficient_n"

    return {
        "test": test_name,
        "p_value": float(p_val),
        "mean_diff": float(np.mean(tx) - np.mean(bx)),
        "diff_ci_low": float(diff_ci["ci_low"]),
        "diff_ci_high": float(diff_ci["ci_high"]),
        "cliffs_delta": delta,
        "effect_magnitude": mag,
        "cohens_d": d_val,
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down family-wise error rate adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted
