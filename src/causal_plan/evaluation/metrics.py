"""Quantitative evaluation metrics for causal discovery, counterfactuals, and adaptive planning."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import spearmanr


def structural_hamming_distance(
    estimated_edges: Iterable[Tuple[str, str]],
    true_edges: Iterable[Tuple[str, str]],
) -> int:
    """Compute Structural Hamming Distance (additions + deletions) between directed edge sets."""
    est = set(estimated_edges)
    true = set(true_edges)
    return int(len(est - true) + len(true - est))


def edge_f1_score(
    estimated_edges: Iterable[Tuple[str, str]],
    true_edges: Iterable[Tuple[str, str]],
) -> Dict[str, float]:
    """Compute precision, recall, and F1 over directed causal edges."""
    est = set(estimated_edges)
    true = set(true_edges)
    tp = len(est & true)
    precision = tp / len(est) if est else (1.0 if not true else 0.0)
    recall = tp / len(true) if true else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def localization_f1(
    flagged_variables: Iterable[str],
    true_shifted_variables: Iterable[str],
) -> Dict[str, float]:
    """Evaluate precision, recall, and F1 of shifted-mechanism localization."""
    flagged: Set[str] = set(flagged_variables)
    truth: Set[str] = set(true_shifted_variables)
    tp = len(flagged & truth)
    precision = tp / len(flagged) if flagged else (1.0 if not truth else 0.0)
    recall = tp / len(truth) if truth else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def cvar(values: Sequence[float], alpha: float = 0.10) -> float:
    """Compute lower-tail Conditional Value-at-Risk (CVaR_alpha)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    k = max(1, int(np.ceil(float(np.clip(alpha, 0.01, 1.0)) * arr.size)))
    return float(np.mean(np.sort(arr)[:k]))


def cumulative_regret(returns: Sequence[float], oracle_return: float) -> float:
    """Compute cumulative regret relative to an oracle return benchmark."""
    arr = np.asarray(returns, dtype=np.float64)
    return float(np.sum(oracle_return - arr))


def recovery_time_tau90(
    post_shift_returns: Sequence[float],
    oracle_return: float,
    baseline_floor: Optional[float] = None,
    window: int = 5,
) -> Optional[int]:
    """Return steps/episodes required to recover >= 90% of oracle performance."""
    arr = np.asarray(post_shift_returns, dtype=np.float64)
    if arr.size == 0:
        return None
    floor = float(np.min(arr)) if baseline_floor is None else float(baseline_floor)
    threshold = floor + 0.90 * (oracle_return - floor)
    for idx in range(len(arr)):
        start = max(0, idx - window + 1)
        if float(np.mean(arr[start : idx + 1])) >= threshold:
            return int(idx + 1)
    return None


def twin_world_counterfactual_error(
    estimated_outcome: Dict[str, float],
    oracle_outcome: Dict[str, float],
) -> float:
    """Mean absolute error between estimated counterfactual state and ground-truth twin-world state."""
    common = [k for k in oracle_outcome if k in estimated_outcome]
    if not common:
        return 0.0
    errs = [abs(estimated_outcome[k] - oracle_outcome[k]) for k in common]
    return float(np.mean(errs))


def interventional_faithfulness_score(
    explained_attributions: Dict[str, float],
    true_interventional_deltas: Dict[str, float],
) -> float:
    """Spearman rank correlation between explained causal attributions and true interventional effects."""
    keys = [k for k in explained_attributions if k in true_interventional_deltas]
    if len(keys) < 2:
        return 1.0
    x = np.array([abs(explained_attributions[k]) for k in keys], dtype=np.float64)
    y = np.array([abs(true_interventional_deltas[k]) for k in keys], dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 1.0 if np.allclose(x, y, atol=1e-6) else 0.0
    corr, _ = spearmanr(x, y)
    return float(0.0 if np.isnan(corr) else corr)
