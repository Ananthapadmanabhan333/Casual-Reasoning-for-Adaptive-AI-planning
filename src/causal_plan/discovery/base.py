"""Shared utilities for missing-data handling and graph evaluation in causal discovery."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.impute import KNNImputer


def handle_missing_data(
    data: np.ndarray, strategy: str = "median"
) -> Tuple[np.ndarray, float, List[str]]:
    """Clean NaN/inf entries according to the requested imputation strategy.

    Returns ``(clean_data, missing_fraction, warnings)``.
    """
    arr = np.asarray(data, dtype=np.float64).copy()
    arr[~np.isfinite(arr)] = np.nan
    total = arr.size
    missing_count = int(np.isnan(arr).sum())
    missing_fraction = float(missing_count / max(1, total))
    warnings: List[str] = []

    if missing_count == 0:
        return arr, 0.0, warnings

    if missing_fraction > 0.20:
        warnings.append(
            f"High missingness ({missing_fraction:.1%}); causal edge estimates may suffer "
            "selection or imputation bias unless Missing-At-Random (MAR) holds."
        )

    if strategy == "complete_case":
        mask = ~np.isnan(arr).any(axis=1)
        clean = arr[mask]
        if len(clean) < 5:
            warnings.append("Complete-case deletion left <5 rows; falling back to median imputation.")
            strategy = "median"
        else:
            return clean, missing_fraction, warnings

    if strategy == "knn":
        n_neighbors = max(1, min(5, arr.shape[0] - 1))
        imputer = KNNImputer(n_neighbors=n_neighbors)
        clean = imputer.fit_transform(arr)
        return clean, missing_fraction, warnings

    if strategy == "mean":
        col_stats = np.nanmean(arr, axis=0)
    else:
        col_stats = np.nanmedian(arr, axis=0)
    col_stats = np.where(np.isnan(col_stats), 0.0, col_stats)
    inds = np.where(np.isnan(arr))
    arr[inds] = np.take(col_stats, inds[1])
    return arr, missing_fraction, warnings


def fisher_z_pvalue(corr: float, n: int, cond_size: int) -> float:
    """Two-sided Fisher-Z p-value for conditional independence testing."""
    from scipy.stats import norm

    dof = n - cond_size - 3
    if dof <= 0:
        return 1.0
    c = float(np.clip(corr, -0.999999, 0.999999))
    z = 0.5 * np.log((1.0 + c) / (1.0 - c)) * np.sqrt(dof)
    return float(2.0 * (1.0 - norm.cdf(abs(z))))


def partial_correlation(data: np.ndarray, i: int, j: int, cond: List[int]) -> float:
    """Compute sample partial correlation between columns i and j given cond."""
    if not cond:
        ci = data[:, i]
        cj = data[:, j]
        si, sj = np.std(ci), np.std(cj)
        if si < 1e-12 or sj < 1e-12:
            return 0.0
        return float(np.corrcoef(ci, cj)[0, 1])

    X_cond = data[:, cond]
    X_design = np.column_stack([np.ones(data.shape[0]), X_cond])
    beta_i, *_ = np.linalg.lstsq(X_design, data[:, i], rcond=None)
    beta_j, *_ = np.linalg.lstsq(X_design, data[:, j], rcond=None)
    res_i = data[:, i] - X_design @ beta_i
    res_j = data[:, j] - X_design @ beta_j
    si, sj = np.std(res_i), np.std(res_j)
    if si < 1e-12 or sj < 1e-12:
        return 0.0
    return float(np.corrcoef(res_i, res_j)[0, 1])


def local_bic_score(X: np.ndarray, target: int, parents: List[int]) -> float:
    """Gaussian BIC score (higher is better) for node ``target`` given ``parents``."""
    n = X.shape[0]
    y = X[:, target]
    if not parents:
        resid = y - np.mean(y)
        k = 1
    else:
        design = np.column_stack([np.ones(n), X[:, parents]])
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ beta
        k = len(parents) + 1
    rss = float(np.sum(resid**2))
    sigma2 = max(rss / max(1, n), 1e-12)
    return float(-n * np.log(sigma2) - k * np.log(max(n, 2)))
