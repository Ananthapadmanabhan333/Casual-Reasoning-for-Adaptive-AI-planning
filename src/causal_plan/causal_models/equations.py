"""Structural equation models with aleatoric/epistemic uncertainty and abduction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from causal_plan.device import get_device


class StructuralEquation(ABC):
    """Abstract structural equation V_i <- f_i(Pa(V_i), U_i) with uncertainty & abduction."""

    def __init__(self, target: str, parents: List[str], noise_std: float = 0.1) -> None:
        self.target = target
        self.parents = list(parents)
        self.noise_std = float(max(noise_std, 1e-4))
        self.is_fitted: bool = False
        self.n_samples_fitted: int = 0
        self.identifiable_abduction: bool = True

    def _extract_parent_vec(self, context: Dict[str, float]) -> np.ndarray:
        if not self.parents:
            return np.zeros((1, 0), dtype=np.float64)
        return np.array([[float(context[p]) for p in self.parents]], dtype=np.float64)

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit structural mechanism parameters and epistemic uncertainty from data."""

    @abstractmethod
    def predict_distribution(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(mean, aleatoric_std, epistemic_std)`` for batch matrix X."""

    @abstractmethod
    def predict_member(self, X: np.ndarray, member_idx: int = 0) -> np.ndarray:
        """Predict deterministic mean under posterior sample / ensemble member ``member_idx``."""

    def predict_single(self, context: Dict[str, float]) -> Tuple[float, float, float]:
        X = self._extract_parent_vec(context)
        mean, ale, epi = self.predict_distribution(X)
        return float(mean[0]), float(ale[0]), float(epi[0])

    def evaluate(
        self,
        context: Dict[str, float],
        exogenous: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        member_idx: Optional[int] = None,
    ) -> float:
        """Evaluate f_i(Pa(i), U_i) for a single context dictionary."""
        X = self._extract_parent_vec(context)
        if member_idx is not None:
            mean = float(self.predict_member(X, member_idx=member_idx)[0])
            ale = self.noise_std
        else:
            m_arr, ale_arr, _ = self.predict_distribution(X)
            mean, ale = float(m_arr[0]), float(ale_arr[0])

        if exogenous is not None:
            return float(mean + exogenous)
        if rng is not None:
            return float(mean + rng.normal(0.0, ale))
        return float(mean)

    def nll(self, context: Dict[str, float], observed: float) -> float:
        """Standardized Gaussian negative log-predictive density (causal surprise)."""
        mean, ale, epi = self.predict_single(context)
        total_var = max(ale**2 + epi**2, 1e-6)
        return float(0.5 * (np.log(2.0 * np.pi * total_var) + ((observed - mean) ** 2) / total_var))

    def abduct(
        self, context: Dict[str, float], observed: float
    ) -> Tuple[float, float, str]:
        """Infer latent exogenous noise U_i given parents and observed outcome."""
        mean, _, epi = self.predict_single(context)
        u_hat = float(observed - mean)
        status = "identifiable" if self.identifiable_abduction else "non_identifiable_fallback"
        return u_hat, float(epi), status

    def inflate_uncertainty(self, factor: float = 3.0) -> None:
        """Inflate epistemic uncertainty upon detected shift so planner hedges safely."""
        self.noise_std = min(self.noise_std * factor, 5.0)


class BayesianLinearEquation(StructuralEquation):
    """Bayesian Ridge Linear-Gaussian structural equation with exact epistemic covariance."""

    def __init__(
        self,
        target: str,
        parents: List[str],
        prior_precision: float = 1.0,
        noise_std: float = 0.1,
        n_posterior_samples: int = 8,
        seed: int = 42,
    ) -> None:
        super().__init__(target=target, parents=parents, noise_std=noise_std)
        self.prior_precision = prior_precision
        self.n_posterior_samples = n_posterior_samples
        self._rng = np.random.default_rng(seed)
        k = len(parents) + 1
        self.mean_w = np.zeros(k, dtype=np.float64)
        self.cov_w = np.eye(k, dtype=np.float64) / max(prior_precision, 1e-6)
        self._w_samples = self._draw_weight_samples()

    def _design(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if X.shape[1] == 0:
            return np.ones((n, 1), dtype=np.float64)
        return np.column_stack([np.ones(n, dtype=np.float64), X])

    def _draw_weight_samples(self) -> np.ndarray:
        try:
            return self._rng.multivariate_normal(
                self.mean_w, self.cov_w + 1e-8 * np.eye(len(self.mean_w)), size=self.n_posterior_samples
            )
        except np.linalg.LinAlgError:
            std = np.sqrt(np.maximum(np.diag(self.cov_w), 1e-8))
            return self.mean_w[None, :] + self._rng.normal(0.0, std, size=(self.n_posterior_samples, len(self.mean_w)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        Phi = self._design(np.asarray(X, dtype=np.float64))
        y_vec = np.asarray(y, dtype=np.float64).reshape(-1)
        n, k = Phi.shape
        # Initial OLS/ridge residual estimate for empirical Bayes noise variance
        reg = self.prior_precision * np.eye(k, dtype=np.float64)
        w_init = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y_vec)
        resid = y_vec - Phi @ w_init
        dof = max(1, n - k)
        sigma2 = max(float(np.sum(resid**2) / dof), 1e-4)
        self.noise_std = float(np.sqrt(sigma2))

        precision = (1.0 / sigma2) * (Phi.T @ Phi) + self.prior_precision * np.eye(k, dtype=np.float64)
        self.cov_w = np.linalg.inv(precision)
        self.mean_w = self.cov_w @ ((1.0 / sigma2) * (Phi.T @ y_vec))
        self._w_samples = self._draw_weight_samples()
        self.is_fitted = True
        self.n_samples_fitted = int(n)

    def predict_distribution(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Phi = self._design(np.asarray(X, dtype=np.float64))
        mean = Phi @ self.mean_w
        epi_var = np.einsum("ni,ij,nj->n", Phi, self.cov_w, Phi)
        epi_std = np.sqrt(np.maximum(epi_var, 1e-10))
        ale_std = np.full_like(mean, self.noise_std)
        return mean, ale_std, epi_std

    def predict_member(self, X: np.ndarray, member_idx: int = 0) -> np.ndarray:
        Phi = self._design(np.asarray(X, dtype=np.float64))
        w = self._w_samples[member_idx % len(self._w_samples)]
        return Phi @ w

    def inflate_uncertainty(self, factor: float = 3.0) -> None:
        self.cov_w = np.minimum(self.cov_w * (factor**2), 25.0)
        self._w_samples = self._draw_weight_samples()


class NonlinearEnsembleEquation(StructuralEquation):
    """PyTorch GPU/CPU bootstrapped MLP ensemble capturing nonlinear structural equations."""

    def __init__(
        self,
        target: str,
        parents: List[str],
        hidden_dim: int = 32,
        n_members: int = 5,
        lr: float = 1e-2,
        epochs: int = 120,
        prefer_gpu: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__(target=target, parents=parents, noise_std=0.1)
        self.hidden_dim = hidden_dim
        self.n_members = n_members
        self.lr = lr
        self.epochs = epochs
        self.device = get_device(prefer_gpu=prefer_gpu)
        self.seed = seed
        self._in_dim = max(1, len(parents))
        self._x_mean = np.zeros((1, self._in_dim), dtype=np.float32)
        self._x_std = np.ones((1, self._in_dim), dtype=np.float32)
        self._y_mean = 0.0
        self._y_std = 1.0
        self.models: List[nn.Module] = self._build_ensemble()

    def _build_ensemble(self) -> List[nn.Module]:
        models: List[nn.Module] = []
        for idx in range(self.n_members):
            torch.manual_seed(self.seed + idx * 17)
            net = nn.Sequential(
                nn.Linear(self._in_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 1),
            ).to(self.device)
            models.append(net)
        return models

    def _prep_x(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.shape[1] == 0:
            return np.zeros((arr.shape[0], 1), dtype=np.float32)
        return arr

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_arr = self._prep_x(X)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        n = X_arr.shape[0]
        self._x_mean = X_arr.mean(axis=0, keepdims=True)
        self._x_std = np.where(X_arr.std(axis=0, keepdims=True) < 1e-6, 1.0, X_arr.std(axis=0, keepdims=True))
        self._y_mean = float(y_arr.mean())
        self._y_std = float(y_arr.std()) if float(y_arr.std()) > 1e-6 else 1.0

        X_norm = (X_arr - self._x_mean) / self._x_std
        y_norm = (y_arr - self._y_mean) / self._y_std

        self.models = self._build_ensemble()
        rng = np.random.default_rng(self.seed)
        X_all_t = torch.tensor(X_norm, dtype=torch.float32, device=self.device)
        y_all_t = torch.tensor(y_norm, dtype=torch.float32, device=self.device)

        val_resids = []
        for m_idx, net in enumerate(self.models):
            boot_idx = rng.integers(0, n, size=n) if n >= 10 else np.arange(n)
            xb = X_all_t[boot_idx]
            yb = y_all_t[boot_idx]
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
            net.train()
            for _ in range(self.epochs):
                opt.zero_grad()
                pred = net(xb)
                loss = torch.mean((pred - yb) ** 2)
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                pred_all = net(X_all_t).cpu().numpy() * self._y_std + self._y_mean
                val_resids.append(y_arr - pred_all)

        mean_resid = np.mean(val_resids, axis=0)
        self.noise_std = float(max(np.std(mean_resid), 1e-3))
        self.is_fitted = True
        self.n_samples_fitted = int(n)

    def predict_distribution(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_arr = self._prep_x(X)
        X_norm = (X_arr - self._x_mean) / self._x_std
        X_t = torch.tensor(X_norm, dtype=torch.float32, device=self.device)
        preds = []
        with torch.no_grad():
            for net in self.models:
                net.eval()
                out = net(X_t).cpu().numpy().reshape(-1) * self._y_std + self._y_mean
                preds.append(out)
        stack = np.stack(preds, axis=0)
        mean = np.mean(stack, axis=0)
        epi_std = np.maximum(np.std(stack, axis=0), 1e-4)
        ale_std = np.full_like(mean, self.noise_std)
        return mean, ale_std, epi_std

    def predict_member(self, X: np.ndarray, member_idx: int = 0) -> np.ndarray:
        X_arr = self._prep_x(X)
        X_norm = (X_arr - self._x_mean) / self._x_std
        X_t = torch.tensor(X_norm, dtype=torch.float32, device=self.device)
        net = self.models[member_idx % len(self.models)]
        net.eval()
        with torch.no_grad():
            return (net(X_t).cpu().numpy().reshape(-1) * self._y_std + self._y_mean).astype(np.float64)


class DiscreteGumbelMaxEquation(StructuralEquation):
    """Discrete categorical SCM mechanism with Dirichlet epistemic uncertainty and Gumbel-Max abduction."""

    def __init__(
        self,
        target: str,
        parents: List[str],
        cardinality: int,
        dirichlet_alpha: float = 0.5,
        seed: int = 42,
    ) -> None:
        super().__init__(target=target, parents=parents, noise_std=0.25)
        self.cardinality = cardinality
        self.dirichlet_alpha = dirichlet_alpha
        self._rng = np.random.default_rng(seed)
        self.counts: Dict[Tuple[int, ...], np.ndarray] = {}
        self.global_counts = np.full(cardinality, dirichlet_alpha, dtype=np.float64)

    def _key(self, x_row: np.ndarray) -> Tuple[int, ...]:
        return tuple(int(round(v)) for v in x_row)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
        self.counts = {}
        self.global_counts = np.full(self.cardinality, self.dirichlet_alpha, dtype=np.float64)
        for i in range(len(y_arr)):
            key = self._key(X_arr[i]) if X_arr.shape[1] > 0 else ()
            if key not in self.counts:
                self.counts[key] = np.full(self.cardinality, self.dirichlet_alpha, dtype=np.float64)
            cls = int(np.clip(y_arr[i], 0, self.cardinality - 1))
            self.counts[key][cls] += 1.0
            self.global_counts[cls] += 1.0
        self.is_fitted = True
        self.n_samples_fitted = int(len(y_arr))

    def predict_probs(self, context: Dict[str, float]) -> Tuple[np.ndarray, float]:
        key = tuple(int(round(context[p])) for p in self.parents)
        alpha_vec = self.counts.get(key, self.global_counts)
        total = float(np.sum(alpha_vec))
        probs = alpha_vec / total
        # Epistemic concentration proxy: higher when total pseudo-count is small
        epi = float(np.sqrt(1.0 / max(total, 1.0)))
        return probs, epi

    def predict_distribution(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = X.shape[0]
        means = np.zeros(n, dtype=np.float64)
        ales = np.zeros(n, dtype=np.float64)
        epis = np.zeros(n, dtype=np.float64)
        cats = np.arange(self.cardinality, dtype=np.float64)
        for i in range(n):
            ctx = {p: float(X[i, j]) for j, p in enumerate(self.parents)}
            probs, epi = self.predict_probs(ctx)
            mean = float(np.sum(probs * cats))
            var = float(np.sum(probs * (cats - mean) ** 2))
            means[i] = mean
            ales[i] = float(np.sqrt(max(var, 1e-4)))
            epis[i] = epi
        return means, ales, epis

    def predict_member(self, X: np.ndarray, member_idx: int = 0) -> np.ndarray:
        rng = np.random.default_rng(1000 + member_idx)
        n = X.shape[0]
        out = np.zeros(n, dtype=np.float64)
        cats = np.arange(self.cardinality, dtype=np.float64)
        for i in range(n):
            key = self._key(X[i]) if X.shape[1] > 0 else ()
            alpha_vec = self.counts.get(key, self.global_counts)
            p_draw = rng.dirichlet(alpha_vec)
            out[i] = float(np.sum(p_draw * cats))
        return out

    def nll(self, context: Dict[str, float], observed: float) -> float:
        probs, _ = self.predict_probs(context)
        cls = int(np.clip(round(observed), 0, self.cardinality - 1))
        return float(-np.log(max(probs[cls], 1e-6)))

    def abduct_gumbel_posterior(
        self,
        context: Dict[str, float],
        observed_class: int,
        n_samples: int = 64,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Sample Gumbel noise vectors conditioned on argmax(log p + g) == observed_class.

        Uses exact truncated Gumbel posterior sampling (Oberst & Sontag, ICML 2019).
        """
        gen = rng or self._rng
        probs, _ = self.predict_probs(context)
        logits = np.log(np.clip(probs, 1e-9, 1.0))
        k = int(np.clip(observed_class, 0, self.cardinality - 1))
        # Exact posterior: top value M ~ Gumbel(logsumexp(logits)=0, 1); g_k = M - logits[k]
        # For j != k, shifted g_j + logits[j] ~ TruncatedGumbel(logits[j], max=M)
        u_top = gen.uniform(1e-9, 1.0 - 1e-9, size=(n_samples, 1))
        M = -np.log(-np.log(u_top))  # Gumbel(0, 1)
        g_samples = np.zeros((n_samples, self.cardinality), dtype=np.float64)
        g_samples[:, k] = (M[:, 0] - logits[k])
        for j in range(self.cardinality):
            if j == k:
                continue
            u_j = gen.uniform(1e-9, 1.0 - 1e-9, size=(n_samples,))
            # Truncated Gumbel with location logits[j] truncated above at M
            val = -np.log(np.exp(-M[:, 0]) - np.log(u_j) / np.clip(probs[j], 1e-9, 1.0))
            g_samples[:, j] = val - logits[j]
        return g_samples


class ExplicitFunctionEquation(StructuralEquation):
    """Analytic/explicit structural equation f(parents, u) for exact SCM construction."""

    def __init__(
        self,
        target: str,
        parents: List[str],
        fn: Callable[[Dict[str, float], float], float],
        noise_std: float = 0.1,
    ) -> None:
        super().__init__(target=target, parents=parents, noise_std=noise_std)
        self.fn = fn
        self.is_fitted = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.is_fitted = True
        self.n_samples_fitted = int(len(y))

    def predict_distribution(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = X.shape[0]
        means = np.zeros(n, dtype=np.float64)
        for i in range(n):
            ctx = {p: float(X[i, j]) for j, p in enumerate(self.parents)}
            means[i] = float(self.fn(ctx, 0.0))
        return means, np.full(n, self.noise_std), np.zeros(n, dtype=np.float64)

    def predict_member(self, X: np.ndarray, member_idx: int = 0) -> np.ndarray:
        means, _, _ = self.predict_distribution(X)
        return means

    def evaluate(
        self,
        context: Dict[str, float],
        exogenous: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        member_idx: Optional[int] = None,
    ) -> float:
        u = (
            float(exogenous)
            if exogenous is not None
            else (float(rng.normal(0.0, self.noise_std)) if rng is not None else 0.0)
        )
        return float(self.fn(context, u))
