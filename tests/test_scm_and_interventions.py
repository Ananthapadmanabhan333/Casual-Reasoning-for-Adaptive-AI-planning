"""Unit tests for SCMs, dependency tracking, conditioning vs. interventions, and DoWhy bridge."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causal_plan.causal_models import (
    BayesianLinearEquation,
    ExplicitFunctionEquation,
    NonlinearEnsembleEquation,
    StructuralCausalModel,
    estimate_effect_dowhy,
)
from causal_plan.interventions import InterventionEngine
from causal_plan.types import InterventionSpec


def _build_confounded_scm() -> StructuralCausalModel:
    """Classic confounded SCM:
      U ~ N(0, 1)
      X = 2.0 * U + e_x   (e_x ~ N(0, 0.3^2))
      Y = 0.5 * X + 2.5 * U + e_y  (e_y ~ N(0, 0.2^2))

    True interventional effect E[Y | do(X=x)] = 0.5 * x.
    Observational E[Y | X=x] is heavily upward-biased (~1.72 * x) due to confounder U.
    """
    scm = StructuralCausalModel(name="confounded_scm", is_temporal=False)
    scm.add_exogenous("U", mean=0.0, std=1.0)
    scm.add_endogenous(
        "X",
        ExplicitFunctionEquation("X", ["U"], lambda ctx, u: 2.0 * ctx["U"] + u, noise_std=0.3),
    )
    scm.add_endogenous(
        "Y",
        ExplicitFunctionEquation("Y", ["X", "U"], lambda ctx, u: 0.5 * ctx["X"] + 2.5 * ctx["U"] + u, noise_std=0.2),
    )
    return scm


def test_scm_dependency_tracking_and_cycle_prevention() -> None:
    scm = _build_confounded_scm()
    assert set(scm.parents("Y")) == {"X", "U"}
    assert "Y" in scm.descendants("U")
    assert "U" in scm.ancestors("Y")
    assert scm.is_d_separated({"X"}, {"Y"}, set()) is False
    assert set(scm.markov_blanket("X")) == {"U", "Y"}

    # Attempting to introduce a cycle must raise ValueError
    with pytest.raises(ValueError, match="cycle"):
        scm.add_endogenous(
            "U",
            ExplicitFunctionEquation("U", ["Y"], lambda ctx, u: ctx["Y"] + u, noise_std=0.1),
        )


def test_observational_conditioning_differs_from_do_intervention() -> None:
    scm = _build_confounded_scm()
    ie = InterventionEngine(seed=42)

    comp = ie.compare_observation_vs_intervention(
        scm=scm, variable="X", value=2.0, target="Y", n_samples=4000, bandwidth=0.25
    )
    # True E[Y | do(X=2)] = 0.5 * 2 = 1.0
    assert abs(comp["interventional_mean"] - 1.0) < 0.15
    # Confounded E[Y | X=2] should be substantially higher (~3.4)
    assert comp["observational_mean"] > 2.4
    assert comp["confounding_divergence"] > 1.2

    ate_res = ie.estimate_ate(scm, treatment="X", outcome="Y", treat_val=2.0, control_val=0.0, n_samples=3000)
    # True ATE(2 vs 0) = 0.5 * 2 = 1.0
    assert abs(ate_res["ate"] - 1.0) < 0.18


def test_bayesian_linear_and_nonlinear_mlp_gpu_cpu_uncertainty() -> None:
    rng = np.random.default_rng(17)
    X_small = rng.normal(0.0, 1.0, size=(12, 2))
    y_small = 1.5 * X_small[:, 0] - 0.7 * X_small[:, 1] + rng.normal(0.0, 0.1, size=12)
    X_large = rng.normal(0.0, 1.0, size=(200, 2))
    y_large = 1.5 * X_large[:, 0] - 0.7 * X_large[:, 1] + rng.normal(0.0, 0.1, size=200)

    eq_small = BayesianLinearEquation("y", ["x0", "x1"])
    eq_small.fit(X_small, y_small)
    eq_large = BayesianLinearEquation("y", ["x0", "x1"])
    eq_large.fit(X_large, y_large)

    X_test = np.array([[1.0, -1.0]])
    _, _, epi_small = eq_small.predict_distribution(X_test)
    _, _, epi_large = eq_large.predict_distribution(X_test)
    # Epistemic uncertainty shrinks monotonically with more observations
    assert epi_large[0] < epi_small[0]

    # Nonlinear PyTorch MLP ensemble fits sin(x) cleanly
    X_nl = rng.uniform(-2.0, 2.0, size=(120, 1))
    y_nl = np.sin(X_nl[:, 0]) + rng.normal(0.0, 0.05, size=120)
    mlp_eq = NonlinearEnsembleEquation("y", ["x0"], hidden_dim=24, n_members=3, epochs=80, prefer_gpu=True)
    mlp_eq.fit(X_nl, y_nl)
    pred, _, epi = mlp_eq.predict_distribution(np.array([[0.0], [1.5]]))
    assert abs(pred[0] - 0.0) < 0.25
    assert abs(pred[1] - np.sin(1.5)) < 0.25
    assert epi[0] > 0.0


def test_dowhy_formal_identification_and_ate_bridge() -> None:
    scm = _build_confounded_scm()
    samples = scm.sample_observational(n_samples=1200, seed=42)
    df = pd.DataFrame(samples)
    res = estimate_effect_dowhy(
        data=df,
        edges=[("U", "X"), ("U", "Y"), ("X", "Y")],
        treatment="X",
        outcome="Y",
    )
    assert res["available"] is True
    # Adjusting for backdoor confounder U recovers true causal slope 0.5
    assert abs(res["estimated_ate"] - 0.5) < 0.12
