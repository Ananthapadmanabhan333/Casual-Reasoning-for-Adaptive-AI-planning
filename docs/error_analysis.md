# CAUSAL-PLAN: Error Analysis, Failure Modes, and Boundaries of Validity

**Scientific Integrity Commitment:** In strict accordance with our falsification framework ([`research_hypotheses.md`](research_hypotheses.md)), this document catalogs **every empirically observed failure mode, limitation, and non-significant result** from our 10-seed benchmark and ablation laboratory (`results/`), together with root causes and actionable engineering remedies.

---

## 1. Taxonomy of Empirically Observed Failure Modes

### Failure Mode 1 — External Hard Interventions Misclassified as Mechanism Shifts (Scenario C)
- **Observed Result:** In `C_unexpected_interventions` (external clamping `do(ambient = 2.2)` during steps 10–17), `causal_guided_static` achieved **`-7.50`** (`0.0` safety violations, `SHD = 1.4`), whereas `causal_plan_full` degraded to **`-9.46`** (`diff = -1.96`, $p_{\mathrm{Holm}} = 0.0117$, Cliff's $\delta = -0.34$; `0.3` violations, `SHD` degraded from `1.4` to `5.4`).
- **Root Cause:** Although `AdaptiveCausalPlanner.plan()` properly conditioned its rollouts on the active external intervention `do(ambient = 2.2)`, `CausalModelUpdater.process_transition()` evaluated predictive surprise on `ambient` using the *unmutilated* structural equation $f_{\mathrm{ambient}}$. The clamped value `2.2` produced massive NLL spikes, causing CUSUM to falsely diagnose a permanent mechanism shift on `ambient`, inflate variance, and corrupt the `ambient` parent set.
- **Boundary Condition Exposed:** Online causal surprise monitors **must distinguish known external interventions from unmodeled environmental shifts**.
- **Concrete Fix (Next Phase):** Pass `active_interventions` into `CausalModelUpdater.process_transition()` and mask hard-intervened targets out of CUSUM accumulation and buffer ingestion (truncated factorization must apply to *both* planning and surprise monitoring!).

---

### Failure Mode 2 — Unobserved Shared Latent Confounding Breaks Per-Variable Additive Abduction (Scenario E)
- **Observed Result:** In `E_partially_observable_med` (`CausalMed-POMDP`, unobserved persistent `latent_frailty` $Z_t$ with $\rho = 0.90$), `causal_plan_full` (`-22.69`, `7.8` violations) did **not** significantly outperform `model_based_online` (`-23.76`, $p_{\mathrm{Holm}} = 1.00$) and slightly trailed `causal_guided_static` (`-21.94`, n.s.) and `abl_no_counterfactual` (`-21.41`, n.s.).
- **Root Cause:** The unobserved confounder $Z_t$ induces *correlated* non-additive shifts simultaneously across `inflammation`, `organ_load` (via multiplicative interaction `dosage * Z_t`), `vital_stability`, and `risk_cue`. Independent per-variable additive abduction $u_i = s_{t+1}^{(i)} - \hat{f}_i(\mathrm{Pa}(i))$ cannot infer a shared latent state $Z_t$ or its nonlinear interaction with dosage, and occasionally triggered false CUSUM alerts (`LocF1 = 0.40`).
- **Boundary Condition Exposed:** Per-variable additive abduction requires **causal sufficiency across dynamics residuals**; under shared unobserved confounders, latent-variable inference (e.g., proxy-variable / Kalman / variational belief filtering over $Z_t$ using `risk_cue`) is necessary.
- **Concrete Fix (Next Phase):** Integrate a dedicated **Latent Confounder Belief Filter** (using proxy observables such as `risk_cue` and cross-variable residual covariance) rather than assuming diagonal independent exogenous noise.

---

### Failure Mode 3 — Low-Sample Tabular Sparsity and Latency Bottleneck in Discrete Gumbel-Max SCMs (Scenario F2)
- **Observed Result:** In `F2_discrete_gumbel_grid` (`CausalGrid-Logistics`), `causal_plan_full` achieved **`-6.24`** (`CF_MAE = 0.207`, `Violations = 1.5`) at **`184.6 ms/step`**, underperforming `model_free_rl` (`-2.81`, `0.1 ms/step`) and `model_based_online` (`-4.11`, `2.6 ms/step`), though differences were not statistically significant ($p_{\mathrm{Holm}} = 1.00$).
- **Root Cause (Twofold):**
  1. *Tabular CPT Sparsity:* With only 110 warmup transitions distributed across multi-parent discrete combinations (e.g., `zone(4) × door(2) × battery(4) × action(5) = 160` cells), many state-action cells had zero warmup visits and fell back to diffuse Dirichlet priors, inflating both planning error and counterfactual error (`0.207`).
  2. *Unvectorized Python Discrete Rollout:* Unlike continuous `BayesianLinearEquation` (which ran vectorized in `24.6 ms/step`), `DiscreteGumbelMaxEquation` evaluated Dirichlet draws via nested Python dictionary lookups, creating a **`71×` latency overhead** (`184.6 ms/step`).
- **Concrete Fix (Next Phase):** Replace tabular CPTs with **parametric factored logistic / neural Gumbel-Softmax structural equations** (generalizing across unseen discrete parent combinations) and vectorize batch discrete rollouts in NumPy/PyTorch.

---

### Failure Mode 4 — Continuous DAG Discovery (NOTEARS) Orientation Collapse on Standardized Data
- **Observed Result:** Across 10 seeds on `linear_er_d6`, `nonlinear_anm_d5`, and `asia_8node_discrete`, standardized PyTorch NOTEARS achieved `Directed F1 = 0.262`, `0.042`, and `0.133` respectively (with `SHD = 7.5–11.6`) and required `3.19–3.48 seconds` per run—far worse than PC (`DirF1 = 0.657–0.792`, `5–13 ms`) and GES (`DirF1 = 0.689–0.812`, `9–26 ms`).
- **Root Cause:** As theoretically analyzed by Seng et al. (ICLR 2024), continuous MSE + acyclicity losses rely heavily on marginal variance growth along causal orderings (varsortability). Once variables are standardized to unit variance—a necessary safeguard against spurious scale bias—the continuous loss becomes non-identifiable with respect to edge direction and frequently converges to reversed orientations.
- **Design Validation:** This confirms why CAUSAL-PLAN uses **temporal precedence + local BIC** for online planning graphs rather than static NOTEARS, and underscores why discovery methods must never be treated as ground-truth causal oracles without interventional verification.

---

### Failure Mode 5 — Stationary False-Alarm Drift, Dense-Shift Refit Lag, and Risk-Weight Over-Hedging (Scenarios A1, B2, G)
- **Observed Results:**
  - *Stationary False Alarms (`A1`):* Rare Gaussian tail events occasionally crossed CUSUM over 35 steps, increasing final `SHD` from `1.4` (`causal_guided_static`) to `3.3` (`causal_plan_full`) and costing `-0.75` reward (n.s., $p_{\mathrm{Holm}} = 0.863$).
  - *Immediate Post-Shift Refit Lag (`B2`, `G`):* Although CAUSAL-PLAN cut cumulative losses dramatically (`+402.20` in `B2`, `+88.05` in `G`, both $p_{\mathrm{Holm}} = 0.0078$), safety violations remained high (`25.8` in `B2`, `34.5` in `G`) because a sudden catastrophic jump (+1.35 pressure + reversed valve relief) violates limits immediately during the 6-step window required to collect post-shift samples for surgical refitting.
  - *Risk-Weight Sensitivity (`G`):* Increasing $\lambda$ from `0.25` (`-313.59`) to `0.50` (`-348.18`) degraded return before stabilizing at `0.80` (`-324.74`, slightly lower violations `33.2`), showing that aggressive CVaR weights on high-variance post-shift posteriors can temporarily freeze corrective control.
- **Concrete Fixes (Next Phase):**
  1. Calibrate CUSUM slack $\kappa$ dynamically via empirical false-alarm control (target $< 2\%$ stationary false-alarm rate).
  2. Add an immediate **safe fallback / shield mode** (inspired by Vinzent et al., AAAI 2023) active specifically during the 6-step post-shift uncertainty inflation window before the surgical refit completes.

---

## 2. Hypothesis Falsification Audit (Comparing Prompt 01 Pre-Registered Criteria vs. Actual Results)

| Hypothesis | Pre-Registered Criterion (Prompt 01) | Observed Experimental Outcome (Prompt 03) | Honest Verdict |
| :---: | :--- | :--- | :---: |
| **H1 (Sparse Shift Adaptation)** | $\ge 20\%$ post-shift regret reduction vs. online MBRL ($p < 0.05$, $|\delta| \ge 0.33$); stationary parity within $5\%$. | `B1`: $+140.00$ reward gain (`78%` loss reduction, $p_{\mathrm{Holm}} = 0.0078$, $\delta = +1.00$); `D`: $+23.68$ ($p_{\mathrm{Holm}} = 0.0098$, $\delta = +0.78$, `LocF1 = 0.87`); `A1`: $-0.85$ n.s. (`SHD` drift `1.4->3.3` noted). | **Strongly Supported** (stationary CUSUM calibration needs tightening) |
| **H2 (Rung-3 Counterfactual Action Selection)** | Significant $+10\%$ success / $\ge 25\%$ violation drop under persistent identifiable disturbances; bounded fallback when non-identifiable. | `F1`: Success `80%` vs `50%`, Violations `0.2` vs `1.3` (`-85%`) and `0.2` vs `0.8` vs `abl_no_cf`; non-identifiable stress test properly triggers fallback. However, mean reward vs `abl_no_cf` was n.s. (`+0.93`, $p=1.00$) and failed under shared confounder `E`. | **Partially Supported** (safety/auditing gains confirmed; prospective reward gain narrow & fails under shared confounding) |
| **H3 (Structured Epistemic Uncertainty)** | $\ge 15\%$ $\mathrm{CVaR}_{0.10}$ improvement over certainty-equivalent causal planning under shifts. | `D`: $\mathrm{CVaR}_{0.10}$ improved by `30.3%` (`-5.18` -> `-3.61`), violations fell `34.6%` (`7.8` -> `5.1`), Cliff's $\delta = +0.54$ (`p_holm = 0.082` at $N=10$); `G`: $+12.54$ reward gain. | **Supported Directionally** (large effect in `D`; needs $N=20$ seeds for Holm-adjusted $p < 0.05$) |
| **H4 (Compute Overhead & Scalability)** | Low amortized overhead in continuous regimes & clear Pareto trade-off. | Continuous `CausalChem`: only **`1.30×`** overhead (`24.6ms` vs `18.9ms`); `-Uncertainty` runs in `5.8ms`. Discrete tabular `F2`: failed efficiency target (`184.6ms`, `71×`). | **Supported on Continuous Control; Falsified on Tabular Discrete** (vectorized neural discrete SCM required) |
