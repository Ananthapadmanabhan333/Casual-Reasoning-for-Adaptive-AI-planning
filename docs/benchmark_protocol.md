# CAUSAL-PLAN: Experimental Benchmark Protocol

**Project:** CAUSAL-PLAN — Causal Reasoning for Adaptive AI Planning  
**Configuration Files:** [`experiments/main_benchmark_config.json`](../experiments/main_benchmark_config.json), [`experiments/ablation_config.json`](../experiments/ablation_config.json)  
**Runner Scripts:** [`scripts/run_experiments.py`](../scripts/run_experiments.py), [`scripts/run_ablations.py`](../scripts/run_ablations.py)

---

## 1. Dataset and Environment Investigation

Every benchmark dataset and simulation environment was evaluated against our four hypotheses (H1–H4), licensing clarity, Python 3.11 / Gymnasium 1.4 compatibility, and ground-truth causal verifiability (exact DAG $\mathcal{G}_t^*$, exact shifted set $\Delta_s^*$, and exact exogenous realizations $\mathbf{u}_t^*$ for non-circular twin-world counterfactual evaluation).

| Dataset / Environment | Source | License | Included? | Ground Truth Available | Key Assumptions & Limitations |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`synthetic_er_linear_dag`** | `datasets/synthetic_scms.py` | MIT (Project) | **Yes** | Exact DAG, weights $W^*$, noise $\sigma$ | Linear Gaussian SEM, causal sufficiency; equal-variance scaling exposes varsortability in NOTEARS. |
| **`synthetic_nonlinear_anm`** | `datasets/synthetic_scms.py` | MIT (Project) | **Yes** | Exact 5-node `tanh`/`sin` ANM DAG | Smooth additive nonlinear noise; tests failure of linear Gaussian discovery methods. |
| **`asia_8node_discrete`** | Topology inspired by Lauritzen–Spiegelhalter ASIA (`bnlearn` repo, Scutari) | GPL $\ge 2$ / CC BY-SA (reference); MIT generator | **Yes** | Exact 8-node discrete diagnostic DAG | Static binary Markovian network without sequential actions; tests discrete discovery accuracy. |
| **`synthetic_confounded_ate`** | `datasets/synthetic_scms.py` | MIT (Project) | **Yes** | Exact analytical $\mathrm{ATE}^* = 1.07$, confounder $U$, mediator $M$ | Low-dimensional continuous covariates; isolates Rung-1 vs. Rung-2 confounding bias cleanly. |
| **`CartPoleShiftEnv`** | Farama Foundation Gymnasium `CartPole-v1` wrapped in `datasets/cartpole_shift.py` | MIT License | **Yes** | Exact Euler-Lagrange physics, temporal DAG, controlled gravity/actuator shifts | Fully observable 4D kinematics; short-horizon instability causes rapid failure if unadapted. |
| **`CausalChemEnv`** | `src/causal_plan/environments/causal_chem.py` | MIT (Project) | **Yes** | Exact 6D+ nonlinear temporal SCM, exact $\Delta_s^*$, exact $\mathbf{u}_t^*$ twin-world oracle | Pre-factored semantic variables; selectable identifiable Gaussian vs. non-identifiable bimodal noise. |
| **`CausalGridLogisticsEnv`** | `src/causal_plan/environments/causal_grid.py` | MIT (Project) | **Yes** | Exact discrete transition DAG & Gumbel-Max noise vectors | Tabular Dirichlet parameterization assumes moderate discrete cardinality. |
| **`CausalMedPOMDPEnv`** | `src/causal_plan/environments/causal_med.py` | MIT (Project) | **Yes** | Exact unobserved AR(1) confounder $Z_t^*$ logged by simulator | Stylized partially observable confounded benchmark; not for real clinical use. |
| **CausalWorld** | Ahmed et al. (ICLR 2021), `rr-learning/CausalWorld` | MIT License | **Deferred** | PyBullet TriFinger physics & programmatic do-interventions | Depends on legacy OpenAI Gym ($<0.26$) and C++ PyBullet builds incompatible with Gymnasium 1.4 / Python 3.11 without downgrading core stack; lacks lightweight twin-world noise replay. |
| **Sachs et al. (2005)** | *Science* 308(5721):523–529, DOI `10.1126/science.1105809` | CC BY 4.0 (Zenodo data) | **Reference** | Consensus biological graph (11 proteins; partially contested) | Static biological signaling without sequential planning actions or undisputed ground-truth DAG. |

The complete machine-readable catalog is persisted alongside every run in [`results/environment_manifest.json`](../results/environment_manifest.json).

---

## 2. Experimental Scenarios (A–G)

Eleven reproducible scenarios cover all seven required experimental regimes, including explicit **negative/boundary controls**:

| Code | Scenario ID | Environment | Controlled Perturbation / Regime | Primary Test |
| :---: | :--- | :--- | :--- | :--- |
| **A1** | `A1_stable_causal_chem` | `CausalChemEnv` | Stationary, i.i.d. noise ($\rho = 0$) | Stationary parity & overhead baseline |
| **A2** | `A2_stable_cartpole` | `CartPoleShiftEnv` | Stationary Gymnasium `CartPole-v1` | Standard classic-control parity |
| **B1** | `B1_sparse_shift_chem` | `CausalChemEnv` | Sparse actuator inversion on `temp_a` ($k/d = 1/6$) at step 10 | Sparse Mechanism Shift adaptation (H1) |
| **B2** | `B2_dense_shift_boundary` | `CausalChemEnv` | Dense shift on 4 of 6 mechanisms simultaneously at step 10 | Negative boundary control where SMS breaks |
| **B3** | `B3_cartpole_gravity_shift` | `CartPoleShiftEnv` | Mid-episode gravity jump ($+10.0\,\mathrm{m/s^2}$) at step 10 | Physical dynamics shift on Gymnasium |
| **C** | `C_unexpected_interventions` | `CausalChemEnv` | External `do(ambient = 2.2)` clamping during steps 10–17 | Truncated factorization under clamping |
| **D** | `D_changing_causal_graph` | `CausalChemEnv` | Structural edge addition (`catalyst -> pressure`) + removal (`level -> temp_b`) at step 10 | Online structural graph revision |
| **E** | `E_partially_observable_med` | `CausalMedPOMDPEnv` | Persistent unobserved confounder `latent_frailty` ($\rho = 0.90$) | Partial observability & confounding |
| **F1** | `F1_counterfactual_persistent_chem` | `CausalChemEnv` | High-variance persistent exogenous disturbances ($\rho = 0.88$) | Twin-world counterfactual accuracy & Rung-3 recovery (H2) |
| **F2** | `F2_discrete_gumbel_grid` | `CausalGridLogisticsEnv` | Discrete Gumbel-Max stochastic planning + storm drain structural fault at step 8 | Discrete counterfactuals & symbolic planning |
| **G** | `G_replanning_after_failure` | `CausalChemEnv` | Sudden safety-critical pressure jump ($+1.35$) & valve relief reversal at step 10 | Post-failure safety & recovery time $\tau_{90}$ (H1, H3) |

---

## 3. Fair Baseline Comparison Matrix

All five systems receive **identical deterministic warmup transitions**, **identical environment seeds**, **identical episode steps**, and (across model-based planners) **matched rollout horizon ($H = 4$), candidate budget ($C = 24$), CEM iterations ($2$), and ensemble particles ($P = 6$)**:

1. **`model_free_rl`:** Conventional online Fitted-Q / semi-gradient TD(0) RL baseline learning $Q(s, a)$ directly from rewards with zero dynamics model or causal graph.
2. **`model_based_online`:** PETS-style monolithic probabilistic ensemble MPC retraining globally over a sliding window every 10 steps without causal factorization.
3. **`fixed_transition_model`:** Monolithic probabilistic ensemble MPC frozen after warmup (`retrain_interval = 0`).
4. **`causal_guided_static`:** Factored temporal SCM constructed via causal discovery + Rung-2 receding-horizon planning without online CUSUM updates or Rung-3 counterfactual recovery.
5. **`causal_plan_full`:** Complete CAUSAL-PLAN engine combining temporal causal discovery, factored epistemic Bayesian SCM, CUSUM localized shift detection & surgical $\mathcal{O}(k)$ updating, CVaR structured causal ambiguity sets ($\alpha = 0.25, \lambda = 0.35$), surprise-triggered Rung-3 counterfactual recovery, and intrinsic contrastive causal traces.

---

## 4. Six Systematic Component Ablations

Evaluated across `A1_stable_causal_chem`, `B1_sparse_shift_chem`, `D_changing_causal_graph`, `E_partially_observable_med`, `F1_counterfactual_persistent_chem`, and `G_replanning_after_failure` over 10 paired random seeds (`1000..1009`):

| Ablation ID | Component Removed | Implementation |
| :--- | :--- | :--- |
| **`abl_no_discovery`** | Causal Discovery | Replaces discovered sparse parent sets with fully dense parent sets ($S_t \cup A_t \to S_{t+1}^{(i)}$) and disables localization. |
| **`abl_no_scm`** | Structural Causal Model | Replaces factored SCM equations with monolithic joint ridge ensemble (`MonolithicMBRLPlanner`). |
| **`abl_no_counterfactual`** | Counterfactual Engine | Disables surprise-triggered Rung-3 abduction-conditioned recovery rollouts (`enable_counterfactual_recovery = False`). |
| **`abl_no_adaptive_planner`** | Adaptive Planner | Collapses receding-horizon causal CEM planning to myopic 1-step greedy action selection ($H = 1$). |
| **`abl_no_uncertainty`** | Uncertainty Estimation | Removes epistemic ensemble spread & CVaR ambiguity set (`n_particles = 1, risk_weight = 0.0`, certainty-equivalent). |
| **`abl_no_model_update`** | Causal Model Update | Disables CUSUM surprise monitoring, surgical refitting, and structural graph revision (`enable_adaptation = False`). |

---

## 5. Twelve Evaluation Metrics & Statistical Validation Protocol

### Metrics Logged Per Run
1. **Goal achievement rate** (fraction of seeds meeting scenario target without catastrophic failure)
2. **Cumulative reward** ($\sum_t r_t$)
3. **Planning success rate** (zero safety violations + sustained control completion)
4. **Average decision cost** (mean per-step action + safety penalty cost)
5. **Adaptation time ($\tau_{90}$)** (post-shift steps to recover $\ge 90\%$ of pre-shift rolling reward)
6. **Recovery ratio** (normalized post-shift recovery relative to worst post-shift drop)
7. **Counterfactual prediction error** (mean absolute twin-world error vs. simulator-logged $\mathbf{u}_t^*$)
8. **Causal graph recovery accuracy** (SHD, Directed Precision/Recall/F1, Skeleton F1 across PC, GES, NOTEARS)
9. **Intervention effect estimation error** ($|\widehat{\mathrm{ATE}} - \mathrm{ATE}^*|$ vs. naive observational bias)
10. **Computational overhead** (mean wall-clock planning ms/step and model build ms)
11. **Memory consumption** (peak traced Python memory in KB via `tracemalloc`)
12. **Performance under distribution shift** (post-shift mean reward & lower-tail $\mathrm{CVaR}_{0.10}$)

### Statistical Rigor & Artifact Management
- **Multi-seed protocol:** $N = 10$ paired seeds (`1000..1009`) per cell; $N = 6$ seeds for sensitivity sweeps.
- **Uncertainty quantification:** 95% percentile bootstrap confidence intervals (2,000 resamples).
- **Hypothesis tests:** Two-sided paired Wilcoxon signed-rank tests (Mann–Whitney $U$ fallback) with **Holm–Bonferroni** family-wise error rate correction ($\alpha = 0.05$), paired with **Cliff's $\delta$** and **Cohen's $d$** effect sizes.
- **Experiment Management (`results/`):** Raw per-seed CSVs (`main_benchmarks_raw.csv`, `ablation_study_raw.csv`), aggregated summary & statistical test JSONs, discovered causal graphs, model checkpoints (`results/checkpoints/*.json`), discovery/intervention/counterfactual-stress JSON, sensitivity JSON, and hardware/software manifest (`results/environment_manifest.json`).
