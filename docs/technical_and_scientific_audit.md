# CAUSAL-PLAN: Technical Audit, Scientific Peer Review, and Final Component Classification

**Audit Scope:** Complete repository inspection (`src/`, `benchmarks/`, `datasets/`, `experiments/`, `results/`, `frontend/`, `tests/`, `docs/`)  
**Audit Standard:** External academic peer review (NeurIPS / ICML / ICLR / AAAI / ICAPS reproducibility and rigor bar)

---

## 1. Comprehensive Technical Audit (11 Subsystems)

Each subsystem was inspected at the source-code level and cross-checked against automated tests (`30 passed` in Pytest), live build verification (`tsc -b && vite build`), and 10-seed empirical outputs (`results/`).

| # | Subsystem | Primary Files | Automated Verification | Technical Findings & Identified Weaknesses |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Causal Discovery** | `src/causal_plan/discovery/{pc,ges,notears,engine,base}.py` | 4 unit tests + 10-seed benchmark | PC and GES perform fast and accurately (`Skeleton F1 = 0.924–0.994`, `5–26 ms`). Standardized PyTorch NOTEARS suffers severe orientation collapse (`DirF1 = 0.042–0.262`, `~3.3 s`), confirming Seng et al. (ICLR 2024). Missing-data imputation assumes MAR; no FCI/RFCI latent-confounder discovery implemented yet. |
| **2** | **Structural Causal Models** | `src/causal_plan/causal_models/{scm,equations,dowhy_bridge}.py` | 4 unit tests + DoWhy bridge | Cycle prevention, topological sorting, Markov blanket, and $d$-separation verified. `BayesianLinearEquation` has exact posterior covariance and vectorized batch rollouts. `NonlinearEnsembleEquation` (PyTorch GPU/CPU MLP) is tested in unit tests, **not yet benchmarked inside the full 10-seed planning sweep**. `DiscreteGumbelMaxEquation` uses tabular Dirichlet CPTs that suffer low-sample sparsity. |
| **3** | **Intervention Engine** | `src/causal_plan/interventions/engine.py` | Unit + 10-seed ATE benchmark | Graph-mutilated `do()` removes `96.2%` of backdoor confounding bias (`MAE = 0.0441` vs naive `1.1478`). Supports `hard`, `soft_shift`, and `scale` interventions. Observational kernel conditioning uses a fixed Gaussian bandwidth (`0.25`), which requires tuning in high dimensions. |
| **4** | **Counterfactual Engine** | `src/causal_plan/counterfactuals/engine.py` | 3 unit tests + stress test | Full 6-step Pearl workflow implemented for static SCMs, continuous additive-noise transitions (`MAE = 0.0115`), and discrete Gumbel-Max transitions. Explicit identifiability status & non-identifiable fallback verified. **Weakness:** assumes diagonal independent exogenous residuals across variables, failing to abduct shared unobserved confounders (`CausalMed-POMDP`). |
| **5** | **Adaptive Planner** | `src/causal_plan/planning/{causal_planner,baselines,base}.py` | 3 unit tests + 10-seed suite | Vectorized continuous CEM-MPC over factored SCM posteriors runs at `24.4–24.8 ms/step` (`1.30×` online MBRL) with CVaR risk sensitivity and intrinsic contrastive traces. **Weakness:** discrete tabular lookahead is unvectorized (`184.6 ms/step` on `CausalGrid-Logistics`); active safety-constrained diagnostic exploration bonus is designed in theory but not yet fully integrated into the CEM objective. |
| **6** | **Model Update Mechanism** | `src/causal_plan/adaptation/{detector,updater}.py` | 3 unit tests + 10-seed suite | CUSUM change-point monitor localizes sparse shifts (`LocF1 = 0.87` in Scenario `D`) and performs surgical $\mathcal{O}(k)$ node refitting and local BIC graph revision without polluting invariant mechanisms. **Identified Bug/Weakness (Scenario C):** externally clamped interventions (`do(ambient = 2.2)`) are not yet masked from CUSUM residual scoring, causing spurious updates (`-9.46` vs `-7.50` static, $p_{\mathrm{Holm}} = 0.0117$). Stationary false-alarm rate caused minor SHD drift (`1.4 -> 3.3` in `A1`). |
| **7** | **Environment Integration** | `src/causal_plan/environments/*`, `datasets/cartpole_shift.py` | 8 unit tests | Gymnasium-compliant continuous (`CausalChem`, `CausalMed`), discrete (`CausalGrid`), and classic control (`CartPoleShiftEnv`) environments with exact ground-truth graphs, shift injection, and `twin_world_step` oracles. Abstracted to pre-factored state variables (no raw pixel observations). |
| **8** | **Benchmarking & Stats** | `benchmarks/{baselines,scenarios,runner,stats}.py` | 4 unit tests + 10-seed runs | 11 scenarios (A–G), 5 baselines, 6 ablations, 12 metrics, 95% bootstrap CIs, paired Wilcoxon + Holm–Bonferroni + Cliff's $\delta$ / Cohen's $d$, `tracemalloc` peak memory, and 22 saved checkpoints. **Limitation:** `N = 10` seeds (and `N = 6` for sensitivity) limits power for medium effects (e.g., Scenario `D` uncertainty ablation achieved large $\delta = +0.54$ but $p_{\mathrm{Holm}} = 0.082$). |
| **9** | **Frontend Workbench** | `frontend/src/*` | `tsc -b && vite build` clean | React 18 + TypeScript + Tailwind + Three.js WebGL + Recharts; zero mocked backend responses; explicit `DataOriginBadge` separating live simulated runs from 10-seed empirical results. **Limitation:** bundle size (`1.15 MB` unsplit JS chunk due to Three.js + Recharts) can be code-split; no headless browser E2E Playwright tests yet. |
| **10** | **FastAPI Backend** | `src/causal_plan/api/app.py` | 8 integration tests | 16 validated Pydantic v2 endpoints with CORS, CSV upload, error handling, persistent history (`results/platform_history.json`), and live `docs/` serving. Synchronous endpoints execute sequentially (suitable for local research workbench; production multi-user deployment would require async task queues). |
| **11** | **Tests & Hygiene** | `tests/*.py` | **30 / 30 passed** (`41.6s`) | Zero secrets, private keys, or `.env` files detected across all project source directories. All unit & API integration tests execute deterministically without network access. |

---

## 2. Critical Scientific Audit (Peer-Review Assessment)

### 2.1 Research Question, Literature Review, and Research Gaps
- **Assessment:** The central question (*Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*) is well-scoped, falsifiable, and anchored by 45 verified peer-reviewed references ([`docs/references.bib`](references.bib)) spanning Pearl (2009), Peters et al. (2017), Schölkopf et al. (2021), Richens & Everitt (ICLR 2024), Oberst & Sontag (ICML 2019), Buesing et al. (ICLR 2019), Huang et al. (ICLR 2022), Wang et al. (ICML 2022), Karimi et al. (NeurIPS 2020), and Seng et al. (ICLR 2024).
- **Strength:** Clearly rejects combinatorial pseudo-novelty and frames CAUSAL-PLAN around the non-reducible coupling of CUSUM localized updating, structured epistemic ambiguity sets, and surprise-triggered counterfactual recovery.

### 2.2 Causal Assumptions and Identifiability
- **Honest Audit:**
  - *Temporal Precedence & Markov Sufficiency:* Valid for `CausalChem` and `CartPoleShift`, **violated by design** in `CausalMed-POMDP` (`E`), which transparently exposes the breakdown of causal sufficiency under shared latent confounding.
  - *Counterfactual Identifiability:* Explicitly restricted to additive noise (continuous) and Gumbel-Max stability (discrete). Stress-testing against `non_identifiable_bimodal` noise demonstrated honest degradation (`MAE = 0.14–0.22`) paired with calibrated epistemic uncertainty widening (`σ = 0.195–0.258`) and `non_identifiable_fallback` flagging.

### 2.3 Baseline Fairness & Statistical Validity
- **Fairness Verified:** All 5 systems share identical warmup transitions, seeds, and rollout budgets; both `AdaptiveCausalPlanner` and `MonolithicMBRLPlanner` use matched vectorized NumPy batch rollouts so the `1.30×` continuous latency overhead reflects genuine algorithmic cost rather than implementation bias.
- **Fairness Caveat:** `ModelFreeRLBaseline` uses linear-quadratic Fitted-Q/TD(0) suited to low-sample regimes (`110` warmup steps); deep model-free RL (SAC/PPO) requires orders of magnitude more interactions and would be unfairly disadvantaged in a 110-step online regime, so comparing against Fitted-Q is task-appropriate while acknowledging that asymptotic deep RL performance after $10^6$ steps is outside scope.

### 2.4 Do the Experimental Findings Support the Claims?
| Claim / Hypothesis | Evidence Verdict | Exact Nuance Required in Manuscript |
| :--- | :---: | :--- |
| **Sparse shift & graph-change adaptability (H1)** | **Strongly Supported** | $+140.00$ (`B1`), $+23.68$ (`D`), $+88.05$ (`G`), all $p_{\mathrm{Holm}} \le 0.0098$, Cliff's $\delta \in [0.78, 1.00]$. Must disclose Scenario `C` intervention-masking bug and minor stationary SHD drift. |
| **Counterfactual action selection (H2)** | **Partially Supported** | Strong twin-world fidelity (`MAE = 0.0115`) and safety-violation drop in `F1` (`0.2` vs `1.3`), **but** mean reward gain over `abl_no_counterfactual` (`+0.93`) was not statistically significant and failed under shared confounding (`E`). Do NOT overclaim universal Rung-3 planning superiority! |
| **Epistemic causal ambiguity sets (H3)** | **Directionally Supported** | Large practical effect in `D` (`CVaR10`: `-3.61` vs `-5.18`, violations `-35%`, $\delta = +0.54$), but $p_{\mathrm{Holm}} = 0.082$ at $N = 10$ — requires $N \ge 20$ seeds for definitive statistical confirmation. |
| **Compute–reliability efficiency (H4)** | **Supported (Continuous) / Falsified (Discrete Tabular)** | Continuous `1.30×` latency overhead (`24.6 ms` vs `18.9 ms`) is highly practical; discrete tabular `71×` overhead (`184.6 ms`) requires neural/vectorized discrete parameterization. |

---

## 3. Final Component Classification Matrix (Prompt 05 §8)

| Classification | Components | Justification / Evidence |
| :--- | :--- | :--- |
| **Implemented and Tested** | `CausalChemEnv`, `CausalGridLogisticsEnv`, `CausalMedPOMDPEnv`, `CartPoleShiftEnv`; PC & GES discovery; `StructuralCausalModel` (DAG, dependencies, conditioning vs. `do()`); `BayesianLinearEquation`; `InterventionEngine` & DoWhy bridge; 6-step `CounterfactualEngine` (static, additive, Gumbel-Max, fallback); `CausalSurpriseDetector` (CUSUM) & surgical `CausalModelUpdater`; vectorized continuous `AdaptiveCausalPlanner`; 5 baselines & 6 ablations; statistical suite; FastAPI 16-endpoint backend; React/TS/Tailwind/Three.js frontend build. | Verified across `30/30` passing Pytest tests, clean `tsc -b && vite build`, and full 10-seed empirical runs persisted in `results/`. |
| **Implemented but Not Fully Validated** | `NonlinearEnsembleEquation` (PyTorch GPU/CPU MLP structural equations); `CausalModelUpdater` under external hard interventions (Scenario `C` masking needed); CVaR structured uncertainty ablation at high statistical power ($N \ge 20$ seeds); `Interventional Faithfulness Score (IFS)` metric (implemented in `metrics.py`, not yet run as an automated human-oversight benchmark). | Code and unit tests exist and pass, but full multi-seed empirical validation or bug-fix re-benchmarking remains to be completed. |
| **Experimental** | PyTorch GPU NOTEARS continuous discovery (verified to exhibit standardized orientation collapse); tabular `DiscreteGumbelMaxEquation` planning (`184.6 ms/step`, sparse CPTs); surprise-triggered Rung-3 abduction inside `CausalMed-POMDP` (degrades slightly under shared latent confounding). | Functional and empirically benchmarked, with documented failure modes preventing production reliability claims. |
| **Planned** | Intervention-masked CUSUM surprise monitoring (Fix for Scenario `C`); Latent Confounder Belief Filter using proxy variables (Fix for Scenario `E`); vectorized neural Gumbel-Softmax discrete SCM (Fix for Scenario `F2`); immediate safety shield during the 6-step post-shift refit window (Fix for Scenarios `B2`/`G`); active safety-constrained diagnostic intervention bonus; code-splitting & Playwright E2E tests for `frontend/`. | Explicitly scoped next-phase engineering derived directly from Prompt 03 error analysis. |
| **Not Implemented** | Visual causal representation learning from raw pixels; CausalWorld PyBullet integration (deferred due to legacy OpenAI Gym / Python 3.11 incompatibility); FCI/RFCI latent-confounder causal discovery; formal CEGAR predicate-abstraction safety verification (Vinzent et al., AAAI 2023); human-subject explainable planning study. | Explicitly declared out-of-scope non-claims to maintain sharp scientific focus. |

---

## 4. Unresolved Scientific Questions

1. **Joint Blame Attribution Under Unobserved Confounders:** How can an online planner reliably distinguish a *persistent shared latent confounder* $Z_t$ from a *correlated multi-variable mechanism shift* without assuming causal sufficiency across residuals?
2. **Optimal Active Diagnostic Interventions Under Safety Constraints:** When a shift is detected on variable $V_i$ (e.g., Scenario `B1`/`D`), what minimal-risk exploratory intervention maximally accelerates post-shift structural identifiability without triggering safety violations during the refit lag?
3. **Scaling Factorized Structural Posteriors to High Dimensions ($d > 50$):** How do localized temporal BIC parent updates and sparse CVaR rollouts scale when state dimensionality grows and parent sets become nonlinear?
4. **Bridging Learned Adaptive SCMs with Formal Policy Verification:** Can localized post-shift SCM bounds be exported directly to predicate-abstraction safety verifiers (connecting to Saarland University's FAI/NSP verification line) to certify safety *online* immediately after shift adaptation?
