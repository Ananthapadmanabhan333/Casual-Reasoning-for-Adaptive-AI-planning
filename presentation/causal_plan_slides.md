---
marp: true
theme: default
paginate: true
backgroundColor: #07090F
color: #F1F5F9
---

# CAUSAL-PLAN
### Causal Reasoning for Adaptive AI Planning

**Surprise-Triggered Localized Causal Adaptation & Uncertainty-Aware Counterfactual Replanning**

*Academic Research Presentation · Open-Source Reproducible System*  
*Status: Independent Research Preprint & Reproducible Laboratory (Not Peer-Reviewed)*

---

## 1. Motivation & Central Research Question

**Why Current AI Planners Break Under Non-Stationarity:**
- Monolithic MBRL world models (PETS, Dreamer) entangle independent physical mechanisms — a single actuator or edge shift corrupts global predictions.
- Unstructured $(s,a)$-rectangular robust MDPs hedge everywhere simultaneously, sacrificing nominal performance.
- Richens & Everitt (ICLR 2024) proved that low-regret shift-robust agents *must* encode approximate causal models — yet their proof is non-constructive.

> **Central Research Question:**  
> *Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*

---

## 2. Scientific Gaps Addressed

1. **Gap 1 (Distribution Shift):** Lack of constructive modular causal planners exploiting Sparse Mechanism Shifts online.
2. **Gap 2 (Counterfactuals):** Offline counterfactual RL (CF-GPS, MoCoDA, Gumbel-Max OPE) vs. online surprise-triggered recovery replanning with identifiability guards.
3. **Gap 3 (Model Updates):** Distinguishing aleatoric noise vs. parametric drift vs. structural edge shifts without slow/fragile global DAG rediscovery (Seng et al., ICLR 2024).
4. **Gap 4 (Uncertainty):** Structured causal ambiguity sets vs. fragile point-estimate SCMs and over-conservative robust MDPs.
5. **Gap 5 & 6 (Faithfulness & Compute):** Intrinsic contrastive causal traces + real-time latency characterization.

---

## 3. CAUSAL-PLAN Closed-Loop Architecture

```mermaid
flowchart LR
    E["Environment E_t"] --> O["Observation (s_t, s_{t+1})"]
    O --> D["Temporal Causal Discovery (BIC + Bootstrap)"]
    D --> S["Factored Epistemic SCM"]
    O --> M["CUSUM Causal Surprise Monitor"]
    M -->|"Exogenous Anomaly"| CF["Rung-3 Counterfactual Abduction"]
    M -->|"Persistent Shift"| U["Surgical O(k) Node Update & Graph Revision"]
    U --> S
    CF --> P["CVaR Structured Ambiguity Planner"]
    S --> P
    P --> A["Action Selection do(a_t) + Intrinsic Trace"]
    A --> E
```

---

## 4. Structural Causal Model Example (Confounded Mediator)

Consider a confounded sequential decision slice (`datasets/synthetic_scms.py`):
- $U \sim \mathcal{N}(0, 1)$ *(latent confounder)*
- $T \leftarrow 1.8\,U + \varepsilon_T$ *(treatment/action)*
- $M \leftarrow 0.8\,T + \varepsilon_M$ *(mediator)*
- $Y \leftarrow 0.75\,T + 0.40\,M + 2.2\,U + \varepsilon_Y$ *(outcome)*

**Analytical Total Causal Effect:** $\mathrm{ATE}^* = 0.75 + 0.8 \times 0.40 = \mathbf{1.070}$.

| Estimator ($N=10$ Seeds) | Mean Estimate | Abs. Error (MAE) | Behavior |
| :--- | :---: | :---: | :--- |
| Naive Observational $E[Y \mid T=1]$ | $2.218$ | $1.1478$ | Severely biased by backdoor $U$ |
| **SCM Graph-Mutilated $\mathrm{do}(T)$** | **$1.076$** | **$0.0441$** | **96.2% confounding bias removed** |

---

## 5. Intervention Demonstration: Graph Mutilation

```
   Observational Graph P(V)              Mutilated Graph P(V | do(T = t))
         ┌───────┐                             ┌───────┐
         │   U   │                             │   U   │
         └──┬─┬──┘                             └──┬─┬──┘
            │ │                                   ╳ │   <-- Incoming edge CUT
            ▼ │                                   │ │
         ┌──┴─┼──┐                             ┌──┴─┼──┐
         │ T  │  │                             │do(T)  │
         └──┬─┼──┘                             └──┬─┼──┘
            ▼ ▼                                   ▼ ▼
          M ──► Y                               M ──► Y
```

- Verified programmatically via `StructuralCausalModel.condition_observational()` vs. `InterventionEngine.estimate_ate()` and cross-checked with **DoWhy** formal backdoor identification.

---

## 6. Counterfactual Reasoning: 6-Step Pearl Workflow

1. **Observe:** Factual state $s_t$, action $a_t$, and adverse outcome $s_{t+1}^{\mathrm{obs}}$.
2. **Abduct:** Infer exogenous state $\hat{\mathbf{U}}_t \mid s_t, a_t, s_{t+1}^{\mathrm{obs}}$ (additive inversion or exact truncated Gumbel-Max posterior; Oberst & Sontag, ICML 2019).
3. **Intervene:** Apply counterfactual action $\mathrm{do}(A_t = a')$.
4. **Predict:** Propagate abducted $\hat{\mathbf{U}}_t$ across posterior SCM ensemble members.
5. **Compare:** Quantify state deltas $\Delta s$, reward delta $\Delta R$, and twin-world oracle MAE.
6. **Audit:** Explicitly emit `identifiability_status`, structural assumptions, and non-identifiable fallback warnings.

| Noise Regime | Persistence $\rho$ | Status Emitted | Twin-World MAE | Reported $\sigma_{\mathrm{epi}}$ |
| :--- | :---: | :--- | :---: | :---: |
| Additive Gaussian | $0.85$ | `identifiable` | **$0.0115$** | $0.0108$ |
| Bimodal Non-Ident. | $0.85$ | `non_identifiable_fallback` | $0.1396$ | $0.1950$ |

---

## 7. Experimental Laboratory Design

- **11 Scenarios (A–G):** Stable (`CausalChem`, Gymnasium `CartPole-v1`), sparse & dense distribution shifts, external `do()` interventions, changing causal graphs, partially observable confounding (`CausalMed-POMDP`), persistent counterfactuals, discrete Gumbel-Max grid, and post-failure replanning.
- **5 Fair Baselines:** `model_free_rl`, `fixed_transition_model`, `model_based_online` (vectorized PETS-style), `causal_guided_static`, and `causal_plan_full`.
- **Statistical Rigor:** $N=10$ paired seeds (`1000..1009`), 95% bootstrap CIs (2,000 resamples), paired Wilcoxon signed-rank tests with **Holm–Bonferroni** FWER control ($\alpha=0.05$), Cliff's $\delta$, and `tracemalloc` memory profiling.

---

## 8. Main Benchmark Results (10 Paired Seeds)

![Main 5-System Benchmark Results](../paper/figures/fig1_main_benchmarks.png)

- **Sparse Actuator Shift (`B1`):** **`+140.00`** vs Online MBRL ($p_{\mathrm{Holm}} = 0.0078$, $\delta = +1.00$, **100% vs 0% goal achievement**).
- **Changing Causal Graph (`D`):** **`+23.68`** vs Online MBRL ($p_{\mathrm{Holm}} = 0.0098$, $\delta = +0.78$, **57.5% fewer safety violations**, $\tau_{90}$ cut `5.1 -> 2.5`).
- **Post-Failure Replanning (`G`):** **`+88.05`** vs Online MBRL ($p_{\mathrm{Holm}} = 0.0078$, $\delta = +1.00$).

---

## 9. Causal Discovery & Confounded ATE Results

![Causal Discovery and ATE Benchmark](../paper/figures/fig3_discovery_and_ate.png)

- **PC & GES** achieve `Skeleton F1 = 0.924–0.994` and `Directed F1 = 0.657–0.812` in `5–26 ms`.
- **Standardized PyTorch NOTEARS** collapses on orientation (`DirF1 = 0.042–0.262`, `~3.3 s`), empirically corroborating **Seng et al. (ICLR 2024)** and justifying temporal local BIC in online planning.

---

## 10. 6-Component Ablation Study (10 Paired Seeds)

![6-Component Ablation Results](../paper/figures/fig2_ablations.png)

- **Largest Drivers:** Removing **Model Update** (`-141.5` to `-172.5`), **Factored SCM** (`-23.7` to `-140.0`), or **Multi-Step Planning** (`-28.9` to `-78.5`) causes statistically significant failure ($p_{\mathrm{Holm}} \le 0.039$).
- **Uncertainty Estimation:** Removing CVaR epistemic spread worsens `D` $\mathrm{CVaR}_{0.10}$ by `30.3%` and increases violations by `+53%` ($\delta = +0.54$).

---

## 11. Sparsity Sensitivity & Counterfactual Calibration

![Sparsity Sensitivity and Counterfactual Stress Test](../paper/figures/fig4_sparsity_and_counterfactual.png)

- **Compute Overhead:** Continuous `CausalChem` runs at **`24.6 ms/step`** vs **`18.9 ms/step`** for online MBRL (**`1.30×` compute**, **`1.25×` memory**).
- **Counterfactual Nuance:** In `F1` ($\rho = 0.88$), Rung-3 boosts goal rate (`70%` vs `40%`) and cuts violations (`0.2` vs `1.3`), though cumulative reward gain vs `abl_no_counterfactual` (`+0.93`) is not statistically significant.

---

## 12. Honest Failure Modes & Boundaries of Validity

1. **Unmasked External `do()` Interventions (`C`):** Clamped `ambient=2.2` triggered spurious CUSUM updates (`-9.46` vs `-7.50` static, $p=0.012$) $\rightarrow$ *Fix: mask externally intervened targets in CUSUM*.
2. **Shared Latent Confounders (`E`):** Per-variable additive abduction cannot infer shared unobserved `latent_frailty` $\rightarrow$ *Fix: proxy-variable latent belief filter*.
3. **Tabular Discrete Sparsity & Latency (`F2`):** Unvectorized Dirichlet CPTs cost `184.6 ms/step` $\rightarrow$ *Fix: vectorized neural Gumbel-Softmax equations*.
4. **Immediate Post-Shift Refit Lag (`B2`, `G`):** Sudden severe faults still cause violations during the 6-step refit window $\rightarrow$ *Fix: formal safety shield during uncertainty inflation*.

---

## 13. Interactive Causal AI Research Platform

- **Tech Stack:** React 18 + TypeScript + Tailwind CSS + Three.js WebGL + Recharts + FastAPI (`16` validated endpoints).
- **7 Integrated Workspaces:** Overview (3D Causal Manifold), Causal Discovery Lab (CSV upload + PC/GES/NOTEARS), SCM & Graph Mutilation Lab, 6-Step Counterfactual Lab, Adaptive Planning Lab (animated transitions + 3D phase space), Experiment Laboratory (real 10-seed `results/` + live history), and Live Research Documentation.
- **Provenance Hygiene:** Explicit UI badges separate live simulated backend runs from verified 10-seed empirical benchmarks.

---

## 14. Reproducibility & Research Positioning

- **Verified Reproducibility:** `30/30` Pytest tests passing, clean `tsc -b && vite build`, zero secret leaks, 22 saved SCM checkpoints, complete raw CSV/JSON artifacts, GitHub Actions CI.
- **Research Ecosystem Alignment *(no institutional affiliation or endorsement claimed)*:**
  - *TU Darmstadt themes:* Continuous DAG fragility & hybrid causal circuits (AIML Lab), probabilistic MBRL/control (IAS/PEARL), Bayesian POMDP decision-making (Rothkopf/Koeppl).
  - *Saarland University themes:* Automated planning & neural policy safety verification (FAI/NSP), probabilistic causal recourse under imperfect SCMs (Probabilistic ML), MDL event-sequence discovery (CISPA/Saarland).

---

## 15. Summary & Open Questions

- **Takeaway:** Modular causal belief updating + structured epistemic uncertainty dramatically improves online adaptability under sparse shifts, structural graph changes, and post-failure replanning at modest continuous compute cost (`1.30×`).
- **Open Research Frontier:**
  1. Distinguishing *shared latent confounders* from *correlated mechanism shifts* online.
  2. Safety-shielded diagnostic interventions during post-shift refit windows.
  3. Connecting adaptive SCM ambiguity bounds with formal CEGAR policy verification.

*Repository: `docs/`, `src/causal_plan/`, `benchmarks/`, `results/`, `frontend/`, `paper/`*
