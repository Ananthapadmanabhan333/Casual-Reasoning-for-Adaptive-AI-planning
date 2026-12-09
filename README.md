# CAUSAL-PLAN — Causal Reasoning for Adaptive AI Planning

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch CUDA/CPU](https://img.shields.io/badge/PyTorch-CUDA%20%2F%20CPU-EE4C2C?logo=pytorch&logoColor=white)](docs/environment_report.md)
[![Pytest](https://img.shields.io/badge/pytest-30%20passed-34D399)](tests/)
[![Frontend](https://img.shields.io/badge/workbench-React%20%2B%20TS%20%2B%20Three.js-22D3EE)](frontend/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI%20%2B%20Pydantic%20v2-009688)](docs/api_integration.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Central Research Question**  
> *Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*

**CAUSAL-PLAN** is an open-source, end-to-end **causal AI planning engine**, **reproducible 10-seed experimental laboratory**, **working academic manuscript & presentation suite**, and **interactive scientific research workbench**. It implements **Surprise-Triggered Localized Causal Adaptation and Uncertainty-Aware Counterfactual Replanning** — translating theoretical causal world-model necessity (Richens & Everitt, ICLR 2024) and the Independent Causal Mechanisms (ICM) principle (Peters et al., 2017; Schölkopf et al., 2021) into a working, falsifiably evaluated online planning architecture.

---

## Table of Contents

1. [Scientific Thesis & Motivation](#1-scientific-thesis--motivation)
2. [System Architecture & Mathematical Formulation](#2-system-architecture--mathematical-formulation)
3. [Key Empirical Findings (10 Paired Seeds)](#3-key-empirical-findings-10-paired-seeds)
4. [Six-Component Ablation Study](#4-six-component-ablation-study)
5. [Causal Discovery, Confounded ATE & Counterfactual Stress Tests](#5-causal-discovery-confounded-ate--counterfactual-stress-tests)
6. [Honest Failure Modes & Boundaries of Validity](#6-honest-failure-modes--boundaries-of-validity)
7. [Interactive Causal AI Research Platform](#7-interactive-causal-ai-research-platform)
8. [Installation & Quickstart](#8-installation--quickstart)
9. [Reproducing All Experiments, Ablations & Figures](#9-reproducing-all-experiments-ablations--figures)
10. [API Reference Summary](#10-api-reference-summary)
11. [Datasets & Simulation Environments](#11-datasets--simulation-environments)
12. [Repository Structure & Complete Documentation Index](#12-repository-structure--complete-documentation-index)
13. [Academic Positioning & Integrity Notice](#13-academic-positioning--integrity-notice)
14. [Citation & License](#14-citation--license)

---

## 1. Scientific Thesis & Motivation

Modern AI planning and model-based reinforcement learning (MBRL) systems — from symbolic automated acting (Ghallab et al., 2016) to probabilistic world models like PILCO (Deisenroth & Rasmussen, 2011), PETS (Chua et al., 2018), and DreamerV3 (Hafner et al., 2025) — remain brittle when physical laws, action effects, or causal dependencies shift at deployment time:

1. **Monolithic Entanglement Under Sparse Shift:** Dense transition models $P(s_{t+1} \mid s_t, a_t)$ entangle independent physical mechanisms. When a single actuator inverts or one causal link changes, sliding-window retraining mixes pre-shift and post-shift trajectories across all variables, causing catastrophic slope cancellation.
2. **Rung-2 Blindness to Persistent Latent Disturbances:** Standard receding-horizon planners evaluate forward interventional rollouts sampled from an unconditioned disturbance prior $P(\mathbf{U})$, discarding retrospective evidence carried by unexpected execution failures.
3. **The Conservatism–Exploitation Dilemma:** Point-estimate causal graphs invite planner exploitation (especially given continuous DAG discovery pathologies documented by Seng et al., ICLR 2024), whereas classical $(s,a)$-rectangular robust MDPs (Iyengar, 2005; Nilim & El Ghaoui, 2005) hedge everywhere simultaneously and sacrifice nominal performance.

**CAUSAL-PLAN** addresses these coupled failure modes through three non-reducible mechanisms:
- **Per-Mechanism CUSUM Causal Surprise Localization & Surgical $\mathcal{O}(k)$ Updating:** Detects which specific variable mechanism(s) shifted and refits *only* those structural equations and local parent sets, preserving all $d-k$ invariant mechanisms untouched.
- **Structured Causal Ambiguity Sets:** Propagates per-mechanism Bayesian/ensemble epistemic posteriors into CVaR risk-sensitive planning, concentrating conservatism *automatically* along uncertain or newly shifted causal pathways.
- **Identifiability-Guarded Rung-3 Counterfactual Evaluation & Intrinsic Causal Traces:** Executes Pearl's 6-step abduction–action–prediction workflow (additive noise inversion and exact truncated Gumbel-Max posterior sampling per Oberst & Sontag, ICML 2019) with explicit `non_identifiable_fallback` guards and contrastive causal explanations derived directly from the active SCM.

---

## 2. System Architecture & Mathematical Formulation

### Closed-Loop 9-Stage Pipeline (`src/causal_plan/pipeline.py`)

```mermaid
flowchart LR
    E["1. Environment E_t<br/>(Gymnasium SCM / POMDP)"] --> O["2. Observation<br/>(s_t, s_{t+1})"]
    O --> D["3. Causal Discovery<br/>(PC / GES / NOTEARS / Temporal BIC)"]
    D --> S["4. Structural Causal Model<br/>(NetworkX DAG + Epistemic Equations)"]
    O --> M["8. CUSUM Surprise Monitor<br/>psi_t^(i) = -log p(s_{t+1}^(i) | Pa(i))"]
    M -->|"Exogenous Anomaly"| CF["5. Counterfactual Engine<br/>(Rung-3 Abduction + Fallback)"]
    M -->|"Persistent Shift"| U["9. Surgical O(k) Model Update<br/>(Parametric Refit + Local BIC Revision)"]
    U --> S
    CF --> P["6. Adaptive Causal Planner<br/>(CVaR Structured Ambiguity MPC)"]
    S --> P
    P --> A["7. Action Selection do(a_t)<br/>+ Intrinsic Causal Decision Trace"]
    A --> E
```

### Non-Stationary Factored Structural Causal Decision Process (FSC-DP)

Each state variable $i \in \{1, \dots, d\}$ evolves via an autonomous time-indexed structural mechanism:

$$S_{t+1}^{(i)} \leftarrow f_{i, t}\Big(\mathrm{Pa}_t(S_{t+1}^{(i)}),\, U_t^{(i)}\Big), \qquad \mathrm{Pa}_t(S_{t+1}^{(i)}) \subseteq \{S_t^{(1)}, \dots, S_t^{(d)}, A_t\}$$

Exploiting the temporal arrow $t \to t+1$ guarantees inter-step transition acyclicity and avoids static varsortability orientation failures. During receding-horizon planning over posterior SCM samples $m \sim p_t(\theta, \mathrm{Pa})$, candidate action sequences $\pi = (a_t, \dots, a_{t+H-1})$ are optimized via:

$$\mathcal{J}_{\mathrm{CAUSAL}}(\pi) = (1 - \lambda)\,\mathbb{E}_{m}[G_m(\pi)] + \lambda\,\mathrm{CVaR}_{\alpha}\big(G_m(\pi)\big) - \beta\,\widehat{P}_{\mathrm{viol}}(\pi)$$

---

## 3. Key Empirical Findings (10 Paired Seeds)

All results below were executed across **$N = 10$ paired random seeds** (`1000..1009`) on Windows 11, Python `3.11.9`, PyTorch `2.14.1+cu126`, NVIDIA GeForce RTX 4060 Laptop GPU (`8.0 GB` VRAM), with 95% stratified bootstrap confidence intervals (2,000 resamples) and two-sided paired Wilcoxon signed-rank tests with **Holm–Bonferroni** correction ($\alpha = 0.05$). Raw per-seed CSVs and JSONs live in [`results/`](results/).

![Main 5-System Benchmark Comparison](paper/figures/fig1_main_benchmarks.png)

### Five-System Comparison Across All 11 Scenarios (A–G)

| Scenario | `model_free_rl` | `fixed_transition_model` | `model_based_online` | `causal_guided_static` | **`causal_plan_full`** | `full` vs `online MBRL` ($\Delta$, $p_{\mathrm{Holm}}$, Cliff's $\delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1. Stable Chem** | $-18.23$ | $-11.97$ | **$-10.43$** | $-10.54$ | $-11.28$ | $-0.85$, $p=0.863$, $\delta=-0.14$ (n.s.) |
| **A2. Stable CartPole** | $17.00$ | $44.80$ | $44.86$ | **$44.99$** | **$44.99$** | $+0.13$, **$p=0.0078$**, $\delta=+0.80$ (large) |
| **B1. Sparse Actuator Shift** | $-185.24$ | $-178.05$ | $-178.47$ | $-180.00$ | **$-38.47$** | **$+140.00$**, **$p=0.0078$**, $\delta=+1.00$ (large) |
| **B2. Dense Shift (4/6)** | $-364.94$ | $-484.63$ | $-663.35$ | $-435.25$ | **$-261.15$** | **$+402.20$**, **$p=0.0078$**, $\delta=+1.00$ (large) |
| **B3. CartPole Gravity Shift** | $14.28$ | $44.78$ | $44.82$ | **$44.99$** | **$44.99$** | $+0.17$, **$p=0.0078$**, $\delta=+0.86$ (large) |
| **C. External `do()` Clamp** | $-39.40$ | $-8.35$ | $-8.02$ | **$-7.50$** | $-9.46$ | $-1.45$, $p=0.645$ (`-1.96` vs static, $p=0.012$)* |
| **D. Changing Causal Graph** | $-177.53$ | $-177.26$ | $-57.50$ | $-190.13$ | **$-33.82$** | **$+23.68$**, **$p=0.0098$**, $\delta=+0.78$ (large) |
| **E. Partially Obs. POMDP** | $-47.27$ | $-26.13$ | $-23.76$ | **$-21.94$** | $-22.69$ | $+1.07$, $p=1.000$, $\delta=+0.02$ (n.s.) |
| **F1. Persistent CF Chem** | $-170.86$ | $-26.86$ | $-26.26$ | $-27.39$ | **$-26.06$** | $+0.20$, $p=1.000$ (**Viol `0.2` vs `1.3`**, **Goal `70%` vs `40%`**) |
| **F2. Discrete Gumbel Grid** | **$-2.81$** | $-4.11$ | $-4.11$ | $-8.34$ | $-6.24$ | $-2.13$, $p=1.000$ (`184.6 ms/step` tabular bottleneck)* |
| **G. Post-Failure Replanning** | $-467.30$ | $-498.11$ | $-412.49$ | $-496.89$ | **$-324.44$** | **$+88.05$**, **$p=0.0078$**, $\delta=+1.00$ (large) |

### Operational Reliability & Compute Highlights
- **Sparse Shift Recovery (`B1`):** `100%` goal achievement and `0.88` recovery ratio vs. `0%` goal achievement and `0.32` recovery for online monolithic MBRL (`model_based_online`).
- **Structural Graph Change (`D`):** Cuts adaptation time $\tau_{90}$ in half (`2.5` vs `5.1` steps), slashes safety violations by **`57.5%`** (`5.1` vs `12.0` online MBRL, `30.1` static causal), and localizes shifted variables at **`Localization F1 = 0.87`**.
- **Continuous Compute & Memory Efficiency:** Vectorized continuous `CausalChem` runs at **`24.4–24.8 ms/step`** vs **`18.5–19.1 ms/step`** for identically vectorized online MBRL (**`1.30×` compute overhead**) and `332 KB` vs `263 KB` peak traced memory (**`1.25×`**).

---

## 4. Six-Component Ablation Study

Each architectural component was removed individually across 10 paired seeds (`results/ablation_study_summary.json`). Negative deltas indicate performance loss when removing the component:

![Six-Component Ablation Study](paper/figures/fig2_ablations.png)

| Scenario | Full CAUSAL-PLAN | `- Discovery` | `- SCM` | `- Counterfactual` | `- Adaptive Planner` | `- Uncertainty` | `- Model Update` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1. Stable Chem** | $-11.28$ | $-1.15$ | $+0.85$ | $0.00$ | **$-69.81$** ($p=0.012$) | $-0.79$ | $+0.75$ |
| **B1. Sparse Shift** | $-38.47$ | $-9.95$ | **$-140.00$** ($p=0.012$) | $0.00$ | **$-66.27$** ($p=0.012$) | $-1.38$ | **$-141.54$** ($p=0.012$) |
| **D. Graph Change** | $-33.82$ | $-7.98$ | **$-23.68$** ($p=0.039$) | $0.00$ | **$-28.85$** ($p=0.020$) | $-12.68$ ($\delta=0.54$) | **$-156.31$** ($p=0.012$) |
| **E. POMDP Med** | $-22.69$ | $-2.21$ | $-1.07$ | $+1.28$ | $+2.08$ | $-0.96$ | $+0.75$ |
| **F1. Persist. CF** | $-26.06$ | $-10.99$ | $-0.20$ | $-0.93$ | **$-78.48$** ($p=0.012$) | $-2.33$ | $-1.33$ |
| **G. Post-Failure** | $-324.44$ | $-14.39$ | **$-88.05$** ($p=0.012$) | $0.00$ | $+4.29$ | $-12.54$ | **$-172.45$** ($p=0.012$) |

---

## 5. Causal Discovery, Confounded ATE & Counterfactual Stress Tests

![Causal Discovery and Confounded ATE](paper/figures/fig3_discovery_and_ate.png)

- **Causal Discovery ($N=10$ Seeds):** Across `linear_er_d6`, `nonlinear_anm_d5`, and `asia_8node_discrete`, **PC** (`Skeleton F1 = 0.924–0.994`, `DirF1 = 0.657–0.792`, `5–13 ms`) and **GES** (`DirF1 = 0.689–0.812`, `9–26 ms`) substantially outperform standardized PyTorch **NOTEARS** (`DirF1 = 0.042–0.262`, `~3.3 s`), empirically reproducing the continuous DAG loss fragility proven by **Seng et al. (ICLR 2024)**.
- **Confounded ATE Estimation ($N=10$ Seeds, True $\mathrm{ATE}^* = 1.070$):** Graph-mutilated `do()`-calculus estimates **`1.076` (`MAE = 0.0441`)** vs. naive observational conditioning `2.218` (`MAE = 1.1478`), removing **`96.2%` of backdoor confounding bias** (independently cross-checked via DoWhy).

![Sparsity Sensitivity and Counterfactual Identifiability](paper/figures/fig4_sparsity_and_counterfactual.png)

- **Counterfactual Identifiability Stress Test:** Against hidden-noise simulator `twin_world_step` oracles, identifiable additive-Gaussian counterfactuals achieve **`MAE = 0.0115–0.0116`** (closely matching reported epistemic $\sigma = 0.0108–0.0121$). Under non-identifiable bimodal noise, MAE increases to `0.1396–0.2249`, and the engine transparently flags `non_identifiable_fallback` while expanding epistemic $\sigma$ (`0.1950–0.2575`) rather than asserting speculative certainty.

---

## 6. Honest Failure Modes & Boundaries of Validity

Full root-cause diagnostics are documented in [`docs/error_analysis.md`](docs/error_analysis.md) and [`docs/technical_and_scientific_audit.md`](docs/technical_and_scientific_audit.md):

1. **Unmasked External Hard Interventions (`Scenario C`):** Known external clamps (`do(ambient = 2.2)`) were not masked from CUSUM residual scoring, triggering spurious mechanism updates (`-9.46` vs `-7.50` static, $p_{\mathrm{Holm}} = 0.0117$). *Remediation:* apply truncated factorization to the surprise monitor as well as the planner.
2. **Unobserved Shared Latent Confounders (`Scenario E`):** Per-variable diagonal additive abduction cannot identify shared latent `latent_frailty` $Z_t$, yielding no statistically significant advantage over online MBRL (`-22.69` vs `-23.76`, $p = 1.00$). *Remediation:* proxy-variable latent belief filtering.
3. **Tabular Discrete Sparsity & Latency (`Scenario F2`):** Unvectorized Dirichlet CPTs in `CausalGrid-Logistics` incurred `184.6 ms/step` (`71×` linear baseline) and sparse cell coverage (`CF_MAE = 0.207`). *Remediation:* vectorized neural Gumbel-Softmax structural equations.
4. **Standardized NOTEARS Orientation Collapse:** Confirmed on all three discovery benchmarks; CAUSAL-PLAN intentionally avoids static NOTEARS inside online planning.
5. **Post-Shift Refit Lag (`Scenarios B2, G`):** Sudden severe faults still incur safety violations during the 6-step post-shift sample window before surgical refitting completes. *Remediation:* immediate formal safety shielding during uncertainty inflation.

---

## 7. Interactive Causal AI Research Platform

The repository ships a complete dark-mode scientific workbench (`frontend/`, React 18 + TypeScript + Tailwind CSS + Three.js WebGL + Recharts) connected directly to the 16-endpoint FastAPI backend with zero mocked responses and explicit `EMPIRICAL 10-SEED BENCHMARK` vs. `LIVE SIMULATED BACKEND RUN` provenance badges:

| Workspace | Capabilities |
| :--- | :--- |
| **A. Research Overview** | Live GPU/CUDA/PyTorch status (`/api/health`), 9-stage pipeline diagram, 10-seed benchmark highlights, and an interactive **Three.js 3D Pearl Causal Hierarchy Manifold**. |
| **B. Causal Discovery Lab** | Upload custom numeric `.csv` files or load 4 presets; run PC, GES, or PyTorch NOTEARS with bootstrap edge stability, missing-data imputation, draggable directed causal graph, and explicit assumption warnings. |
| **C. Structural Causal Model** | Inspect equations, topological order, ancestors, and Markov blankets; execute `hard` / `soft_shift` / `scale` `do()`-interventions with **crimson graph-mutilation cuts**, Observational vs. Interventional density overlays, and ATE readouts. |
| **D. Counterfactual Lab** | Run Pearl's 6-step workflow across `CausalChem` (twin-world verified), `CausalGrid` (Gumbel-Max), and static confounded SCMs, including an interactive **Non-Identifiable Fallback** toggle. |
| **E. Adaptive Planning Lab** | Configure environments & mid-episode shifts, run live episodes against the Monolithic MBRL baseline, animate transitions across a **Three.js 3D phase-space trajectory viewport**, CUSUM surprise chart, active temporal SCM graph, and intrinsic contrastive causal traces. |
| **F. Experiment Laboratory** | Explore all 10-seed benchmarks, Holm–Bonferroni tests, 6-component ablations, discovery/sparsity sweeps, and persisted interactive run history (`results/platform_history.json`). |
| **G. Research Documentation** | Live markdown reader serving every document directly from `docs/`. |

---

## 8. Installation & Quickstart

### Prerequisites
- **Python 3.11+** (tested on `3.11.9`)
- **Node.js 20+** and **npm 10+** (tested on `v24.19.0` / `11.17.0`)
- Optional: NVIDIA GPU with CUDA 12.x/13.x driver (automatic CPU fallback included)

### Step 1 — Set Up Python Environment
```powershell
git clone https://github.com/Ananthapadmanabhan333/Casual-Reasoning-for-Adaptive-AI-planning.git
cd Casual-Reasoning-for-Adaptive-AI-planning

python -m venv .venv

# Option A: NVIDIA GPU (CUDA 12.6 wheel)
.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126

# Option B: CPU-only
# .venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cpu

.venv\Scripts\pip.exe install -r requirements.txt
.venv\Scripts\pip.exe install -e .
```

### Step 2 — Run the Automated Test Suite (`30/30` tests)
```powershell
.venv\Scripts\pytest.exe -v
```

### Step 3 — Run the CLI End-to-End Demonstration
```powershell
.venv\Scripts\python.exe scripts\run_demo.py
```

### Step 4 — Launch the Interactive Research Workbench
```powershell
# Terminal 1 — FastAPI Backend (OpenAPI docs at http://127.0.0.1:8000/docs)
.venv\Scripts\uvicorn.exe causal_plan.api.app:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React + Vite Frontend (opens at http://localhost:5173)
npm --prefix frontend install
npm --prefix frontend run dev
```

---

## 9. Reproducing All Experiments, Ablations & Figures

Every table and figure in the manuscript and presentation can be regenerated deterministically from pre-registered configurations (`experiments/main_benchmark_config.json`, `experiments/ablation_config.json`):

```powershell
# 1. Full 10-seed benchmark suite (11 scenarios x 5 systems) + discovery/ATE/CF stress + sensitivity
.venv\Scripts\python.exe scripts\run_experiments.py

# 2. Full 10-seed 6-component ablation study (6 scenarios x 7 variants)
.venv\Scripts\python.exe scripts\run_ablations.py

# 3. Print complete statistical summary tables from saved results/
.venv\Scripts\python.exe scripts\summarize_results.py

# 4. Regenerate all four high-DPI figures in paper/figures/
.venv\Scripts\python.exe scripts\generate_figures.py
```

For quick smoke tests, pass `--max-seeds 2` to `scripts/run_experiments.py` or `scripts/run_ablations.py`. Full reproduction specifications appear in [`docs/reproducibility_checklist.md`](docs/reproducibility_checklist.md).

---

## 10. API Reference Summary

Full Pydantic v2 request/response contracts are documented in [`docs/api_integration.md`](docs/api_integration.md):

| Endpoint | Method | Function |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Live OS, Python, PyTorch, CUDA GPU/VRAM, artifact & doc status |
| `/api/discovery/presets`, `/api/discovery/run` | `GET`, `POST` | Run PC, GES, or NOTEARS on presets, raw matrices, or uploaded CSVs |
| `/api/scm/presets`, `/api/scm/inspect` | `GET`, `POST` | Build SCM, verify DAG acyclicity, compute ancestors & Markov blankets |
| `/api/scm/intervene` | `POST` | Execute `hard` / `soft_shift` / `scale` `do()`, ATE, histograms & cut edges |
| `/counterfactual`, `/api/counterfactual/environment` | `POST` | 6-step Pearl counterfactuals (static, CausalChem twin-world, CausalGrid Gumbel-Max) |
| `/api/planning/run` | `POST` | Live closed-loop adaptive planning vs. Monolithic MBRL with shifts & traces |
| `/api/experiments/{summary,ablations,discovery,sensitivity,manifest,history}` | `GET` | Serve verified 10-seed empirical benchmarks & persisted interactive history |
| `/api/docs`, `/api/docs/{slug}` | `GET` | Enumerate and serve repository markdown documentation |

---

## 11. Datasets & Simulation Environments

| Benchmark | Type | License | Ground Truth | Role in CAUSAL-PLAN |
| :--- | :--- | :--- | :--- | :--- |
| **`CausalChemEnv`** | Continuous nonlinear control ($d=6+$) | MIT (Internal) | Exact temporal SCM, $\Delta_s^*$, $\mathbf{u}_t^*$ | Sparse/dense shifts, graph changes, twin-world CF (Scenarios A1, B1, B2, C, D, F1, G) |
| **`CartPoleShiftEnv`** | Farama Gymnasium `CartPole-v1` + shifts | MIT (Gymnasium) | Exact Euler-Lagrange physics & shift onset | Standard classic control parity & gravity shift (Scenarios A2, B3) |
| **`CausalGridLogisticsEnv`** | Discrete stochastic Gumbel-Max grid | MIT (Internal) | Exact discrete DAG & Gumbel vectors | Discrete automated planning & Gumbel-Max CF (Scenario F2) |
| **`CausalMedPOMDPEnv`** | Partially observable confounded POMDP | MIT (Internal) | Hidden persistent confounder $Z_t^*$ | Unobserved confounding boundary stress test (Scenario E) |
| **`linear_er_d6` / `nonlinear_anm_d5` / `asia_8node_discrete`** | Synthetic & ASIA-inspired DAGs | MIT / CC BY-SA ref. | Exact DAG adjacency & weights | 10-seed PC vs. GES vs. NOTEARS discovery accuracy |
| **`synthetic_confounded_ate`** | Confounded mediator SCM | MIT (Internal) | Exact analytical $\mathrm{ATE}^* = 1.070$ | Confounding bias removal & DoWhy verification |

Detailed provenance (including why legacy-Gym/PyBullet `CausalWorld` and static biological `Sachs 2005` are documented as references rather than runtime dependencies) is provided in [`datasets/catalog.py`](datasets/catalog.py) and [`docs/benchmark_protocol.md`](docs/benchmark_protocol.md).

---

## 12. Repository Structure & Complete Documentation Index

```
.
├── src/causal_plan/             # Core causal AI & adaptive planning package
│   ├── environments/            # CausalChemEnv, CausalGridLogisticsEnv, CausalMedPOMDPEnv
│   ├── discovery/               # PC, GES, PyTorch GPU/CPU NOTEARS, temporal BIC + bootstrap
│   ├── causal_models/           # NetworkX SCM, BayesianLinear, PyTorch MLP, DiscreteGumbelMax, DoWhy bridge
│   ├── interventions/           # do-calculus graph mutilation, ATE, conditioning vs. intervention
│   ├── counterfactuals/         # 6-step Pearl abduction-action-prediction + identifiability fallback
│   ├── adaptation/              # CUSUM causal surprise monitor & surgical O(k) SCM updater
│   ├── planning/                # Vectorized AdaptiveCausalPlanner (CVaR) & MonolithicMBRLPlanner
│   ├── evaluation/              # SHD, Edge/Loc F1, CVaR, regret, tau_90, twin-world MAE, IFS
│   ├── api/                     # 16-endpoint FastAPI backend (CORS, Pydantic v2, history)
│   ├── device.py                # Automatic GPU/CPU detection & hardware diagnostics
│   └── pipeline.py              # End-to-end 9-stage closed-loop integration
├── datasets/                    # Verified catalog, synthetic SCMs, Gymnasium CartPoleShiftEnv
├── benchmarks/                  # 5 baselines, 11 scenarios, 6 ablations, Wilcoxon/Holm/Cliff's delta
├── experiments/                 # Reproducible JSON experiment & ablation configs
├── results/                     # Saved 10-seed CSV/JSON benchmarks, graphs, 22 SCM checkpoints
├── scripts/                     # run_experiments.py, run_ablations.py, summarize_results.py, generate_figures.py, run_demo.py
├── frontend/                    # React 18 + TypeScript + Tailwind + Three.js + Recharts workbench
├── paper/                       # 15-section working manuscript (Markdown + LaTeX) & 4 PNG figures
├── presentation/                # 15-slide academic presentation & 15-minute live demo guide
├── tests/                       # 30 unit & integration tests (all passing)
├── docs/                        # Complete research, protocol, audit, and platform documentation
└── .github/workflows/ci.yml     # GitHub Actions CI (Pytest + Frontend Build + Secret Hygiene)
```

### Documentation Map
- **Research Foundation:** [Research Proposal](docs/research_proposal.md) · [Literature Review](docs/literature_review.md) · [Research Gaps](docs/research_gap.md) · [Novelty Assessment](docs/novelty_assessment.md) · [Hypotheses](docs/research_hypotheses.md) · [Methodology](docs/methodology.md) · [Verified References (45 BibTeX entries)](docs/references.bib)
- **Experimental Laboratory:** [Benchmark Protocol](docs/benchmark_protocol.md) · [Evaluation Results](docs/evaluation_results.md) · [Causal Analysis](docs/causal_analysis.md) · [Error Analysis](docs/error_analysis.md) · [Environment Report](docs/environment_report.md)
- **Interactive Platform:** [Interface Architecture](docs/interface_architecture.md) · [User Guide](docs/user_guide.md) · [API Integration](docs/api_integration.md)
- **Validation & Publication:** [Technical & Scientific Audit](docs/technical_and_scientific_audit.md) · [Reproducibility Checklist](docs/reproducibility_checklist.md) · [University Positioning](docs/university_positioning.md) · [Manuscript (Markdown)](paper/causal_plan_manuscript.md) · [Manuscript (LaTeX)](paper/causal_plan_manuscript.tex) · [Academic Presentation](presentation/causal_plan_slides.md) · [Live Demo Guide](presentation/technical_demo_guide.md)

---

## 13. Academic Positioning & Integrity Notice

CAUSAL-PLAN is positioned at the scientific intersection of **causal machine learning**, **automated AI planning**, **model-based reinforcement learning**, and **robust autonomous decision-making** — themes actively investigated at leading European research hubs such as **TU Darmstadt** (AIML Lab, IAS Lab, PEARL Lab, hessian.AI, DFKI Darmstadt) and **Saarland University / Saarland Informatics Campus** (FAI/NSP, Probabilistic ML, CISPA Exploratory Data Analysis); see [`docs/university_positioning.md`](docs/university_positioning.md).

> **Scientific Integrity Disclosure:** *CAUSAL-PLAN is an independent open-source research project. No institutional affiliation, funding relationship, supervisor agreement, university endorsement, or peer-reviewed publication acceptance is claimed or implied.*

---

## 14. Citation & License

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) or use:

```bibtex
@software{causal_plan_2026,
  title   = {{CAUSAL-PLAN}: Causal Reasoning for Adaptive {AI} Planning},
  author  = {CAUSAL-PLAN Research Contributors},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/Ananthapadmanabhan333/Casual-Reasoning-for-Adaptive-AI-planning},
  license = {MIT}
}
```
