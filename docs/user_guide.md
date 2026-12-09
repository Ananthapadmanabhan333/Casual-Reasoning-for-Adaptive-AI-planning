# CAUSAL-PLAN: Researcher User Guide

This guide explains how to launch the CAUSAL-PLAN Interactive Research Platform locally and walk through the full scientific workflow from causal discovery to adaptive planning and empirical auditing.

---

## 1. Launching the Platform Locally

### Step 1 — Start the FastAPI Backend (Terminal 1)
From the repository root (`e:\Casual Plan`):
```powershell
.venv\Scripts\uvicorn.exe causal_plan.api.app:app --host 127.0.0.1 --port 8000 --reload
```
Verify live health at `http://127.0.0.1:8000/api/health` (or OpenAPI interactive docs at `http://127.0.0.1:8000/docs`).

### Step 2 — Start the React/Vite Research Workbench (Terminal 2)
```powershell
npm --prefix frontend run dev
```
Open `http://localhost:5173` in your browser. Vite automatically proxies `/api/*` and `/health` requests to `http://127.0.0.1:8000`.

### Optional — Production Build Verification
```powershell
npm --prefix frontend run build
```

---

## 2. End-to-End Researcher Workflow (Sections A–G)

### A. Research Overview
- Inspect live backend connectivity, active compute device (**CUDA GPU** vs **CPU**), PyTorch version, VRAM, and empirical 10-seed benchmark highlights.
- Orbit/zoom the **3D Pearl Causal Hierarchy Manifold** and review the 9-stage closed-loop CAUSAL-PLAN architecture.

### B. Causal Discovery Lab
1. Choose a built-in benchmark preset (`Linear Gaussian ER DAG`, `Nonlinear ANM DAG`, `ASIA Diagnostic Topology`, or live `CausalChem-Control Rollout`), **or** upload your own numeric `.csv` file with column headers.
2. Select an algorithm (**PC**, **GES**, or PyTorch **NOTEARS**), bootstrap stability resample count (`0–15`), confidence threshold, and missing-data strategy (`median`, `mean`, `knn`, `complete_case`).
3. Click **Run Causal Discovery**.
4. Drag nodes in the estimated directed causal graph, inspect per-edge bootstrap stability percentages, review ground-truth Directed F1 & SHD (when ground truth is available), and read the explicit **Discovery Assumptions vs. Proven Causality** notice.

### C. Structural Causal Model & Intervention Lab
1. Load a preset SCM (`Confounded Treatment–Mediator–Outcome`, `Reactor Thermal–Pressure`, or `Confounded Clinical Dosage`).
2. Click any variable in the equation list or graph to inspect its **Parents, Children, Ancestors, and Markov Blanket**.
3. Configure an intervention (`do(X = x)` Hard mutilation, Soft shift, or Scale) and target outcome `Y`, then click **Execute Intervention**.
4. Observe the **dashed crimson `CUT (do)` edges** in the mutilated graph, compare **Observational $E[Y \mid X=x]$** vs. **Interventional $E[Y \mid \mathrm{do}(X=x)]$**, inspect the **Confounding Divergence** and **ATE**, and examine the overlaid probability densities and downstream variable deltas.

### D. Counterfactual Lab (Rung 3)
1. Select an observed scenario:
   - **CausalChem Over-Pressure Anomaly** (continuous additive-noise SCM verified against the exact hidden-noise twin-world oracle),
   - **CausalGrid Discrete Gumbel-Max SCM** (discrete counterfactual stability), or
   - **Static Confounded Policy SCM**.
2. Adjust the alternative counterfactual action/variable intervention.
3. Optionally toggle **Simulate Non-Identifiable Fallback Mode** to observe how the engine flags unverified assumptions and widens epistemic uncertainty instead of outputting speculative certainty.
4. Click **Evaluate Counterfactual** to inspect all 6 Pearl steps: Observed actual outcome, Abducted exogenous state $\hat{u}$, Counterfactual prediction $\pm \sigma$, Reward improvement $\Delta R$, Twin-World MAE, and Step 6 Identifiability Assumptions & Warnings.

### E. Adaptive Planning Lab
1. Choose an environment (`CausalChem-Control`, `Gymnasium CartPole-v1`, `CausalGrid-Logistics`, or `CausalMed-POMDP`).
2. Configure an environmental shift (`Actuator Fault`, `Parametric Jump`, `Structural Edge Addition`, or `Stationary`), onset step, episode length, horizon $H$, and **Compare Baseline**.
3. Click **Run Live Episode**.
4. Click **Animate Transitions** (or drag the step scrubber) to watch state transitions evolve across the **3D State-Space Trajectory Viewport**, the **Reward Comparison Chart** (`CAUSAL-PLAN` vs. `Monolithic MBRL`), the **CUSUM Causal Surprise Chart**, the **Active Temporal SCM Graph**, and the per-step **Intrinsic Contrastive Causal Decision Trace**.

### F. Experiment Laboratory
- Switch between **5-System Benchmarks (A–G)**, **6-Component Ablations**, **Discovery & Sparsity Sweeps** (all clearly badged as `EMPIRICAL 10-SEED BENCHMARK (results/)`), and **Interactive History** (persisted live runs from `results/platform_history.json`).
- Inspect 95% bootstrap confidence intervals, Holm–Bonferroni Wilcoxon p-values, Cliff's $\delta$ effect sizes, latency (ms/step), and peak memory (KB).

### G. Research Documentation
- Browse and read every markdown document in `docs/` (`research_proposal.md`, `literature_review.md`, `research_gap.md`, `novelty_assessment.md`, `research_hypotheses.md`, `methodology.md`, `benchmark_protocol.md`, `evaluation_results.md`, `causal_analysis.md`, `error_analysis.md`, and platform specifications) directly inside the workbench.
