# CAUSAL-PLAN: Live Technical Demonstration Guide

**Duration:** 15 Minutes (Academic Seminar / Committee / Reviewer Walkthrough)  
**Prerequisites:** `.venv` installed (`requirements.txt`), `frontend` installed (`npm --prefix frontend install`), `results/` populated.

---

## 0. Pre-Demo Startup (2 Minutes Before Presentation)

Open two terminals in the repository root (`e:\Casual Plan`):

```powershell
# Terminal 1 — Start FastAPI Backend (CUDA GPU automatically detected)
.venv\Scripts\uvicorn.exe causal_plan.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — Start React + Vite Workbench
npm --prefix frontend run dev
```

Confirm:
- Backend health: `http://127.0.0.1:8000/api/health` shows `"status": "ok"` and `"cuda_available": true`.
- OpenAPI docs: `http://127.0.0.1:8000/docs`.
- Interactive platform: `http://localhost:5173`.

---

## 1. Live Demo Script (Minute-by-Minute)

### Minute 0–2 · Research Overview (Section A)
- Show the live **CUDA GPU / PyTorch** status tile and the **10-Seed Empirical Highlights** panel (`+140.0` in `B1`, `57.5%` fewer violations in `D`).
- Orbit the **3D Pearl Causal Hierarchy Manifold** (Three.js) to explain the progression from Rung 1 (Association) → Rung 2 (Intervention) → Rung 3 (Counterfactual).

### Minute 2–5 · Causal Discovery & Varsortability Demo (Section B)
1. Select preset **`Linear Gaussian ER DAG (6 nodes)`**, method **`GES`**, `Bootstrap Resamples = 6`, and click **Run Causal Discovery**.
2. Drag nodes in the estimated DAG and show the **Bootstrap Stability Confidence** bars and ground-truth `Directed F1` / `SHD`.
3. Switch method to **`NOTEARS`** and re-run: highlight the live empirical confirmation of **Seng et al. (ICLR 2024)** (lower directed F1 under unit-variance standardization) alongside the explicit **Discovery Assumptions vs. Proven Causality** warning box.

### Minute 5–7.5 · SCM & Graph Mutilation Demo (Section C)
1. Select **`Confounded Treatment–Mediator–Outcome SCM`**.
2. Click node **`Y`** to inspect its structural equation, parents, ancestors, and Markov blanket.
3. Set `Intervene On = T`, `Type = Hard do(X=x)`, `Value = 1.5`, `Target = Y`, and click **Execute Intervention**.
4. Point out:
   - The **dashed crimson `CUT (do)` arc** severing `U -> T`.
   - The sharp divergence between confounded **Rung-1 $E[Y \mid T=1.5]$** and causal **Rung-2 $E[Y \mid \mathrm{do}(T=1.5)]$** in both metric tiles and the overlaid probability density chart.

### Minute 7.5–10 · 6-Step Counterfactual & Fallback Demo (Section D)
1. Select **`CausalChem Over-Pressure Anomaly (Twin-World)`**.
2. Move `CF do(heater_cmd)` to `-0.7` and `CF do(valve_cmd)` to `+0.9`, then click **Evaluate Counterfactual**.
3. Show how the **Counterfactual Estimate (violet)** tightly matches the **Hidden Twin-World Oracle (emerald)** (`Twin-World MAE < 0.05`) and examine Step 2's abducted exogenous table.
4. Check **`Simulate Non-Identifiable Fallback Mode`** and re-run: highlight how the badge flips to **`NON-IDENTIFIABLE FALLBACK`**, epistemic uncertainty widens, and explicit warnings appear.

### Minute 10–13 · Live Adaptive Planning Under Actuator Fault (Section E)
1. Configure `Environment = CausalChem-Control`, `Environmental Change = Actuator Fault (Gain Inversion)`, `Shift Onset Step = 8`, `Compare Baseline = ON`, and click **Run Live Episode**.
2. Click **Animate Transitions** and watch:
   - At Step 8 (crimson shift marker), both planners drop briefly.
   - The **CUSUM Causal Surprise Chart** spikes past $\tau_{\mathrm{shift}}$, surgically refitting `temp_a` while leaving invariant mechanisms untouched.
   - **CAUSAL-PLAN (cyan)** recovers cleanly in both the reward curve and the **3D State-Space Trajectory Viewport**, while **Monolithic MBRL (amber)** diverges.
3. Scrub to Step 10 and read the **Intrinsic Contrastive Causal Decision Trace** explaining why the chosen recovery action beat its runner-up.

### Minute 13–15 · Empirical Experiment Lab & Honest Limitations (Sections F & G)
1. Open **Section F (`Experiment Laboratory`)**, switch between **`B1_sparse_shift_chem`**, **`D_changing_causal_graph`**, and **`C_unexpected_interventions`** (honestly showing the unmasked external-intervention failure mode!).
2. Switch to **6-Component Ablations** and **Interactive History** (showing every live demo run just logged to `results/platform_history.json`).
3. Open **Section G (`Research Documentation`)** and display `error_analysis.md` and `technical_and_scientific_audit.md` to conclude with transparent scientific rigor.

---

## 2. Optional CLI Verification Demo (1 Minute)

```powershell
# Re-verify all 30 unit & integration tests
.venv\Scripts\pytest.exe -v

# Print exact 10-seed tables directly from raw results/
.venv\Scripts\python.exe scripts\summarize_results.py
```
