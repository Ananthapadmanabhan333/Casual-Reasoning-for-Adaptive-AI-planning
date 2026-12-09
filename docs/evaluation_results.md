# CAUSAL-PLAN: Experimental Evaluation Results

**Experiment Artifacts:**
- Raw 10-seed main benchmark data: [`results/main_benchmarks_raw.csv`](../results/main_benchmarks_raw.csv) & [`results/main_benchmarks_summary.json`](../results/main_benchmarks_summary.json)
- Raw 10-seed ablation study data: [`results/ablation_study_raw.csv`](../results/ablation_study_raw.csv) & [`results/ablation_study_summary.json`](../results/ablation_study_summary.json)
- Discovery, ATE & counterfactual stress tests: [`results/discovery_and_interventions.json`](../results/discovery_and_interventions.json)
- Sensitivity sweeps: [`results/sensitivity_analysis.json`](../results/sensitivity_analysis.json)
- Hardware/software manifest & checkpoints: [`results/environment_manifest.json`](../results/environment_manifest.json), `results/checkpoints/` (22 saved SCM checkpoints)

All results below are reported verbatim from 10 paired random seeds (`1000..1009`; 6 seeds for sensitivity sweeps) executed on Windows 11 / Python 3.11.9 / PyTorch `2.14.1+cu126` / NVIDIA RTX 4060 Laptop GPU (`8.0 GB` VRAM). Statistical significance uses two-sided paired Wilcoxon signed-rank tests with Holm–Bonferroni family-wise error rate correction ($\alpha = 0.05$).

---

## 1. Main Benchmark Results Across Scenarios A–G (5 Comparable Systems, $N = 10$ Seeds)

### 1.1 Cumulative Reward (Mean & 95% Bootstrap CI)

| Scenario | `model_free_rl` | `fixed_transition_model` | `model_based_online` | `causal_guided_static` | **`causal_plan_full`** | `full` vs `model_based_online` ($\Delta$, $p_{\mathrm{Holm}}$, Cliff's $\delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1. Stable Chem** | $-18.23$ `[-21.52, -14.96]` | $-11.97$ `[-13.20, -10.73]` | **$-10.43$** `[-11.49, -9.42]` | $-10.54$ `[-11.91, -9.30]` | $-11.28$ `[-13.09, -9.74]` | $-0.85$, $p=0.863$, $\delta=-0.14$ (n.s.) |
| **A2. Stable CartPole** | $17.00$ `[8.63, 28.06]` | $44.80$ `[44.64, 44.93]` | $44.86$ `[44.76, 44.94]` | **$44.99$** `[44.98, 44.99]` | **$44.99$** `[44.98, 44.99]` | $+0.13$, **$p=0.0078$**, $\delta=+0.80$ (large) |
| **B1. Sparse Shift Chem** | $-185.24$ `[-194.13, -176.21]` | $-178.05$ `[-182.07, -173.96]` | $-178.47$ `[-181.68, -175.61]` | $-180.00$ `[-185.63, -175.40]` | **$-38.47$** `[-40.33, -36.20]` | **$+140.00$**, **$p=0.0078$**, $\delta=+1.00$ (large) |
| **B2. Dense Shift (Boundary)** | $-364.94$ `[-485.09, -282.47]` | $-484.63$ `[-565.35, -404.12]` | $-663.35$ `[-736.33, -590.61]` | $-435.25$ `[-525.55, -354.04]` | **$-261.15$** `[-284.81, -235.19]` | **$+402.20$**, **$p=0.0078$**, $\delta=+1.00$ (large) |
| **B3. CartPole Gravity Shift** | $14.28$ `[6.33, 25.34]` | $44.78$ `[44.64, 44.91]` | $44.82$ `[44.70, 44.92]` | **$44.99$** `[44.98, 44.99]` | **$44.99$** `[44.98, 44.99]` | $+0.17$, **$p=0.0078$**, $\delta=+0.86$ (large) |
| **C. Unexpected Interventions** | $-39.40$ `[-69.57, -19.67]` | $-8.35$ `[-9.01, -7.65]` | $-8.02$ `[-8.73, -7.25]` | **$-7.50$** `[-8.42, -6.66]` | $-9.46$ `[-12.40, -7.47]` | $-1.45$, $p=0.645$, $\delta=-0.14$ (n.s.)* |
| **D. Changing Causal Graph** | $-177.53$ `[-229.59, -123.43]` | $-177.26$ `[-195.90, -158.30]` | $-57.50$ `[-68.19, -46.99]` | $-190.13$ `[-201.80, -177.82]` | **$-33.82$** `[-37.78, -29.85]` | **$+23.68$**, **$p=0.0098$**, $\delta=+0.78$ (large) |
| **E. Partially Obs. POMDP** | $-47.27$ `[-87.26, +1.54]` | $-26.13$ `[-65.04, +23.46]` | $-23.76$ `[-63.02, +23.91]` | **$-21.94$** `[-60.30, +25.20]` | $-22.69$ `[-60.77, +24.46]` | $+1.07$, $p=1.000$, $\delta=+0.02$ (n.s.) |
| **F1. Persistent CF Chem** | $-170.86$ `[-253.97, -106.03]` | $-26.86$ `[-36.41, -18.67]` | $-26.26$ `[-35.73, -18.30]` | $-27.39$ `[-37.20, -19.23]` | **$-26.06$** `[-36.54, -17.52]` | $+0.20$, $p=1.000$, $\delta=+0.06$ (n.s.) |
| **F2. Discrete Gumbel Grid** | **$-2.81$** `[-4.82, -0.75]` | $-4.11$ `[-5.31, -3.39]` | $-4.11$ `[-5.31, -3.39]` | $-8.34$ `[-17.07, -1.54]` | $-6.24$ `[-13.35, -1.03]` | $-2.13$, $p=1.000$, $\delta=+0.11$ (n.s.) |
| **G. Replanning After Failure** | $-467.30$ `[-504.76, -425.22]` | $-498.11$ `[-518.58, -477.01]` | $-412.49$ `[-427.82, -395.43]` | $-496.89$ `[-517.29, -479.01]` | **$-324.44$** `[-335.26, -312.63]` | **$+88.05$**, **$p=0.0078$**, $\delta=+1.00$ (large) |

*\*Note on Scenario C:* `causal_guided_static` outperformed `causal_plan_full` (`-7.50` vs `-9.46`, $p_{\mathrm{Holm}} = 0.0117$) because unmasked external clamping triggered spurious mechanism updates on `ambient` (see [`error_analysis.md`](error_analysis.md)).

### 1.2 Reliability, Adaptation, Decision Cost, Compute, and Memory Metrics

| Scenario | System | Goal Rate | Plan Succ. | Safety Viol. | Avg Cost | $\mathrm{CVaR}_{0.10}$ | Post-Shift Mean | $\tau_{90}$ (steps) | Recov. Ratio | CF MAE | Step Time (ms) | Peak Mem (KB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1 (Stable)** | `model_based_online` | 1.00 | 1.00 | 0.0 | 0.04 | $-0.78$ | $-0.30$ | 0.0 | 1.00 | — | 18.7 | 270 |
| **A1 (Stable)** | `causal_plan_full` | 0.90 | 1.00 | 0.0 | 0.03 | $-0.81$ | $-0.32$ | 0.0 | 1.00 | 0.011 | 24.8 | 331 |
| **B1 (Sparse Shift)** | `model_based_online` | 0.00 | 1.00 | 0.0 | 0.05 | $-7.63$ | $-5.60$ | 1.0 | 0.32 | — | 18.5 | 263 |
| **B1 (Sparse Shift)** | `causal_plan_full` | **1.00** | 1.00 | 0.0 | **0.04** | **$-4.50$** | **$-1.09$** | 1.0 | **0.88** | 0.025 | 24.8 | 332 |
| **D (Graph Change)** | `model_based_online` | 0.00 | 0.00 | 12.0 | 0.99 | $-4.36$ | $-1.70$ | 5.1 | 0.74 | — | 19.1 | 260 |
| **D (Graph Change)** | `causal_guided_static` | 0.00 | 0.00 | 30.1 | 4.38 | $-7.31$ | $-5.99$ | 4.9 | 0.22 | 0.002 | 24.9 | 293 |
| **D (Graph Change)** | `causal_plan_full` | 0.00 | 0.00 | **5.1** | **0.45** | **$-3.61$** | **$-0.95$** | **2.5** | **0.90** | 0.005 | 24.6 | 332 |
| **F1 (Persist. CF)** | `model_based_online` | 0.40 | 0.50 | 1.3 | 0.13 | $-1.96$ | $-0.75$ | 0.0 | 1.00 | — | 18.9 | 260 |
| **F1 (Persist. CF)** | `causal_plan_full` | **0.70** | **0.80** | **0.2** | **0.05** | **$-1.86$** | **$-0.74$** | 0.0 | 1.00 | 0.006 | 24.7 | 325 |
| **F2 (Discrete Grid)** | `model_based_online` | 0.00 | 0.90 | 0.2 | 0.17 | $-0.35$ | $-0.15$ | 5.8 | — | — | 2.6 | 197 |
| **F2 (Discrete Grid)** | `causal_plan_full` | 0.20 | 0.60 | 1.5 | 0.35 | $-1.03$ | $0.00$ | 9.0 | 2.12 | 0.207 | **184.6** | 137 |
| **G (Post-Failure)** | `model_based_online` | 0.00 | 0.00 | 36.0 | 6.53 | $-13.40$ | $-11.32$ | 45.0 | 0.19 | — | 18.9 | 261 |
| **G (Post-Failure)** | `causal_plan_full` | 0.00 | 0.00 | **34.5** | **3.56** | **$-11.69$** | **$-8.88$** | 45.0 | **0.30** | 0.009 | 24.4 | 337 |

---

## 2. Systematic 6-Component Ablation Study ($N = 10$ Paired Seeds)

Table reports cumulative reward change ($\Delta = \text{Ablated} - \text{Full CAUSAL-PLAN}$; negative values indicate performance degradation when removing the component, bold indicates statistically significant degradation at $p_{\mathrm{Holm}} < 0.05$):

| Scenario | Full CAUSAL-PLAN | `- Discovery` | `- SCM` | `- Counterfactual` | `- Adaptive Planner` | `- Uncertainty` | `- Model Update` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1. Stable Chem** | $-11.28$ | $-1.15$ | $+0.85$ | $0.00$ | **$-69.81$** ($p=0.012$) | $-0.79$ | $+0.75$ |
| **B1. Sparse Shift** | $-38.47$ | $-9.95$ | **$-140.00$** ($p=0.012$) | $0.00$ | **$-66.27$** ($p=0.012$) | $-1.38$ | **$-141.54$** ($p=0.012$) |
| **D. Graph Change** | $-33.82$ | $-7.98$ ($\delta=0.46$) | **$-23.68$** ($p=0.039$) | $0.00$ | **$-28.85$** ($p=0.020$) | $-12.68$ ($\delta=0.54$) | **$-156.31$** ($p=0.012$) |
| **E. POMDP Med** | $-22.69$ | $-2.21$ | $-1.07$ | $+1.28$ | $+2.08$ | $-0.96$ | $+0.75$ |
| **F1. Persist. CF** | $-26.06$ | $-10.99$ | $-0.20$ | $-0.93$ | **$-78.48$** ($p=0.012$) | $-2.33$ | $-1.33$ |
| **G. Post-Failure** | $-324.44$ | $-14.39$ | **$-88.05$** ($p=0.012$) | $0.00$ | $+4.29$ | $-12.54$ | **$-172.45$** ($p=0.012$) |

### Key Ablation Findings
1. **Causal Model Update (`- Model Update`) & Factored SCM (`- SCM`) are the dominant drivers of shift adaptability:** Removing either causes massive, statistically significant collapse across `B1` (`-141.54` / `-140.00`), `D` (`-156.31` / `-23.68`), and `G` (`-172.45` / `-88.05`), all $p_{\mathrm{Holm}} \le 0.039$, Cliff's $\delta \in [0.78, 1.00]$.
2. **Adaptive Multi-Step Planning (`- Adaptive Planner`, $H=1$) is indispensable for multi-step thermal-pressure coupling:** Collapsing to myopic 1-step planning degrades `A1`, `B1`, `D`, and `F1` by `28.85` to `78.48` reward points ($p_{\mathrm{Holm}} \le 0.020$).
3. **Causal Discovery (`- Discovery`) provides consistent secondary gains under shifts (`-7.98` to `-14.39` when removed)** by eliminating spurious dense couplings during localized refitting.
4. **Epistemic Uncertainty (`- Uncertainty`) reduces tail risk and safety violations under structural shifts:** In Scenario `D`, removing uncertainty degrades return by `-12.68` (large Cliff's $\delta = 0.54$), worsens $\mathrm{CVaR}_{0.10}$ from `-3.61` to `-5.18`, and increases safety violations by `+53%` (`5.1 -> 7.8`), while reducing latency from `24.6 ms` to `5.9 ms` (a clean compute–safety trade-off).
5. **Counterfactual Engine (`- Counterfactual`) has narrow, regime-specific impact:** It improved goal rate (`70%` vs `60%`) and cut violations (`0.2` vs `0.8`) in `F1_counterfactual_persistent_chem` ($\rho = 0.88$), had zero effect on sustained mechanism shifts (`B1`, `D`, `G`, where CUSUM updates take over), and slightly underperformed in confounded `E_partially_observable_med` (`+1.28` when removed, n.s.).

---

## 3. Sensitivity Analysis ($N = 6$ Seeds)

### 3.1 Shift Sparsity Sweep ($k / d \in \{0.00, 0.17, 0.33, 0.67\}$)

| Shift Fraction $k/d$ | `causal_plan_full` Return | `model_based_online` Return | CAUSAL-PLAN Gain | `causal_plan_full` $\mathrm{CVaR}_{0.10}$ | `model_based_online` $\mathrm{CVaR}_{0.10}$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` (Stationary) | $-11.76$ | **$-11.08$** | $-0.68$ | $-0.81$ | $-0.82$ |
| `0.17` (1 of 6) | **$-40.74$** | $-145.72$ | **$+104.98$** | **$-4.69$** | $-7.35$ |
| `0.33` (2 of 6) | **$-42.85$** | $-185.17$ | **$+142.32$** | **$-4.98$** | $-10.60$ |
| `0.67` (4 of 6) | **$-270.10$** | $-431.45$ | **$+161.35$** | **$-14.84$** | $-33.71$ |

### 3.2 CVaR Risk Weight Sweep ($\lambda \in \{0.00, 0.25, 0.50, 0.80\}$ on Scenario G)
- $\lambda = 0.00$: Return $= -313.79$, $\mathrm{CVaR}_{0.10} = -10.70$, Violations $= 34.2$
- $\lambda = 0.25$: Return $= \mathbf{-313.59}$, $\mathrm{CVaR}_{0.10} = -11.02$, Violations $= 34.2$
- $\lambda = 0.50$: Return $= -348.18$, $\mathrm{CVaR}_{0.10} = -12.28$, Violations $= 35.2$
- $\lambda = 0.80$: Return $= -324.74$, $\mathrm{CVaR}_{0.10} = -11.43$, Violations $= \mathbf{33.2}$

Moderate risk aversion ($\lambda \approx 0.25$) balances nominal recovery and safety; excessive risk weight ($\lambda = 0.50$) induces temporary over-conservatism during post-failure refitting.

---

## 4. Direct Evidence-Based Answers to the Five Completion Questions

1. **Does causal reasoning improve planning?**  
   **Conditionally yes.** In stationary continuous regimes (`A1`), factored causal planning matches online MBRL (`-11.28` vs `-10.43`, n.s.) while strongly outperforming model-free RL (`+6.94`, $p_{\mathrm{Holm}} = 0.0156$). On Gymnasium `CartPole-v1` (`A2`, `B3`), causal planning achieves near-perfect control (`44.99 / 45.00`, statistically exceeding both online MBRL and model-free RL, $p_{\mathrm{Holm}} = 0.0078$). Crucially, under structural/parametric shifts (`B1`, `B2`, `D`, `G`), causal reasoning yields large, statistically significant gains (`+23.68` to `+402.20` reward; Cliff's $\delta \in [0.78, 1.00]$).
2. **Does it improve adaptability under environmental changes?**  
   **Strongly yes.** Under sparse actuator faults (`B1`), CAUSAL-PLAN achieves **100% goal attainment** and `0.88` recovery ratio versus **0% goal attainment** and `0.32` recovery for online monolithic MBRL (`+140.00` reward, $p_{\mathrm{Holm}} = 0.0078$). Under changing causal graphs (`D`), it cuts adaptation time $\tau_{90}$ in half (`2.5` vs `5.1` steps) and slashes safety violations by **57.5%** (`5.1` vs `12.0`).
3. **Are counterfactual predictions useful for action selection?**  
   **Selectively yes for identifiable persistent disturbances, but NOT universally.** Twin-world counterfactual estimation is highly accurate on identifiable additive-noise SCMs (`MAE = 0.0115`), cutting safety violations (`0.2` vs `1.3`) and boosting goal rate (`70%` vs `40%`) in `F1`. However, average cumulative reward gains vs. `abl_no_counterfactual` were modest and not statistically significant (`+0.93`, $p = 1.00$), and counterfactual abduction failed to help under unobserved shared confounding (`E`).
4. **What is the computational overhead?**  
   On vectorized continuous control (`CausalChem`), CAUSAL-PLAN runs at **`24.4–24.8 ms/step`** vs **`18.5–19.1 ms/step`** for monolithic online MBRL (**`1.30×` compute overhead**) and `325–337 KB` vs `260–270 KB` peak memory (**`1.25×` memory overhead**). Removing epistemic ensemble particles drops latency to `5.7–6.0 ms/step`. By contrast, non-vectorized tabular discrete planning (`F2`) incurred **`184.6 ms/step`** (`71×` monolithic baseline), highlighting vectorization as critical for discrete SCMs.
5. **Under which conditions does the approach fail?**  
   Empirical failures were documented in five distinct regimes: (i) **external hard interventions** unmasked from CUSUM surprise (`C`, `-1.96` vs static causal), (ii) **unobserved shared latent confounders** (`E`, no statistically significant edge over online MBRL), (iii) **low-sample discrete tabular CPTs** (`F2`, high variance and latency), (iv) **continuous NOTEARS discovery on standardized static data** (severe orientation collapse), and (v) **extreme simultaneous dense shifts** (`B2`, `G`, where safety violations still occur during the 6-step post-shift refit lag). Full root-cause analysis is provided in [`error_analysis.md`](error_analysis.md).
