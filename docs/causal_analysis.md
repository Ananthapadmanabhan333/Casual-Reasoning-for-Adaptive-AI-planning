# CAUSAL-PLAN: Causal Discovery, Intervention, and Counterfactual Analysis

**Data Source:** [`results/discovery_and_interventions.json`](../results/discovery_and_interventions.json), [`results/main_benchmarks_causal_graphs.json`](../results/main_benchmarks_causal_graphs.json), and `results/checkpoints/*.json`.

---

## 1. Causal Discovery Accuracy Across Synthetic & Diagnostic Benchmarks ($N = 10$ Seeds)

To evaluate graph recovery rigorously against known ground truth—while explicitly testing identifiability assumptions—we benchmarked **PC** (constraint-based Fisher-Z), **GES** (score-based Gaussian BIC), and **NOTEARS** (PyTorch GPU augmented-Lagrangian continuous optimization with feature standardization) across three ground-truth DAG families:

| Benchmark Dataset | Ground-Truth Properties | Method | SHD ($\downarrow$, mean $\pm$ std) | Directed F1 ($\uparrow$) | Skeleton F1 ($\uparrow$) | Runtime (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`linear_er_d6`** | 6-node linear Gaussian ER DAG ($n=450$) | **PC** | $4.80 \pm 1.60$ | $0.657$ | **$0.955$** | $13.0$ |
| **`linear_er_d6`** | 6-node linear Gaussian ER DAG ($n=450$) | **GES** | **$3.40 \pm 2.20$** | **$0.754$** | $0.945$ | $15.7$ |
| **`linear_er_d6`** | 6-node linear Gaussian ER DAG ($n=450$) | **NOTEARS** | $7.50 \pm 2.97$ | $0.262$ | $0.477$ | $3477.9$ |
| **`nonlinear_anm_d5`** | 5-node nonlinear `tanh`/`sin` ANM ($n=450$) | **PC** | $3.30 \pm 1.00$ | $0.659$ | $0.924$ | **$5.2$** |
| **`nonlinear_anm_d5`** | 5-node nonlinear `tanh`/`sin` ANM ($n=450$) | **GES** | **$2.00 \pm 1.61$** | **$0.812$** | **$0.949$** | $9.2$ |
| **`nonlinear_anm_d5`** | 5-node nonlinear `tanh`/`sin` ANM ($n=450$) | **NOTEARS** | $7.90 \pm 0.70$ | $0.042$ | $0.530$ | $3310.9$ |
| **`asia_8node_discrete`** | 8-node discrete ASIA diagnostic DAG ($n=700$) | **PC** | **$4.00 \pm 1.34$** | **$0.792$** | **$0.994$** | $13.2$ |
| **`asia_8node_discrete`** | 8-node discrete ASIA diagnostic DAG ($n=700$) | **GES** | $5.80 \pm 2.60$ | $0.689$ | $0.956$ | $25.6$ |
| **`asia_8node_discrete`** | 8-node discrete ASIA diagnostic DAG ($n=700$) | **NOTEARS** | $11.60 \pm 1.69$ | $0.133$ | $0.385$ | $3190.5$ |

### Identifiability Assumptions and Scientific Findings
1. **Markov Equivalence Limits Static Observational Orientation:** Even with near-perfect skeleton recovery (`Skeleton F1 = 0.924–0.994`), PC and GES achieve `Directed F1 = 0.657–0.812` because purely observational data can orient only v-structures (colliders) and Meek-implied edges, leaving non-collider edges within a Markov equivalence class (CPDAG) unidentifiable without interventions or temporal precedence.
2. **Empirical Confirmation of Continuous DAG Discovery Fragility (Seng et al., ICLR 2024):** When variables are standardized to unit variance (eliminating artificial varsortability shortcuts), NOTEARS suffers severe orientation collapse (`Directed F1 = 0.042–0.262`, `SHD = 7.50–11.60`) while costing **~250× more compute** (`3.2–3.5s` vs `5–25ms` for PC/GES). This directly validates CAUSAL-PLAN's architectural choice to **avoid running static NOTEARS inside online planning loops**, relying instead on **temporal precedence ($S_t, A_t \to S_{t+1}$) + local BIC parent selection + bootstrap edge stability**.
3. **Online Temporal Discovery Accuracy in Planning Environments:** In `A2_stable_cartpole`, temporal BIC achieved `SHD = 0.8` (almost exact physics recovery); in `A1_stable_causal_chem`, initial temporal discovery achieved `SHD = 1.4`. Under structural graph shifts (`D_changing_causal_graph`), CAUSAL-PLAN localized the shifted mechanisms with **`Localization F1 = 0.87`** (vs `0.00` for non-adaptive baselines) and reduced safety violations from `30.1` (static causal) and `12.0` (online monolithic MBRL) down to `5.1`.

---

## 2. Observational Conditioning vs. Interventional Effect Estimation ($N = 10$ Seeds)

Evaluated on the confounded mediator SCM (`datasets/synthetic_scms.py`: $U \to T$, $U \to Y$, $T \to M \to Y$, $T \to Y$) with exact analytical total causal effect $\mathrm{ATE}^* = 0.75 + 0.8 \times 0.4 = 1.070$:

| Estimator | True $\mathrm{ATE}^*$ | Mean Estimate ($N = 10$) | Mean Absolute Error (MAE) | Confounding Bias Removed |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Observational Conditioning** ($E[Y \mid T=1]$) | $1.070$ | $2.218$ | $1.1478$ | $0.000$ (baseline bias) |
| **SCM Graph-Mutilated Intervention** ($E[Y \mid \mathrm{do}(T=1)] - E[Y \mid \mathrm{do}(T=0)]$) | $1.070$ | **$1.076$** | **$0.0441$** | **$+1.104$ ($96.2\%$ bias reduction)** |

Graph mutilation inside `StructuralCausalModel` and `InterventionEngine` eliminates $96.2\%$ of backdoor confounding error, corroborated independently by the DoWhy graphical identification bridge (`test_dowhy_formal_identification_and_ate_bridge`).

---

## 3. Counterfactual Identifiability & Twin-World Accuracy Stress Test

To test Pearl's Rung-3 counterfactual engine without circular evaluation, we compared estimated counterfactual next-states against the simulator's exact `twin_world_step` oracle (evaluated under the hidden ground-truth exogenous realization $\mathbf{u}_t^*$) across identifiable additive-Gaussian noise vs. non-identifiable bimodal noise and persistence $\rho \in \{0.00, 0.85\}$:

| Exogenous Noise Regime | Persistence $\rho$ | Reported Identifiability Status | Twin-World MAE ($\downarrow$) | Mean Epistemic Std |
| :--- | :---: | :--- | :---: | :---: |
| **`additive_gaussian`** | $0.00$ (i.i.d.) | `identifiable` | **$0.0116$** | $0.0121$ |
| **`additive_gaussian`** | $0.85$ (persistent) | `identifiable` | **$0.0115$** | $0.0108$ |
| **`non_identifiable_bimodal`** | $0.00$ (i.i.d.) | `non_identifiable_fallback` | $0.2249$ | $0.2575$ |
| **`non_identifiable_bimodal`** | $0.85$ (persistent) | `non_identifiable_fallback` | $0.1396$ | $0.1950$ |

### Crucial Scientific Takeaway
1. **Calibrated Uncertainty Under Broken Identifiability:** Under identifiable additive noise, twin-world counterfactual MAE is `0.0115` and closely matches the reported epistemic standard deviation (`0.0108–0.0121`). When identifiability assumptions are violated (`non_identifiable_bimodal`), MAE increases roughly $12\times\text{–}19\times$, **and the engine transparently flags `non_identifiable_fallback` while expanding epistemic uncertainty (`0.195–0.258`) to bracket the true error**—never presenting speculative counterfactuals as certain facts.
2. **Retrospective Accuracy vs. Prospective Action-Selection Value:** High counterfactual accuracy (`MAE = 0.006` in `F1_counterfactual_persistent_chem`) translates into fewer tail safety violations (`0.2` vs `0.8` without CF) and higher goal attainment (`70%` vs `40%` for online MBRL) *only when exogenous disturbances persist* ($\rho > 0$) and are not driven by an unmodeled shared confounder (`E`).

---

## 4. Mechanism-Level Adaptation Dynamics (Why Factored Updating Beat Global Retraining)

Across Scenarios `B1`, `B2`, `D`, and `G`, CAUSAL-PLAN outperformed `model_based_online` despite both systems receiving online post-shift transitions. Inspecting the saved SCM checkpoints (`results/checkpoints/`) reveals three structural reasons:
1. **No Pre-Shift Pollution Across Mechanisms:** Monolithic sliding-window retraining (`model_based_online`) mixes pre-shift and post-shift trajectories in a shared 120-step buffer, attenuating inverted actuator slopes toward zero for dozens of steps (`B1`: `-178.47`). In contrast, CAUSAL-PLAN's CUSUM detector isolated `temp_a` within steps of shift onset and seeded a clean post-shift window strictly for the flagged variable (`-38.47`).
2. **Preservation of Invariant Dynamics:** In `B1` ($k/d = 1/6$), invariant mechanisms (`level`, `catalyst`, `ambient`) retained tight, converged posteriors with zero re-estimation noise.
3. **Localized Epistemic Hedging During Recovery:** Immediately upon flagging a shifted node, inflating epistemic variance *only* on the shifted node caused CVaR planning to avoid actions routing high uncertainty through the broken mechanism until post-shift data accumulated—directly explaining the `-12.68` reward drop and `+53%` violation jump when uncertainty estimation was ablated in Scenario `D`.
