# CAUSAL-PLAN: Research Hypotheses and Falsification Framework

**Project:** CAUSAL-PLAN — Causal Reasoning for Adaptive AI Planning  
**Central Research Question:** *Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*

---

## 1. Scientific Formulation Principles

To ensure that CAUSAL-PLAN produces falsifiable scientific findings rather than unfalsifiable engineering claims, each hypothesis below adheres to four strict requirements:
1. **Explicit Variable Specification:** Independent, dependent, and control variables are isolated so causal gains cannot be confounded with larger model capacity, extra wall-clock compute, or privileged oracle knowledge.
2. **Pre-Registered Metrics:** Every dependent variable is tied to a closed-form mathematical evaluation metric.
3. **Boundary Conditions:** Each hypothesis specifies *both* regimes where CAUSAL-PLAN is expected to excel and boundary regimes where performance should converge or degrade (guarding against cherry-picking).
4. **Explicit Falsification Criteria:** Each hypothesis defines exact quantitative and statistical conditions under which it must be rejected or revised.

Across all experiments, statistical comparisons are conducted over $N \ge 20$ independent random seeds per experimental cell, reporting means, 95% stratified bootstrap confidence intervals, paired Wilcoxon signed-rank or Mann–Whitney $U$ tests with Holm–Bonferroni family-wise error rate control ($\alpha = 0.05$), and standardized effect sizes (Cliff's $\delta$ or Cohen's $d$).

---

## 2. Hypothesis H1 — Sparse Structural Shift Adaptation via Localized Causal Belief Updating

### Formal Statement
> **H1:** Under *sparse structural or parametric distribution shifts* affecting $k \ll d$ causal mechanisms in a $d$-factor planning environment, a causal-model-guided adaptive planner using surprise-triggered localized mechanism updating achieves **significantly lower post-shift cumulative regret** and **faster recovery time** (fewer post-shift episodes to reach $90\%$ of post-shift oracle return) than both monolithic probabilistic MBRL planners (e.g., PETS-style ensemble MPC) and static-graph causal planners, **without** degrading asymptotic performance in stationary environments.

### Theoretical Grounding
Follows directly from the Independent Causal Mechanisms (ICM) principle and Sparse Mechanism Shift (SMS) hypothesis (Peters et al., 2017; Schölkopf et al., 2021) and operationalizes the necessity result of Richens & Everitt (2024). Updating only the $k$ localized mechanisms reduces post-shift effective sample complexity from $\mathcal{O}(d)$ to $\mathcal{O}(k)$ while preventing catastrophic interference across the $d - k$ invariant mechanisms.

### Experimental Variables
- **Independent Variables (IVs):**
  - Planner family: `CAUSAL-PLAN (Localized SCM Update)` vs. `Monolithic MBRL (PETS-style Ensemble MPC)` vs. `Online-Retrained Monolithic MBRL` vs. `Static-Graph Causal Planner (CDL-style)` vs. `Oracle Post-Shift SCM Planner`.
  - Shift sparsity ratio $k / d \in \{1/d, 2/d, 0.25, 0.5, 1.0\}$ (including dense shift $k/d = 1.0$ as a negative boundary control).
  - Shift type: parametric drift vs. sudden parametric jump vs. structural edge addition/deletion vs. spurious correlation reversal.
- **Dependent Variables (DVs):**
  - Post-shift cumulative regret $R_{\mathrm{post}}(T)$ over $T$ episodes after shift onset $t_s$.
  - Adaptation recovery time $\tau_{90}$ (episodes until rolling mean return $\ge 0.90 \cdot J^*_{\mathrm{post}}$).
  - Mechanism localization F1 score ($\mathrm{F1}_{\mathrm{loc}}$) and Structural Hamming Distance ($\mathrm{SHD}_t$) over time.
  - Stationary-regime asymptotic return $J_{\mathrm{stat}}$.
- **Control Variables (CVs):**
  - Identical planning optimizer (same CEM/MCTS rollout budget, horizon $H$, action space, and discount $\gamma$).
  - Matched parameter budget per model family and matched pre-shift training interactions.
  - Identical environment seeds, shift onset times $t_s$, and reward functions.

### Evaluation Metrics
- **Post-Shift Cumulative Regret:**
  $$R_{\mathrm{post}}(T) = \sum_{e=e_s}^{e_s + T - 1} \big(J^*_{\mathrm{post}} - J(\pi_e)\big)$$
- **Normalized Recovery Speedup:**
  $$\mathrm{Speedup} = \frac{\tau_{90}^{\mathrm{baseline}}}{\tau_{90}^{\mathrm{CAUSAL\text{-}PLAN}}}$$
- **Mechanism Localization F1:** Harmonic mean of precision and recall of variables flagged as shifted within $W$ steps after $t_s$.

### Experimental Conditions
- **Condition 1A (Stationary Parity):** $k = 0$ (stable environment).
- **Condition 1B (Sparse Shift):** $k / d \le 0.2$ (single- or dual-mechanism parametric/structural shifts).
- **Condition 1C (Dense Shift Boundary Control):** $k / d \in \{0.5, 1.0\}$ (expected convergence toward global retraining).

### Falsification Criteria
**H1 is falsified if any of the following occur:**
1. Under Condition 1B ($k/d \le 0.2$), CAUSAL-PLAN fails to reduce $R_{\mathrm{post}}(T)$ by at least $20\%$ relative to the strongest online-retrained monolithic MBRL baseline at $p < 0.05$ (Holm–Bonferroni corrected) with Cliff's $|\delta| \ge 0.33$.
2. Mechanism localization $\mathrm{F1}_{\mathrm{loc}} < 0.70$ or false-alarm rate under heavy-tailed stationary noise exceeds $10\%$ of episodes, causing spurious mechanism resets.
3. Under Condition 1A (stationary), CAUSAL-PLAN underperforms monolithic MBRL by $> 5\%$ in asymptotic return $J_{\mathrm{stat}}$.

---

## 3. Hypothesis H2 — Online Counterfactual Action Evaluation Under Persistent Latent Disturbances

### Formal Statement
> **H2:** In partially observed or confounded environments where unexpected outcomes stem from **persistent unobserved exogenous disturbances** $\mathbf{U}_t$, online **abduction-conditioned counterfactual action evaluation (Rung 3)** achieves significantly higher post-anomaly task success rate and lower safety-violation rate than forward interventional planning (Rung 2, sampling $\mathbf{U}$ from its prior) *when structural counterfactual identifiability assumptions hold* (additive/invertible noise or Gumbel-Max stability), and maintains bounded, non-catastrophic degradation when those assumptions are violated.

### Theoretical Grounding
Grounds Pearl's three-step abduction–action–prediction calculus (Pearl, 2009; Bareinboim et al., 2022) and Gumbel-Max counterfactual stability (Oberst & Sontag, 2019) inside online replanning. When $\mathbf{U}_t$ exhibits temporal autocorrelation ($\mathrm{Corr}(\mathbf{U}_t, \mathbf{U}_{t+1}) > 0$) or acts as a latent confounder across coupled variables, Rung-2 rollouts integrate over the unconditioned prior $P(\mathbf{U})$ and repeat failing actions, whereas Rung-3 rollouts condition on $P(\mathbf{U}_t \mid s_t, a_t, s_{t+1}^{\mathrm{obs}})$ to evaluate recovery actions specifically adapted to the active disturbance.

### Experimental Variables
- **Independent Variables (IVs):**
  - Action-evaluation rung: `Rung-3 Abduction-Conditioned Counterfactual Replanning` vs. `Rung-2 Forward Interventional Replanning (Prior U)` vs. `Standard POMCP Particle Filter (Non-Causal)`.
  - Disturbance temporal persistence $\rho \in \{0.0, 0.5, 0.85, 1.0\}$ (where $\rho = 0.0$ is purely i.i.d. noise—a critical negative control!).
  - Identifiability regime: `Identifiable (Additive Gaussian / Gumbel-Max Discrete)` vs. `Non-Identifiable (Multi-Modal / Non-Monotonic Mixing)`.
- **Dependent Variables (DVs):**
  - Post-anomaly task success rate ($\mathrm{SR}_{\mathrm{rec}}$) and episode return.
  - Safety constraint violation rate ($\mathrm{VR}_{\mathrm{safe}}$).
  - Twin-world counterfactual value error $\varepsilon_{\mathrm{CF}}$ (measured against simulator-logged ground-truth exogenous realizations $\mathbf{u}^*$).
- **Control Variables (CVs):**
  - Identical learned SCM graph and mechanism parameters across Rung-2 and Rung-3 planners (isolating the pure effect of abduction).
  - Identical number of candidate action plans evaluated at each replanning step.

### Evaluation Metrics
- **Twin-World Counterfactual Value Error:**
  $$\varepsilon_{\mathrm{CF}} = \mathbb{E}\left[\left|\widehat{Q}_{\mathrm{CF}}(s_t, a' \mid e_t) - Q^{\mathrm{oracle}}(s_t, a'; \mathbf{u}_t^*)\right|\right]$$
- **Counterfactual Regret Reduction:** Difference in regret between the action chosen by Rung-3 counterfactual ranking and Rung-2 prior ranking in episodes experiencing a latent disturbance shock.

### Experimental Conditions
- **Condition 2A (Persistent Identifiable Disturbance):** $\rho \in \{0.85, 1.0\}$, identifiable SCM noise.
- **Condition 2B (I.I.D. Noise Negative Control):** $\rho = 0.0$ (Rung-3 should offer no prospective advantage over Rung-2; verifying zero spurious overfitting).
- **Condition 2C (Non-Identifiable Stress Test):** Multi-modal/non-monotonic noise (verifying epistemic fallback prevents catastrophic counterfactual hallucination).

### Falsification Criteria
**H2 is falsified if any of the following occur:**
1. Under Condition 2A, Rung-3 counterfactual replanning fails to achieve a statistically significant ($p < 0.05$) improvement of at least $+10$ percentage points in $\mathrm{SR}_{\mathrm{rec}}$ or $\ge 25\%$ reduction in $\mathrm{VR}_{\mathrm{safe}}$ over Rung-2 interventional replanning using the *same* SCM.
2. Under Condition 2C (non-identifiable noise), Rung-3 planning degrades return by $> 10\%$ below Rung-2 planning (indicating failure of epistemic uncertainty fallback).
3. Twin-world error $\varepsilon_{\mathrm{CF}}$ fails to correlate positively ($r < 0.5$) with observed planning gains under Condition 2A.

---

## 4. Hypothesis H3 — Structured Causal Ambiguity Sets vs. Certainty-Equivalent and Unstructured Robust Planning

### Formal Statement
> **H3:** Propagating per-mechanism epistemic uncertainty (over both local parent-set hypotheses and mechanism parameters) via **structured causal ambiguity sets** dominates the reliability–performance Pareto frontier: it achieves **significantly higher tail reliability** (10th-percentile CVaR return and safety compliance) than certainty-equivalent (point-estimate) causal planners under imperfect causal graphs or post-shift low-data regimes, while achieving **significantly higher nominal mean return** (lower over-conservatism) than unstructured $(s,a)$-rectangular robust MDP planners.

### Theoretical Grounding
Bridges Robust Dynamic Programming (Iyengar, 2005; Nilim & El Ghaoui, 2005) with Probabilistic Algorithmic Recourse under Imperfect Causal Knowledge (Karimi et al., 2020) and addresses the empirical fragility of point-estimate causal discovery highlighted by Ke et al. (2021) and Seng et al. (2024). By restricting adversarial/risk-sensitive perturbations strictly to *epistemically uncertain* causal mechanisms rather than the entire joint transition kernel, structured causal ambiguity sets avoid vacuous worst-case pessimism.

### Experimental Variables
- **Independent Variables (IVs):**
  - Uncertainty-handling paradigm: `Structured Causal Ambiguity Set (CVaR over Factored SCM Posterior)` vs. `Certainty-Equivalent Point-Estimate Causal Planner` vs. `Unstructured (s,a)-Rectangular Robust MDP` vs. `Dense Ensemble MBRL (PETS)`.
  - Risk-aversion level $\alpha_{\mathrm{CVaR}} \in \{0.05, 0.10, 0.25, 1.0\}$.
  - Causal graph misspecification level: initial $\mathrm{SHD}_0 \in \{0, 2, 4, 6\}$ corrupted edges (testing robustness to imperfect discovery).
- **Dependent Variables (DVs):**
  - Nominal mean episodic return $\bar{J}$.
  - Tail return $\mathrm{CVaR}_{0.10}(J)$ (expected return of the worst $10\%$ of episodes/shifts).
  - Catastrophic failure / safety violation rate $\mathrm{VR}_{\mathrm{cat}}$.
  - Hypervolume indicator of the $(\bar{J}, \mathrm{CVaR}_{0.10}(J))$ Pareto frontier across $\alpha_{\mathrm{CVaR}}$.
- **Control Variables (CVs):**
  - Identical environment transition dynamics, shift schedules, and safety thresholds.
  - Identical initial corrupted DAGs across point-estimate and uncertainty-aware causal planners.

### Evaluation Metrics
- **Conditional Value-at-Risk ($\mathrm{CVaR}_{0.10}$):**
  $$\mathrm{CVaR}_{0.10}(J) = \mathbb{E}\big[J \mid J \le \mathrm{VaR}_{0.10}(J)\big]$$
- **Conservatism Tax:** Relative drop in nominal return under stationary dynamics compared to the certainty-equivalent oracle:
  $$\Delta_{\mathrm{cons}} = \frac{J^*_{\mathrm{nom}} - \bar{J}_{\mathrm{robust}}}{J^*_{\mathrm{nom}}}$$

### Experimental Conditions
- **Condition 3A (Imperfect Initial Graph):** $\mathrm{SHD}_0 \in \{2, 4, 6\}$ spurious/missing edges.
- **Condition 3B (Immediate Post-Shift Low-Data Regime):** First $15$ episodes immediately after a sparse structural shift.
- **Condition 3C (Severe Out-of-Distribution Shock):** Rare high-magnitude disturbance with safety constraints.

### Falsification Criteria
**H3 is falsified if any of the following occur:**
1. Under Conditions 3A–3B, structured causal ambiguity planning fails to improve $\mathrm{CVaR}_{0.10}(J)$ by at least $15\%$ (at $p < 0.05$) over certainty-equivalent point-estimate causal planning.
2. At matched $\mathrm{CVaR}_{0.10}(J)$ (within $\pm 3\%$), structured causal ambiguity planning fails to reduce the conservatism tax $\Delta_{\mathrm{cons}}$ by at least $25\%$ relative to unstructured $(s,a)$-rectangular robust planning.
3. Its $(\bar{J}, \mathrm{CVaR}_{0.10}(J))$ Pareto frontier hypervolume does not strictly exceed both point-estimate causal planning and unstructured robust planning.

---

## 5. Hypothesis H4 — Compute–Reliability Pareto Efficiency and Intrinsic Explanation Faithfulness

### Formal Statement
> **H4:** Invoking causal belief updates and Rung-3 counterfactual evaluation **selectively via calibrated causal surprise triggering** reduces mean per-step wall-clock planning latency by **at least $50\%$** compared to continuous every-step causal discovery and counterfactual rollouts without statistically significant degradation in adaptation regret; furthermore, **intrinsic SCM-derived contrastive causal traces** achieve higher interventional faithfulness and faster shift-failure diagnosis than post-hoc feature-attribution baselines.

### Theoretical Grounding
Directly confronts Gap 5 and Gap 6: causal planning is only deployable if its computational overhead amortizes gracefully during stationary regimes (invoking costly discovery/abduction only when surprise indicates model violation), and causal explanations only improve reliability if they faithfully mirror the planner's actual interventional sensitivities rather than post-hoc correlations (Fox et al., 2017; Madumal et al., 2020; Karimi et al., 2021).

### Experimental Variables
- **Independent Variables (IVs):**
  - Invocation schedule: `Surprise-Triggered CAUSAL-PLAN` vs. `Every-Step Continuous Causal Update + Counterfactual Rollout` vs. `Periodic Fixed-Interval Causal Update` vs. `Non-Causal MPC`.
  - State dimensionality $d \in \{5, 10, 20, 40\}$ and planning horizon $H \in \{5, 10, 20\}$.
  - Explanation method: `Intrinsic SCM Contrastive Trace` vs. `Post-Hoc Gradient/SHAP Attribution` vs. `Static Action-Influence Graph (Madumal-style)`.
- **Dependent Variables (DVs):**
  - Wall-clock planning time per decision step $t_{\mathrm{step}}$ (ms) and total compute (FLOPs / forward model calls).
  - Regret under **matched wall-clock compute budget** (anytime planning comparison).
  - Interventional Faithfulness Score ($\mathrm{IFS}$) and Shift-Cause Attribution Accuracy ($\mathrm{Acc}_{\mathrm{attr}}$).
- **Control Variables (CVs):**
  - Identical hardware (fixed CPU/GPU device, single-threaded deterministic execution for timing benchmarks), software stack, and simulator dynamics.
  - Identical surprise-threshold calibration validation split (never tuned on test shift seeds).

### Evaluation Metrics
- **Compute Overhead Ratio:** $\rho_{\mathrm{comp}} = t_{\mathrm{step}}^{\mathrm{triggered}} / t_{\mathrm{step}}^{\mathrm{continuous}}$.
- **Interventional Faithfulness Score ($\mathrm{IFS}$):** Rank correlation (Spearman's $\rho$) between the causal importance assigned to state variables/mechanisms in the planner's contrastive explanation for $(a^* \text{ vs. } a')$ and the true interventional outcome change observed when intervening on those variables in the environment simulator.
- **Shift-Cause Attribution Accuracy ($\mathrm{Acc}_{\mathrm{attr}}$):** Top-1 / Top-$k$ accuracy with which the emitted causal trace identifies the true ground-truth shifted mechanism upon plan failure.

### Experimental Conditions
- **Condition 4A (Mixed Stationary–Shift Timeline):** $80\%$ stationary steps, $20\%$ post-shift adaptation periods (realistic deployment duty cycle).
- **Condition 4B (Dimensionality Scaling Sweep):** $d \in \{5, 10, 20, 40\}$ under fixed step-latency budget (e.g., $50\,\mathrm{ms}/\mathrm{step}$).
- **Condition 4C (Explanation Faithfulness & Automated Oversight Audit):** Evaluating whether an automated safety monitor using causal traces detects silent model failures earlier than one using reward-drop monitoring or post-hoc attributions.

### Falsification Criteria
**H4 is falsified if any of the following occur:**
1. Under Condition 4A, surprise-triggered CAUSAL-PLAN fails to reduce $t_{\mathrm{step}}$ by $\ge 50\%$ relative to continuous every-step causal planning, OR incurs a $> 5\%$ statistically significant ($p < 0.05$) increase in cumulative regret.
2. Under matched wall-clock latency budgets (Condition 4B), CAUSAL-PLAN fails to outperform non-causal MPC under sparse distribution shifts for $d \le 20$.
3. Intrinsic SCM causal traces fail to achieve $\mathrm{IFS} \ge 0.80$ or fail to significantly outperform post-hoc attribution baselines ($p < 0.05$) on $\mathrm{IFS}$ and $\mathrm{Acc}_{\mathrm{attr}}$.

---

## 6. Summary Hypothesis-to-Gap Traceability Matrix

| Hypothesis | Targeted Research Gaps | Primary Metric(s) | Key Negative / Boundary Control | Core Falsification Threshold |
| :---: | :--- | :--- | :--- | :--- |
| **H1** | Gap 1, Gap 3 | $R_{\mathrm{post}}(T)$, $\tau_{90}$, $\mathrm{F1}_{\mathrm{loc}}$ | Dense shift ($k/d = 1.0$) & stationary ($k=0$) | $< 20\%$ regret drop or $\mathrm{F1}_{\mathrm{loc}} < 0.70$ |
| **H2** | Gap 2 | $\mathrm{SR}_{\mathrm{rec}}$, $\mathrm{VR}_{\mathrm{safe}}$, $\varepsilon_{\mathrm{CF}}$ | I.I.D. noise ($\rho = 0$) & non-identifiable noise | $< +10\%$ success gain or $> 10\%$ drop on non-identifiable |
| **H3** | Gap 4 | $\mathrm{CVaR}_{0.10}(J)$, $\Delta_{\mathrm{cons}}$, Hypervolume | High initial graph error ($\mathrm{SHD}_0 = 6$) | $< 15\%$ CVaR gain or $< 25\%$ conservatism-tax drop |
| **H4** | Gap 5, Gap 6 | $t_{\mathrm{step}}$, Anytime Regret, $\mathrm{IFS}$, $\mathrm{Acc}_{\mathrm{attr}}$ | Scaling to $d=40$ under fixed latency cap | $< 50\%$ compute savings or $\mathrm{IFS} < 0.80$ |
