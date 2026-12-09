# CAUSAL-PLAN: Surprise-Triggered Localized Causal Adaptation and Uncertainty-Aware Counterfactual Replanning

> **Status:** *Working Research Manuscript Draft (Preprint Format — Not Peer-Reviewed or Accepted at Any Venue)*  
> **Code & Reproducible Artifacts:** Open-source repository (`src/causal_plan/`, `benchmarks/`, `results/`, `docs/references.bib`)

---

## 1. Abstract

Model-based reinforcement learning (MBRL) and automated planning systems perform reliably in stationary environments, yet frequently collapse under unannounced structural distribution shifts, actuator faults, and unobserved disturbances. While recent theory proves that agents achieving bounded regret across broad distribution shifts must encode approximate causal world models (Richens & Everitt, 2024), constructing a computationally tractable, statistically calibrated online adaptive causal planner remains open. We introduce **CAUSAL-PLAN**, a modular causal planning framework built on the Independent Causal Mechanisms (ICM) principle. Rather than naively coupling batch causal discovery with standard model predictive control, CAUSAL-PLAN integrates three interdependent components: (i) **per-mechanism CUSUM causal surprise monitoring** that localizes shifted structural equations online and performs surgical $\mathcal{O}(k)$ parameter and parent-set updates while preserving invariant mechanisms; (ii) **structured causal ambiguity sets** propagating per-mechanism epistemic posteriors into CVaR risk-sensitive receding-horizon planning; and (iii) **surprise-triggered Rung-3 counterfactual action evaluation** with explicit identifiability guards and epistemic fallback. Across 11 reproducible scenarios ($N=10$ paired seeds, Holm–Bonferroni $\alpha=0.05$) spanning nonlinear factored control, Gymnasium `CartPole-v1`, discrete stochastic logistics, and partially observable confounding, CAUSAL-PLAN achieves statistically significant gains over online-retrained monolithic MBRL under sparse actuator faults (`+140.00` cumulative reward, `100%` vs `0%` goal achievement, $p_{\mathrm{Holm}}=0.0078$, Cliff's $\delta=+1.00$), changing causal graphs (`+23.68` reward, `57.5%` fewer safety violations, $p_{\mathrm{Holm}}=0.0098$), and post-failure replanning (`+88.05`, $p_{\mathrm{Holm}}=0.0078$), at only `1.30×` continuous latency overhead (`24.6 ms/step`). Critically, our ablations and error analysis also reveal clear boundaries of validity: Rung-3 counterfactual abduction improves tail safety under persistent identifiable disturbances (`MAE = 0.0115`) yet yields non-significant mean reward gains and fails under shared unobserved confounders; unmasked external hard interventions trigger spurious shifts; and unvectorized tabular discrete SCMs suffer sparsity and high latency.

---

## 2. Introduction

Autonomous planning systems—from symbolic automated planning and acting (Ghallab et al., 2016) to deep probabilistic world models such as PETS (Chua et al., 2018) and DreamerV3 (Hafner et al., 2025)—rely on learned or specified transition dynamics $P(s_{t+1} \mid s_t, a_t)$. In real-world dynamic environments, physical mechanisms shift sparsely (e.g., an actuator gain inverts, a thermal coupling emerges, or a precondition breaks), external interventions perturb state variables, and persistent latent disturbances confound observations.

Monolithic transition models entangle independent physical laws inside shared parameters. When a single causal mechanism changes, global predictions fail and sliding-window retraining mixes incompatible pre-shift and post-shift trajectories across all variables. Conversely, classical robust dynamic programming (Iyengar, 2005; Nilim & El Ghaoui, 2005) hedges over unstructured $(s,a)$-rectangular uncertainty sets that sacrifice nominal performance.

This work investigates a central research question:

> *Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*

Guided by the **Independent Causal Mechanisms (ICM)** principle and **Sparse Mechanism Shift (SMS)** hypothesis (Peters et al., 2017; Schölkopf et al., 2021), we design, implement, and empirically stress-test **CAUSAL-PLAN**. Our contributions are:
1. A modular online **Surprise-Triggered Localized Causal Adaptation** algorithm separating nominal fluctuations, exogenous disturbances, parametric shifts, and structural graph changes.
2. **Structured Causal Ambiguity Sets** that confine CVaR risk hedging strictly to epistemically uncertain mechanisms during receding-horizon planning.
3. A **6-step Pearl Counterfactual Engine** with additive and Gumbel-Max abduction plus transparent identifiability fallback guards.
4. A **reproducible 10-seed experimental laboratory** evaluating 5 comparable baselines, 6 systematic component ablations, causal discovery accuracy, confounded ATE estimation, sensitivity sweeps, and an honest taxonomy of five empirically observed failure modes.

---

## 3. Related Work

**Causal Foundations & Discovery.** Structural Causal Models (SCMs), the $\mathrm{do}$-operator, and Pearl's three-rung Causal Hierarchy (Association, Intervention, Counterfactual) establish that lower-rung distributions rarely determine higher-rung queries without structural assumptions (Pearl, 2009; Peters et al., 2017; Bareinboim et al., 2022). Constraint-based (PC), score-based (GES), information-theoretic MDL (Budhathoki & Vreeken, 2018), and continuous optimization methods such as NOTEARS (Zheng et al., 2018), DCDI (Brouillard et al., 2020), and ENCO (Lippe et al., 2022) estimate causal graphs from data. However, Seng et al. (2024) prove that continuous DAG losses can attain global minima on incorrect DAGs due to varsortability, and Ke et al. (2021) document discovery fragility inside visual MBRL.

**Causal Reinforcement Learning & World Models.** Surveys by Deng et al. (2023) and Zeng et al. (2025) synthesize causal RL across confounding (Lu et al., 2018; Lee & Bareinboim, 2018, 2020; Zhang & Bareinboim, 2020), task-independent causal dynamics abstraction (Zhang et al., 2020; Seitzer et al., 2021; Wang et al., 2022; Huang et al., 2022a), and multi-domain transfer via AdaRL (Huang et al., 2022b). Richens & Everitt (2024) prove theoretically that low-regret agents under broad distribution shifts must encode an approximate causal world model, though their proof is non-constructive.

**Counterfactual RL, Robust Planning & Explanations.** Counterfactuals have powered batch policy search (CF-GPS; Buesing et al., 2019), trajectory-level Gumbel-Max off-policy auditing (Oberst & Sontag, 2019), and offline data augmentation (CoDA/MoCoDA; Pitis et al., 2020, 2022), rather than online surprise-triggered recovery replanning. Probabilistic MBRL (PILCO; Deisenroth & Rasmussen, 2011; PETS; Chua et al., 2018), online POMDP tree search (POMCP; Silver & Veness, 2010), robust MDPs (Iyengar, 2005), neural policy safety verification (Vinzent et al., 2023), explainable planning (Fox et al., 2017; Chakraborti et al., 2017; Madumal et al., 2020), and probabilistic algorithmic recourse under imperfect causal knowledge (Karimi et al., 2020, 2021) provide foundational ingredients that CAUSAL-PLAN unifies into a single online adaptive planning loop.

---

## 4. Problem Formulation

We formulate sequential planning in dynamic uncertain environments as a **Non-Stationary Factored Structural Causal Decision Process (FSC-DP)** $\mathcal{E}_t = \langle \mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{M}_t, R, \gamma, \mathcal{C}_{\mathrm{safe}} \rangle$:
- Factored state $\mathcal{S} = \mathcal{S}_1 \times \dots \times \mathcal{S}_d$ and action space $\mathcal{A}$ (atomic or vector interventions $\mathrm{do}(A_t = a_t)$).
- Time-indexed transition SCM $\mathcal{M}_t = \langle \mathbf{U}_t, \mathbf{V}_t, \mathcal{F}_t, P(\mathbf{U}_t) \rangle$ whose autonomous mechanisms satisfy:
  $$S_{t+1}^{(i)} \leftarrow f_{i,t}\big(\mathrm{Pa}_t(S_{t+1}^{(i)}),\, U_t^{(i)}\big), \quad \mathrm{Pa}_t(S_{t+1}^{(i)}) \subseteq \{S_t^{(1)}, \dots, S_t^{(d)}, A_t\}.$$
  Temporal precedence ($t \to t+1$) guarantees transition acyclicity across timesteps.
- At unknown shift times $t_s$, a subset $\Delta_s \subseteq \{1,\dots,d\}$ of size $k = |\Delta_s|$ changes parametrically or structurally (sparse when $k \ll d$).
- Exogenous disturbances evolve with configurable persistence $\rho \in [0, 1)$ ($\mathbf{U}_{t+1} = \rho \mathbf{U}_t + \sqrt{1-\rho^2}\eta_t$), enabling clean tests of i.i.d. ($\rho=0$) vs. persistent ($\rho=0.88$) regimes.
- The agent maximizes expected discounted return while minimizing safety violations $\mathcal{C}_{\mathrm{safe}}(s_t, a_t) > 0$ and maintaining high lower-tail reliability ($\mathrm{CVaR}_{0.10}$).

---

## 5. Research Gap

Our literature synthesis identifies six interrelated gaps:
1. **Non-Constructive Shift Robustness:** Existing theory (Richens & Everitt, 2024) proves causal world models are necessary under shift, while online MBRL planners remain monolithic and static causal RL methods (Wang et al., 2022) do not revise graphs online.
2. **Offline vs. Online Counterfactuals:** Rung-3 methods (Buesing et al., 2019; Oberst & Sontag, 2019; Pitis et al., 2022) operate offline rather than during surprise-triggered online recovery with explicit identifiability fallbacks.
3. **Lack of Online Mechanism-Change Localization:** Re-running global continuous discovery online is slow and fragile (Seng et al., 2024); planners lack statistically calibrated localizers separating aleatoric tail noise, parametric shifts, and structural edge revisions.
4. **Conservatism–Exploitation Dilemma:** Point-estimate causal planners suffer model exploitation under imperfect graphs, while $(s,a)$-rectangular robust MDPs suffer excessive conservatism.
5. **Post-Hoc Explanation Decoupling:** External explanation wrappers can diverge from the interventional sensitivities actually governing plan selection.
6. **Uncharacterized Compute–Reliability Frontier:** Causal RL literature routinely omits step-latency and memory overhead relative to matched-budget baselines.

---

## 6. Causal Architecture

CAUSAL-PLAN implements a 9-stage closed-loop architecture (`src/causal_plan/pipeline.py`):

```
Environment -> Observation -> Temporal Causal Discovery -> Factored Epistemic SCM
  -> CUSUM Surprise Monitor & Blame Attribution -> [Rung-3 Counterfactual Abduction | Surgical O(k) Update]
  -> CVaR Structured Ambiguity Planner -> Action Selection do(a_t) -> Outcome Audit & Intrinsic Trace
```

Each state variable $i$ is represented by an autonomous `StructuralEquation` (exact-covariance `BayesianLinearEquation`, GPU/CPU `NonlinearEnsembleEquation`, or Dirichlet `DiscreteGumbelMaxEquation`) registered in a NetworkX-backed `StructuralCausalModel` that strictly separates Rung-1 conditioning $P(Y \mid X=x)$ from Rung-2 graph-mutilated interventions $P(Y \mid \mathrm{do}(X=x))$.

---

## 7. Proposed Method

### 7.1 Temporal Causal Discovery
Rather than relying on static continuous DAG optimization inside planning, CAUSAL-PLAN discovers initial transition parent sets $\mathrm{Pa}_0(S_{t+1}^{(i)}) \subseteq S_t \cup A_t$ via forward–backward local Gaussian BIC selection aggregated across bootstrap resamples (`min_confidence = 0.45`). Exploiting the temporal arrow $t \to t+1$ avoids static varsortability orientation errors.

### 7.2 Per-Mechanism Causal Surprise & Surgical $\mathcal{O}(k)$ Model Updating
At each step, `CausalSurpriseDetector` computes per-variable negative log-predictive density $\psi_t^{(i)} = -\log p_t(s_{t+1}^{(i),\mathrm{obs}} \mid \mathrm{Pa}(i), a_t)$ and updates a sequential CUSUM change-point statistic $C_t^{(i)}$ against a rolling median baseline.
- If $C_t^{(i)} \ge \tau_{\mathrm{shift}}$ (`blame = parametric_shift` or `structural_shift`), node $i$ enters surgical recovery: its epistemic covariance is immediately inflated (triggering localized risk hedging), a clean post-shift window is seeded strictly from anomalous post-shift transitions (preventing pre-shift slope cancellation), and ONLY node $i$'s equation (and local BIC parent set once adequate post-shift samples accrue) is refitted. All $d-k$ invariant mechanisms remain untouched.
- If instant standardized residual $z_t^{(i)} \ge z_{\mathrm{anom}}$ before CUSUM confirms a permanent shift (`blame = exogenous_disturbance`), Rung-3 counterfactual abduction is armed for the next replanning step.

### 7.3 Risk-Sensitive Planning Over Structured Causal Ambiguity Sets
Receding-horizon planning (vectorized CEM-MPC over $P$ posterior SCM weight draws) scores candidate action sequences $\pi = (a_t, \dots, a_{t+H-1})$ via:
$$\mathcal{J}_{\mathrm{CAUSAL}}(\pi) = (1 - \lambda)\,\mathbb{E}_{m}[G_m(\pi)] + \lambda\,\mathrm{CVaR}_{\alpha}(G_m(\pi)) - \beta\,\widehat{P}_{\mathrm{viol}}(\pi).$$
Because invariant mechanisms have tight posterior spread while newly shifted mechanisms have inflated epistemic variance, CVaR pessimism concentrates automatically on shifted causal pathways. When Rung-3 recovery is triggered, rollouts condition on abducted exogenous state $\hat{\mathbf{U}}_t$ decayed by $\rho^h$. Contrasting the chosen sequence $\pi^*$ against a runner-up $\pi_{\mathrm{alt}}$ directly inside the SCM emits an **Intrinsic Contrastive Causal Decision Trace** without post-hoc surrogate fitting.

---

## 8. Experimental Methodology

We developed a deterministic experimental laboratory (`benchmarks/`, `datasets/`, `experiments/`) executed over **$N = 10$ paired random seeds** (`1000..1009`; $N=6$ for sensitivity sweeps) on Windows 11, Python `3.11.9`, PyTorch `2.14.1+cu126`, NVIDIA GeForce RTX 4060 Laptop GPU (`8.0 GB` VRAM).

- **11 Scenarios (A–G):** Stationary `CausalChem-Control` (`A1`) & Gymnasium `CartPole-v1` (`A2`); sparse actuator gain inversion (`B1`, $k/d = 1/6$), dense 4-of-6 shift boundary control (`B2`), and CartPole gravity jump (`B3`); external hard `do(ambient=2.2)` clamping (`C`); structural edge addition + removal (`D`); partially observable confounded `CausalMed-POMDP` (`E`, $\rho=0.90$); persistent exogenous disturbance `CausalChem` (`F1`, $\rho=0.88$) & discrete Gumbel-Max `CausalGrid-Logistics` (`F2`); and sudden safety-critical pressure-valve failure (`G`).
- **5 Comparable Baselines (matched warmup & rollout budgets):** (1) `model_free_rl` (Fitted-Q / TD(0)), (2) `fixed_transition_model` (frozen monolithic ensemble), (3) `model_based_online` (sliding-window retrained monolithic PETS-style MPC, vectorized identically to CAUSAL-PLAN), (4) `causal_guided_static` (discovered SCM, Rung-2 only, no online updates), and (5) `causal_plan_full`.
- **Statistical Tests:** 95% percentile bootstrap CIs (2,000 resamples), two-sided paired Wilcoxon signed-rank tests with Holm–Bonferroni correction ($\alpha=0.05$), Cliff's $\delta$, and Cohen's $d$.

---

## 9. Results

![Main 5-System Benchmark Comparison](../paper/figures/fig1_main_benchmarks.png)

*Figure 1: Mean cumulative reward with 95% bootstrap confidence intervals across 10 paired seeds for all five comparable systems.*

| Scenario | `model_free_rl` | `fixed_model` | `model_based_online` | `causal_guided_static` | **`causal_plan_full`** | `full` vs `online MBRL` ($\Delta$, $p_{\mathrm{Holm}}$, $\delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A1. Stable Chem** | $-18.23$ | $-11.97$ | **$-10.43$** | $-10.54$ | $-11.28$ | $-0.85$, $p=0.863$, $\delta=-0.14$ (n.s.) |
| **A2. Stable CartPole** | $17.00$ | $44.80$ | $44.86$ | **$44.99$** | **$44.99$** | $+0.13$, **$p=0.0078$**, $\delta=+0.80$ |
| **B1. Sparse Shift** | $-185.24$ | $-178.05$ | $-178.47$ | $-180.00$ | **$-38.47$** | **$+140.00$**, **$p=0.0078$**, $\delta=+1.00$ |
| **B2. Dense Shift (4/6)** | $-364.94$ | $-484.63$ | $-663.35$ | $-435.25$ | **$-261.15$** | **$+402.20$**, **$p=0.0078$**, $\delta=+1.00$ |
| **B3. CartPole Gravity** | $14.28$ | $44.78$ | $44.82$ | **$44.99$** | **$44.99$** | $+0.17$, **$p=0.0078$**, $\delta=+0.86$ |
| **C. External `do()`** | $-39.40$ | $-8.35$ | $-8.02$ | **$-7.50$** | $-9.46$ | $-1.45$, $p=0.645$ (`-1.96` vs static, $p=0.012$) |
| **D. Changing Graph** | $-177.53$ | $-177.26$ | $-57.50$ | $-190.13$ | **$-33.82$** | **$+23.68$**, **$p=0.0098$**, $\delta=+0.78$ |
| **E. POMDP Med** | $-47.27$ | $-26.13$ | $-23.76$ | **$-21.94$** | $-22.69$ | $+1.07$, $p=1.000$ (n.s.) |
| **F1. Persistent CF** | $-170.86$ | $-26.86$ | $-26.26$ | $-27.39$ | **$-26.06$** | $+0.20$, $p=1.000$ (Viol `0.2` vs `1.3`) |
| **F2. Discrete Grid** | **$-2.81$** | $-4.11$ | $-4.11$ | $-8.34$ | $-6.24$ | $-2.13$, $p=1.000$ (`184.6 ms/step`) |
| **G. Post-Failure** | $-467.30$ | $-498.11$ | $-412.49$ | $-496.89$ | **$-324.44$** | **$+88.05$**, **$p=0.0078$**, $\delta=+1.00$ |

**Causal Discovery & ATE Benchmarks ($N=10$ Seeds).** As shown in Figure 3, PC (`Skeleton F1 = 0.924–0.994`, `Directed F1 = 0.657–0.792`, `5.2–13.2 ms`) and GES (`Directed F1 = 0.689–0.812`, `9.2–25.6 ms`) strongly outperform standardized PyTorch NOTEARS (`Directed F1 = 0.042–0.262`, `3.19–3.48 s`), empirically confirming Seng et al. (2024). On the confounded mediator benchmark ($\mathrm{ATE}^* = 1.070$), SCM graph-mutilated intervention estimates `1.076` (`MAE = 0.0441`) versus naive observational `2.218` (`MAE = 1.1478`), removing **`96.2%` of confounding bias**.

![Causal Discovery Accuracy and Confounded ATE Estimation](../paper/figures/fig3_discovery_and_ate.png)

*Figure 2: (Left) 10-seed directed edge F1 across three ground-truth DAG benchmarks. (Right) Confounding bias removal via graph-mutilated `do()`-calculus.*

**Computational Overhead & Sparsity Sensitivity.** On vectorized continuous control (`CausalChem`), `causal_plan_full` executes in **`24.4–24.8 ms/step`** vs **`18.5–19.1 ms/step`** for `model_based_online` (**`1.30×` compute overhead**) and `332 KB` vs `263 KB` peak memory (**`1.25×`**). Across the sparsity sweep ($k/d \in \{0.00, 0.17, 0.33, 0.67\}$, Figure 4 Left), CAUSAL-PLAN matches online MBRL at $k=0$ and widens its advantage from `+104.98` ($k/d=0.17$) to `+161.35` ($k/d=0.67$).

---

## 10. Counterfactual Analysis

![Sparsity Sensitivity and Counterfactual Identifiability Stress Test](../paper/figures/fig4_sparsity_and_counterfactual.png)

*Figure 3: (Left) Sensitivity to shift sparsity $k/d$. (Right) Twin-world counterfactual MAE vs. reported epistemic $\sigma$ under identifiable additive Gaussian vs. non-identifiable bimodal noise.*

Under identifiable additive-Gaussian noise, twin-world counterfactual error against hidden ground-truth exogenous realizations $\mathbf{u}_t^*$ is **`MAE = 0.0115–0.0116`** (closely calibrated to reported epistemic $\sigma = 0.0108–0.0121$). Under non-identifiable bimodal noise, MAE rises to `0.1396–0.2249`, and the engine transparently flags `non_identifiable_fallback` while expanding epistemic $\sigma$ to `0.1950–0.2575`.

In active planning (`F1`, $\rho=0.88$), Rung-3 counterfactual recovery raised goal achievement from `40%` (`model_based_online`) and `50%` (`causal_guided_static`) to **`70%`** and cut safety violations from `1.3` to **`0.2`**. However, cumulative reward improvement over `abl_no_counterfactual` (`+0.93`) was not statistically significant ($p_{\mathrm{Holm}}=1.00$), and per-variable additive abduction slightly hurt under shared unobserved confounding (`E`: `-22.69` vs `-21.41`). Thus, counterfactuals prove high-value for **retrospective safety auditing and identifiable persistent disturbances**, but are **not a panacea under unobserved shared confounding**.

---

## 11. Ablation Studies

![6-Component Ablation Study Across 10 Paired Seeds](../paper/figures/fig2_ablations.png)

*Figure 4: Cumulative reward drop ($\text{Ablated} - \text{Full CAUSAL-PLAN}$) across 10 paired seeds when removing each individual architectural component.*

Removing **Causal Model Update** (`-141.54` in `B1`, `-156.31` in `D`, `-172.45` in `G`; all $p_{\mathrm{Holm}} = 0.0117$, $\delta = +1.00$), **Factored SCM** (`-140.00` in `B1`, `-23.68` in `D`, `-88.05` in `G`; all $p_{\mathrm{Holm}} \le 0.039$), or **Multi-Step Adaptive Planning** (`-28.85` to `-78.48`; $p_{\mathrm{Holm}} \le 0.020$) causes severe, statistically significant degradation. Removing **Causal Discovery** degrades shifted regimes by `-7.98` to `-14.39`. Removing **Epistemic Uncertainty (`-Uncertainty`)** degrades `D` by `-12.68` (`CVaR10`: `-3.61 -> -5.18`, violations `5.1 -> 7.8`, large Cliff's $\delta = +0.54$, $p_{\mathrm{Holm}} = 0.082$ at $N=10$) while cutting latency to `5.8 ms/step`.

---

## 12. Discussion

Our empirical findings reconcile causal RL theory with practical online planning engineering:
1. **Why surgical localized updating wins:** Monolithic replay buffers average pre-shift and post-shift dynamics across all variables, causing catastrophic slope cancellation under actuator inversion (`B1`). Factored CUSUM localization isolates shifted equations immediately and preserves invariant dynamics intact.
2. **Temporal precedence solves continuous discovery fragility:** Avoiding static NOTEARS in favor of temporal local BIC + bootstrap confidence overcomes the scale/varsortability collapse documented by Seng et al. (2024).
3. **Value of honest negative results:** Scenarios `C`, `E`, and `F2` revealed concrete algorithmic boundaries—intervention-unmasked CUSUM, unobserved shared confounders, and unvectorized tabular discrete CPTs—that directly inform next-generation causal planners.

---

## 13. Limitations

1. **Unmasked External Hard Interventions (`C`):** `CausalModelUpdater` currently evaluates CUSUM residuals without masking known external `do()`-clamped targets, causing false shift alarms (`-9.46` vs `-7.50` static).
2. **Unobserved Shared Latent Confounding (`E`):** Diagonal per-variable additive abduction cannot identify shared confounders; proxy-variable latent belief filters are required.
3. **Discrete Tabular Sparsity & Latency (`F2`):** Unvectorized Dirichlet CPTs incurred `184.6 ms/step` and high low-sample variance; vectorized neural Gumbel-Softmax equations are needed.
4. **Post-Shift Refit Lag (`B2`, `G`):** Sudden severe faults still incur safety violations during the 6-step post-shift sample-collection window; pairing CAUSAL-PLAN with an immediate formal safety shield (Vinzent et al., 2023) is an important next step.
5. **Pre-Factored State Representations & Sample Power:** Benchmarks operate on pre-factored semantic variables rather than raw pixels, and $N=10$ seeds leaves medium effects (e.g., Scenario `D` uncertainty ablation, $\delta=+0.54$) slightly underpowered after Holm–Bonferroni correction.

---

## 14. Conclusion

CAUSAL-PLAN demonstrates that integrating **surprise-triggered localized causal belief updating**, **structured causal epistemic ambiguity sets**, and **identifiability-guarded counterfactual reasoning** substantially improves AI planning adaptability and safety under unannounced parametric shifts, structural graph changes, and post-failure replanning—at modest (`1.30×`) continuous compute overhead. Simultaneously, our reproducible 10-seed laboratory establishes precise empirical boundaries where causal sufficiency breaks down, discrete tabular parameterizations stall, and external interventions must be explicitly masked from surprise monitors, providing a transparent foundation for future research in reliable causal autonomous decision-making.

---

## 15. References

All 45 citations are verified and maintained in BibTeX format in [`docs/references.bib`](../docs/references.bib). Key cited works include:

- Bareinboim, E., Correa, J. D., Ibeling, D., & Icard, T. (2022). On Pearl's Hierarchy and the Foundations of Causal Inference. *Probabilistic and Causal Inference: The Works of Judea Pearl*, ACM Books, 507–556.
- Brouillard, P., Lachapelle, S., Lacoste, A., Lacoste-Julien, S., & Drouin, A. (2020). Differentiable Causal Discovery from Interventional Data. *NeurIPS 33*, 21865–21877.
- Budhathoki, K., & Vreeken, J. (2018). Causal Inference on Event Sequences. *SIAM SDM*.
- Buesing, L., Weber, T., Zwols, Y., Racanière, S., Guez, A., Lespiau, J.-B., & Heess, N. (2019). Woulda, Coulda, Shoulda: Counterfactually-Guided Policy Search. *ICLR*.
- Chakraborti, T., Sreedharan, S., Zhang, Y., & Kambhampati, S. (2017). Plan Explanations as Model Reconciliation. *IJCAI*, 156–163.
- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models. *NeurIPS 31*, 4759–4770.
- Deisenroth, M. P., & Rasmussen, C. E. (2011). PILCO: A Model-Based and Data-Efficient Approach to Policy Search. *ICML*.
- Deng, Z., Jiang, J., Long, G., & Zhang, C. (2023). Causal Reinforcement Learning: A Survey. *TMLR*.
- Fox, M., Long, D., & Magazzeni, D. (2017). Explainable Planning. *IJCAI-17 XAI Workshop*.
- Ghallab, M., Nau, D., & Traverso, P. (2016). *Automated Planning and Acting*. Cambridge University Press.
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2025). Mastering diverse control tasks through world models. *Nature*, 640, 647–653.
- Huang, B., Feng, F., Lu, C., Magliacane, S., & Zhang, K. (2022b). AdaRL: What, Where, and How to Adapt in Transfer Reinforcement Learning. *ICLR*.
- Huang, B., Lu, C., Leqi, L., Hernández-Lobato, J. M., Glymour, C., Schölkopf, B., & Zhang, K. (2022a). Action-Sufficient State Representation Learning for Control with Structural Constraints. *ICML*, PMLR 162:9260–9279.
- Iyengar, G. N. (2005). Robust Dynamic Programming. *Mathematics of Operations Research*, 30(2), 257–280.
- Karimi, A.-H., von Kügelgen, J., Schölkopf, B., & Valera, I. (2020). Algorithmic Recourse Under Imperfect Causal Knowledge: A Probabilistic Approach. *NeurIPS 33*, 265–277.
- Karimi, A.-H., Schölkopf, B., & Valera, I. (2021). Algorithmic Recourse: From Counterfactual Explanations to Interventions. *ACM FAccT*, 353–362.
- Ke, N. R., et al. (2021). Systematic Evaluation of Causal Discovery in Visual Model Based Reinforcement Learning. *NeurIPS Datasets and Benchmarks*.
- Lee, S., & Bareinboim, E. (2018). Structural Causal Bandits: Where to Intervene? *NeurIPS 31*, 2568–2578.
- Lee, S., & Bareinboim, E. (2020). Characterizing Optimal Mixed Policies: Where to Intervene and What to Observe. *NeurIPS 33*, 8565–8576.
- Lippe, P., Cohen, T., & Gavves, E. (2022). Efficient Neural Causal Discovery without Acyclicity Constraints. *ICLR*.
- Lu, C., Schölkopf, B., & Hernández-Lobato, J. M. (2018). Deconfounding Reinforcement Learning in Observational Settings. *arXiv:1812.10576*.
- Madumal, P., Miller, T., Sonenberg, L., & Vetere, F. (2020). Explainable Reinforcement Learning Through a Causal Lens. *AAAI*, 34(3), 2493–2500.
- Nilim, A., & El Ghaoui, L. (2005). Robust Control of Markov Decision Processes with Uncertain Transition Matrices. *Operations Research*, 53(5), 780–798.
- Oberst, M., & Sontag, D. (2019). Counterfactual Off-Policy Evaluation with Gumbel-Max Structural Causal Models. *ICML*, PMLR 97:4881–4890.
- Pearl, J. (2009). *Causality: Models, Reasoning, and Inference* (2nd ed.). Cambridge University Press.
- Peters, J., Janzing, D., & Schölkopf, B. (2017). *Elements of Causal Inference*. MIT Press.
- Pitis, S., Creager, E., & Garg, A. (2020). Counterfactual Data Augmentation using Locally Factored Dynamics. *NeurIPS 33*.
- Pitis, S., Creager, E., Mandlekar, A., & Garg, A. (2022). MoCoDA: Model-based Counterfactual Data Augmentation. *NeurIPS 35*.
- Richens, J., & Everitt, T. (2024). Robust Agents Learn Causal World Models. *ICLR* (Oral).
- Schölkopf, B., Locatello, F., Bauer, S., Ke, N. R., Kalchbrenner, N., Goyal, A., & Bengio, Y. (2021). Toward Causal Representation Learning. *Proceedings of the IEEE*, 109(5), 612–634.
- Seitzer, M., Schölkopf, B., & Martius, G. (2021). Causal Influence Detection for Improving Efficiency in Reinforcement Learning. *NeurIPS 34*, 22905–22918.
- Seng, J., Zečević, M., Dhami, D. S., & Kersting, K. (2024). Learning Large DAGs is Harder than you Think: Many Losses are Minimal for the Wrong DAG. *ICLR*.
- Silver, D., & Veness, J. (2010). Monte-Carlo Planning in Large POMDPs. *NeurIPS 23*, 2164–2172.
- Vinzent, M., Sharma, S., & Hoffmann, J. (2023). Neural Policy Safety Verification via Predicate Abstraction: CEGAR. *AAAI*, 37(12), 15188–15196.
- Wang, Z., Xiao, X., Xu, Z., Zhu, Y., & Stone, P. (2022). Causal Dynamics Learning for Task-Independent State Abstraction. *ICML*, PMLR 162.
- Zeng, Y., Cai, R., Sun, F., Huang, L., & Hao, Z. (2025). A Survey on Causal Reinforcement Learning. *IEEE TNNLS*, 36(4), 5942–5962.
- Zhang, A., Lyle, C., Sodhani, S., Filos, A., Kwiatkowska, M., Pineau, J., Gal, Y., & Precup, D. (2020). Invariant Causal Prediction for Block MDPs. *ICML*, PMLR 119:11214–11224.
- Zhang, J., & Bareinboim, E. (2020). Designing Optimal Dynamic Treatment Regimes: A Causal Reinforcement Learning Approach. *ICML*, PMLR 119:11012–11022.
- Zheng, X., Aragam, B., Ravikumar, P. K., & Xing, E. P. (2018). DAGs with NO TEARS: Continuous Optimization for Structure Learning. *NeurIPS 31*.
