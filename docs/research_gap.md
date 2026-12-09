# CAUSAL-PLAN: Research Gap Identification

**Project:** CAUSAL-PLAN — Causal Reasoning for Adaptive AI Planning  
**Central Research Question:** *Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*

---

## 1. Overview of Identified Research Gaps

Synthesizing the literature reviewed in [`literature_review.md`](literature_review.md) reveals a fundamental disconnect between **causal inference theory** (which establishes *why* causal models are necessary for out-of-distribution robustness and *how* counterfactuals operate in static/offline settings) and **online adaptive AI planning** (which requires real-time sequential decision-making, model revision, and risk control under non-stationarity).

We identify **six distinct, verifiable research gaps** directly addressing the core scientific questions of CAUSAL-PLAN:

1. **Gap 1 (Distribution Shift):** Lack of Constructive, Modular Causal Planning Algorithms Under Sparse Structural Distribution Shifts
2. **Gap 2 (Counterfactual Action Selection):** Absence of Online Abduction-Conditioned Counterfactual Replanning After Unexpected Outcomes
3. **Gap 3 (Online Belief Updating):** No Principled Mechanism-Change Localization and Selective Causal Model Updating in Sequential Planning
4. **Gap 4 (Epistemic Structural Uncertainty):** Over-Conservatism of Unstructured Robust MDPs vs. Fragility of Point-Estimate Causal Planners
5. **Gap 5 (Causal Explanations & Reliability):** Decoupling Between Post-Hoc Causal Plan Explanations and Operational Decision Reliability
6. **Gap 6 (Computational Complexity):** Uncharacterized Compute–Reliability Pareto Frontier of Real-Time Causal Inference Inside Planning Loops

---

## 2. Detailed Gap Analysis

### Gap 1: Constructive Modular Causal Planning Under Non-Stationary Distribution Shifts
*Addresses: Can causal models improve planning under distribution shift?*

- **Existing Approaches:**
  - *Model-Based RL (MBRL) planners* such as PILCO (Deisenroth & Rasmussen, 2011), PETS (Chua et al., 2018), and DreamerV3 (Hafner et al., 2025) learn monolithic or entangled latent dynamics models and replan via trajectory sampling or policy imagination.
  - *Causal RL transfer and abstraction methods* such as ICP for Block MDPs (Zhang et al., 2020), Causal Dynamics Learning (CDL; Wang et al., 2022), Action-Sufficient State Representations (Huang et al., 2022), and AdaRL (Huang et al., 2022) separate invariant mechanisms from spurious distractors or domain-specific change factors.
  - *Theoretical necessity:* Richens & Everitt (2024, ICLR) prove that any agent achieving low regret across broad distributional shifts must encode an approximate causal world model.
- **Limitations:**
  - Monolithic MBRL models violate the Independent Causal Mechanisms (ICM) principle (Peters et al., 2017; Schölkopf et al., 2021): when even one physical law or environment rule shifts, entangled representations degrade globally and require extensive replay buffer flushing and full retraining.
  - Existing causal transfer frameworks (e.g., AdaRL) typically assume access to multiple labeled training domains to pre-identify change factors $\theta_k$ before adaptation, while CDL learns a *static* causal graph once and assumes stationarity during downstream planning.
  - Richens & Everitt (2024) provide a non-constructive existence proof rather than an operational online planning algorithm.
- **Unsolved Problem:**
  How can an online planner exploit a factored Structural Causal Model (SCM) to achieve **zero-retraining preservation of invariant mechanisms** and rapid, sample-efficient replanning when encountering *unannounced, sparse structural distribution shifts* at deployment time?
- **Potential Contribution:**
  A factored causal receding-horizon planner that plans directly over modular structural equations $f_i(\mathrm{Pa}(V_i), A_t, U_i)$, isolating shifted mechanisms from invariant dynamics so that planning trajectories remain accurate across unaffected state factors immediately following shift.
- **Experimental Feasibility:**
  **High.** Directly testable in controlled factored MDP/POMDP planning benchmarks (discrete logistics/resource planning and continuous multi-object/kinematic control) where exact sparse mechanism shifts (modifying $k \in \{1, 2, \dots, d\}$ structural equations) can be injected programmatically and compared against monolithic PETS-style MBRL and oracle SCM planners.

---

### Gap 2: Online Abduction-Conditioned Counterfactual Evaluation of Alternative Actions
*Addresses: Can counterfactual reasoning identify better alternative actions?*

- **Existing Approaches:**
  - *Counterfactually-Guided Policy Search (CF-GPS; Buesing et al., 2019)* uses observed off-policy trajectories in POMDPs to infer exogenous noise realizations and perform batch policy gradient updates.
  - *Gumbel-Max Counterfactual Off-Policy Evaluation (Oberst & Sontag, 2019)* evaluates fixed target policies retrospectively on historical patient trajectories to debug high-risk discrepancies.
  - *CoDA / MoCoDA (Pitis et al., 2020; 2022)* leverage local causal independence to synthesize counterfactual state transitions for offline replay-buffer augmentation.
- **Limitations:**
  - Virtually all online planners (MCTS, POMCP, MPC) operate at **Rung 2 (interventional rollouts)**, evaluating candidate action sequences via $P(S_{t+1:H} \mid s_t, \mathrm{do}(a_{t:H-1}))$ by sampling exogenous disturbances $\mathbf{U}$ from a *prior* distribution $P(\mathbf{U})$.
  - When an action produces an unexpected adverse outcome caused by a persistent latent disturbance or unobserved confounder (e.g., hidden wind gust, jammed actuator bias, unobserved adversary intent), Rung-2 rollouts discard the retrospective evidence carried by that failure.
  - Conversely, existing Rung-3 counterfactual RL methods operate *offline* (for data augmentation or post-hoc policy evaluation) and rarely address **counterfactual non-identifiability** (Bareinboim et al., 2022) when used actively to choose next actions.
- **Unsolved Problem:**
  How can an online planner incorporate **abduction-conditioned counterfactual action evaluation**—inferring the posterior $P(\mathbf{U}_t \mid s_t, a_t, s_{t+1}^{\mathrm{obs}})$ from an observed execution discrepancy and evaluating counterfactual recovery alternatives under persistent latent disturbances—while explicitly verifying or bounding counterfactual identifiability (e.g., via Gumbel-Max stability or additive-noise structural constraints)?
- **Potential Contribution:**
  An online *Counterfactual Recovery Replanning* module triggered upon execution anomalies that performs bounded-horizon abduction over persistent exogenous factors, re-evaluates candidate recovery actions in the abducted twin world, and falls back gracefully to interventional bounds when identifiability assumptions are violated.
- **Experimental Feasibility:**
  **High.** Evaluable using ground-truth structural simulators where the true exogenous realization $\mathbf{u}^*$ is recorded (hidden from the agent) to permit exact *twin-world counterfactual verification* without circular evaluation bias, including stress-tests under both identifiable (additive noise / Gumbel-Max) and non-identifiable noise models.

---

### Gap 3: Online Causal Belief Updating and Mechanism-Change Localization After Unexpected Outcomes
*Addresses: How should planning systems update causal beliefs after unexpected outcomes?*

- **Existing Approaches:**
  - *Offline/batch causal discovery*—PC/FCI/GES (Spirtes et al., 2000; Glymour et al., 2019), NOTEARS (Zheng et al., 2018), DCDI (Brouillard et al., 2020), ENCO (Lippe et al., 2022), and MDL event-sequence discovery (Budhathoki & Vreeken, 2018)—estimates a single static causal graph from accumulated datasets.
  - *Active causal curiosity* (Sontakke et al., 2021) and *causal influence detection* (Seitzer et al., 2021) incentivize exploratory actions during training to expose hidden causal factors.
  - *Classical execution monitoring* (Ghallab et al., 2016) detects state-prediction mismatches and triggers replanning, but typically without revising underlying causal structure.
- **Limitations:**
  - Re-running global causal discovery online after every anomaly is computationally prohibitive and statistically unstable in low-sample regimes; moreover, continuous DAG losses can achieve global minima on incorrect structures (Seng et al., 2024, ICLR).
  - Standard online planners cannot formally disambiguate three fundamentally different causes of an unexpected outcome $s_{t+1}^{\mathrm{obs}} \not\approx \hat{s}_{t+1}$:
    1. **Exogenous/Aleatoric Shock:** The SCM $\mathcal{M}$ is unchanged, but an unlikely tail value of $U_t$ occurred.
    2. **Parametric Mechanism Shift:** The graph $\mathcal{G}$ is unchanged, but parameters $\theta_i$ of a single structural equation $f_i$ drifted.
    3. **Structural Shift:** The causal graph $\mathcal{G}$ itself changed (e.g., a broken link, a new side-effect edge, or an altered action precondition).
  - Treating an aleatoric shock as a structural shift causes catastrophic forgetting of valid mechanisms; treating a structural shift as noise causes repeated plan failure.
- **Unsolved Problem:**
  How to design a statistically calibrated **online causal belief update rule** that uses per-mechanism predictive surprise (Bayesian log-evidence / sequential change-point detection) to localize shifted structural equations, distinguish aleatoric outliers from parametric/structural shifts, and—when needed—select *low-risk diagnostic interventions* to resolve structural ambiguity?
- **Potential Contribution:**
  A sequential Bayesian mechanism-localization algorithm maintaining per-node mechanism posteriors and graph-edge hypotheses, performing targeted surgical updates on high-surprise mechanisms while leaving low-surprise invariant mechanisms untouched.
- **Experimental Feasibility:**
  **High.** Directly measurable via localization F1/precision-recall (identifying the exact shifted variable $V_i$), false-alarm rate under heavy-tailed aleatoric noise, structural Hamming distance (SHD) recovery trajectory, and episodes-to-recovery after unannounced environmental faults.

---

### Gap 4: Uncertainty-Aware Causal Planning Over Structured Causal Ambiguity Sets
*Addresses: Integrating epistemic causal uncertainty into robust sequential decision-making.*

- **Existing Approaches:**
  - *Probabilistic MBRL* (Deisenroth & Rasmussen, 2011; Chua et al., 2018) propagates neural/GP parameter uncertainty in dense transition models.
  - *Robust Dynamic Programming / Robust MDPs* (Iyengar, 2005; Nilim & El Ghaoui, 2005) maximize worst-case return over unstructured $(s,a)$-rectangular transition ambiguity sets.
  - *Probabilistic Causal Recourse* (Karimi et al., 2020, NeurIPS) propagates Bayesian uncertainty over imperfect SCMs for single-step interventions.
  - *Optimal Mixed Policies* (Lee & Bareinboim, 2020) and *Causal DTRs* (Zhang & Bareinboim, 2020) handle unobserved confounding via causal bounds in stylized bandits/DTRs.
- **Limitations:**
  - Point-estimate causal planners (e.g., planning with a single maximum-likelihood DAG and point parameters) suffer severe **causal model exploitation**: planning optimizers actively exploit spurious or misoriented edges, leading to brittle failures when discovery is imperfect (Ke et al., 2021; Seng et al., 2024).
  - Conversely, unstructured $(s,a)$-rectangular robust MDPs allow adversarial perturbations across all state dimensions simultaneously, inducing excessive conservatism that degrades nominal performance.
  - Probabilistic uncertainty over imperfect SCMs (Karimi et al., 2020) has been formulated for one-shot algorithmic recourse, not multi-step sequential planning with propagating epistemic ambiguity across horizons $H > 1$.
- **Unsolved Problem:**
  How to formulate and tractably optimize **structured causal ambiguity sets**—factorizing epistemic uncertainty across individual structural mechanisms $f_i$ and local parent sets $\mathrm{Pa}(V_i)$—to achieve high worst-case reliability (CVaR / tail safety) without the over-conservatism of unstructured robust MDPs?
- **Potential Contribution:**
  Risk-sensitive causal planning (e.g., CVaR-weighted trajectory evaluation over posterior-sampled factored SCM ensembles) that confines robustness hedging strictly to uncertain mechanisms rather than the full joint transition kernel.
- **Experimental Feasibility:**
  **High.** Directly testable by plotting the **Mean Return vs. 10th-Percentile CVaR Return** Pareto frontier across varying structural-shift magnitudes and partial-observation noise levels, comparing certainty-equivalent causal planners, unstructured robust MDPs, and uncertainty-aware CAUSAL-PLAN.

---

### Gap 5: Faithful Causal Explanations Coupled to Operational Planning Reliability
*Addresses: Can causal explanations improve decision reliability?*

- **Existing Approaches:**
  - *Explainable AI Planning (XAIP)* (Fox et al., 2017; Chakraborti et al., 2017) generates contrastive plan explanations via symbolic PDDL model reconciliation.
  - *Causal Explainable RL* (Madumal et al., 2020, AAAI) fits structural equations onto a pre-specified, static action-influence graph to answer contrastive *"why / why not"* questions for model-free RL agents.
  - *Algorithmic Recourse* (Karimi et al., 2021, ACM FAccT) grounds explanations in minimal actionable interventions.
- **Limitations:**
  - Post-hoc causal explanation models trained separately from the acting policy can be **unfaithful**: they rationalize behavior via correlations that do not govern the planner's actual action selection.
  - Existing XAIP and causal XRL evaluations measure subjective user comprehension on *static* domains rather than **operational reliability**—whether explanations faithfully track interventional sensitivities and enable faster failure detection, human-in-the-loop override, or safety auditing during environmental shifts.
  - Symbolic model reconciliation struggles in stochastic, continuous, or partially observed domains where the transition model is learned and evolving online.
- **Unsolved Problem:**
  How can an adaptive causal planner emit **intrinsic, interventionally faithful contrastive causal traces** directly from its active SCM and counterfactual evaluations, and does exposing mechanism-shift attributions measurably improve failure-detection accuracy and oversight reliability?
- **Potential Contribution:**
  Intrinsic *Causal Decision Traces* extracted directly from the planner's factored SCM—reporting (i) the minimal causal pathway differentiating chosen plan $\pi^*$ from rejected alternative $\pi'$, (ii) localized mechanism-surprise attributions during shifts, and (iii) epistemic confidence intervals—evaluated quantitatively via *interventional faithfulness* and automated/simulated human-oversight reliability benchmarks.
- **Experimental Feasibility:**
  **Moderate-to-High.** Interventional faithfulness (agreement between explained causal sensitivity and true interventional outcome deltas), shift-attribution accuracy, and simulated oversight intervention benchmarks are 100% reproducible without human-subject logistics; optional human-subject studies can be scoped cleanly as a later phase if desired.

---

### Gap 6: Computational Complexity and Real-Time Feasibility of Causal Inference Inside Planning
*Addresses: What computational costs arise from integrating causal inference into planning?*

- **Existing Approaches:**
  - Most Causal RL papers (Wang et al., 2022; Pitis et al., 2022; Ding et al., 2022; Brouillard et al., 2020) report learning curves solely against **environment interaction steps** (sample efficiency), omitting wall-clock planning latency, structure-learning cost, and memory scaling with state dimension $d$ and horizon $H$.
  - Differentiable causal discovery scales super-linearly ($\mathcal{O}(d^3)$ per acyclicity matrix-exponential step in NOTEARS/DCDI), and exact counterfactual abduction over continuous nonlinear SCMs can require iterative variational or MCMC inference at every node.
- **Limitations:**
  - Running global causal discovery or Rung-3 counterfactual abduction at *every* planning step renders real-time control and receding-horizon planning intractable for moderate-to-large $d$ and $H$.
  - Even when causal models improve sample efficiency, no systematic benchmark characterizes **when** causal inference overhead pays off versus when lightweight Rung-2 associative rollouts suffice (e.g., in stationary regimes).
- **Unsolved Problem:**
  What algorithmic triggering and localization mechanisms can make causal belief updating and counterfactual evaluation **anytime and compute-adaptive**, formally characterizing the **compute–reliability Pareto frontier** across stationary and non-stationary regimes?
- **Potential Contribution:**
  **Surprise-Triggered Selective Causality**: defaulting to fast factored Rung-2 planning during stationary nominal execution, and selectively invoking localized mechanism updates (affecting only $\mathcal{O}(k)$ high-surprise variables with $k \ll d$) and targeted Rung-3 counterfactual abduction only when causal prediction surprise or epistemic risk crosses a calibrated threshold.
- **Experimental Feasibility:**
  **High.** Directly quantifiable via wall-clock planning time per step (ms), FLOPs/model-evaluations per step, scaling curves across state dimensionality $d \in \{5, 10, 20, 50\}$ and planning horizon $H$, and regret-vs-compute Pareto curves under matched wall-clock budgets.

---

## 3. Prioritization Matrix of Candidate Research Gaps

| Gap ID | Research Dimension | Theoretical Depth | Algorithmic Originality | Experimental Feasibility | Priority Role in CAUSAL-PLAN |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **Gap 1** | Modular Causal Planning under Sparse Shift | High | High | High | **Core Foundation** |
| **Gap 2** | Online Abduction-Conditioned Counterfactual Replanning | Very High | Very High | High | **Primary Novelty Pillar** |
| **Gap 3** | Online Mechanism-Change Localization & Selective Updating | High | Very High | High | **Primary Novelty Pillar** |
| **Gap 4** | Structured Causal Ambiguity Sets in Sequential Planning | Very High | High | High | **Core Reliability Pillar** |
| **Gap 5** | Intrinsic Faithful Causal Traces for Oversight Reliability | Moderate–High | Moderate–High | Moderate–High | **Supporting Diagnostic Pillar** |
| **Gap 6** | Anytime Compute–Reliability Trade-Off via Surprise Triggering | Moderate–High | High | High | **Core Systems & Scalability Pillar** |

---

## 4. Conclusion

The six gaps above reveal why causal AI planning has not yet crossed from theoretical promise (Richens & Everitt, 2024) into standard adaptive planning practice: **stationary batch causal discovery is too slow and fragile, offline counterfactual RL does not support online recovery, and point-estimate causal models invite planner exploitation while unstructured robust MDPs sacrifice performance.** Addressing Gaps 1–4 jointly—disciplined by Gap 6's compute-adaptive triggering and audited through Gap 5's intrinsic causal traces—forms a rigorous, high-impact scientific agenda. The companion document [`novelty_assessment.md`](novelty_assessment.md) critically evaluates candidate contributions and selects the strongest defensible novelty claim.
