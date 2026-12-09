# CAUSAL-PLAN: Critical Novelty Assessment

**Project:** CAUSAL-PLAN — Causal Reasoning for Adaptive AI Planning  
**Objective:** Critically evaluate five candidate contributions (A–E), reject superficial "algorithm combination" claims, identify theoretical failure modes, and establish the strongest scientifically defensible contribution for CAUSAL-PLAN.

---

## 1. Methodological Standard for Scientific Novelty

A common flaw in applied AI proposals is **combinatorial pseudo-novelty**: bolting an existing causal discovery package (e.g., NOTEARS or DCDI) onto a standard planner (e.g., MCTS or CEM-MPC) and claiming novelty from the juxtaposition. Top-tier venues (NeurIPS, ICML, ICLR, AAAI, ICAPS) rightly reject such combinations unless they resolve a **fundamental mathematical, statistical, or algorithmic tension** that arises specifically from the interaction of the components.

Accordingly, each candidate contribution below is evaluated against five strict criteria:
1. **Non-Reducibility:** Does it solve a problem that cannot be addressed by trivially chaining existing off-the-shelf algorithms?
2. **Theoretical Defensibility:** Are identifiability, convergence, or robustness assumptions explicitly stated and stress-tested?
3. **Empirical Falsifiability:** Can a well-controlled ablation prove that the proposed mechanism—not extra compute or hand-crafted priors—drives the gain?
4. **Failure-Mode Awareness:** Are regimes where the contribution fails or degrades transparently characterized?
5. **Alignment with Prior Art:** How sharply does it differentiate from closest baselines (AdaRL, CDL, MoCoDA, CF-GPS, Gumbel-Max OPE, PETS, Robust MDPs)?

---

## 2. Evaluation of Candidate Contributions (A–E)

### Candidate A: Causal-Model-Guided Adaptive Planning

- **Core Idea:** Replace monolithic transition dynamics $P(s_{t+1} \mid s_t, a_t)$ inside an online planner with a factored Structural Causal Model (SCM) so the planner exploits modular causal pathways under distribution shift.
- **Closest Prior Art:** Causal Dynamics Learning (CDL; Wang et al., 2022), AdaRL (Huang et al., 2022), Action-Sufficient State Representations (Huang et al., 2022), and the theoretical necessity proof of Richens & Everitt (2024).
- **Critical Assessment:**
  - *Strengths:* Directly operationalizes Richens & Everitt's (2024) necessity theorem in a constructive planning setting; cleanly leverages the Sparse Mechanism Shift hypothesis (Schölkopf et al., 2021).
  - *Vulnerability (Standalone):* By itself, planning with a factored causal dynamics model is **incrementally close** to CDL + MPC or factored MDPs unless the planner actively handles *online unannounced shifts* and *imperfect graph structure* during execution.
- **Verdict:** **Necessary architectural substrate, but insufficient as a standalone novelty claim.** Must be unified with online shift localization (C) and epistemic uncertainty (D).

---

### Candidate B: Counterfactual Evaluation of Candidate Actions

- **Core Idea:** Use Pearl's Rung-3 abduction–action–prediction procedure during online planning so that after observing an unexpected outcome, the planner infers the latent exogenous disturbance $\mathbf{U}_t$ and counterfactually evaluates alternative actions under that *same* inferred disturbance.
- **Closest Prior Art:** CF-GPS (Buesing et al., 2019), Gumbel-Max Counterfactual OPE (Oberst & Sontag, 2019), and CoDA/MoCoDA (Pitis et al., 2020; 2022).
- **Critical Assessment:**
  - *Strengths:* Genuine paradigm shift from *offline* counterfactual policy evaluation/data augmentation to **online counterfactual recovery replanning**. Clearly distinguishes Rung-3 abduction-conditioned planning from standard Rung-2 forward interventional rollouts whenever unobserved disturbances persist across steps (e.g., hidden wind/friction bias, latent actuator fault, unobserved confounder).
  - *Critical Theoretical Risk:* **Counterfactual non-identifiability** (Bareinboim et al., 2022). For arbitrary stochastic transitions, the posterior over exogenous noise $P(\mathbf{U} \mid \mathbf{e})$ is not uniquely determined by observational or interventional data alone. Claiming universal Rung-3 gains without specifying structural identifiability assumptions (such as Gumbel-Max counterfactual stability for discrete variables or additive/invertible noise for continuous variables) would be scientifically indefensible!
  - *When It Fails:* If exogenous noise $\mathbf{U}_t$ is strictly i.i.d. across timesteps with zero temporal persistence and no unobserved confounding, Rung-3 abduction at step $t$ provides zero prospective advantage at step $t+1$ over Rung-2 planning (it only aids retrospective credit assignment). Acknowledging and testing this boundary condition is essential for intellectual rigor.
- **Verdict:** **High scientific novelty when scoped precisely to persistent latent disturbances / partial observability with explicit identifiability conditions and graceful fallback.**

---

### Candidate C: Causal Model Updates After Environmental Changes

- **Core Idea:** Maintain a factored SCM online and, when unexpected outcomes occur, localize *which* structural mechanism(s) shifted via per-variable causal surprise—distinguishing aleatoric tail events from parametric mechanism drift and structural edge changes—and update only affected mechanisms (optionally issuing low-risk diagnostic interventions).
- **Closest Prior Art:** Differentiable interventional discovery (DCDI; Brouillard et al., 2020; ENCO; Lippe et al., 2022), AdaRL (Huang et al., 2022), and classical execution monitoring (Ghallab et al., 2016).
- **Critical Assessment:**
  - *Strengths:* Directly tackles a genuine unsolved algorithmic bottleneck. Standard causal discovery is offline and vulnerable to misspecification (Seng et al., 2024, ICLR); standard MBRL retrains globally and suffers catastrophic interference. **Sparse mechanism-change localization** exploits the ICM principle (Peters et al., 2017) online: if 1 out of 20 variables changes its causal mechanism, updating only that node's structural equation preserves 95% of world knowledge immediately and reduces adaptation sample complexity from $\mathcal{O}(d)$ to $\mathcal{O}(k)$.
  - *Critical Theoretical Risk:* Distinguishability between *rare exogenous noise* and *sudden mechanism shift* requires calibrated sequential hypothesis testing (e.g., CUSUM / Bayesian surprise over predictive log-likelihood) and cannot rely on a single noisy outlier. Furthermore, structural edge shifts may remain unidentifiable from passive task trajectories alone without targeted diagnostic actions.
- **Verdict:** **Very high originality, clear theoretical grounding (ICM / Sparse Mechanism Shift), and strong empirical falsifiability.**

---

### Candidate D: Uncertainty-Aware Causal Decision-Making

- **Core Idea:** Propagate epistemic uncertainty over *both* causal graph structure (local parent hypotheses) and structural mechanism parameters into **structured causal ambiguity sets**, optimizing a risk-sensitive objective (e.g., CVaR over posterior SCM samples) during planning.
- **Closest Prior Art:** Robust MDPs (Iyengar, 2005; Nilim & El Ghaoui, 2005), PETS probabilistic ensembles (Chua et al., 2018), and Probabilistic Algorithmic Recourse under Imperfect Causal Knowledge (Karimi et al., 2020, NeurIPS).
- **Critical Assessment:**
  - *Strengths:* Solves two mirror-image failure modes simultaneously: (1) it prevents **causal model exploitation** when the learned graph/mechanisms are imperfect (directly responding to Seng et al., 2024 and Ke et al., 2021), and (2) it replaces the over-conservative $(s,a)$-rectangular uncertainty sets of classical robust MDPs with *causally factored ambiguity sets* where uncertainty is confined to unverified mechanisms. Extending Karimi et al.'s (2020) one-shot imperfect-causal-knowledge analysis into *multi-step sequential planning* is a clean, mathematically substantive contribution.
  - *Critical Risk:* Maintaining a full Bayesian posterior over all DAGs is super-exponential in $d$. Tractability requires **localized structural posteriors** (e.g., parent-set posteriors per variable constrained by temporal ordering $t \to t+1$, which automatically eliminates cyclic intra-step ambiguities for Markovian transition graphs!).
- **Verdict:** **High theoretical rigor and essential safeguard against imperfect causal models; naturally complements B and C.**

---

### Candidate E: Causal Explanations for Planning Decisions

- **Core Idea:** Generate contrastive causal explanations (*"Why action $a^*$ over $a'$?"*, *"Which shifted causal mechanism invalidated the prior plan?"*) directly from the planner's active SCM.
- **Closest Prior Art:** Explainable Planning / Model Reconciliation (Fox et al., 2017; Chakraborti et al., 2017) and Causal XRL (Madumal et al., 2020, AAAI).
- **Critical Assessment:**
  - *Strengths:* Because the planner reasons natively over an explicit SCM, explanations are **intrinsic and interventionally faithful by construction**, avoiding the unfaithfulness of post-hoc surrogate explainers.
  - *Vulnerability (Standalone):* As a standalone core thesis, causal plan explanation risks leaning toward HCI/interpretability evaluation rather than advancing core adaptive planning performance, and overlaps considerably with Madumal et al. (2020) and XAIP unless tied tightly to *dynamic shift attribution* and *verifiable interventional faithfulness*.
- **Verdict:** **Strong supporting/diagnostic contribution, but should NOT be the primary novelty pillar.** Position as an intrinsic reliability-auditing capability derived from the core adaptive causal planner.

---

## 3. Comparative Novelty Scorecard

| Candidate | Core Mechanism | Non-Reducibility | Theoretical Risk | Falsifiability | Recommended Role |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **A** | Factored Causal Adaptive Planning | Medium (alone) | Low | High | **Architectural Foundation** |
| **B** | Online Abduction-Conditioned Counterfactual Replanning | **Very High** | **High** (Identifiability) | High | **Co-Primary Pillar (Conditional)** |
| **C** | Surprise-Triggered Sparse Mechanism Localization & Update | **Very High** | Medium (Noise vs. Shift) | **Very High** | **Primary Novelty Pillar** |
| **D** | Structured Causal Ambiguity Sets (Epistemic SCM Planning) | **High** | Medium (Posterior Scaling) | **Very High** | **Co-Primary Reliability Pillar** |
| **E** | Intrinsic Faithful Causal Decision Traces | Medium | Low–Medium | Medium–High | **Supporting Auditing Layer** |

---

## 4. Strongest Defensible Contribution: The CAUSAL-PLAN Thesis

Rather than choosing a single isolated component or superficially concatenating all five, the strongest, most coherent, and most publication-defensible contribution is an **integrated, non-reducible framework** where three tightly coupled mechanisms solve each other's core failure modes:

> ### **Surprise-Triggered Localized Causal Adaptation and Uncertainty-Aware Counterfactual Replanning (CAUSAL-PLAN)**

#### Why This Synthesis Is Non-Reducible (Not "Just Combining Algorithms")

Each component resolves a fatal failure mode that breaks the others in isolation:

1. **Why C (Localized Online Causal Updating) needs D (Epistemic Causal Uncertainty):**
   Immediately after a sparse environmental shift occurs, the planner has only a handful of post-shift observations for the shifted mechanism $f_i$. Updating $f_i$ to a point estimate causes catastrophic **model exploitation** during replanning. Maintaining a *localized epistemic posterior* over the shifted mechanism (while keeping low-variance posteriors on invariant mechanisms $f_{j \neq i}$) lets the planner hedge conservatively *only* along causal pathways passing through $V_i$—achieving reliability without unstructured robust-MDP conservatism.
2. **Why B (Online Counterfactual Replanning) needs C (Surprise Triggering) and D (Identifiability/Epistemic Bounds):**
   Running Rung-3 counterfactual abduction at every timestep is both computationally wasteful (in stationary nominal operation) and statistically dangerous (when structural mechanisms have shifted rather than exogenous noise!). By **triggering counterfactual abduction only on causal surprise**, and jointly weighing *exogenous-disturbance hypotheses* (abduction of persistent $U_t$) against *mechanism-shift hypotheses* (update of $f_i$), the planner solves the fundamental **blame-attribution ambiguity** (*"Was this failure caused by a persistent hidden disturbance under the same physics, or did a physical mechanism itself change?"*).
3. **Why A (Factored Causal Planning) and E (Intrinsic Causal Traces) emerge naturally:**
   Temporal transition SCMs ($S_t, A_t \to S_{t+1}$) automatically satisfy acyclicity across time steps, bypassing many static DAG-discovery pathologies identified by Seng et al. (2024). Meanwhile, planning directly over posterior-weighted factored mechanisms yields **intrinsic contrastive causal traces** (E) at negligible extra cost, making the planner's adaptation auditable and verifiable.

---

## 5. Explicit Non-Claims and Boundary Conditions

To uphold strict scientific integrity, **CAUSAL-PLAN explicitly does NOT claim**:
- **No claim of universal causal discovery from raw pixels:** Prompt 01 focuses on factored state-variable representations (or pre-extracted object/state factors) to isolate the *causal planning, adaptation, and counterfactual reasoning* hypotheses cleanly from unsupervised visual representation learning.
- **No claim of unconditional counterfactual identifiability:** Rung-3 counterfactual action evaluation is explicitly scoped to environments satisfying stated structural assumptions (additive/invertible continuous noise or Gumbel-Max counterfactual stability for discrete variables); environments violating these assumptions are explicitly tested as negative/degradation controls.
- **No claim of zero-cost causality:** CAUSAL-PLAN explicitly measures and reports wall-clock compute overhead against non-causal baselines under matched compute budgets.
- **No claim of superiority under dense/total environment replacement:** If *all* mechanisms shift simultaneously ($k = d$, violating the Sparse Mechanism Shift hypothesis), localized causal adaptation is theoretically expected to match—not dramatically outperform—global retraining; this boundary condition is explicitly included in our falsification protocol.

---

## 6. Target Publication Venues and Positioning

| Target Venue | Framing Angle | Core Reviewer Bar Addressed |
| :--- | :--- | :--- |
| **NeurIPS / ICML / ICLR** | Theoretical + empirical framework for online localized causal adaptation, structured causal ambiguity sets, and Rung-3 recovery planning | Tight differentiation from AdaRL, CDL, MoCoDA, PETS, and Robust MDPs; rigorous identifiability assumptions and compute-matched ablations |
| **AAAI / IJCAI / ICAPS** | Adaptive causal planning, execution monitoring, surprise-triggered replanning, and faithful contrastive plan traces | Integration with automated planning & acting formalism (Ghallab et al., 2016), safety/reliability guarantees, and explainable planning faithfulness |
| **UAI / AISTATS** | Bayesian mechanism-change localization, epistemic SCM ambiguity bounds, and counterfactual stability in sequential decision processes | Statistical calibration of surprise detectors, finite-sample posterior bounds, and partial-identification behavior |
