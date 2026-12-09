# CAUSAL-PLAN: Systematic Literature Review

**Project:** CAUSAL-PLAN — Causal Reasoning for Adaptive AI Planning  
**Central Research Question:** *Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*

---

## 1. Scope and Taxonomy of the Review

AI planning systems traditionally assume that the transition dynamics governing an environment are either symbolically specified a priori or learned as stationary statistical approximations. When deployed in dynamic, partially observed, or non-stationary environments, purely associative planners fail catastrophically under distribution shift, unobserved confounding, and structural perturbations.

This literature review synthesizes peer-reviewed research across twelve interconnected domains—prioritizing NeurIPS, ICML, ICLR, AAAI, IJCAI, AISTATS, UAI, ICAPS, and flagship journals—to establish the theoretical and empirical foundation of **CAUSAL-PLAN**:

1. Causal Inference, Structural Causal Models (SCMs), Intervention Calculus, and Counterfactual Reasoning
2. Causal Discovery (Observational, Interventional, Differentiable, and Information-Theoretic)
3. Causal Reinforcement Learning (CRL) and Causal Decision-Making
4. Model-Based Reinforcement Learning (MBRL) and World Models
5. Automated Planning, Adaptive Planning, and Formal Policy Verification
6. Distribution Shift, Domain Generalization, and Robust Decision-Making
7. Causal Explanations and Explainable AI Planning (XAIP)
8. Relevant Research Landscape at TU Darmstadt and Saarland University

All references correspond to verified bibliographic entries in [`references.bib`](references.bib).

---

## 2. Foundations of Causal Inference, Interventions, and Counterfactuals

### 2.1 Structural Causal Models and the Causal Hierarchy

Modern mathematical causality is formalized through **Structural Causal Models (SCMs)** (Pearl, 2009; Peters et al., 2017). An SCM $\mathcal{M} = \langle \mathbf{U}, \mathbf{V}, \mathcal{F}, P(\mathbf{U}) \rangle$ consists of exogenous noise variables $\mathbf{U}$, endogenous variables $\mathbf{V} = \{V_1, \dots, V_d\}$, a distribution $P(\mathbf{U})$, and deterministic structural equations $f_i \in \mathcal{F}$ such that:

$$V_i \leftarrow f_i\big(\mathrm{Pa}(V_i), U_i\big)$$

where $\mathrm{Pa}(V_i) \subseteq \mathbf{V} \setminus \{V_i\}$ denotes the causal parents of $V_i$ in an induced directed acyclic graph (DAG) $\mathcal{G}$.

Bareinboim et al. (2022) formalize **Pearl's Causal Hierarchy (PCH)**—the Ladder of Causation—and prove the *Causal Hierarchy Theorem*: distributions at a lower rung almost never uniquely determine quantities at a higher rung without structural assumptions:

| Rung | Reasoning Type | Formal Query | Role in Sequential Planning |
| :--- | :--- | :--- | :--- |
| **Rung 1** | Association (Seeing) | $P(Y \mid X = x)$ | Passive trajectory prediction, behavioral cloning, correlational state value estimation |
| **Rung 2** | Intervention (Doing) | $P(Y \mid \mathrm{do}(X = x))$ | Forward action rollouts, policy optimization, active experimental exploration |
| **Rung 3** | Counterfactual (Imagining) | $P(Y_x \mid X = x', Y = y')$ | Retrospective credit assignment, post-failure recovery under inferred disturbances, contrastive plan justification |

### 2.2 Intervention Calculus and the Independent Causal Mechanisms Principle

Interventions are modeled via the $\mathrm{do}$-operator (Pearl, 2009): performing $\mathrm{do}(V_i = v)$ replaces the structural equation $f_i$ with the constant assignment $v$, yielding a mutilated graph $\mathcal{G}_{\overline{V_i}}$ and an interventional distribution governed by the truncated factorization:

$$P(\mathbf{V} \mid \mathrm{do}(V_i = v)) = \prod_{j \neq i} P\big(V_j \mid \mathrm{Pa}(V_j)\big)\Big|_{V_i = v}$$

A cornerstone for *adaptive* planning is the **Independent Causal Mechanisms (ICM) principle** (Peters et al., 2017; Schölkopf et al., 2021): the causal generative process of a system decomposes into autonomous physical mechanisms $P(V_i \mid \mathrm{Pa}(V_i))$ that neither inform nor influence one another. Crucially, the **Sparse Mechanism Shift (SMS) hypothesis** (Schölkopf et al., 2021) posits that realistic environmental distribution shifts modify only a small subset of structural mechanisms rather than the entire joint distribution. In a monolithic neural transition model $P(s_{t+1} \mid s_t, a_t)$, a single changed mechanism corrupts the global representation; in a factored SCM, unchanged mechanisms remain valid without retraining.

### 2.3 Counterfactual Reasoning and Identifiability

Counterfactual evaluation follows Pearl's three-step procedure (Pearl, 2009):
1. **Abduction:** Update the exogenous distribution $P(\mathbf{U})$ to the posterior $P(\mathbf{U} \mid \mathbf{E} = \mathbf{e})$ given observed evidence $\mathbf{e}$ (e.g., an unexpected transition failure).
2. **Action:** Modify $\mathcal{M}$ by replacing target equations with the counterfactual intervention $\mathrm{do}(\mathbf{X} = \mathbf{x})$.
3. **Prediction:** Compute the target outcome distribution under the modified model and abducted posterior $P(\mathbf{U} \mid \mathbf{e})$.

A central theoretical challenge—frequently overlooked in applied AI papers—is **counterfactual non-identifiability**: distinct SCMs can induce identical observational *and* interventional distributions while producing contradictory counterfactuals (Oberst & Sontag, 2019; Bareinboim et al., 2022). Oberst & Sontag (2019, ICML) address this for discrete stochastic MDPs/POMDPs by introducing **Gumbel-Max SCMs**, proving they satisfy a desirable *counterfactual stability* monotonicity axiom enabling trajectory-level off-policy counterfactual evaluation.

---

## 3. Causal Discovery

Integrating causal models into adaptive planning requires either known causal graphs or mechanisms to infer and refine causal structure from data.

### 3.1 Classical Constraint-Based, Score-Based, and Functional Methods

Spirtes et al. (2000) and the review by Glymour et al. (2019) categorize observational causal discovery into three families:
- **Constraint-based methods** (e.g., PC, FCI) leverage conditional independence tests and $d$-separation to recover a Markov equivalence class (CPDAG or PAG under latent confounding).
- **Score-based methods** (e.g., GES) optimize penalized likelihood scores (such as BIC) over equivalence classes.
- **Functional Causal Models (FCMs)** exploit parametric or noise-distribution asymmetries (non-Gaussianity, additive nonlinear noise) to break Markov equivalence.

In information-theoretic discovery—prominently developed by Vreeken's group at CISPA/Saarland University—Minimum Description Length (MDL) principles infer causal direction via stochastic complexity and sequential compression, including on discrete event sequences via CUTE (Budhathoki & Vreeken, 2018).

### 3.2 Differentiable and Interventional Neural Causal Discovery

To scale causal discovery to high-dimensional ML pipelines, Zheng et al. (2018, NeurIPS) introduced **NOTEARS**, reformulating combinatorial acyclicity as a smooth equality constraint $h(W) = \mathrm{tr}(e^{W \circ W}) - d = 0$. Subsequent work incorporated interventional data directly:
- **DCDI** (Brouillard et al., 2020, NeurIPS) extends differentiable causal discovery to unknown and imperfect interventions, improving identifiability beyond Markov equivalence classes.
- **ENCO** (Lippe et al., 2022, ICLR) eliminates explicit acyclicity penalty constraints by parameterizing edge existence and orientation separately, achieving convergence guarantees on intervened graphs.
- **Causal Probabilistic Circuits:** Recent work from TU Darmstadt's AIML Lab (Poonia et al., 2024, UAI) introduces Characteristic Interventional Sum-Product Networks ($\chi$SPNs) for tractable interventional inference in hybrid discrete-continuous domains.

### 3.3 Critical Caveats for Online Planning

Despite impressive progress, causal discovery faces severe limitations when embedded inside real-time planners. Notably, Seng et al. (2024, ICLR — TU Darmstadt AIML Lab) demonstrate that continuous structure-learning losses frequently attain global minima on *incorrect* DAGs due to varsortability and scale-sensitivity artifacts. Furthermore, Ke et al. (2021, NeurIPS) systematically benchmark causal discovery inside visual model-based RL and show that graph recovery degrades sharply under sparse interventions and partial observability. Consequently, **CAUSAL-PLAN** must explicitly account for *structural uncertainty* rather than treating a point-estimated causal graph as ground truth.

---

## 4. Causal Reinforcement Learning and Causal Decision-Making

Comprehensive surveys by Deng et al. (2023, TMLR) and Zeng et al. (2025, IEEE TNNLS) map how causality resolves sample inefficiency, confounding bias, and poor out-of-distribution generalization in sequential decision-making.

### 4.1 Intervention Selection and Unobserved Confounding

Lee & Bareinboim (2018, NeurIPS) formalize **Structural Causal Bandits**, proving that naively intervening on all manipulable variables can be strictly suboptimal compared to identifying *minimal intervention sets* (MIS) dictated by the causal diagram. They extend this to sequential **mixed policies** (Lee & Bareinboim, 2020, NeurIPS), characterizing both *where to intervene* and *what to observe* when latent confounders exist. Zhang & Bareinboim (2020, ICML) develop causal RL algorithms for Dynamic Treatment Regimes with unobserved confounding by deriving sharp partial-identification bounds from observational data to accelerate online interventional learning. Similarly, Lu et al. (2018) demonstrate that ignoring unobserved confounders in observational RL leads to systematically biased policies and propose deconfounding actor-critic updates.

### 4.2 Causal World Models, Abstraction, and Influence Detection

A rapidly maturing literature learns factored causal dynamics models for control:
- **Causal Influence Detection (CID):** Seitzer et al. (2021, NeurIPS) measure situation-dependent conditional mutual information $I(A_t; S_{t+1}^{(j)} \mid S_t)$ to identify *when* an agent's action causally influences specific environmental objects, improving exploration and credit assignment.
- **Causal Dynamics Learning (CDL):** Wang et al. (2022, ICML) learn task-independent state abstractions by discovering sparse causal dependencies between state variables and actions via conditional mutual information, discarding irrelevant distractors to boost model-based planning generalization.
- **Action-Sufficient Representations & Block MDPs:** Zhang et al. (2020, ICML) apply Invariant Causal Prediction (ICP) to Block MDPs to extract minimal invariant state abstractions across spurious observation shifts. Huang et al. (2022, ICML) learn compact Action-Sufficient State Representations (ASRs) using structural constraints that preserve policy-relevant causal pathways.
- **Causal Curiosity & Variational Causal Reasoning:** Sontakke et al. (2021, ICML) design intrinsic rewards that incentivize RL agents to execute self-supervised experimental sequences revealing hidden causal factors (e.g., mass, friction). Ding et al. (2022, NeurIPS) combine variational causal reasoning with goal-conditioned RL to generalize over unseen compositional object interactions.
- **AdaRL (Adaptive RL):** Huang et al. (2022, ICLR) explicitly decompose multi-domain MDPs into invariant mechanisms and compact *domain change factors* ($\theta_k$), answering *"what, where, and how to adapt"* under distribution shift. However, AdaRL primarily targets multi-domain offline-to-online policy transfer rather than online receding-horizon planning with active shift detection and counterfactual action recovery.

### 4.3 Counterfactual Reasoning in RL

Three landmark papers anchor counterfactual reasoning in sequential decision-making:
- **Counterfactually-Guided Policy Search (CF-GPS):** Buesing et al. (2019, ICLR) cast model-based POMDP policy optimization inside an SCM, using observed off-policy trajectories to infer exogenous noise realizations and evaluate alternative policies counterfactually, drastically reducing model bias.
- **Counterfactual Off-Policy Evaluation:** Oberst & Sontag (2019, ICML) introduce Gumbel-Max SCMs to audit policies at the individual-trajectory level, identifying specific historical episodes where an alternative policy would have averted failure.
- **Counterfactual Data Augmentation (CoDA & MoCoDA):** Pitis et al. (2020, NeurIPS; 2022, NeurIPS) exploit *local causal independence*—where objects interact only sparsely—to stitch sub-transitions from distinct trajectories into valid counterfactual transitions, dramatically improving sample efficiency and out-of-distribution generalization.

Notably, all three paradigms employ counterfactuals for *offline training, policy search, or retrospective auditing*—not for **online surprise-triggered recovery replanning** during active execution.

---

## 5. Model-Based Reinforcement Learning, Automated Planning, and Verification

### 5.1 Classical, Probabilistic, and Online Planning

Ghallab et al. (2016) provide the unifying framework for **Automated Planning and Acting**, contrasting offline deliberation with online *acting* under partial observability, nondeterminism, and execution monitoring (replanning upon discrepancy between predicted and observed states). In large partially observable stochastic domains, **POMCP** (Silver & Veness, 2010, NeurIPS) integrates Monte Carlo Tree Search (MCTS) with unweighted particle-filter belief updates to plan online without enumerating the full belief space.

### 5.2 Model-Based RL and World Models

Modern MBRL replaces hand-crafted symbolic PDDL operators with learned probabilistic dynamics models:
- **PILCO** (Deisenroth & Rasmussen, 2011, ICML) uses nonparametric Gaussian Processes to propagate epistemic uncertainty through multi-step planning rollouts, overcoming model exploitation in low-data robotics.
- **PETS** (Chua et al., 2018, NeurIPS) scales uncertainty-aware planning to deep neural networks by pairing probabilistic ensembles (separating aleatoric and epistemic uncertainty) with trajectory sampling and Cross-Entropy Method (CEM) Model Predictive Control (MPC).
- **DreamerV3** (Hafner et al., 2025, *Nature*) demonstrates that general-purpose latent world models can master diverse control benchmarks via imagination rollouts.

Yet standard MBRL world models remain **monolithic and Rung-1/Rung-2 associative**: they lack factored causal graphs, cannot localize sparse physical shifts without full replay retraining, and cannot condition recovery rollouts on abducted exogenous disturbances.

### 5.3 Bridging Symbolic Planning, Neural Policies, and Safety Verification

A distinct research frontier—strongly represented at Saarland University (Hoffmann's FAI/NSP group)—bridges classical automated planning with deep learning and formal safety guarantees. Ferber et al. (2022, ICAPS) investigate bootstrapping neural network heuristic functions for classical planning, while Vinzent et al. (2023, AAAI) develop CEGAR-based predicate abstraction to formally verify the safety of neural action policies. Integrating explicit causal transition structure into this planning-and-verification loop offers a natural route toward both *adaptability* (when dynamics shift) and *verifiable reliability*.

---

## 6. Distribution Shift and Robust Decision-Making

### 6.1 Theoretical Necessity of Causal Models for Robust Agents

A landmark theoretical result directly motivates **CAUSAL-PLAN**: Richens & Everitt (2024, ICLR Oral & Outstanding Paper Honorable Mention) prove in *"Robust Agents Learn Causal World Models"* that **any agent capable of achieving bounded regret across a sufficiently rich set of distributional shifts must implicitly or explicitly encode an approximate causal model of its environment**. Furthermore, they show that the causal graph can be extracted from a shift-robust optimal policy. While this theorem establishes *necessity*, it is non-constructive: it does not prescribe an algorithmically efficient online planner that maintains, updates, and plans over an explicit causal model under real-time compute constraints.

### 6.2 Robust MDPs vs. Causal Ambiguity Sets

Classical **Robust Dynamic Programming** (Iyengar, 2005, *MOR*) and **Robust Control of MDPs** (Nilim & El Ghaoui, 2005, *OR*) hedge against transition-model mismatch by solving a minimax game against an adversarial nature choosing transition kernels within an uncertainty (ambiguity) set $\mathcal{P}$:

$$\max_{\pi} \min_{P \in \mathcal{P}} \mathbb{E}_{P, \pi}\left[\sum_{t=0}^{H-1} \gamma^t R(s_t, a_t)\right]$$

To preserve Bellman tractability, classical robust MDPs enforce *(s,a)-rectangularity*, allowing nature to perturb every state-action transition independently. In factored environments, this assumption is severely over-conservative: it allows physically impossible, simultaneous shifts across unrelated variables, sacrificing nominal performance. Structuring ambiguity sets around **factored causal mechanisms**—where uncertainty is localized to specific structural equations $f_i$—promises robust reliability without vacuous pessimism.

---

## 7. Causal Explanations, Algorithmic Recourse, and Explainable Planning

Explainability in sequential decision-making has evolved along two largely separate tracks:
- **Explainable AI Planning (XAIP):** Fox et al. (2017, IJCAI XAI Workshop) outline the roadmap for contrastive plan explanations (*"Why action $A$ instead of $B$?"*). Chakraborti et al. (2017, IJCAI) formalize plan explanation as **Model Reconciliation**—identifying minimal differences between the planner's domain model $\mathcal{M}^R$ and the human's mental model $\mathcal{M}^H$ that explain why the planner's choice is optimal.
- **Causal Explainable RL & Algorithmic Recourse:** Madumal et al. (2020, AAAI) introduce action-influence graphs (a subclass of SCMs) to generate contrastive *"why"* and *"why not"* explanations for model-free RL agents. In parallel, Karimi et al. (2021, ACM FAccT) prove that naive counterfactual explanations fail as actionable recommendations unless formulated as minimal *causal interventions*, and Karimi et al. (2020, NeurIPS — with Isabel Valera at Saarland University) derive probabilistic causal recourse under *imperfect causal knowledge* by propagating structural/parametric epistemic uncertainty.

A major open opportunity lies in unifying these tracks: using the planner's *own* adaptive SCM to generate faithful, interventionally verified causal explanations that actively assist failure diagnosis and reliability auditing under environmental shift.

---

## 8. Synthesis Matrix of Key Literature

| Study | Venue / Year | Causal Rung | Online Adaptation | Uncertainty Handling | Planning Paradigm | Key Limitation Relative to CAUSAL-PLAN |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Chua et al. (PETS)** | NeurIPS 2018 | Rung 2 (Associative) | Global replay | Ensemble epistemic/aleatoric | MPC / CEM | Monolithic dynamics; fails under sparse structural shifts |
| **Hafner et al. (DreamerV3)** | Nature 2025 | Rung 2 (Latent) | Global replay | Stochastic latent state | Latent imagination | Entangled latent space; no mechanism-level shift localization |
| **Silver & Veness (POMCP)** | NeurIPS 2010 | Rung 2 (Known model) | Belief update only | Particle belief over state | Online MCTS | Assumes fixed, known transition simulator |
| **Iyengar / Nilim & El Ghaoui** | MOR / OR 2005 | Rung 2 (Robust) | None (static worst-case) | Unstructured rectangular sets | Robust DP | Over-conservative; ignores factored causal independence |
| **Buesing et al. (CF-GPS)** | ICLR 2019 | Rung 3 | Batch policy search | Exogenous posterior | Model-based policy search | Offline batch updates; assumes stationary known/fixed SCM |
| **Oberst & Sontag** | ICML 2019 | Rung 3 | None (OPE) | Gumbel-Max SCM | Retrospective auditing | Evaluates fixed policies offline; no online replanning |
| **Pitis et al. (CoDA / MoCoDA)** | NeurIPS 2020 / 2022 | Rung 3 | Offline augmentation | Local factorization | Model-free / MBRL training | Focuses on data augmentation, not online shift adaptation |
| **Huang et al. (AdaRL)** | ICLR 2022 | Rung 2 | Multi-domain transfer | Latent change factors | Policy transfer | Assumes pre-trained multi-domain structure; no Rung-3 recovery |
| **Wang et al. (CDL)** | ICML 2022 | Rung 2 | Task-independent graph | Point-estimate graph | MBRL / MPC | Static graph post-discovery; no structural uncertainty or Rung 3 |
| **Richens & Everitt** | ICLR 2024 | Rung 2 (Theory) | Theoretical shift | Regret-bounded policy | Existence proof | Non-constructive; no online adaptive planning algorithm |
| **Karimi et al.** | NeurIPS 2020 | Rung 2–3 | Single-step recourse | Epistemic SCM posterior | One-shot decision | Single-step classification recourse, not sequential planning |
| **Madumal et al.** | AAAI 2020 | Rung 2–3 | None (static graph) | None | Post-hoc XRL | Assumes fixed human-supplied graph; no adaptive planning |

---

## 9. Relevant Research Landscape: TU Darmstadt and Saarland University

To situate **CAUSAL-PLAN** within leading European AI research ecosystems, we surveyed publicly documented research groups at **TU Darmstadt** and **Saarland University (Saarland Informatics Campus)** whose published work directly intersects causal reasoning, reinforcement learning, automated planning, and reliable decision-making. *(Note: No institutional affiliation, collaboration, or endorsement is claimed or implied.)*

### 9.1 TU Darmstadt

- **Artificial Intelligence and Machine Learning (AIML) Lab (Prof. Dr. Kristian Kersting; also connected to hessian.AI, DFKI Laboratory Darmstadt, and the Cluster of Excellence "Reasonable Artificial Intelligence"):** Conducts foundational research in probabilistic circuits, neuro-symbolic AI, statistical relational learning, and causal inference—including hybrid-domain interventional inference ($\chi$SPNs; Poonia et al., 2024, UAI) and critical theoretical analyses of continuous causal discovery pathologies (Seng et al., 2024, ICLR).
- **Intelligent Autonomous Systems (IAS) Lab (Prof. Dr. Jan Peters; also DFKI Systemic AI for Learning Robots):** Internationally recognized for model-based reinforcement learning, probabilistic trajectory optimization, robot motor learning, and data-efficient autonomous control (including foundational Gaussian-process MBRL collaborations preceding PILCO).
- **Interactive Robot Perception and Learning (PEARL) Lab (Prof. Dr. Georgia Chalvatzaki):** Bridges task-and-motion planning, safe reinforcement learning, and structured/generative world models for adaptive robotic decision-making.
- **Psychology of Information Processing / Centre for Cognitive Science (Prof. Dr. Constantin A. Rothkopf) & Self-Organizing Systems (Prof. Dr. Heinz Koeppl):** Investigate sequential decision-making under uncertainty, POMDPs, Bayesian knowledge inference, and structured multi-agent stochastic control (anchored in *hessian.AI* and *The Adaptive Mind*).

### 9.2 Saarland University (Saarland Informatics Campus)

- **Foundations of Artificial Intelligence (FAI) / Neuro-Symbolic Planning (NSP) Group (Prof. Dr. Jörg Hoffmann, Saarland University / DFKI):** World-leading group in automated planning, heuristic search, neural-guided planning (Ferber et al., 2022, ICAPS), and formal safety verification and debugging of neural action policies (Vinzent et al., 2023, AAAI).
- **Probabilistic Machine Learning Group (Prof. Dr. Isabel Valera, Saarland University):** Advances trustworthy machine learning, causal generative models, and causal counterfactual reasoning—including probabilistic algorithmic recourse under imperfect causal knowledge (Karimi et al., 2020, NeurIPS; Karimi et al., 2021, ACM FAccT).
- **Exploratory Data Analysis Group (Prof. Dr. Jilles Vreeken, CISPA Helmholtz Center for Information Security & Honorary Professor at Saarland University):** Pioneers information-theoretic (MDL-based) causal discovery for discrete variables and event sequences (e.g., CISC and CUTE; Budhathoki & Vreeken, 2018, SDM), directly relevant to discovering causal dynamics in discrete-event planning domains.

### 9.3 Positioning Synthesis

CAUSAL-PLAN sits squarely at the **interdisciplinary bridge** uniting these two hubs' complementary strengths: TU Darmstadt's emphasis on *causal probabilistic models, neuro-symbolic reasoning, and uncertainty-aware model-based control*, and Saarland University's strengths in *automated planning, formal policy reliability/verification, information-theoretic causal discovery, and causal decision-making under imperfect knowledge*.
