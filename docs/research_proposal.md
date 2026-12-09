# CAUSAL-PLAN: Research Proposal

**Title:** CAUSAL-PLAN — Causal Reasoning for Adaptive AI Planning  
**Document Status:** Phase 1 Scientific Foundation (Pre-Implementation Specification)  
**Companion Documents:**
- [`literature_review.md`](literature_review.md) — Systematic Literature Review across 12 Research Areas
- [`research_gap.md`](research_gap.md) — Identification and Prioritization of Six Research Gaps
- [`novelty_assessment.md`](novelty_assessment.md) — Critical Evaluation of Candidate Contributions (A–E)
- [`research_hypotheses.md`](research_hypotheses.md) — Formal Hypotheses, Variables, Metrics, and Falsification Criteria
- [`methodology.md`](methodology.md) — Formal Problem Definition, Benchmarks, Baselines, and Reproducibility Protocol
- [`references.bib`](references.bib) — Verified BibTeX Reference Library

---

## 1. Executive Summary

Autonomous planning systems—whether symbolic planners grounded in automated acting (Ghallab et al., 2016) or modern model-based reinforcement learning (MBRL) world models (Chua et al., 2018; Hafner et al., 2025)—achieve impressive performance in stationary environments, yet remain notoriously brittle when deployed in dynamic, partially observed, and non-stationary worlds. Recent theoretical work proves that any agent capable of achieving bounded regret across broad distributional shifts *must* encode an approximate causal model of its environment (Richens & Everitt, 2024, ICLR). However, translating this theoretical necessity into a practical, computationally viable, and statistically reliable **online adaptive planner** remains an open scientific problem.

**Central Research Question:**
> *Can causal inference and counterfactual reasoning improve the reliability and adaptability of AI planning systems in dynamic and uncertain environments?*

**CAUSAL-PLAN** addresses this question by developing and empirically falsifying a unified framework for **Surprise-Triggered Localized Causal Adaptation and Uncertainty-Aware Counterfactual Replanning**. Rather than naively stacking offline causal discovery onto a standard planner, CAUSAL-PLAN resolves three coupled bottlenecks:
1. **Localized Online Causal Belief Updating:** Exploiting the Independent Causal Mechanisms (ICM) principle (Peters et al., 2017; Schölkopf et al., 2021) to detect per-variable causal surprise, localize sparse structural or parametric shifts, and surgically update only affected mechanisms without corrupting invariant knowledge.
2. **Surprise-Triggered Online Counterfactual Recovery:** Extending Pearl's Rung-3 abduction–action–prediction calculus (Pearl, 2009; Oberst & Sontag, 2019; Buesing et al., 2019) from offline evaluation into online replanning under persistent latent disturbances—subject to explicit structural identifiability checks and epistemic fallback.
3. **Structured Causal Ambiguity Sets & Intrinsic Causal Traces:** Replacing both fragile point-estimate causal planners and over-conservative $(s,a)$-rectangular robust MDPs (Iyengar, 2005; Nilim & El Ghaoui, 2005) with risk-sensitive planning over causally factored epistemic posteriors, while emitting faithful contrastive causal decision traces directly from the active SCM.

---

## 2. Scientific Motivation and Problem Statement

Contemporary AI planners face four interlocking failure modes in real-world dynamic environments:

1. **Global Fragility Under Sparse Distribution Shifts:** Monolithic neural world models entangle independent physical laws in shared latent weights. When a single actuator gain, transition precondition, or environmental rule changes (a *sparse mechanism shift*), global predictions deteriorate and adaptation requires slow, sample-expensive retraining across the entire state space.
2. **Rung-2 Blindness to Latent Disturbances:** Standard online planners (MPC, MCTS, POMCP) evaluate candidate actions via forward interventional rollouts sampled from a *prior* disturbance distribution $P(\mathbf{U})$. When an unexpected failure is driven by a persistent unobserved disturbance or hidden confounder, forward rollouts ignore the retrospective evidence contained in the failure itself.
3. **The Conservatism–Exploitation Dilemma Under Imperfect Models:** Continuous causal structure learning is fragile under finite samples and scale artifacts (Ke et al., 2021; Seng et al., 2024). Planning greedily over a point-estimated causal graph invites *model exploitation*, while classical unstructured robust MDPs hedge against simultaneous adversarial perturbations everywhere—sacrificing nominal performance.
4. **Unamortized Compute Overhead and Unfaithful Post-Hoc Explanations:** Running global causal discovery or Rung-3 counterfactual inference at every planning step is computationally prohibitive for real-time control, while post-hoc explanation wrappers can diverge from the causal sensitivities actually governing plan selection.

---

## 3. Research Objectives and Hypotheses Overview

CAUSAL-PLAN is structured around four primary research objectives, each anchored by a quantitative, pre-registered, falsifiable hypothesis (detailed in [`research_hypotheses.md`](research_hypotheses.md)):

| Objective | Focus | Anchoring Hypothesis | Key Falsifiable Claim |
| :--- | :--- | :---: | :--- |
| **O1** | Sparse shift localization & modular causal replanning | **H1** | $\ge 20\%$ reduction in post-shift cumulative regret and faster $\tau_{90}$ recovery under sparse shifts ($k/d \le 0.2$) vs. online-retrained monolithic MBRL, with localization $\mathrm{F1} \ge 0.70$ and stationary parity. |
| **O2** | Online abduction-conditioned counterfactual recovery | **H2** | $\ge +10\%$ post-anomaly success gain or $\ge 25\%$ safety-violation reduction over Rung-2 planning on the *same* SCM under persistent identifiable disturbances, with non-catastrophic fallback under non-identifiable noise. |
| **O3** | Risk-sensitive planning over structured causal ambiguity sets | **H3** | $\ge 15\%$ improvement in $\mathrm{CVaR}_{0.10}$ over certainty-equivalent causal planning and $\ge 25\%$ lower conservatism tax than unstructured $(s,a)$-rectangular robust planning. |
| **O4** | Compute-adaptive triggering & faithful intrinsic causal traces | **H4** | $\ge 50\%$ wall-clock latency reduction vs. continuous every-step causal planning without regret loss, and interventional faithfulness $\mathrm{IFS} \ge 0.80$ outperforming post-hoc baselines. |

---

## 4. Conceptual Framework and Methodological Design

As formalized in [`methodology.md`](methodology.md), CAUSAL-PLAN operates over a **Non-Stationary Factored Structural Causal Decision Process (FSC-DP)** with time-indexed structural equations $S_{t+1}^{(i)} \leftarrow f_{i,t}(\mathrm{Pa}_t(S_{t+1}^{(i)}), U_t^{(i)})$.

```
                     ┌──────────────────────────────────────────────┐
                     │     Dynamic / Uncertain Environment E_t      │
                     │  (Stable, Shifting, POMDP, Intervened, Fault)│
                     └──────────────┬───────────────────▲───────────┘
                        obs (s_t,   │                   │ action a_t
                        s_{t+1})    ▼                   │ (intervention)
                     ┌──────────────────────────────────┴───────────┐
                     │     Per-Mechanism Causal Surprise Monitor    │
                     │   psi_t^(i) = -log p(s_{t+1}^(i) | Pa(i))    │
                     │   CUSUM Change-Point & Anomaly Classifier    │
                     └──────┬───────────────────────────────┬───────┘
          Nominal (Low      │                               │ High Surprise
          Surprise)         │                               ▼
                            │              ┌────────────────────────────────┐
                            │              │   Blame Attribution Module     │
                            │              │  H_exo (Persistent U_t)  vs.   │
                            │              │  H_shift (Mechanism f_i Shift) │
                            │              └───────┬────────────────┬───────┘
                            │       Abduction      │                │ Localized
                            │    P(U_t | e_t)      ▼                ▼ Update O(k)
                            │         ┌─────────────────┐   ┌──────────────────┐
                            │         │ Rung-3 Twin-World│   │ Surgical SCM     │
                            │         │ Counterfactual   │   │ Posterior Update │
                            │         │ Rollout Engine   │   │ (Pa_i, theta_i)  │
                            │         └────────┬────────┘   └────────┬─────────┘
                            ▼                  ▼                     ▼
                     ┌──────────────────────────────────────────────────────┐
                     │     Uncertainty-Aware Receding-Horizon Planner       │
                     │   CVaR Risk-Sensitive Optimization over Structured   │
                     │   Causal Ambiguity Sets  +  Intrinsic Causal Traces  │
                     └──────────────────────────────────────────────────────┘
```

### Verification Across Seven Experimental Regimes
Every baseline and ablation will be evaluated under deterministic multi-seed protocols ($N = 20$ test seeds; separate validation seeds for tuning) across **all seven required regimes**:
1. **Stable environments** (stationary parity and compute baseline),
2. **Dynamic environments** (continuous drift and periodic regime switches),
3. **Partially observed environments** (latent confounders and hidden state factors),
4. **Distribution shifts** (covariate, sparse parametric, sparse structural, spurious reversal, and dense shift $k=d$ boundary control),
5. **Interventions** (external mid-episode clamping and active diagnostic interventions),
6. **Counterfactual scenarios** (simulator-logged ground-truth exogenous twin-world verification across persistence $\rho \in [0,1]$ and identifiable vs. non-identifiable noise),
7. **Unexpected environmental changes** (unannounced actuator faults, broken preconditions, and OOD shocks).

---

## 5. Academic Positioning: Relevance to TU Darmstadt and Saarland University

> **Academic Integrity Notice:** *This section evaluates thematic alignment with publicly documented research groups and publications at TU Darmstadt and Saarland University. CAUSAL-PLAN is an independent research project; no institutional affiliation, formal collaboration, funding relationship, or supervisor endorsement is claimed or implied.*

### 5.1 Alignment with TU Darmstadt Research Themes

TU Darmstadt hosts one of Europe's densest ecosystems in **foundational AI, probabilistic causal reasoning, neuro-symbolic systems, and autonomous robot learning**, anchored by **hessian.AI**, **DFKI Laboratory Darmstadt**, and the **Cluster of Excellence "Reasonable Artificial Intelligence" (RAI)**:

| Verified Research Group / Faculty | Verified Research Focus | Direct Scientific Synergy with CAUSAL-PLAN |
| :--- | :--- | :--- |
| **AIML Lab** (Prof. Dr. Kristian Kersting; with Devendra Singh Dhami, Matej Zečević, Jonas Seng, et al.) | Probabilistic circuits, neuro-symbolic AI, statistical relational learning, interventional inference ($\chi$SPN; Poonia et al., 2024, UAI), and failure modes of continuous DAG learning (Seng et al., 2024, ICLR). | Directly informs CAUSAL-PLAN's skepticism toward point-estimate continuous DAG discovery, motivating *localized temporal parent-set posteriors* and tractable interventional inference in hybrid discrete-continuous planning domains. |
| **IAS Lab** (Prof. Dr. Jan Peters; DFKI Systemic AI for Learning Robots) | Model-based reinforcement learning, data-efficient robot control, probabilistic trajectory planning (including foundational GP-based MBRL). | Directly aligns with CAUSAL-PLAN's continuous control benchmarks (`CausalChem-Control` / `CausalManip-2D`) and epistemic uncertainty propagation in receding-horizon planning. |
| **PEARL Lab** (Prof. Dr. Georgia Chalvatzaki) | Interactive robot perception and learning, safe RL, task-and-motion planning, and structured/generative world models for zero-shot adaptation. | Directly connects to CAUSAL-PLAN's safety-constrained planning under unannounced actuator/environmental shifts and modular world modeling. |
| **Centre for Cognitive Science / Self-Organizing Systems** (Prof. Dr. Constantin A. Rothkopf & Prof. Dr. Heinz Koeppl; *The Adaptive Mind*) | Sequential decision-making under uncertainty, POMDPs, Bayesian knowledge inference, and scalable structured stochastic control. | Aligns closely with CAUSAL-PLAN's Bayesian surprise monitoring, POMDP belief inference, and active diagnostic intervention under uncertainty. |

### 5.2 Alignment with Saarland University (Saarland Informatics Campus) Research Themes

Saarland University and the **Saarland Informatics Campus (SIC)**—spanning the Computer Science Department, **DFKI**, **CISPA Helmholtz Center for Information Security**, and the Max Planck Institutes—combine world-leading **automated planning and formal verification** with **trustworthy causal ML and causal discovery**:

| Verified Research Group / Faculty | Verified Research Focus | Direct Scientific Synergy with CAUSAL-PLAN |
| :--- | :--- | :--- |
| **Foundations of AI (FAI) / Neuro-Symbolic Planning (NSP) Group** (Prof. Dr. Jörg Hoffmann, Saarland University / DFKI) | Automated planning, heuristic search, neural heuristics for classical planning (Ferber et al., 2022, ICAPS), and formal safety verification and debugging of neural action policies via predicate abstraction (Vinzent et al., 2023, AAAI). | Directly bridges CAUSAL-PLAN's discrete stochastic planning benchmarks (`CausalGrid-Logistics`) and safety-constrained replanning with formal policy reliability and structured decision verification. |
| **Probabilistic Machine Learning Group** (Prof. Dr. Isabel Valera, Saarland University) | Trustworthy ML, causal generative models, counterfactual explanations, and *algorithmic recourse under imperfect causal knowledge* (Karimi et al., 2020, NeurIPS; Karimi et al., 2021, ACM FAccT). | Directly inspires CAUSAL-PLAN's **structured causal ambiguity sets** (extending probabilistic recourse under imperfect SCMs from one-shot decisions to multi-step sequential planning) and interventional faithfulness of explanations. |
| **Exploratory Data Analysis Group** (Prof. Dr. Jilles Vreeken, CISPA & Honorary Professor at Saarland University) | Information-theoretic (Minimum Description Length) causal discovery for discrete variables and event sequences (CISC; CUTE, Budhathoki & Vreeken, 2018, SDM). | Directly relevant to CAUSAL-PLAN's discrete-event causal structure updating and lightweight information-theoretic change scoring without fragile continuous acyclicity penalties. |

### 5.3 Strategic Academic Value

Together, TU Darmstadt and Saarland University represent the two foundational pillars required for reliable autonomous decision intelligence: **(1) causal, probabilistic, uncertainty-aware world modeling and control** and **(2) formal automated planning, safety verification, and causal decision-making under imperfect knowledge**. CAUSAL-PLAN is deliberately designed to occupy this exact intersection, making its methodology and open-source benchmark suite directly relevant to research agendas at both institutions and to top-tier international venues (NeurIPS, ICML, ICLR, AAAI, IJCAI, ICAPS, UAI).

---

## 6. Phased Research Plan and Milestones

| Phase | Scope | Primary Deliverables | Exit Criteria |
| :---: | :--- | :--- | :--- |
| **Phase 1 (Current)** | Scientific Foundation, Literature Review, Gaps, Novelty, Hypotheses & Methodology | `docs/research_proposal.md`, `literature_review.md`, `research_gap.md`, `novelty_assessment.md`, `research_hypotheses.md`, `methodology.md`, `references.bib` | All 7 docs peer-review ready; zero unverified references; falsifiable hypotheses locked before implementation. |
| **Phase 2** | Modular Causal Benchmark Suite & Twin-World Simulator | Reproducible implementations of `CausalGrid-Logistics`, `CausalChem-Control`, and `CausalMed-POMDP` with ground-truth $\mathcal{G}_t^*$, $\Delta_s^*$, and $\mathbf{u}_t^*$ logging. | Verified unit tests for all 7 experimental regimes (R1–R7) and deterministic seed reproducibility. |
| **Phase 3** | Core CAUSAL-PLAN Engine & Baselines | Factored epistemic SCM, CUSUM surprise monitor, localized parent/mechanism updater, Rung-3 Gumbel-Max / additive abduction engine, CVaR structured planner, intrinsic trace generator, plus 7 baselines. | Sanity-checked convergence on R1 (stationary) and oracle parity checks. |
| **Phase 4** | Pre-Registered Experimental Evaluation & Ablation Study | Full 20-seed runs across R1–R7, compute-matched latency sweeps ($d \in \{5,10,20,40\}$), boundary controls ($k/d=1.0$, $\rho=0$, non-identifiable noise), and 5 component ablations. | Complete statistical tables (Wilcoxon, Holm–Bonferroni, Cliff's $\delta$, 95% bootstrap CIs) evaluating H1–H4 against falsification criteria. |
| **Phase 5** | Synthesis, Failure-Mode Analysis & Manuscript Preparation | Complete empirical report, transparent negative/boundary results, reproducible artifact bundle, and target venue paper draft. | Full end-to-end regeneration of all figures and tables from logged raw data. |

---

## 7. Key Scientific Risks and Mitigation Strategies

| Risk | Severity | Concrete Mitigation Built into CAUSAL-PLAN |
| :--- | :---: | :--- |
| **Counterfactual Non-Identifiability** (Bareinboim et al., 2022) | High | Restrict Rung-3 abduction to explicitly stated identifiable noise classes (additive continuous / Gumbel-Max discrete); include non-identifiable stress test (Condition 2C) with epistemic uncertainty fallback to Rung-2 bounds. |
| **Fragile DAG Discovery / Varsortability** (Seng et al., 2024) | High | Leverage temporal $t \to t+1$ ordering (eliminating cyclic transition ambiguities), use localized per-node Bayesian parent-set posteriors rather than global NOTEARS-style point estimates, and test robustness under corrupted initial graphs ($\mathrm{SHD}_0 \in \{2,4,6\}$). |
| **Surprise Detector False Alarms Under Heavy-Tailed Noise** | Medium | Use sequential CUSUM/Page–Hinkley evidence accumulation calibrated on separate validation seeds rather than single-step residual thresholds; explicitly measure false-alarm rate in H1 falsification criteria. |
| **Computational Bottleneck in High Dimensions ($d$)** | Medium | Surprise-triggered selective causality invokes localized $\mathcal{O}(k)$ updates and Rung-3 abduction only on anomalies; enforce matched wall-clock latency benchmarks (Condition 4B). |
| **Scope Creep Into Visual Representation Learning** | Medium | Explicitly scope CAUSAL-PLAN to factored state representations (Section 5 of `novelty_assessment.md`), isolating causal planning/adaptation science cleanly from pixel disentanglement. |
