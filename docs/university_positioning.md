# CAUSAL-PLAN: Academic Positioning and Research Ecosystem Relevance

> **Disclaimer:** *This document provides an independent, evidence-based assessment of how CAUSAL-PLAN aligns with publicly documented research themes in causal machine learning, AI planning, reinforcement learning, and robust autonomous decision-making. **No institutional affiliation, funding relationship, formal collaboration, or faculty endorsement from TU Darmstadt, Saarland University, DFKI, CISPA, or any other institution is claimed or implied.***

---

## 1. Thematic Positioning Across Five Core AI Research Pillars

| Research Pillar | Core Open Challenge | CAUSAL-PLAN's Verified Contribution & Evidence |
| :--- | :--- | :--- |
| **Causal Machine Learning** | Bridging static causal discovery and interventional theory with non-stationary online learning while accounting for structure-learning fragility. | Empirically confirms standardized NOTEARS orientation collapse (`DirF1 = 0.04–0.26`, corroborating Seng et al., ICLR 2024), removes `96.2%` of confounding bias via graph mutilation, and exploits temporal precedence + localized BIC parent revision online (`LocF1 = 0.87`). |
| **Automated AI Planning** | Extending online acting and execution monitoring (Ghallab et al., 2016) to learned stochastic models that undergo unannounced structural/parametric faults. | Integrates CUSUM per-mechanism surprise monitoring directly into receding-horizon planning, cutting adaptation time $\tau_{90}$ in half (`2.5` vs `5.1` steps) and reducing safety violations by `57.5%` under changing causal graphs (`D`). |
| **Reinforcement Learning** | Overcoming monolithic world-model collapse under sparse distribution shifts without requiring dense multi-domain pretraining. | Operationalizes Richens & Everitt's (ICLR 2024) causal world-model necessity result via surgical $\mathcal{O}(k)$ mechanism updating, achieving `+140.00` reward and `100%` goal rate (vs `0%` for online monolithic MBRL) under sparse actuator faults (`B1`, $p_{\mathrm{Holm}} = 0.0078$, $\delta = +1.00$). |
| **Autonomous Decision-Making** | Evaluating alternative actions counterfactually (Rung 3) and emitting faithful justifications without hallucinating unidentifiable effects. | Implements Pearl's 6-step counterfactual engine with additive and Gumbel-Max abduction plus calibrated `non_identifiable_fallback` guards, alongside intrinsic contrastive causal decision traces. |
| **Robust AI Systems** | Escaping the dilemma between fragile point-estimate models and over-conservative $(s,a)$-rectangular robust MDPs. | Propagates per-mechanism epistemic uncertainty into structured CVaR causal ambiguity sets, improving `CVaR10` by `30.3%` and cutting safety violations by `34.6%` under structural shifts (`D`) at `1.30×` continuous latency overhead. |

---

## 2. Verified Alignment with TU Darmstadt Research Themes

TU Darmstadt—anchored by **hessian.AI**, **DFKI Laboratory Darmstadt**, and the **Cluster of Excellence "Reasonable Artificial Intelligence" (RAI)**—is a leading European hub for probabilistic causal AI, neuro-symbolic reasoning, and model-based autonomous control:

1. **Artificial Intelligence and Machine Learning (AIML) Lab (Prof. Dr. Kristian Kersting; Devendra Singh Dhami, Matej Zečević, Jonas Seng, et al.):**
   - *Verified Research Focus:* Probabilistic circuits for hybrid-domain causal inference ($\chi$SPNs; Poonia et al., UAI 2024), neuro-symbolic reasoning, and critical analyses of continuous DAG discovery failures (*"Learning Large DAGs is Harder than you Think"*, Seng et al., ICLR 2024).
   - *Evidence-Based Synergy with CAUSAL-PLAN:* Our 10-seed discovery benchmark directly corroborates Seng et al.'s (2024) findings on continuous DAG loss fragility and motivates CAUSAL-PLAN's localized temporal BIC + epistemic uncertainty architecture. Extending CAUSAL-PLAN's hybrid discrete-continuous transition equations with tractable interventional circuits ($\chi$SPNs) represents a natural future direction.
2. **Intelligent Autonomous Systems (IAS) Lab (Prof. Dr. Jan Peters; DFKI Systemic AI for Learning Robots):**
   - *Verified Research Focus:* Data-efficient model-based reinforcement learning, probabilistic dynamics models, and trajectory optimization for autonomous robots.
   - *Evidence-Based Synergy:* CAUSAL-PLAN directly extends uncertainty-propagating MBRL (`PILCO` / `PETS` lineage) with factored causal modularity and surgical online mechanism updates, verified on continuous nonlinear control (`CausalChem-Control`) and Gymnasium `CartPole-v1`.
3. **Interactive Robot Perception and Learning (PEARL) Lab (Prof. Dr. Georgia Chalvatzaki):**
   - *Verified Research Focus:* Safe reinforcement learning, structured/generative world models, and adaptive task-and-motion planning.
   - *Evidence-Based Synergy:* Aligns with CAUSAL-PLAN's CVaR risk-sensitive safety planning and the identified need for an immediate safety shield during the 6-step post-shift refit lag (`error_analysis.md`).
4. **Centre for Cognitive Science & Self-Organizing Systems (Prof. Dr. Constantin A. Rothkopf & Prof. Dr. Heinz Koeppl; *The Adaptive Mind*):**
   - *Verified Research Focus:* Sequential decision-making under uncertainty, POMDPs, Bayesian knowledge inference, and structured stochastic control.
   - *Evidence-Based Synergy:* Directly connects to CAUSAL-PLAN's Bayesian surprise monitoring, blame attribution ($H_{\mathrm{exo}}$ vs. $H_{\mathrm{shift}}$), and the open problem of latent-confounder belief filtering in `CausalMed-POMDP`.

---

## 3. Verified Alignment with Saarland University (Saarland Informatics Campus) Research Themes

Saarland University and the **Saarland Informatics Campus (SIC)**—uniting the Computer Science Department, **DFKI**, and **CISPA Helmholtz Center for Information Security**—combine world-leading automated planning/formal verification with trustworthy causal ML and causal discovery:

1. **Foundations of Artificial Intelligence (FAI) / Neuro-Symbolic Planning (NSP) Group (Prof. Dr. Jörg Hoffmann, Saarland University / DFKI):**
   - *Verified Research Focus:* Automated planning, neural heuristic search (Ferber et al., ICAPS 2022), and formal safety verification and debugging of neural action policies via predicate abstraction (Vinzent et al., ICAPS 2022; AAAI 2023; ICAPS 2024).
   - *Evidence-Based Synergy:* CAUSAL-PLAN's discrete stochastic planning domain (`CausalGrid-Logistics`), execution monitoring, and explicit safety-violation analysis directly complement formal policy verification—suggesting future integration of localized SCM transition bounds with CEGAR safety shielding.
2. **Probabilistic Machine Learning Group (Prof. Dr. Isabel Valera, Saarland University):**
   - *Verified Research Focus:* Trustworthy machine learning, causal generative models, and **algorithmic recourse under imperfect causal knowledge** (Karimi et al., AISTATS 2020; NeurIPS 2020; ACM FAccT 2021).
   - *Evidence-Based Synergy:* CAUSAL-PLAN directly extends the core question of Karimi et al. (NeurIPS 2020)—making reliable interventional decisions when the SCM is imperfect—from single-step algorithmic recourse to **multi-step sequential planning** under non-stationarity and imperfect causal graphs.
3. **Exploratory Data Analysis Group (Prof. Dr. Jilles Vreeken, CISPA & Honorary Professor at Saarland University):**
   - *Verified Research Focus:* Information-theoretic (Minimum Description Length) causal discovery on discrete variables and event sequences (CISC; CUTE, Budhathoki & Vreeken, SDM 2018; SLOPE).
   - *Evidence-Based Synergy:* Directly relevant to resolving Failure Mode 3 (`CausalGrid-Logistics` discrete structure/transition learning) via lightweight MDL-regularized discrete causal discovery without fragile continuous acyclicity penalties.

---

## 4. Summary of Positioning Value

CAUSAL-PLAN demonstrates—through working open-source code, 30 automated tests, 10-seed statistically audited benchmarks, and transparent failure-mode reporting—a concrete research bridge uniting **uncertainty-aware causal world modeling and control** (strong at TU Darmstadt) with **automated planning, safety reliability, MDL discovery, and decision-making under imperfect causal knowledge** (strong at Saarland University).
