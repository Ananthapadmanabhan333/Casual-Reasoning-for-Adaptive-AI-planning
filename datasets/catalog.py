"""Verified catalog of public causal datasets and planning environments for CAUSAL-PLAN."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class DatasetSpec:
    """Structured provenance, licensing, assumptions, and limitations record."""

    id: str
    category: str
    source: str
    license: str
    included_in_experiments: bool
    ground_truth_available: str
    assumptions: List[str]
    limitations: List[str]
    selection_rationale: str


DATASET_CATALOG: List[DatasetSpec] = [
    DatasetSpec(
        id="synthetic_er_linear_dag",
        category="Synthetic Causal Discovery & SCM Benchmark",
        source="CAUSAL-PLAN deterministic generator (datasets/synthetic_scms.py)",
        license="MIT (Project Internal)",
        included_in_experiments=True,
        ground_truth_available="Exact DAG adjacency, structural equations, noise variances, and twin-world exogenous realizations.",
        assumptions=[
            "Linear Gaussian additive noise SCM.",
            "Causal sufficiency and faithfulness (generic non-zero weights).",
        ],
        limitations=[
            "Simplified linearity does not capture real-world visual perception or nonlinear contact dynamics.",
            "Equal-variance scaling can advantage unstandardized continuous DAG optimizers (varsortability).",
        ],
        selection_rationale="Enables exact SHD, Edge-F1, and identifiability testing of PC, GES, and NOTEARS across controlled dimensions and missingness.",
    ),
    DatasetSpec(
        id="synthetic_nonlinear_anm",
        category="Synthetic Nonlinear Causal Discovery Benchmark",
        source="CAUSAL-PLAN deterministic generator (datasets/synthetic_scms.py)",
        license="MIT (Project Internal)",
        included_in_experiments=True,
        ground_truth_available="Exact 5-node nonlinear DAG (tanh/sin mechanisms) and exact noise terms.",
        assumptions=["Additive nonlinear noise model (ANM) with causal sufficiency."],
        limitations=["Linear Fisher-Z/BIC/NOTEARS discovery may under-detect non-monotonic functional dependencies."],
        selection_rationale="Stress-tests discovery failure modes when linear Gaussian assumptions are violated.",
    ),
    DatasetSpec(
        id="synthetic_confounded_ate",
        category="Causal Inference Benchmark Suite",
        source="CAUSAL-PLAN deterministic confounded benchmark (datasets/synthetic_scms.py)",
        license="MIT (Project Internal)",
        included_in_experiments=True,
        ground_truth_available="Exact closed-form ATE, observational confounding bias, and exact counterfactual outcomes.",
        assumptions=["Known backdoor adjustment set U; additive noise for counterfactual identifiability."],
        limitations=["Low-dimensional tabular covariates; evaluates identification/estimation rather than high-dim representation learning."],
        selection_rationale="Directly validates observational vs. interventional separation, DoWhy identification, and ATE estimation error.",
    ),
    DatasetSpec(
        id="gymnasium_cartpole_shift",
        category="Classic Control Gymnasium Environment (with Distribution Shift)",
        source="Farama Foundation Gymnasium CartPole-v1 wrapped in datasets/cartpole_shift.py",
        license="MIT License (Gymnasium)",
        included_in_experiments=True,
        ground_truth_available="Exact Euler-Lagrange physics equations, exact temporal causal graph, and controlled shift onset.",
        assumptions=["Fully observable 4D kinematic state; discrete binary force intervention."],
        limitations=["Short horizon instability makes unadapted failure rapid; continuous control nuances absent."],
        selection_rationale="Standard, universally recognized RL/planning control benchmark extended with gravity/actuator shifts for H1 and Scenario A/B/G.",
    ),
    DatasetSpec(
        id="causal_chem_control",
        category="Dynamic Nonlinear Factored Planning Environment",
        source="CAUSAL-PLAN benchmark suite (src/causal_plan/environments/causal_chem.py)",
        license="MIT (Project Internal)",
        included_in_experiments=True,
        ground_truth_available="Exact temporal SCM, exact shifted variable set Delta_s*, and exact twin-world exogenous realizations u*.",
        assumptions=["Factored continuous state space; selectable additive Gaussian vs. non-identifiable bimodal noise."],
        limitations=["Pre-factored semantic variables (abstracts away raw pixel perception)."],
        selection_rationale="Directly tests sparse vs. dense mechanism shifts, structural edge revisions, external do-interventions, and twin-world counterfactuals (H1-H4).",
    ),
    DatasetSpec(
        id="causal_grid_logistics",
        category="Discrete Stochastic Grid-World Planning Environment",
        source="CAUSAL-PLAN benchmark suite (src/causal_plan/environments/causal_grid.py)",
        license="MIT (Project Internal)",
        included_in_experiments=True,
        ground_truth_available="Exact discrete transition graph and exact Gumbel-Max exogenous noise vectors.",
        assumptions=["Gumbel-Max counterfactual stability (Oberst & Sontag, ICML 2019)."],
        limitations=["Moderate state cardinality; tabular Dirichlet equations do not generalize across unseen high-cardinality discrete factors."],
        selection_rationale="Tests discrete automated planning, broken preconditions/actuator faults, and discrete Gumbel-Max counterfactual reasoning.",
    ),
    DatasetSpec(
        id="causal_med_pomdp",
        category="Partially Observable Confounded Decision Environment",
        source="CAUSAL-PLAN benchmark suite (src/causal_plan/environments/causal_med.py)",
        license="MIT (Project Internal)",
        included_in_experiments=True,
        ground_truth_available="Exact latent confounder trajectory Z_t* logged by simulator (hidden from agents).",
        assumptions=["Persistent AR(1) unobserved confounder affecting both observable biomarkers and treatment toxicity."],
        limitations=["Stylized clinical dynamics; not intended for real medical deployment."],
        selection_rationale="Directly tests partial observability, persistent latent disturbances, and Rung-3 counterfactual recovery (H2, Scenario E/F).",
    ),
    DatasetSpec(
        id="causalworld_benchmark",
        category="Robotic Manipulation Causal Benchmark (Evaluated / Excluded for Compatibility)",
        source="Ahmed et al. (ICLR 2021), github.com/rr-learning/CausalWorld",
        license="MIT License",
        included_in_experiments=False,
        ground_truth_available="Exact PyBullet physics parameters (mass, friction, block dimensions) with programmatic do-interventions.",
        assumptions=["3D TriFinger robotic manipulation via PyBullet and legacy OpenAI Gym API."],
        limitations=[
            "Depends on deprecated OpenAI Gym (<0.26) and C++ PyBullet builds incompatible with Python 3.11 + Gymnasium 1.4 without downgrading core stack.",
            "High simulation cost limits rapid multi-seed ablation sweeps with exact twin-world exogenous noise logging.",
        ],
        selection_rationale="Documented for alignment; deferred in favor of Gymnasium 1.4 CartPoleShift + CausalChem/Grid/Med which preserve exact twin-world logging and native Python 3.11 compatibility.",
    ),
    DatasetSpec(
        id="sachs_2005_protein",
        category="Public Real-World Causal Discovery Dataset (Reference Benchmark)",
        source="Sachs et al. (2005), Science 308(5721):523-529, DOI: 10.1126/science.1105809",
        license="CC BY 4.0 (quantitative benchmark matrices via Zenodo / original authors)",
        included_in_experiments=False,
        ground_truth_available="Consensus biological signaling graph (11 proteins, 17-20 edges); true biological network remains partially contested.",
        assumptions=["Steady-state single-cell signaling with chemical perturbations; potential cyclic feedback omitted in DAG approximation."],
        limitations=[
            "Static biological data without sequential planning actions or rewards.",
            "Consensus graph contains debated edges and possible latent confounders.",
        ],
        selection_rationale="Documented as canonical real-world discovery reference; CAUSAL-PLAN requires interactive sequential environments with verifiable twin-world ground truth.",
    ),
    DatasetSpec(
        id="bnlearn_asia_alarm",
        category="Public Discrete Bayesian Network Benchmarks (Reference / Topology Inspired)",
        source="Marco Scutari bnlearn Repository (Lauritzen & Spiegelhalter ASIA; Beinlich et al. ALARM)",
        license="GPL >= 2 (bnlearn R package) / CC BY-SA (repository network files)",
        included_in_experiments=True,
        ground_truth_available="Exact 8-node discrete diagnostic DAG structure (ASIA topology implemented cleanly in datasets/synthetic_scms.py).",
        assumptions=["Discrete Markovian Bayesian network with causal sufficiency."],
        limitations=["Static diagnostic inference without sequential actions; used specifically for causal discovery accuracy benchmarking."],
        selection_rationale="Provides a standard discrete 8-node diagnostic topology for validating PC/GES/NOTEARS graph recovery.",
    ),
]


def get_catalog_dicts() -> List[Dict[str, Any]]:
    """Return catalog entries serialized as plain dictionaries."""
    return [asdict(spec) for spec in DATASET_CATALOG]
