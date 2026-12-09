"""Shared Pydantic v2 schemas and structured scientific reports for CAUSAL-PLAN."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class InterventionSpec(BaseModel):
    """Formal specification of an atomic or soft causal intervention."""

    variable: str
    value: float
    intervention_type: Literal["hard", "soft_shift", "scale"] = "hard"
    note: str = ""


class ShiftSpec(BaseModel):
    """Specification of an environmental distribution or structural shift."""

    target_variable: str
    shift_type: Literal[
        "parametric_drift",
        "parametric_jump",
        "structural_add",
        "structural_remove",
        "actuator_fault",
        "spurious_reversal",
    ]
    magnitude: float = 0.0
    source_variable: Optional[str] = None
    onset_step: int = 0
    description: str = ""


class DiscoveryEdge(BaseModel):
    """Estimated causal edge with bootstrap confidence and semantic type."""

    source: str
    target: str
    weight: float = 1.0
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    edge_type: Literal["directed", "undirected", "bidirected"] = "directed"


class DiscoveryReport(BaseModel):
    """Output of the Causal Discovery Engine with explicit assumption disclosure."""

    method: str
    nodes: List[str]
    edges: List[DiscoveryEdge]
    adjacency_matrix: List[List[float]]
    stability_matrix: Optional[List[List[float]]] = None
    missing_data_strategy: str = "none"
    missing_fraction: float = 0.0
    assumptions: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    provenance_statement: str = (
        "Edges represent statistical/structural estimates inferred from finite data "
        "under stated causal discovery assumptions, NOT proven causal ground truth "
        "without interventional validation."
    )


class CounterfactualResult(BaseModel):
    """Full 6-step Pearl counterfactual evaluation output with uncertainty & assumptions."""

    # Step 1: Observe an outcome
    observed_context: Dict[str, float]
    actual_action: Dict[str, float]
    actual_outcome: Dict[str, float]
    # Step 2: Infer relevant causal / exogenous state (Abduction)
    abducted_exogenous: Dict[str, float]
    abduction_uncertainty: Dict[str, float]
    # Step 3: Construct alternative intervention
    counterfactual_interventions: List[InterventionSpec]
    # Step 4: Estimate alternative outcome (Prediction)
    counterfactual_outcome: Dict[str, float]
    counterfactual_std: Dict[str, float]
    # Step 5: Compare actual and counterfactual outcomes
    outcome_delta: Dict[str, float]
    counterfactual_reward_actual: Optional[float] = None
    counterfactual_reward_alt: Optional[float] = None
    reward_improvement: Optional[float] = None
    # Step 6: Report assumptions and uncertainty
    identifiability_status: Literal["identifiable", "partially_identifiable", "non_identifiable_fallback"]
    assumptions: List[str]
    warnings: List[str] = Field(default_factory=list)


class ModelUpdateReport(BaseModel):
    """Output of the online causal surprise detector and model updater."""

    step: int
    per_variable_surprise: Dict[str, float]
    cusum_statistics: Dict[str, float]
    flagged_variables: List[str] = Field(default_factory=list)
    blame_hypothesis: Literal[
        "nominal",
        "exogenous_disturbance",
        "parametric_shift",
        "structural_shift",
    ] = "nominal"
    revised_nodes: List[str] = Field(default_factory=list)
    graph_changed: bool = False
    trigger_replan: bool = False
    trigger_counterfactual: bool = False
    details: str = ""


class CausalDecisionTrace(BaseModel):
    """Intrinsic contrastive causal trace extracted directly from the active SCM."""

    chosen_action: List[float]
    alternative_action: List[float]
    expected_return_chosen: float
    expected_return_alt: float
    cvar_return_chosen: float
    planning_mode: Literal["nominal_rung2", "counterfactual_rung3", "diagnostic_exploration"]
    causal_pathway_attributions: Dict[str, float] = Field(default_factory=dict)
    active_shift_attributions: Dict[str, float] = Field(default_factory=dict)
    explanation_summary: str = ""


class PlanResult(BaseModel):
    """Structured output of a single planning step."""

    action: List[float]
    expected_return: float
    cvar_return: float
    safety_violation_prob: float
    planning_time_ms: float
    trace: CausalDecisionTrace


class StepRecord(BaseModel):
    """Complete per-step audit record from the integrated CAUSAL-PLAN pipeline."""

    step: int
    observation: Dict[str, float]
    action: List[float]
    next_observation: Dict[str, float]
    reward: float
    cost: float
    safety_violated: bool
    plan_result: PlanResult
    update_report: ModelUpdateReport
    counterfactual_check: Optional[CounterfactualResult] = None
    active_interventions: List[InterventionSpec] = Field(default_factory=list)
    active_shifts: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
