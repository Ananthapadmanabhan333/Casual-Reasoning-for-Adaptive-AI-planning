"""Experimental scenarios A-G matching Prompt 03 specification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

from causal_plan.environments import (
    CausalChemEnv,
    CausalEnvironment,
    CausalGridLogisticsEnv,
    CausalMedPOMDPEnv,
)
from causal_plan.types import InterventionSpec, ShiftSpec
from datasets.cartpole_shift import CartPoleShiftEnv


@dataclass
class ScenarioConfig:
    """Reproducible specification of one experimental scenario."""

    scenario_id: str
    category: str
    description: str
    env_factory: Callable[[int], CausalEnvironment]
    warmup_steps: int
    episode_steps: int
    scheduled_shifts: List[ShiftSpec] = field(default_factory=list)
    scheduled_interventions: Dict[int, List[InterventionSpec]] = field(default_factory=dict)
    exogenous_persistence: float = 0.0
    shift_onset_step: int = 0
    goal_fn: Callable[[Dict[str, float], List[float], int], bool] = lambda s, r, v: True


def build_scenarios() -> List[ScenarioConfig]:
    """Return the complete suite of Scenarios A through G (including boundary stress tests)."""

    def _chem_goal(final_state: Dict[str, float], rewards: List[float], violations: int) -> bool:
        return (
            violations == 0
            and abs(final_state.get("temp_b", 0.0) - 1.2) < 0.85
            and abs(final_state.get("level", 0.0) - 0.8) < 0.85
        )

    def _cartpole_goal(final_state: Dict[str, float], rewards: List[float], violations: int) -> bool:
        return len(rewards) >= 25 and violations == 0

    def _med_goal(final_state: Dict[str, float], rewards: List[float], violations: int) -> bool:
        return violations == 0 and final_state.get("vital_stability", -5.0) > -0.2

    def _grid_goal(final_state: Dict[str, float], rewards: List[float], violations: int) -> bool:
        return (final_state.get("zone", 0.0) >= 2.0 and violations == 0) or (sum(rewards) > 2.0)

    return [
        # A. Stable causal environments
        ScenarioConfig(
            scenario_id="A1_stable_causal_chem",
            category="A. Stable causal environments",
            description="Stationary CausalChem-Control (no shifts, i.i.d. additive Gaussian noise).",
            env_factory=lambda s: CausalChemEnv(seed=s, max_steps=35, noise_std=0.06),
            warmup_steps=110,
            episode_steps=35,
            goal_fn=_chem_goal,
        ),
        ScenarioConfig(
            scenario_id="A2_stable_cartpole",
            category="A. Stable causal environments",
            description="Stationary Farama Gymnasium CartPole-v1 classic control.",
            env_factory=lambda s: CartPoleShiftEnv(seed=s, max_steps=45),
            warmup_steps=110,
            episode_steps=45,
            goal_fn=_cartpole_goal,
        ),
        # B. Environmental distribution shifts (sparse + dense boundary control)
        ScenarioConfig(
            scenario_id="B1_sparse_shift_chem",
            category="B. Environmental distribution shifts",
            description="Sparse actuator gain inversion on temp_a (1 of 6 mechanisms, k/d=0.17) at step 10.",
            env_factory=lambda s: CausalChemEnv(seed=s, max_steps=40, noise_std=0.06),
            warmup_steps=110,
            episode_steps=40,
            scheduled_shifts=[
                ShiftSpec(
                    target_variable="temp_a",
                    shift_type="actuator_fault",
                    magnitude=-1.0,
                    onset_step=10,
                    description="Heater actuator gain inverted",
                )
            ],
            shift_onset_step=10,
            goal_fn=_chem_goal,
        ),
        ScenarioConfig(
            scenario_id="B2_dense_shift_boundary",
            category="B. Environmental distribution shifts (Dense Boundary Stress Test)",
            description="Dense shift altering 4 of 6 mechanisms simultaneously (violates Sparse Mechanism Shift).",
            env_factory=lambda s: CausalChemEnv(seed=s, max_steps=40, noise_std=0.06),
            warmup_steps=110,
            episode_steps=40,
            scheduled_shifts=[
                ShiftSpec(target_variable="temp_a", shift_type="actuator_fault", magnitude=-1.0, onset_step=10),
                ShiftSpec(target_variable="level", shift_type="actuator_fault", magnitude=-1.0, onset_step=10),
                ShiftSpec(target_variable="temp_b", shift_type="parametric_jump", magnitude=0.9, onset_step=10),
                ShiftSpec(target_variable="pressure", shift_type="parametric_jump", magnitude=0.7, onset_step=10),
            ],
            shift_onset_step=10,
            goal_fn=_chem_goal,
        ),
        ScenarioConfig(
            scenario_id="B3_cartpole_gravity_shift",
            category="B. Environmental distribution shifts",
            description="Gymnasium CartPole-v1 mid-episode gravity jump (+10.0 m/s^2) and actuator fault at step 10.",
            env_factory=lambda s: CartPoleShiftEnv(seed=s, max_steps=45),
            warmup_steps=110,
            episode_steps=45,
            scheduled_shifts=[
                ShiftSpec(
                    target_variable="pole_ang_vel",
                    shift_type="parametric_jump",
                    magnitude=10.0,
                    onset_step=10,
                )
            ],
            shift_onset_step=10,
            goal_fn=_cartpole_goal,
        ),
        # C. Unexpected interventions
        ScenarioConfig(
            scenario_id="C_unexpected_interventions",
            category="C. Unexpected interventions",
            description="Mid-episode external hard do-interventions clamping ambient and temp_a.",
            env_factory=lambda s: CausalChemEnv(seed=s, max_steps=35, noise_std=0.06),
            warmup_steps=110,
            episode_steps=35,
            scheduled_interventions={
                k: [InterventionSpec(variable="ambient", value=2.2, intervention_type="hard")]
                for k in range(10, 18)
            },
            shift_onset_step=10,
            goal_fn=_chem_goal,
        ),
        # D. Changing causal relationships
        ScenarioConfig(
            scenario_id="D_changing_causal_graph",
            category="D. Changing causal relationships",
            description="Structural edge addition (catalyst -> pressure) and removal (level -> temp_b) at step 10.",
            env_factory=lambda s: CausalChemEnv(seed=s, max_steps=40, noise_std=0.05),
            warmup_steps=110,
            episode_steps=40,
            scheduled_shifts=[
                ShiftSpec(
                    target_variable="pressure",
                    source_variable="catalyst",
                    shift_type="structural_add",
                    magnitude=1.1,
                    onset_step=10,
                ),
                ShiftSpec(
                    target_variable="temp_b",
                    source_variable="level",
                    shift_type="structural_remove",
                    magnitude=0.0,
                    onset_step=10,
                ),
            ],
            shift_onset_step=10,
            goal_fn=_chem_goal,
        ),
        # E. Partially observable environments
        ScenarioConfig(
            scenario_id="E_partially_observable_med",
            category="E. Partially observable environments",
            description="CausalMed-POMDP with persistent unobserved confounder latent_frailty (rho=0.90).",
            env_factory=lambda s: CausalMedPOMDPEnv(seed=s, max_steps=35, confounder_persistence=0.90),
            warmup_steps=110,
            episode_steps=35,
            exogenous_persistence=0.90,
            goal_fn=_med_goal,
        ),
        # F. Counterfactual action evaluation (persistent latent disturbance in control + discrete grid)
        ScenarioConfig(
            scenario_id="F1_counterfactual_persistent_chem",
            category="F. Counterfactual action evaluation",
            description="CausalChem-Control with persistent exogenous disturbances (rho=0.88) & twin-world CF auditing.",
            env_factory=lambda s: CausalChemEnv(
                seed=s, max_steps=35, noise_std=0.22, exogenous_persistence=0.88
            ),
            warmup_steps=110,
            episode_steps=35,
            exogenous_persistence=0.88,
            goal_fn=_chem_goal,
        ),
        ScenarioConfig(
            scenario_id="F2_discrete_gumbel_grid",
            category="F. Counterfactual action evaluation",
            description="CausalGrid-Logistics discrete stochastic planning with Gumbel-Max SCM and storm drain fault.",
            env_factory=lambda s: CausalGridLogisticsEnv(seed=s, max_steps=25, slip_prob=0.10),
            warmup_steps=110,
            episode_steps=25,
            scheduled_shifts=[
                ShiftSpec(target_variable="battery", shift_type="structural_add", magnitude=1.0, onset_step=8)
            ],
            shift_onset_step=8,
            goal_fn=_grid_goal,
        ),
        # G. Adaptive replanning after failure
        ScenarioConfig(
            scenario_id="G_replanning_after_failure",
            category="G. Adaptive replanning after failure",
            description="Sudden safety-critical pressure jump (+1.6) and valve relief fault at step 10 triggering recovery.",
            env_factory=lambda s: CausalChemEnv(seed=s, max_steps=45, noise_std=0.06, pressure_limit=2.4),
            warmup_steps=110,
            episode_steps=45,
            scheduled_shifts=[
                ShiftSpec(
                    target_variable="pressure",
                    shift_type="parametric_jump",
                    magnitude=1.35,
                    onset_step=10,
                ),
                ShiftSpec(
                    target_variable="pressure",
                    shift_type="actuator_fault",
                    magnitude=-0.6,
                    onset_step=10,
                ),
            ],
            shift_onset_step=10,
            goal_fn=_chem_goal,
        ),
    ]
