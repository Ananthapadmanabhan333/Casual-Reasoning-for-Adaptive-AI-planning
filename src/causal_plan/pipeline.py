"""End-to-end integrated CAUSAL-PLAN execution pipeline.

Pipeline stages:
  Environment -> Observation -> Causal Discovery -> Structural Causal Model
  -> Counterfactual Evaluation -> Adaptive Planner -> Action Selection
  -> Outcome Evaluation -> Model Update
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np

from causal_plan.adaptation.updater import CausalModelUpdater
from causal_plan.causal_models.scm import StructuralCausalModel
from causal_plan.counterfactuals.engine import CounterfactualEngine
from causal_plan.discovery.engine import CausalDiscoveryEngine
from causal_plan.environments.base import CausalEnvironment
from causal_plan.evaluation.metrics import (
    cvar,
    edge_f1_score,
    localization_f1,
    structural_hamming_distance,
)
from causal_plan.planning.baselines import MonolithicMBRLPlanner
from causal_plan.planning.causal_planner import AdaptiveCausalPlanner
from causal_plan.types import (
    CounterfactualResult,
    DiscoveryReport,
    InterventionSpec,
    ModelUpdateReport,
    ShiftSpec,
    StepRecord,
)


class CausalPlanPipeline:
    """Orchestrates discovery, SCM construction, counterfactuals, adaptive planning, and updates."""

    def __init__(
        self,
        env: CausalEnvironment,
        equation_type: str = "bayesian_linear",
        horizon: int = 5,
        n_candidates: int = 40,
        cem_iters: int = 3,
        prefer_gpu: bool = True,
        seed: int = 42,
    ) -> None:
        self.env = env
        self.equation_type = equation_type
        self.horizon = horizon
        self.n_candidates = n_candidates
        self.cem_iters = cem_iters
        self.prefer_gpu = prefer_gpu
        self.seed = seed

        self.is_discrete = isinstance(env.action_space, gym.spaces.Discrete)
        if self.is_discrete:
            self.n_discrete = int(env.action_space.n)  # type: ignore[attr-defined]
            self.action_low = np.array([0.0], dtype=np.float64)
            self.action_high = np.array([float(self.n_discrete - 1)], dtype=np.float64)
        else:
            self.n_discrete = 0
            self.action_low = np.asarray(env.action_space.low, dtype=np.float64)  # type: ignore[attr-defined]
            self.action_high = np.asarray(env.action_space.high, dtype=np.float64)  # type: ignore[attr-defined]

        self.discovery_engine = CausalDiscoveryEngine(prefer_gpu=prefer_gpu, seed=seed)
        self.cf_engine = CounterfactualEngine(n_posterior_draws=16, seed=seed)
        self.scm: Optional[StructuralCausalModel] = None
        self.discovery_report: Optional[DiscoveryReport] = None
        self.updater: Optional[CausalModelUpdater] = None
        self.planner: Optional[AdaptiveCausalPlanner] = None
        self.baseline_planner: Optional[MonolithicMBRLPlanner] = None
        self._warmup_ctx: List[Dict[str, float]] = []
        self._warmup_nxt: List[Dict[str, float]] = []

    def _collect_warmup_data(
        self, n_steps: int = 120
    ) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
        """Collect exploratory transitions from the environment for initial causal discovery."""
        rng = np.random.default_rng(self.seed)
        ctxs: List[Dict[str, float]] = []
        nxts: List[Dict[str, float]] = []
        obs, _ = self.env.reset(seed=self.seed)
        state = self.env.state_to_dict(obs)

        for _ in range(n_steps):
            if self.is_discrete:
                act = int(rng.integers(0, self.n_discrete))
                a_dict = {self.env.action_names[0]: float(act)}
                env_act: Any = act
            else:
                act_vec = rng.uniform(self.action_low, self.action_high).astype(np.float32)
                a_dict = {name: float(act_vec[i]) for i, name in enumerate(self.env.action_names)}
                env_act = act_vec

            next_obs, _, terminated, truncated, _ = self.env.step(env_act)
            next_state = self.env.state_to_dict(next_obs)
            ctxs.append({**state, **a_dict})
            nxts.append(next_state)

            if terminated or truncated:
                obs, _ = self.env.reset()
                state = self.env.state_to_dict(obs)
            else:
                state = next_state
        return ctxs, nxts

    def initialize(
        self,
        warmup_steps: int = 120,
        n_bootstrap: int = 6,
        cardinalities: Optional[Dict[str, int]] = None,
    ) -> DiscoveryReport:
        """Run warmup exploration -> Temporal Causal Discovery -> SCM & Planner setup."""
        ctxs, nxts = self._collect_warmup_data(n_steps=warmup_steps)
        self._warmup_ctx = ctxs
        self._warmup_nxt = nxts

        source_names = self.env.state_names + self.env.action_names
        target_names = self.env.state_names
        X_prev = np.array([[c[s] for s in source_names] for c in ctxs], dtype=np.float64)
        Y_next = np.array([[n[t] for t in target_names] for n in nxts], dtype=np.float64)

        parents_map, edge_conf, report = self.discovery_engine.discover_temporal_parents(
            X_prev=X_prev,
            Y_next=Y_next,
            source_names=source_names,
            target_names=target_names,
            n_bootstrap=n_bootstrap,
            min_confidence=0.45,
        )
        # Ensure every state variable has at least self-persistence if empty on small warmup
        for t in target_names:
            if not parents_map[t]:
                parents_map[t] = [t]

        self.discovery_report = report
        eq_type = "discrete_gumbel" if self.is_discrete else self.equation_type
        cards = cardinalities or getattr(self.env, "CARDINALITIES", None)

        self.scm = StructuralCausalModel.from_temporal_data(
            state_names=self.env.state_names,
            action_names=self.env.action_names,
            parents_map=parents_map,
            transitions_ctx=ctxs,
            transitions_next=nxts,
            equation_type=eq_type,
            edge_confidences=edge_conf,
            prefer_gpu=self.prefer_gpu,
            cardinalities=cards,
        )
        self.updater = CausalModelUpdater(
            state_names=self.env.state_names,
            action_names=self.env.action_names,
            equation_type=eq_type,
            prefer_gpu=self.prefer_gpu,
            cardinalities=cards,
        )
        self.updater.seed_buffers(ctxs, nxts)

        self.planner = AdaptiveCausalPlanner(
            scm=self.scm,
            reward_fn=self.env.reward_and_cost,
            action_low=self.action_low,
            action_high=self.action_high,
            updater=self.updater,
            is_discrete=self.is_discrete,
            n_discrete_actions=self.n_discrete,
            horizon=self.horizon,
            n_candidates=self.n_candidates,
            cem_iters=self.cem_iters,
            seed=self.seed,
        )
        self.baseline_planner = MonolithicMBRLPlanner(
            state_names=self.env.state_names,
            action_names=self.env.action_names,
            action_low=self.action_low,
            action_high=self.action_high,
            reward_fn=self.env.reward_and_cost,
            is_discrete=self.is_discrete,
            n_discrete_actions=self.n_discrete,
            horizon=self.horizon,
            n_candidates=self.n_candidates,
            cem_iters=self.cem_iters,
            retrain_interval=15,
            seed=self.seed,
        )
        self.baseline_planner.fit_transitions(ctxs, nxts)
        return report

    def run_episode(
        self,
        n_steps: int = 40,
        scheduled_shifts: Optional[List[ShiftSpec]] = None,
        scheduled_interventions: Optional[Dict[int, List[InterventionSpec]]] = None,
        use_baseline: bool = False,
        run_counterfactual_audit: bool = True,
        exogenous_persistence: float = 0.0,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute a full online closed-loop episode through all pipeline stages."""
        if self.scm is None or self.planner is None or self.baseline_planner is None:
            raise RuntimeError("Pipeline not initialized; call initialize() first.")

        active_planner = self.baseline_planner if use_baseline else self.planner
        obs, _ = self.env.reset(
            seed=seed if seed is not None else self.seed + 100,
            options={"reset_parameters": True},
        )
        self.env.clear_interventions()
        state = self.env.state_to_dict(obs)

        shifts = scheduled_shifts or []
        interv_schedule = scheduled_interventions or {}
        records: List[StepRecord] = []
        rewards: List[float] = []
        costs: List[float] = []
        safety_violations = 0
        flagged_all: set[str] = set()
        revised_all: set[str] = set()

        for step_idx in range(1, n_steps + 1):
            # Inject any scheduled environmental shift at this step
            for s_spec in shifts:
                if s_spec.onset_step == step_idx:
                    self.env.inject_shift(s_spec)

            # Apply any scheduled external intervention for this step
            self.env.clear_interventions()
            step_interventions = interv_schedule.get(step_idx, [])
            for iv in step_interventions:
                self.env.apply_intervention(iv)

            # Stage: Adaptive Planner -> Action Selection
            plan_res = active_planner.plan(
                state=state,
                interventions=step_interventions if not use_baseline else None,
                exogenous_persistence=exogenous_persistence,
            )
            env_action: Any = (
                int(round(plan_res.action[0]))
                if self.is_discrete
                else np.asarray(plan_res.action, dtype=np.float32)
            )

            # Stage: Environment step -> Outcome Evaluation
            next_obs, reward, terminated, truncated, info = self.env.step(env_action)
            next_state = self.env.state_to_dict(next_obs)
            cost = float(info.get("cost", 0.0))
            viol = bool(info.get("safety_violated", False))
            rewards.append(float(reward))
            costs.append(cost)
            if viol:
                safety_violations += 1

            # Stage: Model Update (Surprise detection & surgical SCM update)
            upd = active_planner.observe_transition(
                state=state,
                action=np.asarray(plan_res.action, dtype=np.float64),
                next_state=next_state,
            )
            if upd is None:
                upd = ModelUpdateReport(
                    step=step_idx,
                    per_variable_surprise={},
                    cusum_statistics={},
                    details="Non-causal baseline step (no SCM surprise monitor).",
                )
            else:
                flagged_all.update(upd.flagged_variables)
                revised_all.update(upd.revised_nodes)

            # Stage: Counterfactual Evaluation (triggered on anomaly/shift or periodic audit)
            cf_res: Optional[CounterfactualResult] = None
            if (
                not use_baseline
                and run_counterfactual_audit
                and (upd.trigger_counterfactual or upd.trigger_replan or step_idx == n_steps)
            ):
                alt_interventions = [
                    InterventionSpec(
                        variable=name,
                        value=float(plan_res.trace.alternative_action[i]),
                        intervention_type="hard",
                        note="Contrastive runner-up plan action",
                    )
                    for i, name in enumerate(self.env.action_names)
                ]
                act_dict = {
                    name: float(plan_res.action[i]) for i, name in enumerate(self.env.action_names)
                }
                cf_res = self.cf_engine.evaluate_transition_counterfactual(
                    scm=self.scm,
                    observed_state=state,
                    actual_action=act_dict,
                    actual_next_state=next_state,
                    counterfactual_interventions=alt_interventions,
                    reward_fn=self.env.reward_and_cost,
                )

            records.append(
                StepRecord(
                    step=step_idx,
                    observation=dict(state),
                    action=list(plan_res.action),
                    next_observation=dict(next_state),
                    reward=float(reward),
                    cost=cost,
                    safety_violated=viol,
                    plan_result=plan_res,
                    update_report=upd,
                    counterfactual_check=cf_res,
                    active_interventions=list(step_interventions),
                    active_shifts=self.env.get_shifted_variables(),
                )
            )
            state = next_state
            if terminated or truncated:
                break

        gt_edges = self.env.get_ground_truth_graph()
        est_edges = self.scm.get_edges()
        shd = structural_hamming_distance(est_edges, gt_edges)
        ef1 = edge_f1_score(est_edges, gt_edges)
        loc_metrics = localization_f1(flagged_all, self.env.get_shifted_variables())

        return {
            "planner": "baseline_monolithic" if use_baseline else "causal_plan",
            "steps_executed": len(records),
            "total_return": float(np.sum(rewards)),
            "mean_step_reward": float(np.mean(rewards)) if rewards else 0.0,
            "cvar10_step_reward": cvar(rewards, alpha=0.10),
            "total_cost": float(np.sum(costs)),
            "safety_violations": safety_violations,
            "mean_planning_time_ms": float(np.mean([r.plan_result.planning_time_ms for r in records])),
            "shd_final": shd,
            "edge_f1": ef1,
            "shift_localization": loc_metrics,
            "revised_nodes": sorted(revised_all),
            "records": records,
        }
