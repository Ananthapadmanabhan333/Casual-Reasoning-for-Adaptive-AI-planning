"""Structural Causal Model (SCM) with DAG dependency tracking, conditioning, and interventions."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np

from causal_plan.causal_models.equations import (
    BayesianLinearEquation,
    DiscreteGumbelMaxEquation,
    NonlinearEnsembleEquation,
    StructuralEquation,
)
from causal_plan.types import InterventionSpec


class StructuralCausalModel:
    """Formal Structural Causal Model M = <U, V, F, P(U)> supporting static & temporal planning.

    Explicitly separates:
    - Exogenous variables ``U`` (root stochastic drivers / noise terms).
    - Endogenous variables ``V`` (nodes governed by structural equations ``f_i``).
    - Observational conditioning ``P(Y | X = x)`` (Rung 1 — unmutilated graph)
      from causal interventions ``P(Y | do(X = x))`` (Rung 2 — mutilated graph).
    - Localized per-node refitting and structural parent revision (for online adaptation).
    """

    def __init__(
        self,
        name: str = "scm",
        is_temporal: bool = False,
        state_names: Optional[List[str]] = None,
        action_names: Optional[List[str]] = None,
    ) -> None:
        self.name = name
        self.is_temporal = is_temporal
        self.state_names = list(state_names or [])
        self.action_names = list(action_names or [])
        self.graph = nx.DiGraph()
        self.equations: Dict[str, StructuralEquation] = {}
        self.exogenous_vars: Dict[str, Tuple[float, float]] = {}  # name -> (mean, std)
        self.endogenous_vars: Set[str] = set()
        self.edge_confidences: Dict[Tuple[str, str], float] = {}

    def add_exogenous(self, name: str, mean: float = 0.0, std: float = 1.0) -> None:
        """Register an exogenous root variable U ~ N(mean, std^2)."""
        self.exogenous_vars[name] = (float(mean), float(max(std, 1e-6)))
        if name not in self.graph:
            self.graph.add_node(name, kind="exogenous")

    def add_endogenous(
        self,
        name: str,
        equation: StructuralEquation,
        edge_confidences: Optional[Dict[str, float]] = None,
    ) -> None:
        """Register an endogenous node with its structural equation and causal parents."""
        self.endogenous_vars.add(name)
        self.equations[name] = equation
        target_node = f"{name}_next" if self.is_temporal else name
        self.graph.add_node(target_node, kind="endogenous")
        for p in equation.parents:
            if p not in self.graph:
                kind = "action" if p in self.action_names else "state_prev" if self.is_temporal else "endogenous"
                self.graph.add_node(p, kind=kind)
            self.graph.add_edge(p, target_node)
            conf = (edge_confidences or {}).get(p, 1.0)
            self.edge_confidences[(p, name)] = float(conf)

        if not self.is_temporal and not nx.is_directed_acyclic_graph(self.graph):
            self.graph.remove_node(target_node)
            self.endogenous_vars.discard(name)
            del self.equations[name]
            raise ValueError(f"Adding endogenous node '{name}' with parents {equation.parents} created a cycle.")

    # ------------------------------------------------------------------
    # Causal Dependency Tracking
    # ------------------------------------------------------------------
    def _node_key(self, var: str) -> str:
        return f"{var}_next" if (self.is_temporal and f"{var}_next" in self.graph) else var

    def parents(self, var: str) -> List[str]:
        if var in self.equations:
            return list(self.equations[var].parents)
        return list(self.graph.predecessors(self._node_key(var)))

    def children(self, var: str) -> List[str]:
        return list(self.graph.successors(var))

    def ancestors(self, var: str) -> Set[str]:
        return set(nx.ancestors(self.graph, self._node_key(var)))

    def descendants(self, var: str) -> Set[str]:
        return set(nx.descendants(self.graph, var))

    def markov_blanket(self, var: str) -> Set[str]:
        node = self._node_key(var)
        pa = set(self.graph.predecessors(node))
        ch = set(self.graph.successors(node))
        spouses: Set[str] = set()
        for c in ch:
            spouses.update(self.graph.predecessors(c))
        spouses.discard(node)
        return pa | ch | spouses

    def is_d_separated(self, x: Set[str], y: Set[str], z: Set[str]) -> bool:
        return bool(nx.is_d_separator(self.graph, x, y, z))

    def topological_order(self) -> List[str]:
        return list(nx.topological_sort(self.graph))

    def get_edges(self) -> List[Tuple[str, str]]:
        if self.is_temporal:
            return [(p, target) for target, eq in self.equations.items() for p in eq.parents]
        return list(self.graph.edges())

    # ------------------------------------------------------------------
    # Static SCM: Observational Sampling, Conditioning (Rung 1), Intervention (Rung 2)
    # ------------------------------------------------------------------
    def sample_exogenous(self, rng: np.random.Generator) -> Dict[str, float]:
        return {
            name: float(rng.normal(mean, std))
            for name, (mean, std) in self.exogenous_vars.items()
        }

    def evaluate_static(
        self,
        exogenous: Optional[Dict[str, float]] = None,
        interventions: Optional[List[InterventionSpec]] = None,
        rng: Optional[np.random.Generator] = None,
        member_idx: Optional[int] = None,
    ) -> Dict[str, float]:
        """Forward-evaluate a static (non-temporal) SCM under optional interventions."""
        if self.is_temporal:
            raise RuntimeError("Use predict_next_state() for temporal transition SCMs.")
        gen = rng or np.random.default_rng()
        imap = {spec.variable: spec for spec in (interventions or [])}
        values: Dict[str, float] = {}

        # Populate exogenous nodes
        exog_in = exogenous or {}
        for name, (mean, std) in self.exogenous_vars.items():
            values[name] = float(exog_in[name]) if name in exog_in else float(gen.normal(mean, std))

        for node in self.topological_order():
            if node in self.exogenous_vars and node not in self.equations:
                if node in imap and imap[node].intervention_type == "hard":
                    values[node] = float(imap[node].value)
                continue
            if node not in self.equations:
                continue

            spec = imap.get(node)
            if spec is not None and spec.intervention_type == "hard":
                # Graph mutilation: sever incoming causal arrows and clamp node
                values[node] = float(spec.value)
                continue

            u_key = f"u_{node}"
            u_val = exog_in.get(u_key)
            val = self.equations[node].evaluate(
                values, exogenous=u_val, rng=gen if u_val is None else None, member_idx=member_idx
            )
            if spec is not None:
                if spec.intervention_type == "soft_shift":
                    val += float(spec.value)
                elif spec.intervention_type == "scale":
                    val *= float(spec.value)
            values[node] = float(val)

        return values

    def sample_observational(
        self, n_samples: int = 1000, seed: int = 42
    ) -> Dict[str, np.ndarray]:
        """Draw samples from the unmutilated joint distribution P(V)."""
        rng = np.random.default_rng(seed)
        rows = [self.evaluate_static(rng=rng) for _ in range(n_samples)]
        keys = list(rows[0].keys())
        return {k: np.array([r[k] for r in rows], dtype=np.float64) for k in keys}

    def condition_observational(
        self,
        evidence: Dict[str, float],
        target: str,
        n_samples: int = 4000,
        bandwidth: float = 0.25,
        seed: int = 42,
    ) -> Tuple[float, float]:
        """Estimate observational conditional E[target | evidence] and std (Rung 1).

        Crucially preserves confounding / backdoor associations, unlike ``intervene()``.
        """
        samples = self.sample_observational(n_samples=n_samples, seed=seed)
        log_w = np.zeros(n_samples, dtype=np.float64)
        for var, val in evidence.items():
            diff = (samples[var] - val) / max(bandwidth, 1e-4)
            log_w += -0.5 * (diff**2)
        log_w -= np.max(log_w)
        weights = np.exp(log_w)
        weights /= np.sum(weights)
        y = samples[target]
        mean = float(np.sum(weights * y))
        var = float(np.sum(weights * (y - mean) ** 2))
        return mean, float(np.sqrt(max(var, 1e-12)))

    def sample_interventional(
        self,
        interventions: List[InterventionSpec],
        n_samples: int = 1000,
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        """Draw samples from the mutilated interventional distribution P(V | do(X=x))."""
        rng = np.random.default_rng(seed)
        rows = [self.evaluate_static(interventions=interventions, rng=rng) for _ in range(n_samples)]
        keys = list(rows[0].keys())
        return {k: np.array([r[k] for r in rows], dtype=np.float64) for k in keys}

    # ------------------------------------------------------------------
    # Temporal Transition SCM: Prediction, Uncertainty & Surgical Node Updating
    # ------------------------------------------------------------------
    def _make_transition_context(
        self,
        state: Dict[str, float],
        action: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, InterventionSpec]]:
        ctx = {**state, **action}
        imap = {spec.variable: spec for spec in (interventions or [])}
        # Apply action-level interventions immediately into context
        for a_name in self.action_names:
            if a_name in imap:
                spec = imap[a_name]
                if spec.intervention_type == "hard":
                    ctx[a_name] = float(spec.value)
                elif spec.intervention_type == "soft_shift":
                    ctx[a_name] = float(ctx[a_name] + spec.value)
                elif spec.intervention_type == "scale":
                    ctx[a_name] = float(ctx[a_name] * spec.value)
        return ctx, imap

    def predict_next_distribution(
        self,
        state: Dict[str, float],
        action: Dict[str, float],
        interventions: Optional[List[InterventionSpec]] = None,
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """Predict next-state ``(mean, aleatoric_std, epistemic_std)`` per variable."""
        ctx, imap = self._make_transition_context(state, action, interventions)
        means: Dict[str, float] = {}
        ales: Dict[str, float] = {}
        epis: Dict[str, float] = {}
        for var in self.state_names:
            spec = imap.get(var)
            if spec is not None and spec.intervention_type == "hard":
                means[var], ales[var], epis[var] = float(spec.value), 0.0, 0.0
                continue
            m, ale, epi = self.equations[var].predict_single(ctx)
            if spec is not None:
                if spec.intervention_type == "soft_shift":
                    m += float(spec.value)
                elif spec.intervention_type == "scale":
                    m *= float(spec.value)
            means[var], ales[var], epis[var] = m, ale, epi
        return means, ales, epis

    def predict_next_state(
        self,
        state: Dict[str, float],
        action: Dict[str, float],
        exogenous: Optional[Dict[str, float]] = None,
        interventions: Optional[List[InterventionSpec]] = None,
        member_idx: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Dict[str, float]:
        """Predict a single next state under posterior member, exogenous noise, and interventions."""
        ctx, imap = self._make_transition_context(state, action, interventions)
        exog = exogenous or {}
        nxt: Dict[str, float] = {}
        for var in self.state_names:
            spec = imap.get(var)
            if spec is not None and spec.intervention_type == "hard":
                nxt[var] = float(spec.value)
                continue
            u_val = exog.get(f"u_{var}")
            val = self.equations[var].evaluate(
                ctx, exogenous=u_val, rng=rng if u_val is None else None, member_idx=member_idx
            )
            if spec is not None:
                if spec.intervention_type == "soft_shift":
                    val += float(spec.value)
                elif spec.intervention_type == "scale":
                    val *= float(spec.value)
            nxt[var] = float(np.clip(val, -9.5, 9.5))
        return nxt

    def refit_node(
        self,
        target: str,
        transitions_ctx: List[Dict[str, float]],
        transitions_next: List[Dict[str, float]],
        new_parents: Optional[List[str]] = None,
        equation_type: str = "bayesian_linear",
        prefer_gpu: bool = True,
        cardinalities: Optional[Dict[str, int]] = None,
    ) -> None:
        """Surgically refit a single structural mechanism (and optionally revise its parents).

        Invariant mechanisms j != target are untouched (ICM principle).
        """
        old_eq = self.equations.get(target)
        parents = list(new_parents) if new_parents is not None else (list(old_eq.parents) if old_eq else [])

        if new_parents is not None:
            target_node = f"{target}_next" if self.is_temporal else target
            if target_node in self.graph:
                for old_p in list(self.graph.predecessors(target_node)):
                    self.graph.remove_edge(old_p, target_node)
                    self.edge_confidences.pop((old_p, target), None)
            else:
                self.graph.add_node(target_node, kind="endogenous")
            for p in parents:
                if p not in self.graph:
                    self.graph.add_node(p, kind="state_prev")
                self.graph.add_edge(p, target_node)
                self.edge_confidences[(p, target)] = 1.0

        if equation_type == "discrete_gumbel":
            card = (cardinalities or {}).get(target, 2)
            eq: StructuralEquation = DiscreteGumbelMaxEquation(target=target, parents=parents, cardinality=card)
        elif equation_type == "nonlinear_mlp":
            eq = NonlinearEnsembleEquation(target=target, parents=parents, prefer_gpu=prefer_gpu)
        else:
            eq = BayesianLinearEquation(target=target, parents=parents)

        X = (
            np.array([[ctx[p] for p in parents] for ctx in transitions_ctx], dtype=np.float64)
            if parents
            else np.zeros((len(transitions_ctx), 0), dtype=np.float64)
        )
        y = np.array([nxt[target] for nxt in transitions_next], dtype=np.float64)
        eq.fit(X, y)
        self.equations[target] = eq
        self.endogenous_vars.add(target)

    @classmethod
    def from_temporal_data(
        cls,
        state_names: List[str],
        action_names: List[str],
        parents_map: Dict[str, List[str]],
        transitions_ctx: List[Dict[str, float]],
        transitions_next: List[Dict[str, float]],
        equation_type: str = "bayesian_linear",
        edge_confidences: Optional[Dict[Tuple[str, str], float]] = None,
        prefer_gpu: bool = True,
        cardinalities: Optional[Dict[str, int]] = None,
    ) -> "StructuralCausalModel":
        """Build and fit a factored temporal transition SCM from observed transitions."""
        scm = cls(
            name="temporal_scm",
            is_temporal=True,
            state_names=state_names,
            action_names=action_names,
        )
        for var in state_names:
            parents = list(parents_map.get(var, []))
            scm.refit_node(
                target=var,
                transitions_ctx=transitions_ctx,
                transitions_next=transitions_next,
                new_parents=parents,
                equation_type=equation_type,
                prefer_gpu=prefer_gpu,
                cardinalities=cardinalities,
            )
            if edge_confidences:
                for p in parents:
                    if (p, var) in edge_confidences:
                        scm.edge_confidences[(p, var)] = edge_confidences[(p, var)]
        return scm
