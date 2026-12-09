"""DoWhy (and optional EconML) bridge for formal graphical identification & ATE cross-checking."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd


def estimate_effect_dowhy(
    data: pd.DataFrame,
    edges: List[Tuple[str, str]],
    treatment: str,
    outcome: str,
    method_name: str = "backdoor.linear_regression",
) -> Dict[str, Any]:
    """Use DoWhy's formal graphical identification & estimation pipeline on an SCM graph."""
    try:
        from dowhy import CausalModel
    except ImportError as exc:
        return {
            "available": False,
            "error": f"dowhy not installed: {exc}",
        }

    dot_edges = "; ".join(f'"{u}" -> "{v}"' for u, v in edges)
    gml_graph = f"digraph {{ {dot_edges}; }}"
    model = CausalModel(
        data=data,
        treatment=treatment,
        outcome=outcome,
        graph=gml_graph,
    )
    identified = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(identified, method_name=method_name)
    return {
        "available": True,
        "treatment": treatment,
        "outcome": outcome,
        "estimand": str(identified.estimands),
        "estimated_ate": float(estimate.value),
        "method": method_name,
    }
