/* Typed FastAPI client for the CAUSAL-PLAN Research Platform */

const API_BASE = import.meta.env.VITE_API_BASE || "";

export interface HealthResponse {
  status: string;
  api_version: string;
  environment: {
    os: string;
    python_version: string;
    cpu_count: number;
    pytorch_version: string;
    cuda_available: boolean;
    cuda_runtime_version: string | null;
    gpu_name: string | null;
    vram_gb: number;
    active_device: string;
    storage_free_gb: number;
    storage_total_gb: number;
  };
  artifacts_available: Record<string, boolean>;
  docs_count: number;
}

export interface DiscoveryEdge {
  source: string;
  target: string;
  weight: number;
  confidence: number;
  edge_type: "directed" | "undirected" | "bidirected";
}

export interface DiscoveryReport {
  method: string;
  nodes: string[];
  edges: DiscoveryEdge[];
  adjacency_matrix: number[][];
  stability_matrix: number[][] | null;
  missing_data_strategy: string;
  missing_fraction: number;
  assumptions: string[];
  warnings: string[];
  provenance_statement: string;
}

export interface DiscoveryRunResponse {
  data_origin: string;
  dataset: string;
  n_samples: number;
  runtime_ms: number;
  report: DiscoveryReport;
  true_edges: [string, string][] | null;
  ground_truth_metrics: {
    shd: number;
    precision: number;
    recall: number;
    f1: number;
  } | null;
}

export interface LinearEquationSpec {
  target: string;
  parents: Record<string, number>;
  intercept: number;
  noise_std: number;
}

export interface ScmPreset {
  id: string;
  name: string;
  description: string;
  default_intervention: { variable: string; value: number; target: string };
  equations: LinearEquationSpec[];
}

export interface ScmInspectResponse {
  data_origin: string;
  topological_order: string[];
  nodes: {
    name: string;
    parents: string[];
    children: string[];
    ancestors: string[];
    descendants: string[];
    markov_blanket: string[];
    obs_mean: number;
    obs_std: number;
    equation_str: string;
  }[];
  edges: { source: string; target: string; weight: number }[];
}

export interface InterventionResponse {
  data_origin: string;
  variable: string;
  value: number;
  intervention_type: string;
  target: string;
  observational_mean: number;
  observational_std: number;
  interventional_mean: number;
  interventional_std: number;
  confounding_divergence: number;
  ate: {
    ate: number;
    standard_error: number;
    mean_treated: number;
    mean_control: number;
  };
  mutilated_edges: [string, string][];
  node_effects: { node: string; obs_mean: number; int_mean: number; delta: number }[];
  obs_histogram: { bin_center: number; density: number }[];
  int_histogram: { bin_center: number; density: number }[];
}

export interface CounterfactualResult {
  observed_context: Record<string, number>;
  actual_action: Record<string, number>;
  actual_outcome: Record<string, number>;
  abducted_exogenous: Record<string, number>;
  abduction_uncertainty: Record<string, number>;
  counterfactual_interventions: { variable: string; value: number; intervention_type: string }[];
  counterfactual_outcome: Record<string, number>;
  counterfactual_std: Record<string, number>;
  outcome_delta: Record<string, number>;
  counterfactual_reward_actual: number | null;
  counterfactual_reward_alt: number | null;
  reward_improvement: number | null;
  identifiability_status: "identifiable" | "partially_identifiable" | "non_identifiable_fallback";
  assumptions: string[];
  warnings: string[];
}

export interface PlanningStepRecord {
  step: number;
  observation: Record<string, number>;
  action: number[];
  next_observation: Record<string, number>;
  reward: number;
  cost: number;
  safety_violated: boolean;
  planning_time_ms: number;
  expected_return: number;
  cvar_return: number;
  blame_hypothesis: string;
  flagged_variables: string[];
  revised_nodes: string[];
  graph_changed: boolean;
  cusum_statistics: Record<string, number>;
  per_variable_surprise: Record<string, number>;
  trace: {
    chosen_action: number[];
    alternative_action: number[];
    expected_return_chosen: number;
    expected_return_alt: number;
    cvar_return_chosen: number;
    planning_mode: string;
    causal_pathway_attributions: Record<string, number>;
    active_shift_attributions: Record<string, number>;
    explanation_summary: string;
  };
  counterfactual_check: CounterfactualResult | null;
  active_shifts: string[];
}

export interface SerializedEpisode {
  planner: string;
  steps_executed: number;
  total_return: number;
  mean_step_reward: number;
  cvar10_step_reward: number;
  total_cost: number;
  safety_violations: number;
  mean_planning_time_ms: number;
  shd_final: number;
  edge_f1: { precision: number; recall: number; f1: number };
  shift_localization: { precision: number; recall: number; f1: number };
  revised_nodes: string[];
  trajectory: PlanningStepRecord[];
}

export interface PlanningRunResponse {
  data_origin: string;
  environment: string;
  state_names: string[];
  action_names: string[];
  discovered_edge_count: number;
  initial_edges: [string, string][];
  final_edges: [string, string][];
  ground_truth_edges: [string, string][];
  causal_run: SerializedEpisode;
  baseline_run: SerializedEpisode | null;
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      // ignore parse failure
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => apiFetch<HealthResponse>("/api/health"),
  discoveryPresets: () => apiFetch<any[]>("/api/discovery/presets"),
  runDiscovery: (payload: Record<string, unknown>) =>
    apiFetch<DiscoveryRunResponse>("/api/discovery/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  scmPresets: () => apiFetch<ScmPreset[]>("/api/scm/presets"),
  inspectScm: (equations: LinearEquationSpec[]) =>
    apiFetch<ScmInspectResponse>("/api/scm/inspect", {
      method: "POST",
      body: JSON.stringify({ equations, n_samples: 800, seed: 42 }),
    }),
  interveneScm: (payload: {
    equations: LinearEquationSpec[];
    variable: string;
    value: number;
    target: string;
    intervention_type: "hard" | "soft_shift" | "scale";
    n_samples?: number;
  }) =>
    apiFetch<InterventionResponse>("/api/scm/intervene", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  counterfactualPresets: () => apiFetch<any[]>("/api/counterfactual/presets"),
  runStaticCounterfactual: (payload: Record<string, unknown>) =>
    apiFetch<CounterfactualResult>("/counterfactual", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runEnvCounterfactual: (payload: Record<string, unknown>) =>
    apiFetch<any>("/api/counterfactual/environment", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runPlanning: (payload: Record<string, unknown>) =>
    apiFetch<PlanningRunResponse>("/api/planning/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  experimentsSummary: () => apiFetch<any>("/api/experiments/summary"),
  experimentsAblations: () => apiFetch<any>("/api/experiments/ablations"),
  experimentsDiscovery: () => apiFetch<any>("/api/experiments/discovery"),
  experimentsSensitivity: () => apiFetch<any>("/api/experiments/sensitivity"),
  experimentsManifest: () => apiFetch<any>("/api/experiments/manifest"),
  experimentsHistory: () => apiFetch<{ data_origin: string; runs: any[] }>("/api/experiments/history"),
  clearHistory: () => apiFetch<{ status: string }>("/api/experiments/history", { method: "DELETE" }),
  listDocs: () => apiFetch<{ documents: { slug: string; filename: string; title: string; bytes: number }[] }>("/api/docs"),
  getDoc: (slug: string) => apiFetch<{ slug: string; filename: string; content: string }>(`/api/docs/${slug}`),
};
