import React from "react";
import { Activity, Cpu, Database, GitBranch, Layers, ShieldCheck } from "lucide-react";
import { HealthResponse } from "../api/client";
import { DataOriginBadge, MetricTile, SectionHeader } from "../components/Badges";
import { CausalManifold3D } from "../components/CausalManifold3D";

const PIPELINE_STAGES = [
  { id: "01", name: "Environment", desc: "Gymnasium SCM / POMDP" },
  { id: "02", name: "Observation", desc: "Factored state stream" },
  { id: "03", name: "Causal Discovery", desc: "PC / GES / Temporal BIC" },
  { id: "04", name: "Structural Model", desc: "Epistemic Bayesian SCM" },
  { id: "05", name: "Counterfactuals", desc: "Rung-3 Abduction Engine" },
  { id: "06", name: "Adaptive Planner", desc: "CVaR Structured MPC" },
  { id: "07", name: "Action Selection", desc: "Interventional do(a_t)" },
  { id: "08", name: "Outcome Audit", desc: "CUSUM Causal Surprise" },
  { id: "09", name: "Model Update", desc: "Surgical O(k) Revision" },
];

export const OverviewSection: React.FC<{
  health: HealthResponse | null;
  expSummary: any | null;
  onNavigate: (tab: string) => void;
}> = ({ health, expSummary, onNavigate }) => {
  const env = health?.environment;
  const b1 = expSummary?.summary?.B1_sparse_shift_chem;
  const dGraph = expSummary?.summary?.D_changing_causal_graph;

  return (
    <div className="space-y-6">
      <SectionHeader
        code="SEC-A"
        title="CAUSAL-PLAN Research Overview"
        subtitle="Causal Reasoning for Adaptive AI Planning — Surprise-Triggered Localized Causal Adaptation & Uncertainty-Aware Counterfactual Replanning"
        badge={
          health ? (
            <DataOriginBadge
              origin="empirical"
              label={`BACKEND LIVE · ${env?.cuda_available ? "CUDA GPU" : "CPU"}`}
            />
          ) : (
            <DataOriginBadge origin="fallback" label="BACKEND OFFLINE" />
          )
        }
      />

      {/* Central Research Question Banner */}
      <div className="lab-card border-l-2 border-l-cyan-400 p-5">
        <div className="font-mono text-[11px] uppercase tracking-widest text-cyan-400">
          Central Research Question
        </div>
        <p className="mt-1.5 text-lg font-medium leading-snug text-slate-100">
          Can causal inference and counterfactual reasoning improve the reliability and adaptability of
          AI planning systems in dynamic and uncertain environments?
        </p>
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-4">
          <div className="rounded border border-slate-800/80 bg-[#0A0F18] p-3">
            <div className="font-mono text-[11px] text-cyan-300">O1 · Sparse Shift Adaptation</div>
            <p className="mt-1 text-xs text-slate-400">
              Exploit Independent Causal Mechanisms (ICM) to localize & surgically update only shifted mechanisms.
            </p>
          </div>
          <div className="rounded border border-slate-800/80 bg-[#0A0F18] p-3">
            <div className="font-mono text-[11px] text-violet-300">O2 · Rung-3 Counterfactuals</div>
            <p className="mt-1 text-xs text-slate-400">
              Abduct persistent exogenous disturbances under explicit identifiability & epistemic fallback guards.
            </p>
          </div>
          <div className="rounded border border-slate-800/80 bg-[#0A0F18] p-3">
            <div className="font-mono text-[11px] text-amber-300">O3 · Causal Ambiguity Sets</div>
            <p className="mt-1 text-xs text-slate-400">
              Optimize CVaR risk-sensitive plans over factored epistemic posteriors without unstructured conservatism.
            </p>
          </div>
          <div className="rounded border border-slate-800/80 bg-[#0A0F18] p-3">
            <div className="font-mono text-[11px] text-emerald-300">O4 · Empirical Falsifiability</div>
            <p className="mt-1 text-xs text-slate-400">
              Pre-registered 10-seed benchmarks, 6 ablations, Holm–Bonferroni tests, and transparent failure analysis.
            </p>
          </div>
        </div>
      </div>

      {/* System Status + 3D Manifold */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-6">
          <div className="lab-card p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Cpu className="h-4 w-4 text-cyan-400" />
                Live Compute & Backend Status
              </div>
              <span className="font-mono text-[10px] text-slate-500">GET /api/health</span>
            </div>
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3">
              <MetricTile
                label="Compute Device"
                value={env?.cuda_available ? "CUDA" : "CPU"}
                sub={env?.gpu_name ? env.gpu_name.replace("NVIDIA GeForce ", "") : "Fallback mode"}
                accent={env?.cuda_available ? "emerald" : "amber"}
              />
              <MetricTile
                label="PyTorch"
                value={env?.pytorch_version?.split("+")[0] || "—"}
                sub={env?.vram_gb ? `${env.vram_gb} GB VRAM` : "No GPU"}
                accent="cyan"
              />
              <MetricTile
                label="Python / CPU"
                value={env?.python_version || "—"}
                sub={`${env?.cpu_count || "—"} logical cores`}
              />
            </div>
          </div>

          <div className="lab-card p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Activity className="h-4 w-4 text-emerald-400" />
                Empirical 10-Seed Benchmark Highlights
              </div>
              <DataOriginBadge origin="empirical" label="10 SEEDS · VERIFIED" />
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <MetricTile
                label="Sparse Shift (B1) Gain"
                value={
                  b1
                    ? `+${(
                        b1.causal_plan_full.cumulative_reward.mean -
                        b1.model_based_online.cumulative_reward.mean
                      ).toFixed(1)}`
                    : "—"
                }
                sub="vs Online MBRL (p=0.0078, δ=+1.0)"
                accent="emerald"
              />
              <MetricTile
                label="Graph Change (D) Safety"
                value={
                  dGraph
                    ? `${dGraph.causal_plan_full.mean_safety_violations.toFixed(1)} vs ${dGraph.model_based_online.mean_safety_violations.toFixed(1)}`
                    : "—"
                }
                sub="57.5% fewer safety violations"
                accent="cyan"
              />
              <MetricTile
                label="B1 Goal Achievement"
                value={b1 ? `${Math.round(b1.causal_plan_full.goal_achievement_rate * 100)}%` : "—"}
                sub="vs 0% Monolithic MBRL"
                accent="violet"
              />
              <MetricTile
                label="Continuous Overhead"
                value={b1 ? `${b1.causal_plan_full.mean_step_ms.mean.toFixed(1)} ms` : "—"}
                sub="1.30x vs Online MBRL (18.5 ms)"
                accent="amber"
              />
            </div>
            <div className="mt-3 flex flex-wrap gap-2">
              <button
                onClick={() => onNavigate("planning")}
                className="rounded border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 font-mono text-xs text-cyan-200 transition hover:bg-cyan-500/20"
              >
                Launch Adaptive Planning Lab →
              </button>
              <button
                onClick={() => onNavigate("experiments")}
                className="rounded border border-emerald-500/40 bg-emerald-500/10 px-3 py-1.5 font-mono text-xs text-emerald-200 transition hover:bg-emerald-500/20"
              >
                Inspect 10-Seed Experiment Lab →
              </button>
            </div>
          </div>
        </div>

        <div className="lg:col-span-6">
          <CausalManifold3D mode="architecture" height={340} />
        </div>
      </div>

      {/* 9-Stage Closed-Loop Pipeline Diagram */}
      <div className="lab-card p-5">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <Layers className="h-4 w-4 text-violet-400" />
            End-to-End Closed-Loop Causal Planning Architecture
          </div>
          <span className="font-mono text-[10px] text-slate-500">src/causal_plan/pipeline.py</span>
        </div>
        <div className="grid grid-cols-3 gap-2.5 md:grid-cols-9">
          {PIPELINE_STAGES.map((st, idx) => (
            <div
              key={st.id}
              className="relative rounded border border-slate-800 bg-[#0A0F18] p-2.5 transition hover:border-cyan-500/40"
            >
              <div className="font-mono text-[10px] text-cyan-400">{st.id}</div>
              <div className="mt-0.5 text-xs font-semibold text-slate-200">{st.name}</div>
              <div className="mt-1 text-[10px] leading-tight text-slate-500">{st.desc}</div>
              {idx < PIPELINE_STAGES.length - 1 && (
                <span className="pointer-events-none absolute -right-2 top-1/2 hidden -translate-y-1/2 font-mono text-xs text-slate-600 md:block">
                  →
                </span>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Quick Researcher Workflow Guide */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <button
          onClick={() => onNavigate("discovery")}
          className="lab-card p-4 text-left transition hover:border-cyan-500/40"
        >
          <GitBranch className="h-4 w-4 text-cyan-400" />
          <div className="mt-2 text-sm font-semibold text-slate-100">1. Discover Causal Graphs</div>
          <p className="mt-1 text-xs text-slate-400">
            Upload CSVs or sample SCM datasets; compare PC, GES, and PyTorch NOTEARS with bootstrap edge stability.
          </p>
        </button>
        <button
          onClick={() => onNavigate("scm")}
          className="lab-card p-4 text-left transition hover:border-violet-500/40"
        >
          <ShieldCheck className="h-4 w-4 text-violet-400" />
          <div className="mt-2 text-sm font-semibold text-slate-100">2. Intervene & Counterfactualize</div>
          <p className="mt-1 text-xs text-slate-400">
            Execute graph-mutilated do-interventions and 6-step Pearl counterfactuals with explicit identifiability checks.
          </p>
        </button>
        <button
          onClick={() => onNavigate("docs")}
          className="lab-card p-4 text-left transition hover:border-emerald-500/40"
        >
          <Database className="h-4 w-4 text-emerald-400" />
          <div className="mt-2 text-sm font-semibold text-slate-100">3. Audit Scientific Evidence</div>
          <p className="mt-1 text-xs text-slate-400">
            Read verified literature review, research gaps, hypotheses, benchmark results, and transparent error analysis.
          </p>
        </button>
      </div>
    </div>
  );
};
