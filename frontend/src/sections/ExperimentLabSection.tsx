import React, { useEffect, useState } from "react";
import { RefreshCw, Trash2 } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api/client";
import { DataOriginBadge, SectionHeader } from "../components/Badges";

export const ExperimentLabSection: React.FC = () => {
  const [subTab, setSubTab] = useState<"benchmarks" | "ablations" | "discovery" | "history">("benchmarks");
  const [summary, setSummary] = useState<any | null>(null);
  const [ablations, setAblations] = useState<any | null>(null);
  const [discData, setDiscData] = useState<any | null>(null);
  const [sensData, setSensData] = useState<any | null>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [selectedScenario, setSelectedScenario] = useState<string>("B1_sparse_shift_chem");
  const [selectedAblScenario, setSelectedAblScenario] = useState<string>("B1_sparse_shift_chem");
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    setError(null);
    try {
      const [s, a, d, se, h] = await Promise.all([
        api.experimentsSummary(),
        api.experimentsAblations(),
        api.experimentsDiscovery(),
        api.experimentsSensitivity(),
        api.experimentsHistory(),
      ]);
      setSummary(s);
      setAblations(a);
      setDiscData(d);
      setSensData(se);
      setHistory(h.runs || []);
    } catch (e: any) {
      setError(e?.message || "Failed to load empirical artifacts from backend.");
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const benchChartData = summary?.summary?.[selectedScenario]
    ? Object.entries(summary.summary[selectedScenario]).map(([sys, m]: [string, any]) => ({
        system: sys,
        reward: Number(m.cumulative_reward.mean.toFixed(2)),
        cvar10: Number(m.cvar10_reward.mean.toFixed(2)),
        violations: Number(m.mean_safety_violations.toFixed(2)),
        latency_ms: Number(m.mean_step_ms.mean.toFixed(1)),
        mem_kb: Math.round(m.peak_memory_kb.mean),
        ci: `[${m.cumulative_reward.ci_low.toFixed(1)}, ${m.cumulative_reward.ci_high.toFixed(1)}]`,
      }))
    : [];

  const benchStats = (summary?.statistical_comparisons || []).filter(
    (c: any) => c.scenario_id === selectedScenario
  );

  const ablChartData = ablations?.summary?.[selectedAblScenario]
    ? (() => {
        const fullMean = ablations.summary[selectedAblScenario].causal_plan_full.cumulative_reward.mean;
        return Object.entries(ablations.summary[selectedAblScenario])
          .filter(([k]) => k !== "causal_plan_full")
          .map(([sys, m]: [string, any]) => ({
            ablation: sys.replace("abl_", "-"),
            delta_vs_full: Number((m.cumulative_reward.mean - fullMean).toFixed(2)),
            mean_reward: Number(m.cumulative_reward.mean.toFixed(2)),
            violations: Number(m.mean_safety_violations.toFixed(2)),
            latency_ms: Number(m.mean_step_ms.mean.toFixed(1)),
          }));
      })()
    : [];

  // Aggregate discovery benchmark means per (dataset, method)
  const discSummaryRows = discData?.discovery
    ? ["linear_er_d6", "nonlinear_anm_d5", "asia_8node_discrete"].map((ds) => {
        const avg = (method: string, field: string) => {
          const rows = discData.discovery.filter((r: any) => r.dataset === ds && r.method === method);
          return rows.length
            ? Number((rows.reduce((acc: number, r: any) => acc + r[field], 0) / rows.length).toFixed(3))
            : 0;
        };
        return {
          dataset: ds,
          PC_F1: avg("pc", "directed_f1"),
          GES_F1: avg("ges", "directed_f1"),
          NOTEARS_F1: avg("notears", "directed_f1"),
          PC_SHD: avg("pc", "shd"),
          GES_SHD: avg("ges", "shd"),
          NOTEARS_SHD: avg("notears", "shd"),
        };
      })
    : [];

  // Aggregate sparsity sensitivity sweep
  const sparsityChart = sensData?.rows
    ? [0.0, 0.1667, 0.3333, 0.6667].map((val) => {
        const match = (sys: string) =>
          sensData.rows.filter(
            (r: any) =>
              r.sweep === "sparsity" &&
              r.system_id === sys &&
              Math.abs(r.param_value - val) < 0.03
          );
        const meanOf = (rows: any[]) =>
          rows.length ? Number((rows.reduce((a, r) => a + r.cumulative_reward, 0) / rows.length).toFixed(2)) : 0;
        return {
          sparsity: `${Math.round(val * 100)}%`,
          causal_plan: meanOf(match("causal_plan_full")),
          model_based_online: meanOf(match("model_based_online")),
        };
      })
    : [];

  return (
    <div className="space-y-6">
      <SectionHeader
        code="SEC-F"
        title="Experiment Laboratory"
        subtitle="Inspect pre-registered 10-seed empirical benchmarks (Scenarios A–G), 6-component ablations, discovery/sparsity sweeps, and live interactive experiment history."
        badge={
          subTab === "history" ? (
            <DataOriginBadge origin="simulated" label="INTERACTIVE RUN HISTORY" />
          ) : (
            <DataOriginBadge origin="empirical" label="EMPIRICAL 10-SEED BENCHMARK (results/)" />
          )
        }
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap gap-2">
          {(
            [
              ["benchmarks", "5-System Benchmarks (A–G)"],
              ["ablations", "6-Component Ablations"],
              ["discovery", "Discovery & Sparsity Sweeps"],
              ["history", `Interactive History (${history.length})`],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setSubTab(id)}
              className={`rounded border px-3 py-1.5 font-mono text-xs transition ${
                subTab === id
                  ? "border-emerald-400 bg-emerald-500/15 text-emerald-200"
                  : "border-slate-800 bg-[#0D121C] text-slate-400 hover:border-slate-700"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <button
          onClick={loadAll}
          className="flex items-center gap-1.5 rounded border border-slate-700 bg-[#0D121C] px-3 py-1.5 font-mono text-xs text-slate-300 hover:border-slate-500"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Reload Artifacts
        </button>
      </div>

      {error && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* SUBTAB 1: 5-System Benchmarks */}
      {subTab === "benchmarks" && summary && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center gap-3">
            <label className="font-mono text-xs text-slate-400">Scenario:</label>
            <select
              value={selectedScenario}
              onChange={(e) => setSelectedScenario(e.target.value)}
              className="rounded border border-slate-700 bg-[#0D121C] px-3 py-1.5 font-mono text-xs text-slate-100"
            >
              {(summary.scenarios || []).map((sc: string) => (
                <option key={sc} value={sc}>
                  {sc}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="lab-card p-4 lg:col-span-6">
              <div className="mb-2 font-mono text-xs font-semibold text-slate-200">
                Mean Cumulative Reward Across 10 Paired Seeds ({selectedScenario})
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={benchChartData} layout="vertical" margin={{ left: 30 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis type="number" stroke="#64748B" tick={{ fontSize: 10 }} />
                    <YAxis type="category" dataKey="system" stroke="#94A3B8" tick={{ fontSize: 10 }} width={125} />
                    <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                    <Bar dataKey="reward" fill="#22D3EE" radius={[0, 3, 3, 0]} name="Mean Reward" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lab-card overflow-hidden lg:col-span-6">
              <div className="border-b border-slate-800 bg-[#0A0F18] px-4 py-2 font-mono text-xs font-semibold text-slate-200">
                Wilcoxon Signed-Rank + Holm–Bonferroni Tests (CAUSAL-PLAN vs Baselines)
              </div>
              <table className="w-full text-left font-mono text-xs">
                <thead className="bg-[#0D121C] text-[10px] uppercase text-slate-500">
                  <tr>
                    <th className="px-3 py-2">Baseline</th>
                    <th className="px-3 py-2">Mean Δ</th>
                    <th className="px-3 py-2">p_Holm</th>
                    <th className="px-3 py-2">Cliff's δ</th>
                    <th className="px-3 py-2">Sig (0.05)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {benchStats.map((c: any, idx: number) => (
                    <tr key={idx} className="hover:bg-slate-900/50">
                      <td className="px-3 py-2 text-slate-200">{c.compared_to}</td>
                      <td className={`px-3 py-2 ${c.mean_diff >= 0 ? "text-emerald-300" : "text-rose-300"}`}>
                        {c.mean_diff >= 0 ? "+" : ""}
                        {c.mean_diff.toFixed(2)}
                      </td>
                      <td className="px-3 py-2 text-slate-300">{c.p_holm.toFixed(4)}</td>
                      <td className="px-3 py-2 text-cyan-300">
                        {c.cliffs_delta >= 0 ? "+" : ""}
                        {c.cliffs_delta.toFixed(2)} ({c.effect_magnitude})
                      </td>
                      <td className="px-3 py-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] ${
                            c.significant_005
                              ? "bg-emerald-500/20 text-emerald-300"
                              : "bg-slate-800 text-slate-400"
                          }`}
                        >
                          {c.significant_005 ? "SIGNIFICANT" : "n.s."}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="lab-card overflow-x-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead className="bg-[#0A0F18] text-[10px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">System</th>
                  <th className="px-4 py-2.5">Mean Reward [95% CI]</th>
                  <th className="px-4 py-2.5">CVaR10</th>
                  <th className="px-4 py-2.5">Safety Viol.</th>
                  <th className="px-4 py-2.5">Latency (ms/step)</th>
                  <th className="px-4 py-2.5">Peak Mem (KB)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {benchChartData.map((row) => (
                  <tr key={row.system} className={row.system === "causal_plan_full" ? "bg-cyan-950/20" : ""}>
                    <td className="px-4 py-2 font-semibold text-cyan-300">{row.system}</td>
                    <td className="px-4 py-2 text-slate-100">
                      {row.reward.toFixed(2)} <span className="text-slate-500">{row.ci}</span>
                    </td>
                    <td className="px-4 py-2 text-slate-300">{row.cvar10.toFixed(2)}</td>
                    <td className="px-4 py-2 text-slate-300">{row.violations.toFixed(1)}</td>
                    <td className="px-4 py-2 text-amber-300">{row.latency_ms.toFixed(1)}</td>
                    <td className="px-4 py-2 text-slate-400">{row.mem_kb}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SUBTAB 2: 6-Component Ablations */}
      {subTab === "ablations" && ablations && (
        <div className="space-y-4">
          <div className="flex items-center gap-3">
            <label className="font-mono text-xs text-slate-400">Ablation Scenario:</label>
            <select
              value={selectedAblScenario}
              onChange={(e) => setSelectedAblScenario(e.target.value)}
              className="rounded border border-slate-700 bg-[#0D121C] px-3 py-1.5 font-mono text-xs text-slate-100"
            >
              {(ablations.scenarios || []).map((sc: string) => (
                <option key={sc} value={sc}>
                  {sc}
                </option>
              ))}
            </select>
          </div>

          <div className="lab-card p-4">
            <div className="mb-2 font-mono text-xs font-semibold text-slate-200">
              Reward Drop When Removing Each Individual Component (Ablated − Full CAUSAL-PLAN; Negative = Component Helps)
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ablChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="ablation" stroke="#94A3B8" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#64748B" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                  <Bar dataKey="delta_vs_full" fill="#FB7185" radius={[3, 3, 0, 0]} name="Δ Reward vs Full" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* SUBTAB 3: Discovery & Sparsity Sensitivity */}
      {subTab === "discovery" && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="lab-card p-4">
            <div className="mb-2 font-mono text-xs font-semibold text-slate-200">
              Causal Discovery Directed F1 Across 10 Seeds (PC vs GES vs Standardized NOTEARS)
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={discSummaryRows}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="dataset" stroke="#94A3B8" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 1]} stroke="#64748B" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="PC_F1" fill="#22D3EE" name="PC Dir-F1" />
                  <Bar dataKey="GES_F1" fill="#34D399" name="GES Dir-F1" />
                  <Bar dataKey="NOTEARS_F1" fill="#FB7185" name="NOTEARS Dir-F1" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="lab-card p-4">
            <div className="mb-2 font-mono text-xs font-semibold text-slate-200">
              Sensitivity to Shift Sparsity k/d (6 Seeds: CAUSAL-PLAN vs Monolithic Online MBRL)
            </div>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sparsityChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                  <XAxis dataKey="sparsity" stroke="#94A3B8" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#64748B" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="causal_plan" stroke="#22D3EE" strokeWidth={2.5} name="CAUSAL-PLAN" />
                  <Line type="monotone" dataKey="model_based_online" stroke="#F59E0B" strokeWidth={2} strokeDasharray="5 3" name="Online MBRL" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}

      {/* SUBTAB 4: Interactive Session History */}
      {subTab === "history" && (
        <div className="lab-card overflow-hidden">
          <div className="flex items-center justify-between border-b border-slate-800 bg-[#0A0F18] px-4 py-2.5">
            <span className="font-mono text-xs font-semibold text-slate-200">
              Persisted Interactive Platform Runs (results/platform_history.json)
            </span>
            <button
              onClick={async () => {
                await api.clearHistory();
                setHistory([]);
              }}
              className="flex items-center gap-1 font-mono text-[11px] text-rose-400 hover:underline"
            >
              <Trash2 className="h-3 w-3" /> Clear History
            </button>
          </div>
          <div className="max-h-96 overflow-y-auto">
            <table className="w-full text-left font-mono text-xs">
              <thead className="bg-[#0D121C] text-[10px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2">UTC Timestamp</th>
                  <th className="px-4 py-2">Module</th>
                  <th className="px-4 py-2">Summary</th>
                  <th className="px-4 py-2">Metrics</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {history.map((h, i) => (
                  <tr key={i} className="hover:bg-slate-900/50">
                    <td className="px-4 py-2 text-slate-500">{String(h.timestamp || "").slice(0, 19).replace("T", " ")}</td>
                    <td className="px-4 py-2 text-cyan-300">{h.module}</td>
                    <td className="px-4 py-2 text-slate-200">{h.summary}</td>
                    <td className="px-4 py-2 text-slate-400">{JSON.stringify(h.metrics || {})}</td>
                  </tr>
                ))}
                {history.length === 0 && (
                  <tr>
                    <td colSpan={4} className="px-4 py-6 text-center text-slate-500">
                      No interactive platform runs recorded yet. Execute Discovery, Intervention, Counterfactual, or Planning labs to log runs here.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
