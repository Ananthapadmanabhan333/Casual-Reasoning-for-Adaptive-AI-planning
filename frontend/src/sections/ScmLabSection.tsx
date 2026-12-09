import React, { useEffect, useState } from "react";
import { Play, Scissors } from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  api,
  InterventionResponse,
  LinearEquationSpec,
  ScmInspectResponse,
  ScmPreset,
} from "../api/client";
import { DataOriginBadge, MetricTile, SectionHeader } from "../components/Badges";
import { CausalGraphView } from "../components/CausalGraphView";

export const ScmLabSection: React.FC = () => {
  const [presets, setPresets] = useState<ScmPreset[]>([]);
  const [activePresetId, setActivePresetId] = useState<string>("confounded_mediator");
  const [equations, setEquations] = useState<LinearEquationSpec[]>([]);
  const [inspectData, setInspectData] = useState<ScmInspectResponse | null>(null);
  const [ivVar, setIvVar] = useState<string>("T");
  const [ivTarget, setIvTarget] = useState<string>("Y");
  const [ivValue, setIvValue] = useState<number>(1.5);
  const [ivType, setIvType] = useState<"hard" | "soft_shift" | "scale">("hard");
  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [ivResult, setIvResult] = useState<InterventionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadPreset = async (preset: ScmPreset) => {
    setActivePresetId(preset.id);
    setEquations(preset.equations);
    setIvVar(preset.default_intervention.variable);
    setIvValue(preset.default_intervention.value);
    setIvTarget(preset.default_intervention.target);
    setSelectedNode(null);
    setLoading(true);
    setError(null);
    try {
      const [ins, iv] = await Promise.all([
        api.inspectScm(preset.equations),
        api.interveneScm({
          equations: preset.equations,
          variable: preset.default_intervention.variable,
          value: preset.default_intervention.value,
          target: preset.default_intervention.target,
          intervention_type: "hard",
        }),
      ]);
      setInspectData(ins);
      setIvResult(iv);
    } catch (e: any) {
      setError(e?.message || "SCM inspection failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    api
      .scmPresets()
      .then((list) => {
        setPresets(list);
        if (list.length > 0) loadPreset(list[0]);
      })
      .catch((e) => setError(e?.message));
  }, []);

  const runIntervention = async () => {
    if (!equations.length) return;
    setLoading(true);
    setError(null);
    try {
      const [ins, iv] = await Promise.all([
        api.inspectScm(equations),
        api.interveneScm({
          equations,
          variable: ivVar,
          value: ivValue,
          target: ivTarget,
          intervention_type: ivType,
        }),
      ]);
      setInspectData(ins);
      setIvResult(iv);
    } catch (e: any) {
      setError(e?.message || "Intervention execution failed");
    } finally {
      setLoading(false);
    }
  };

  const selectedMeta = inspectData?.nodes.find((n) => n.name === selectedNode) || null;
  const densityMerged =
    ivResult?.obs_histogram.map((o, idx) => ({
      bin: o.bin_center,
      observational: o.density,
      interventional: ivResult.int_histogram[idx]?.density ?? 0,
    })) || [];

  return (
    <div className="space-y-6">
      <SectionHeader
        code="SEC-C"
        title="Structural Causal Model & Intervention Lab"
        subtitle="Inspect structural equations, trace ancestors/Markov blankets, and execute graph-mutilated do-interventions vs. observational conditioning."
        badge={<DataOriginBadge origin="simulated" label="RUNG 1 vs RUNG 2 DO-CALCULUS" />}
      />

      {/* Preset Bar */}
      <div className="flex flex-wrap gap-2">
        {presets.map((p) => (
          <button
            key={p.id}
            onClick={() => loadPreset(p)}
            className={`rounded border px-3 py-1.5 font-mono text-xs transition ${
              activePresetId === p.id
                ? "border-cyan-400 bg-cyan-500/15 text-cyan-200"
                : "border-slate-800 bg-[#0D121C] text-slate-400 hover:border-slate-700"
            }`}
          >
            {p.name}
          </button>
        ))}
      </div>

      {error && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Structural Equations + Intervention Controls */}
        <div className="space-y-4 lg:col-span-5">
          <div className="lab-card p-4">
            <div className="mb-3 flex items-center justify-between">
              <span className="font-mono text-xs font-semibold uppercase text-slate-300">
                Structural Equations F
              </span>
              <span className="font-mono text-[10px] text-slate-500">Click node in graph to inspect</span>
            </div>
            <div className="space-y-2">
              {inspectData?.nodes.map((n) => (
                <div
                  key={n.name}
                  onClick={() => setSelectedNode(n.name === selectedNode ? null : n.name)}
                  className={`cursor-pointer rounded border p-2.5 font-mono text-xs transition ${
                    selectedNode === n.name
                      ? "border-cyan-400/70 bg-cyan-500/10"
                      : "border-slate-800/80 bg-[#0A0F18] hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-cyan-300">{n.equation_str}</span>
                  </div>
                  <div className="mt-1 flex gap-4 text-[10px] text-slate-400">
                    <span>obs μ={n.obs_mean.toFixed(2)}</span>
                    <span>σ={n.obs_std.toFixed(2)}</span>
                    <span>Pa: [{n.parents.join(", ") || "∅"}]</span>
                  </div>
                </div>
              ))}
            </div>

            {selectedMeta && (
              <div className="mt-3 rounded border border-cyan-500/30 bg-cyan-950/20 p-3 font-mono text-[11px]">
                <div className="font-semibold text-cyan-300">Dependency Profile: {selectedMeta.name}</div>
                <div className="mt-1 grid grid-cols-2 gap-1 text-slate-300">
                  <span>Parents: [{selectedMeta.parents.join(", ") || "∅"}]</span>
                  <span>Children: [{selectedMeta.children.join(", ") || "∅"}]</span>
                  <span>Ancestors: [{selectedMeta.ancestors.join(", ") || "∅"}]</span>
                  <span>Markov Blanket: [{selectedMeta.markov_blanket.join(", ") || "∅"}]</span>
                </div>
              </div>
            )}
          </div>

          <div className="lab-card space-y-3 p-4">
            <div className="flex items-center gap-2 font-mono text-xs font-semibold uppercase text-rose-300">
              <Scissors className="h-3.5 w-3.5" />
              Configure Intervention Operator do(X = x)
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-mono text-[11px] text-slate-400">Intervene On (X)</label>
                <select
                  value={ivVar}
                  onChange={(e) => setIvVar(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-[#070B12] px-2.5 py-1.5 font-mono text-xs text-slate-100"
                >
                  {equations.map((e) => (
                    <option key={e.target} value={e.target}>
                      {e.target}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block font-mono text-[11px] text-slate-400">Target Outcome (Y)</label>
                <select
                  value={ivTarget}
                  onChange={(e) => setIvTarget(e.target.value)}
                  className="mt-1 w-full rounded border border-slate-700 bg-[#070B12] px-2.5 py-1.5 font-mono text-xs text-slate-100"
                >
                  {equations.map((e) => (
                    <option key={e.target} value={e.target}>
                      {e.target}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block font-mono text-[11px] text-slate-400">Intervention Type</label>
                <select
                  value={ivType}
                  onChange={(e) => setIvType(e.target.value as any)}
                  className="mt-1 w-full rounded border border-slate-700 bg-[#070B12] px-2.5 py-1.5 font-mono text-xs text-slate-100"
                >
                  <option value="hard">Hard do(X = x) (Mutilate)</option>
                  <option value="soft_shift">Soft Shift (X + Δ)</option>
                  <option value="scale">Scale Mechanism (X · α)</option>
                </select>
              </div>
              <div>
                <div className="flex justify-between font-mono text-[11px] text-slate-400">
                  <span>Value</span>
                  <span className="text-rose-300">{ivValue.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-2.5}
                  max={3.0}
                  step={0.1}
                  value={ivValue}
                  onChange={(e) => setIvValue(Number(e.target.value))}
                  className="mt-2 w-full accent-rose-400"
                />
              </div>
            </div>

            <button
              onClick={runIntervention}
              disabled={loading}
              className="flex w-full items-center justify-center gap-2 rounded bg-rose-500 px-4 py-2 font-mono text-xs font-semibold text-slate-950 transition hover:bg-rose-400 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {loading ? "Evaluating do-Calculus..." : "Execute Intervention"}
            </button>
          </div>
        </div>

        {/* Right: Mutilated Graph + Observational vs Interventional Charts */}
        <div className="space-y-4 lg:col-span-7">
          {inspectData && (
            <CausalGraphView
              nodes={inspectData.topological_order}
              edges={inspectData.edges}
              mutilatedEdges={ivResult?.mutilated_edges || []}
              intervenedNode={ivResult?.variable || null}
              selectedNode={selectedNode}
              onSelectNode={setSelectedNode}
              height={310}
              title={`Graph Mutilation View — ${ivResult ? `do(${ivResult.variable} = ${ivResult.value.toFixed(2)})` : "Observational"}`}
            />
          )}

          {ivResult && (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <MetricTile
                  label={`E[${ivResult.target} | ${ivResult.variable}=${ivResult.value.toFixed(1)}]`}
                  value={ivResult.observational_mean.toFixed(3)}
                  sub={`Rung 1 (σ=${ivResult.observational_std.toFixed(2)})`}
                  accent="amber"
                />
                <MetricTile
                  label={`E[${ivResult.target} | do(${ivResult.variable}=${ivResult.value.toFixed(1)})]`}
                  value={ivResult.interventional_mean.toFixed(3)}
                  sub={`Rung 2 (σ=${ivResult.interventional_std.toFixed(2)})`}
                  accent="cyan"
                />
                <MetricTile
                  label="Confounding Gap"
                  value={ivResult.confounding_divergence.toFixed(3)}
                  sub="Obs − Interventional"
                  accent={Math.abs(ivResult.confounding_divergence) > 0.25 ? "rose" : "emerald"}
                />
                <MetricTile
                  label="Estimated ATE"
                  value={ivResult.ate.ate.toFixed(3)}
                  sub={`SE = ±${ivResult.ate.standard_error.toFixed(3)}`}
                  accent="emerald"
                />
              </div>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="lab-card p-3.5">
                  <div className="mb-2 font-mono text-[11px] uppercase text-slate-400">
                    Distribution Shift: Observational vs. Interventional ({ivResult.target})
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={densityMerged}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                        <XAxis dataKey="bin" stroke="#64748B" tick={{ fontSize: 10 }} />
                        <YAxis stroke="#64748B" tick={{ fontSize: 10 }} />
                        <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                        <Area type="monotone" dataKey="observational" stroke="#F59E0B" fill="#F59E0B" fillOpacity={0.18} name="Obs P(Y)" />
                        <Area type="monotone" dataKey="interventional" stroke="#22D3EE" fill="#22D3EE" fillOpacity={0.25} name="Int P(Y|do)" />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="lab-card p-3.5">
                  <div className="mb-2 font-mono text-[11px] uppercase text-slate-400">
                    Downstream Interventional Mean Delta (Δ per Variable)
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={ivResult.node_effects}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                        <XAxis dataKey="node" stroke="#64748B" tick={{ fontSize: 10 }} />
                        <YAxis stroke="#64748B" tick={{ fontSize: 10 }} />
                        <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                        <Bar dataKey="delta" fill="#22D3EE" radius={[3, 3, 0, 0]} name="Int − Obs" />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
