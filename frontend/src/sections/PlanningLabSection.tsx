import React, { useEffect, useMemo, useState } from "react";
import { Pause, Play, RefreshCw, Zap } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, PlanningRunResponse } from "../api/client";
import { DataOriginBadge, MetricTile, SectionHeader } from "../components/Badges";
import { CausalGraphView } from "../components/CausalGraphView";
import { CausalManifold3D, TrajectoryPoint3D } from "../components/CausalManifold3D";

export const PlanningLabSection: React.FC = () => {
  const [environment, setEnvironment] = useState<"causal_chem" | "cartpole_shift" | "causal_grid" | "causal_med">(
    "causal_chem"
  );
  const [shiftType, setShiftType] = useState<string>("actuator_fault");
  const [shiftOnset, setShiftOnset] = useState<number>(8);
  const [episodeSteps, setEpisodeSteps] = useState<number>(28);
  const [horizon, setHorizon] = useState<number>(4);
  const [compareBaseline, setCompareBaseline] = useState<boolean>(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PlanningRunResponse | null>(null);

  // Animated playback state
  const [activeStep, setActiveStep] = useState<number>(1);
  const [playing, setPlaying] = useState<boolean>(false);

  const buildShifts = () => {
    if (shiftType === "none") return [];
    if (environment === "causal_chem") {
      if (shiftType === "actuator_fault") {
        return [{ target_variable: "temp_a", shift_type: "actuator_fault", magnitude: -1.0, onset_step: shiftOnset }];
      }
      if (shiftType === "parametric_jump") {
        return [{ target_variable: "pressure", shift_type: "parametric_jump", magnitude: 1.2, onset_step: shiftOnset }];
      }
      if (shiftType === "structural_add") {
        return [
          {
            target_variable: "pressure",
            source_variable: "catalyst",
            shift_type: "structural_add",
            magnitude: 1.1,
            onset_step: shiftOnset,
          },
        ];
      }
    }
    if (environment === "cartpole_shift") {
      return [
        {
          target_variable: "pole_ang_vel",
          shift_type: shiftType === "actuator_fault" ? "actuator_fault" : "parametric_jump",
          magnitude: 10.0,
          onset_step: shiftOnset,
        },
      ];
    }
    if (environment === "causal_grid") {
      return [{ target_variable: "battery", shift_type: "structural_add", magnitude: 1.0, onset_step: shiftOnset }];
    }
    return [{ target_variable: "organ_load", shift_type: "parametric_jump", magnitude: 0.5, onset_step: shiftOnset }];
  };

  const handleRun = async () => {
    setLoading(true);
    setPlaying(false);
    setError(null);
    try {
      const resp = await api.runPlanning({
        environment,
        warmup_steps: 90,
        episode_steps: episodeSteps,
        horizon,
        scheduled_shifts: buildShifts(),
        compare_baseline: compareBaseline,
        exogenous_persistence: environment === "causal_med" ? 0.85 : 0.0,
        seed: 42,
      });
      setResult(resp);
      setActiveStep(resp.causal_run.trajectory.length || 1);
    } catch (e: any) {
      setError(e?.message || "Planning run failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    handleRun();
  }, []);

  useEffect(() => {
    if (!playing || !result) return;
    const maxStep = result.causal_run.trajectory.length;
    const id = window.setInterval(() => {
      setActiveStep((prev) => (prev >= maxStep ? 1 : prev + 1));
    }, 320);
    return () => window.clearInterval(id);
  }, [playing, result]);

  const traj = result?.causal_run.trajectory || [];
  const baseTraj = result?.baseline_run?.trajectory || [];
  const currentRec = traj[Math.min(Math.max(activeStep - 1, 0), Math.max(0, traj.length - 1))] || null;

  const rewardChartData = useMemo(
    () =>
      traj.map((r, idx) => ({
        step: r.step,
        causal_reward: r.reward,
        baseline_reward: baseTraj[idx]?.reward ?? null,
        max_cusum: Math.max(0, ...Object.values(r.cusum_statistics || {})),
      })),
    [traj, baseTraj]
  );

  const axisNames = useMemo<[string, string, string]>(() => {
    const names = result?.state_names || ["temp_a", "temp_b", "pressure"];
    return [names[0] || "x", names[1] || "y", names[2] || names[0] || "z"];
  }, [result]);

  const causal3D: TrajectoryPoint3D[] = useMemo(
    () =>
      traj.map((r) => ({
        step: r.step,
        x: r.next_observation[axisNames[0]] ?? 0,
        y: r.next_observation[axisNames[1]] ?? 0,
        z: r.next_observation[axisNames[2]] ?? 0,
        flagged: r.flagged_variables.length > 0,
        violated: r.safety_violated,
      })),
    [traj, axisNames]
  );

  const baseline3D: TrajectoryPoint3D[] = useMemo(
    () =>
      baseTraj.map((r) => ({
        step: r.step,
        x: r.next_observation[axisNames[0]] ?? 0,
        y: r.next_observation[axisNames[1]] ?? 0,
        z: r.next_observation[axisNames[2]] ?? 0,
      })),
    [baseTraj, axisNames]
  );

  return (
    <div className="space-y-6">
      <SectionHeader
        code="SEC-E"
        title="Adaptive Planning Lab"
        subtitle="Configure live Gymnasium environments, inject mid-episode environmental shifts, inspect CUSUM replanning & surgical SCM revisions, and compare CAUSAL-PLAN vs. Monolithic MBRL."
        badge={<DataOriginBadge origin="simulated" label="LIVE CLOSED-LOOP EXECUTION" />}
      />

      {/* Config Bar */}
      <div className="lab-card grid grid-cols-1 gap-3 p-4 md:grid-cols-6">
        <div>
          <label className="block font-mono text-[10px] uppercase text-slate-400">Environment</label>
          <select
            value={environment}
            onChange={(e) => setEnvironment(e.target.value as any)}
            className="mt-1 w-full rounded border border-slate-700 bg-[#070B12] px-2.5 py-1.5 font-mono text-xs text-slate-100"
          >
            <option value="causal_chem">CausalChem-Control</option>
            <option value="cartpole_shift">Gymnasium CartPole-v1</option>
            <option value="causal_grid">CausalGrid-Logistics</option>
            <option value="causal_med">CausalMed-POMDP</option>
          </select>
        </div>

        <div>
          <label className="block font-mono text-[10px] uppercase text-slate-400">Environmental Change</label>
          <select
            value={shiftType}
            onChange={(e) => setShiftType(e.target.value)}
            className="mt-1 w-full rounded border border-slate-700 bg-[#070B12] px-2.5 py-1.5 font-mono text-xs text-slate-100"
          >
            <option value="actuator_fault">Actuator Fault (Gain Inversion)</option>
            <option value="parametric_jump">Parametric Jump</option>
            <option value="structural_add">Structural Edge Addition</option>
            <option value="none">Stationary (No Shift)</option>
          </select>
        </div>

        <div>
          <label className="block font-mono text-[10px] uppercase text-slate-400">
            Shift Onset Step ({shiftOnset})
          </label>
          <input
            type="range"
            min={4}
            max={Math.max(6, episodeSteps - 6)}
            value={shiftOnset}
            onChange={(e) => setShiftOnset(Number(e.target.value))}
            className="mt-2.5 w-full accent-amber-400"
          />
        </div>

        <div>
          <label className="block font-mono text-[10px] uppercase text-slate-400">
            Steps / Horizon ({episodeSteps} / H={horizon})
          </label>
          <div className="mt-1 flex gap-1.5">
            <input
              type="number"
              min={12}
              max={60}
              value={episodeSteps}
              onChange={(e) => setEpisodeSteps(Number(e.target.value))}
              className="w-1/2 rounded border border-slate-700 bg-[#070B12] px-2 py-1 font-mono text-xs text-slate-100"
            />
            <input
              type="number"
              min={1}
              max={8}
              value={horizon}
              onChange={(e) => setHorizon(Number(e.target.value))}
              className="w-1/2 rounded border border-slate-700 bg-[#070B12] px-2 py-1 font-mono text-xs text-slate-100"
            />
          </div>
        </div>

        <label className="flex items-center gap-2 self-end pb-1.5 font-mono text-xs text-slate-300">
          <input
            type="checkbox"
            checked={compareBaseline}
            onChange={(e) => setCompareBaseline(e.target.checked)}
            className="accent-cyan-400"
          />
          Compare Baseline
        </label>

        <button
          onClick={handleRun}
          disabled={loading}
          className="flex items-center justify-center gap-2 self-end rounded bg-cyan-500 px-3 py-2 font-mono text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          {loading ? "Planning..." : "Run Live Episode"}
        </button>
      </div>

      {error && (
        <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
          {error}
        </div>
      )}

      {result && (
        <>
          {/* Summary KPIs */}
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            <MetricTile
              label="CAUSAL-PLAN Return"
              value={result.causal_run.total_return.toFixed(2)}
              sub={`CVaR10=${result.causal_run.cvar10_step_reward.toFixed(2)} · Viol=${result.causal_run.safety_violations}`}
              accent="cyan"
            />
            <MetricTile
              label="Monolithic Baseline"
              value={result.baseline_run ? result.baseline_run.total_return.toFixed(2) : "Disabled"}
              sub={
                result.baseline_run
                  ? `Δ = ${(result.causal_run.total_return - result.baseline_run.total_return >= 0 ? "+" : "")}${(
                      result.causal_run.total_return - result.baseline_run.total_return
                    ).toFixed(2)}`
                  : ""
              }
              accent={
                result.baseline_run && result.causal_run.total_return >= result.baseline_run.total_return
                  ? "emerald"
                  : "amber"
              }
            />
            <MetricTile
              label="Revised Mechanisms"
              value={String(result.causal_run.revised_nodes.length)}
              sub={result.causal_run.revised_nodes.join(", ") || "None"}
              accent="amber"
            />
            <MetricTile
              label="Localization F1"
              value={result.causal_run.shift_localization.f1.toFixed(2)}
              sub={`Final SHD = ${result.causal_run.shd_final}`}
              accent="violet"
            />
            <MetricTile
              label="Mean Step Latency"
              value={`${result.causal_run.mean_planning_time_ms.toFixed(1)} ms`}
              sub={`${result.discovered_edge_count} discovered edges`}
            />
          </div>

          {/* Animated Step Playback Controls */}
          <div className="lab-card flex flex-wrap items-center gap-4 px-4 py-3">
            <button
              onClick={() => setPlaying((p) => !p)}
              className="flex items-center gap-1.5 rounded border border-cyan-500/40 bg-cyan-500/15 px-3 py-1 font-mono text-xs text-cyan-200 hover:bg-cyan-500/25"
            >
              {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              {playing ? "Pause" : "Animate Transitions"}
            </button>
            <div className="flex flex-1 items-center gap-3">
              <span className="font-mono text-xs text-slate-400">
                Step <strong className="text-emerald-300">{activeStep}</strong> / {traj.length}
              </span>
              <input
                type="range"
                min={1}
                max={Math.max(1, traj.length)}
                value={activeStep}
                onChange={(e) => {
                  setPlaying(false);
                  setActiveStep(Number(e.target.value));
                }}
                className="flex-1 accent-emerald-400"
              />
            </div>
            {currentRec && (
              <span className="rounded border border-slate-700 bg-[#0A0F18] px-2.5 py-1 font-mono text-[11px] text-amber-300">
                Blame: {currentRec.blame_hypothesis}
              </span>
            )}
          </div>

          {/* Trajectory Charts + 3D Phase Space */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-7">
              <div className="lab-card p-4">
                <div className="mb-2 font-mono text-xs font-semibold text-slate-200">
                  Step Reward Trajectory (CAUSAL-PLAN vs. Monolithic Baseline)
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={rewardChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                      <XAxis dataKey="step" stroke="#64748B" tick={{ fontSize: 10 }} />
                      <YAxis stroke="#64748B" tick={{ fontSize: 10 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      {shiftType !== "none" && (
                        <ReferenceLine
                          x={shiftOnset}
                          stroke="#FB7185"
                          strokeDasharray="4 4"
                          label={{ value: "SHIFT", fill: "#FB7185", fontSize: 10 }}
                        />
                      )}
                      <ReferenceLine x={activeStep} stroke="#34D399" strokeWidth={1.5} />
                      <Line type="monotone" dataKey="causal_reward" stroke="#22D3EE" strokeWidth={2} dot={false} name="CAUSAL-PLAN" />
                      {result.baseline_run && (
                        <Line type="monotone" dataKey="baseline_reward" stroke="#F59E0B" strokeWidth={1.8} strokeDasharray="5 3" dot={false} name="Monolithic MBRL" />
                      )}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="lab-card p-4">
                <div className="mb-2 font-mono text-xs font-semibold text-slate-200">
                  CUSUM Causal Surprise Signal (Max Per-Variable Change-Point Statistic)
                </div>
                <div className="h-40">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={rewardChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                      <XAxis dataKey="step" stroke="#64748B" tick={{ fontSize: 10 }} />
                      <YAxis stroke="#64748B" tick={{ fontSize: 10 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                      {shiftType !== "none" && <ReferenceLine x={shiftOnset} stroke="#FB7185" strokeDasharray="4 4" />}
                      <ReferenceLine y={9.0} stroke="#F59E0B" strokeDasharray="3 3" label={{ value: "τ_shift", fill: "#F59E0B", fontSize: 10 }} />
                      <Line type="monotone" dataKey="max_cusum" stroke="#A78BFA" strokeWidth={2} dot={false} name="Max CUSUM" />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            <div className="space-y-4 lg:col-span-5">
              <CausalManifold3D
                mode="trajectory"
                causalPoints={causal3D}
                baselinePoints={baseline3D}
                activeStep={activeStep}
                shiftStep={shiftType !== "none" ? shiftOnset : 0}
                axisLabels={axisNames}
                height={265}
              />

              <CausalGraphView
                nodes={[...result.state_names, ...result.action_names]}
                edges={result.final_edges.map(([source, target]) => ({ source, target, confidence: 0.9 }))}
                flaggedNodes={currentRec?.flagged_variables.length ? currentRec.flagged_variables : result.causal_run.revised_nodes}
                height={235}
                title="Active Temporal SCM Graph (Revised Nodes Highlighted)"
              />
            </div>
          </div>

          {/* Per-Step State Transition & Intrinsic Causal Decision Trace Inspector */}
          {currentRec && (
            <div className="lab-card p-4">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2 font-mono text-xs font-semibold text-cyan-300">
                  <Zap className="h-3.5 w-3.5" />
                  Step {currentRec.step} — Intrinsic Contrastive Causal Decision Trace & State Transition
                </div>
                <span className="font-mono text-[10px] text-slate-400">
                  Mode: {currentRec.trace.planning_mode} · Action: [{currentRec.action.map((v) => v.toFixed(2)).join(", ")}] · Reward: {currentRec.reward.toFixed(3)}
                </span>
              </div>
              <p className="rounded border border-slate-800 bg-[#0A0F18] p-3 font-mono text-xs text-slate-200">
                {currentRec.trace.explanation_summary}
              </p>
              <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-6">
                {result.state_names.map((v) => {
                  const prevV = currentRec.observation[v] ?? 0;
                  const nextV = currentRec.next_observation[v] ?? 0;
                  const delta = nextV - prevV;
                  const flagged = currentRec.flagged_variables.includes(v);
                  return (
                    <div
                      key={v}
                      className={`rounded border p-2 font-mono text-[11px] ${
                        flagged ? "border-amber-500/60 bg-amber-500/10" : "border-slate-800 bg-[#0A0F18]"
                      }`}
                    >
                      <div className="text-[10px] text-slate-400">{v}</div>
                      <div className="mt-0.5 text-slate-100">
                        {prevV.toFixed(2)} → <strong className="text-cyan-300">{nextV.toFixed(2)}</strong>
                      </div>
                      <div className={`text-[10px] ${delta >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                        Δ {delta >= 0 ? "+" : ""}
                        {delta.toFixed(2)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
