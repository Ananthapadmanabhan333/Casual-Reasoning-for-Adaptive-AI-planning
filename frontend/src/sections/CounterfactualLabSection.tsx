import React, { useEffect, useState } from "react";
import { AlertCircle, Play, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, CounterfactualResult } from "../api/client";
import { DataOriginBadge, MetricTile, SectionHeader } from "../components/Badges";

export const CounterfactualLabSection: React.FC = () => {
  const [scenario, setScenario] = useState<"chem_overpressure_anomaly" | "grid_door_gumbel" | "static_confounded">(
    "chem_overpressure_anomaly"
  );
  const [heaterAlt, setHeaterAlt] = useState<number>(-0.7);
  const [valveAlt, setValveAlt] = useState<number>(0.9);
  const [gridActAlt, setGridActAlt] = useState<number>(1);
  const [staticTAlt, setStaticTAlt] = useState<number>(0.0);
  const [forceFallback, setForceFallback] = useState<boolean>(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cfResult, setCfResult] = useState<CounterfactualResult | null>(null);
  const [oracleOutcome, setOracleOutcome] = useState<Record<string, number> | null>(null);
  const [oracleMae, setOracleMae] = useState<number | null>(null);

  const handleRun = async () => {
    setLoading(true);
    setError(null);
    try {
      const override = forceFallback ? "non_identifiable_fallback" : undefined;
      if (scenario === "static_confounded") {
        const res = await api.runStaticCounterfactual({
          equations: [
            { target: "U", parents: {}, intercept: 0.0, noise_std: 1.0 },
            { target: "T", parents: { U: 1.5 }, intercept: 0.0, noise_std: 0.3 },
            { target: "Y", parents: { T: 0.8, U: 2.0 }, intercept: 0.0, noise_std: 0.25 },
          ],
          observed_values: { U: 1.2, T: 2.0, Y: 5.5 },
          interventions: [{ variable: "T", value: staticTAlt, intervention_type: "hard" }],
          identifiability_override: override,
        });
        setCfResult(res);
        setOracleOutcome(null);
        setOracleMae(null);
      } else {
        const altActions =
          scenario === "chem_overpressure_anomaly"
            ? { heater_cmd: heaterAlt, valve_cmd: valveAlt }
            : { action: gridActAlt };
        const resp = await api.runEnvCounterfactual({
          scenario,
          alternative_actions: altActions,
          identifiability_override: override,
          seed: 42,
        });
        setCfResult(resp.result);
        setOracleOutcome(resp.twin_world_oracle_outcome);
        setOracleMae(resp.twin_world_mae);
      }
    } catch (e: any) {
      setError(e?.message || "Counterfactual evaluation failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    handleRun();
  }, [scenario]);

  const compareData = cfResult
    ? Object.keys(cfResult.actual_outcome).map((k) => ({
        variable: k,
        actual: Number(cfResult.actual_outcome[k].toFixed(3)),
        counterfactual: Number((cfResult.counterfactual_outcome[k] ?? 0).toFixed(3)),
        oracle: oracleOutcome ? Number((oracleOutcome[k] ?? 0).toFixed(3)) : undefined,
        std: Number((cfResult.counterfactual_std[k] ?? 0).toFixed(3)),
      }))
    : [];

  return (
    <div className="space-y-6">
      <SectionHeader
        code="SEC-D"
        title="Counterfactual Reasoning Lab (Rung 3)"
        subtitle="Execute Pearl's 6-step abduction–action–prediction workflow, compare actual vs. counterfactual outcomes, and audit identifiability assumptions."
        badge={
          cfResult ? (
            <DataOriginBadge
              origin={
                cfResult.identifiability_status === "identifiable"
                  ? "identifiable"
                  : cfResult.identifiability_status === "partially_identifiable"
                  ? "warning"
                  : "fallback"
              }
            />
          ) : (
            <DataOriginBadge origin="simulated" />
          )
        }
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Controls */}
        <div className="lab-card space-y-4 p-4 lg:col-span-4">
          <div>
            <label className="block font-mono text-[11px] uppercase text-slate-400">
              Observed Scenario
            </label>
            <select
              value={scenario}
              onChange={(e) => setScenario(e.target.value as any)}
              className="mt-1.5 w-full rounded border border-slate-700 bg-[#070B12] px-3 py-2 text-xs text-slate-100"
            >
              <option value="chem_overpressure_anomaly">CausalChem Over-Pressure Anomaly (Twin-World)</option>
              <option value="grid_door_gumbel">CausalGrid Discrete Gumbel-Max SCM</option>
              <option value="static_confounded">Static Confounded Policy SCM</option>
            </select>
          </div>

          {scenario === "chem_overpressure_anomaly" && (
            <div className="space-y-3 rounded border border-slate-800 bg-[#0A0F18] p-3">
              <div className="font-mono text-[10px] text-slate-400">
                Factual Action: heater=+0.80, valve=-0.60
              </div>
              <div>
                <div className="flex justify-between font-mono text-xs">
                  <span className="text-violet-300">CF do(heater_cmd)</span>
                  <span>{heaterAlt.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.1}
                  value={heaterAlt}
                  onChange={(e) => setHeaterAlt(Number(e.target.value))}
                  className="mt-1 w-full accent-violet-400"
                />
              </div>
              <div>
                <div className="flex justify-between font-mono text-xs">
                  <span className="text-violet-300">CF do(valve_cmd)</span>
                  <span>{valveAlt.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.1}
                  value={valveAlt}
                  onChange={(e) => setValveAlt(Number(e.target.value))}
                  className="mt-1 w-full accent-violet-400"
                />
              </div>
            </div>
          )}

          {scenario === "grid_door_gumbel" && (
            <div className="space-y-2 rounded border border-slate-800 bg-[#0A0F18] p-3">
              <div className="font-mono text-[10px] text-slate-400">Factual Action: 4 (stabilize)</div>
              <label className="block font-mono text-xs text-violet-300">Alternative Discrete Action</label>
              <select
                value={gridActAlt}
                onChange={(e) => setGridActAlt(Number(e.target.value))}
                className="w-full rounded border border-slate-700 bg-[#070B12] px-2.5 py-1.5 font-mono text-xs text-slate-100"
              >
                <option value={0}>0 — move_forward</option>
                <option value={1}>1 — toggle_switch (opens door)</option>
                <option value={2}>2 — load_or_deliver</option>
                <option value={3}>3 — recharge</option>
                <option value={4}>4 — stabilize</option>
              </select>
            </div>
          )}

          {scenario === "static_confounded" && (
            <div className="space-y-2 rounded border border-slate-800 bg-[#0A0F18] p-3">
              <div className="font-mono text-[10px] text-slate-400">
                Observed: U=1.2, T=2.0, Y=5.5 (Y = 0.8T + 2.0U + u_Y)
              </div>
              <div className="flex justify-between font-mono text-xs">
                <span className="text-violet-300">CF do(T)</span>
                <span>{staticTAlt.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-2}
                max={3}
                step={0.2}
                value={staticTAlt}
                onChange={(e) => setStaticTAlt(Number(e.target.value))}
                className="w-full accent-violet-400"
              />
            </div>
          )}

          <label className="flex items-center gap-2 rounded border border-slate-800 bg-[#0A0F18] px-3 py-2 font-mono text-[11px] text-slate-300">
            <input
              type="checkbox"
              checked={forceFallback}
              onChange={(e) => setForceFallback(e.target.checked)}
              className="accent-rose-400"
            />
            Simulate Non-Identifiable Fallback Mode
          </label>

          <button
            onClick={handleRun}
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 rounded bg-violet-500 px-4 py-2.5 font-mono text-xs font-semibold text-slate-950 transition hover:bg-violet-400 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {loading ? "Abducting & Simulating Twin World..." : "Evaluate Counterfactual"}
          </button>

          {error && (
            <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}

          {cfResult && (
            <div className="space-y-2 rounded border border-slate-800 bg-[#0A0F18] p-3">
              <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold text-amber-300">
                <AlertCircle className="h-3.5 w-3.5" />
                Step 6 — Identifiability Assumptions & Warnings
              </div>
              <ul className="list-disc space-y-1 pl-4 text-[11px] text-slate-400">
                {cfResult.assumptions.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
              {cfResult.warnings.length > 0 && (
                <div className="mt-2 rounded border border-rose-500/30 bg-rose-500/10 p-2 font-mono text-[10px] text-rose-300">
                  {cfResult.warnings.join(" ")}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: 6-Step Output & Comparison Chart */}
        <div className="space-y-4 lg:col-span-8">
          {cfResult && (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <MetricTile
                  label="Identifiability"
                  value={cfResult.identifiability_status === "identifiable" ? "IDENTIFIABLE" : "FALLBACK"}
                  accent={cfResult.identifiability_status === "identifiable" ? "emerald" : "rose"}
                />
                <MetricTile
                  label="Actual Reward"
                  value={
                    cfResult.counterfactual_reward_actual !== null
                      ? cfResult.counterfactual_reward_actual.toFixed(3)
                      : "N/A"
                  }
                />
                <MetricTile
                  label="CF Reward Delta"
                  value={
                    cfResult.reward_improvement !== null
                      ? `${cfResult.reward_improvement >= 0 ? "+" : ""}${cfResult.reward_improvement.toFixed(3)}`
                      : "N/A"
                  }
                  accent={
                    cfResult.reward_improvement !== null && cfResult.reward_improvement >= 0
                      ? "emerald"
                      : "rose"
                  }
                />
                <MetricTile
                  label="Twin-World MAE"
                  value={oracleMae !== null ? oracleMae.toFixed(4) : "Exact Static"}
                  sub={oracleMae !== null ? "vs hidden u* oracle" : "Analytical SCM"}
                  accent="violet"
                />
              </div>

              <div className="lab-card p-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-slate-200">
                    Actual vs. Counterfactual Outcome Comparison {oracleOutcome ? "(+ Twin-World Oracle)" : ""}
                  </span>
                  <span className="font-mono text-[10px] text-slate-500">Steps 4–5: Prediction & Contrast</span>
                </div>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={compareData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                      <XAxis dataKey="variable" stroke="#94A3B8" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#94A3B8" tick={{ fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: "#0D121C", borderColor: "#334155", fontSize: 11 }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="actual" fill="#64748B" name="Observed Actual" radius={[3, 3, 0, 0]} />
                      <Bar dataKey="counterfactual" fill="#A78BFA" name="Counterfactual Estimate" radius={[3, 3, 0, 0]} />
                      {oracleOutcome && (
                        <Bar dataKey="oracle" fill="#34D399" name="Twin-World Oracle (u*)" radius={[3, 3, 0, 0]} />
                      )}
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Step 2 Abducted Exogenous State Table */}
              <div className="lab-card overflow-hidden">
                <div className="flex items-center gap-2 border-b border-slate-800 bg-[#0A0F18] px-4 py-2 font-mono text-xs font-medium text-violet-300">
                  <Sparkles className="h-3.5 w-3.5" />
                  Step 2 — Abducted Exogenous State U | Evidence & Uncertainty
                </div>
                <table className="w-full text-left font-mono text-xs">
                  <thead className="bg-[#0D121C] text-[10px] uppercase text-slate-500">
                    <tr>
                      <th className="px-4 py-2">Variable</th>
                      <th className="px-4 py-2">Actual</th>
                      <th className="px-4 py-2">Abducted û</th>
                      <th className="px-4 py-2">Counterfactual ± σ</th>
                      <th className="px-4 py-2">Δ (CF − Actual)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {Object.keys(cfResult.actual_outcome).map((k) => {
                      const delta = cfResult.outcome_delta[k] ?? 0;
                      return (
                        <tr key={k} className="hover:bg-slate-900/50">
                          <td className="px-4 py-2 text-cyan-300">{k}</td>
                          <td className="px-4 py-2 text-slate-300">{cfResult.actual_outcome[k].toFixed(3)}</td>
                          <td className="px-4 py-2 text-violet-300">
                            {(cfResult.abducted_exogenous[`u_${k}`] ?? cfResult.abducted_exogenous[k] ?? 0).toFixed(3)}
                          </td>
                          <td className="px-4 py-2 text-slate-100">
                            {(cfResult.counterfactual_outcome[k] ?? 0).toFixed(3)}{" "}
                            <span className="text-slate-500">± {(cfResult.counterfactual_std[k] ?? 0).toFixed(3)}</span>
                          </td>
                          <td className={`px-4 py-2 ${delta >= 0 ? "text-emerald-300" : "text-rose-300"}`}>
                            {delta >= 0 ? "+" : ""}
                            {delta.toFixed(3)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
