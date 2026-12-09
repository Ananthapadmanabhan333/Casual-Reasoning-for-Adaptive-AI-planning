import React, { useEffect, useState } from "react";
import { AlertTriangle, Play, Upload } from "lucide-react";
import { api, DiscoveryRunResponse } from "../api/client";
import { DataOriginBadge, MetricTile, SectionHeader } from "../components/Badges";
import { CausalGraphView } from "../components/CausalGraphView";

export const DiscoveryLabSection: React.FC = () => {
  const [presets, setPresets] = useState<any[]>([]);
  const [preset, setPreset] = useState<string>("linear_er_d6");
  const [method, setMethod] = useState<"pc" | "ges" | "notears">("ges");
  const [nBootstrap, setNBootstrap] = useState<number>(6);
  const [minConf, setMinConf] = useState<number>(0.5);
  const [missingStrategy, setMissingStrategy] = useState<"median" | "mean" | "knn" | "complete_case">("median");
  const [csvText, setCsvText] = useState<string>("");
  const [csvFilename, setCsvFilename] = useState<string>("");
  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<DiscoveryRunResponse | null>(null);

  useEffect(() => {
    api.discoveryPresets().then(setPresets).catch(() => {});
  }, []);

  const handleRun = async () => {
    setLoading(true);
    setError(null);
    setSelectedNode(null);
    try {
      const payload: Record<string, unknown> = {
        method,
        n_bootstrap: nBootstrap,
        min_confidence: minConf,
        missing_strategy: missingStrategy,
        seed: 42,
      };
      if (csvText.trim()) {
        payload.csv_text = csvText;
      } else {
        payload.preset = preset;
      }
      const res = await api.runDiscovery(payload);
      setResult(res);
    } catch (e: any) {
      setError(e?.message || "Discovery execution failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    handleRun();
  }, []);

  const handleFileUpload = (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    setCsvFilename(file.name);
    const reader = new FileReader();
    reader.onload = () => setCsvText(String(reader.result || ""));
    reader.readAsText(file);
  };

  return (
    <div className="space-y-6">
      <SectionHeader
        code="SEC-B"
        title="Causal Discovery Lab"
        subtitle="Estimate directed causal graphs from observational datasets with PC, GES, or PyTorch NOTEARS, bootstrap edge stability, and explicit assumption disclosure."
        badge={<DataOriginBadge origin="simulated" label="LIVE BACKEND DISCOVERY ENGINE" />}
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Controls */}
        <div className="lab-card space-y-4 p-4 lg:col-span-4">
          <div>
            <label className="block font-mono text-[11px] uppercase tracking-wider text-slate-400">
              Dataset Preset
            </label>
            <select
              value={preset}
              onChange={(e) => {
                setPreset(e.target.value);
                setCsvText("");
                setCsvFilename("");
              }}
              className="mt-1.5 w-full rounded border border-slate-700 bg-[#070B12] px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {(presets.length
                ? presets
                : [
                    { id: "linear_er_d6", name: "Linear Gaussian ER DAG (6 nodes)" },
                    { id: "nonlinear_anm_d5", name: "Nonlinear ANM DAG (5 nodes)" },
                    { id: "asia_8node_discrete", name: "ASIA Diagnostic Topology (8 nodes)" },
                    { id: "causal_chem_rollout", name: "CausalChem-Control Rollout (6 states)" },
                  ]
              ).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </div>

          <div className="rounded border border-dashed border-slate-700 bg-[#0A0F18] p-3">
            <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
              <span className="flex items-center gap-2">
                <Upload className="h-3.5 w-3.5 text-cyan-400" />
                {csvFilename ? `CSV: ${csvFilename}` : "Or Upload Numeric CSV"}
              </span>
              <input type="file" accept=".csv,text/csv" className="hidden" onChange={handleFileUpload} />
              <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                Browse
              </span>
            </label>
            {csvText && (
              <button
                onClick={() => {
                  setCsvText("");
                  setCsvFilename("");
                }}
                className="mt-1.5 font-mono text-[10px] text-rose-400 hover:underline"
              >
                Clear uploaded CSV (revert to preset)
              </button>
            )}
          </div>

          <div className="grid grid-cols-3 gap-2">
            {(["pc", "ges", "notears"] as const).map((m) => (
              <button
                key={m}
                onClick={() => setMethod(m)}
                className={`rounded border px-2.5 py-2 font-mono text-xs font-semibold uppercase transition ${
                  method === m
                    ? "border-cyan-400 bg-cyan-500/15 text-cyan-200"
                    : "border-slate-800 bg-[#0A0F18] text-slate-400 hover:border-slate-700"
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          <div>
            <div className="flex justify-between font-mono text-[11px] text-slate-400">
              <span>Bootstrap Stability Resamples</span>
              <span className="text-cyan-300">{nBootstrap}</span>
            </div>
            <input
              type="range"
              min={0}
              max={15}
              value={nBootstrap}
              onChange={(e) => setNBootstrap(Number(e.target.value))}
              className="mt-1 w-full accent-cyan-400"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block font-mono text-[11px] text-slate-400">Min Confidence</label>
              <input
                type="number"
                step={0.1}
                min={0.1}
                max={1.0}
                value={minConf}
                onChange={(e) => setMinConf(Number(e.target.value))}
                className="mt-1 w-full rounded border border-slate-700 bg-[#070B12] px-2.5 py-1.5 font-mono text-xs text-slate-100"
              />
            </div>
            <div>
              <label className="block font-mono text-[11px] text-slate-400">Missing Data</label>
              <select
                value={missingStrategy}
                onChange={(e) => setMissingStrategy(e.target.value as any)}
                className="mt-1 w-full rounded border border-slate-700 bg-[#070B12] px-2 py-1.5 font-mono text-xs text-slate-100"
              >
                <option value="median">Median</option>
                <option value="mean">Mean</option>
                <option value="knn">KNN Impute</option>
                <option value="complete_case">Complete Case</option>
              </select>
            </div>
          </div>

          <button
            onClick={handleRun}
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 rounded bg-cyan-500 px-4 py-2.5 font-mono text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {loading ? "Running Causal Discovery..." : "Run Causal Discovery"}
          </button>

          {error && (
            <div className="rounded border border-rose-500/40 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
              {error}
            </div>
          )}

          {result && (
            <div className="rounded border border-amber-500/30 bg-amber-500/5 p-3">
              <div className="flex items-center gap-1.5 font-mono text-[11px] font-semibold text-amber-300">
                <AlertTriangle className="h-3.5 w-3.5" />
                Discovery Assumptions vs. Proven Causality
              </div>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-300">
                {result.report.provenance_statement}
              </p>
              <ul className="mt-2 list-disc space-y-1 pl-4 text-[11px] text-slate-400">
                {result.report.assumptions.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Graph & Metrics */}
        <div className="space-y-4 lg:col-span-8">
          {result && (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <MetricTile label="Method / Runtime" value={result.report.method.toUpperCase()} sub={`${result.runtime_ms} ms`} accent="cyan" />
                <MetricTile label="Estimated Edges" value={String(result.report.edges.length)} sub={`${result.n_samples} rows`} />
                <MetricTile
                  label="Directed F1 (vs GT)"
                  value={result.ground_truth_metrics ? result.ground_truth_metrics.f1.toFixed(3) : "N/A"}
                  sub={result.ground_truth_metrics ? `SHD = ${result.ground_truth_metrics.shd}` : "No GT graph"}
                  accent={result.ground_truth_metrics && result.ground_truth_metrics.f1 >= 0.65 ? "emerald" : "amber"}
                />
                <MetricTile
                  label="Missing Fraction"
                  value={`${(result.report.missing_fraction * 100).toFixed(1)}%`}
                  sub={`Strategy: ${result.report.missing_data_strategy}`}
                />
              </div>

              <CausalGraphView
                nodes={result.report.nodes}
                edges={result.report.edges}
                selectedNode={selectedNode}
                onSelectNode={setSelectedNode}
                height={340}
                title={`Estimated Causal Graph — ${result.dataset} (${result.report.method.toUpperCase()})`}
              />

              {/* Edge Confidence & Stability Table */}
              <div className="lab-card overflow-hidden">
                <div className="border-b border-slate-800 bg-[#0A0F18] px-4 py-2 font-mono text-xs font-medium text-slate-300">
                  Estimated Edges & Bootstrap Stability Confidence
                </div>
                <div className="max-h-56 overflow-y-auto">
                  <table className="w-full text-left font-mono text-xs">
                    <thead className="sticky top-0 bg-[#0D121C] text-[10px] uppercase text-slate-500">
                      <tr>
                        <th className="px-4 py-2">Source</th>
                        <th className="px-4 py-2">Target</th>
                        <th className="px-4 py-2">Type</th>
                        <th className="px-4 py-2">Weight</th>
                        <th className="px-4 py-2">Stability Confidence</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {result.report.edges.map((e, i) => (
                        <tr key={i} className="hover:bg-slate-900/50">
                          <td className="px-4 py-2 text-cyan-300">{e.source}</td>
                          <td className="px-4 py-2 text-slate-200">{e.target}</td>
                          <td className="px-4 py-2 text-slate-400">{e.edge_type}</td>
                          <td className="px-4 py-2 text-slate-300">{e.weight.toFixed(3)}</td>
                          <td className="px-4 py-2">
                            <div className="flex items-center gap-2">
                              <div className="h-1.5 w-24 overflow-hidden rounded bg-slate-800">
                                <div
                                  className="h-full bg-emerald-400"
                                  style={{ width: `${Math.round(e.confidence * 100)}%` }}
                                />
                              </div>
                              <span className="text-emerald-300">{(e.confidence * 100).toFixed(0)}%</span>
                            </div>
                          </td>
                        </tr>
                      ))}
                      {result.report.edges.length === 0 && (
                        <tr>
                          <td colSpan={5} className="px-4 py-4 text-center text-slate-500">
                            No edges retained above confidence threshold {minConf}.
                          </td>
                        </tr>
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
