import React, { useEffect, useState } from "react";
import {
  Activity,
  BookOpen,
  Compass,
  FlaskConical,
  GitBranch,
  Network,
  Sparkles,
} from "lucide-react";
import { api, HealthResponse } from "./api/client";
import { CounterfactualLabSection } from "./sections/CounterfactualLabSection";
import { DiscoveryLabSection } from "./sections/DiscoveryLabSection";
import { DocsSection } from "./sections/DocsSection";
import { ExperimentLabSection } from "./sections/ExperimentLabSection";
import { OverviewSection } from "./sections/OverviewSection";
import { PlanningLabSection } from "./sections/PlanningLabSection";
import { ScmLabSection } from "./sections/ScmLabSection";

type TabId = "overview" | "discovery" | "scm" | "counterfactual" | "planning" | "experiments" | "docs";

const NAV_ITEMS: { id: TabId; code: string; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "overview", code: "A", label: "Research Overview", icon: Compass },
  { id: "discovery", code: "B", label: "Causal Discovery Lab", icon: GitBranch },
  { id: "scm", code: "C", label: "Structural Causal Model", icon: Network },
  { id: "counterfactual", code: "D", label: "Counterfactual Lab", icon: Sparkles },
  { id: "planning", code: "E", label: "Adaptive Planning Lab", icon: Activity },
  { id: "experiments", code: "F", label: "Experiment Laboratory", icon: FlaskConical },
  { id: "docs", code: "G", label: "Research Documentation", icon: BookOpen },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [expSummary, setExpSummary] = useState<any | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);

  useEffect(() => {
    api
      .health()
      .then((h) => {
        setHealth(h);
        setBackendError(null);
      })
      .catch(() => {
        setBackendError("FastAPI backend unreachable on /api/health. Start uvicorn causal_plan.api.app:app --port 8000.");
      });
    api.experimentsSummary().then(setExpSummary).catch(() => {});
  }, []);

  return (
    <div className="flex min-h-screen bg-[#07090F] text-slate-100">
      {/* Left Research Workbench Sidebar */}
      <aside className="sticky top-0 flex h-screen w-64 shrink-0 flex-col border-r border-slate-800/90 bg-[#0A0F18]">
        <div className="border-b border-slate-800/90 px-5 py-4">
          <div className="flex items-center gap-2">
            <div className="flex h-7 w-7 items-center justify-center rounded border border-cyan-400/50 bg-cyan-500/15 font-mono text-xs font-bold text-cyan-300">
              CP
            </div>
            <div>
              <div className="font-mono text-sm font-bold tracking-wider text-slate-100">
                CAUSAL-PLAN
              </div>
              <div className="font-mono text-[10px] text-slate-500">
                Causal AI Research Workbench
              </div>
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex w-full items-center gap-2.5 rounded-md border px-3 py-2.5 text-left text-xs font-medium transition ${
                  active
                    ? "border-cyan-500/40 bg-cyan-500/10 text-cyan-200"
                    : "border-transparent text-slate-400 hover:bg-slate-900/70 hover:text-slate-200"
                }`}
              >
                <span className="font-mono text-[10px] text-slate-500">{item.code}</span>
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-cyan-400" : "text-slate-500"}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-slate-800/90 p-4 font-mono text-[10px] text-slate-500">
          <div className="flex items-center justify-between">
            <span>API Status</span>
            <span className={health ? "text-emerald-400" : "text-rose-400"}>
              {health ? "CONNECTED" : "OFFLINE"}
            </span>
          </div>
          <div className="mt-1 flex items-center justify-between">
            <span>Device</span>
            <span className="text-cyan-300">
              {health?.environment.cuda_available ? "CUDA GPU" : "CPU"}
            </span>
          </div>
          <div className="mt-1 flex items-center justify-between">
            <span>API Version</span>
            <span>v{health?.api_version || "0.2.0"}</span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 overflow-y-auto">
        {backendError && (
          <div className="border-b border-rose-500/40 bg-rose-950/40 px-6 py-2.5 font-mono text-xs text-rose-200">
            {backendError}
          </div>
        )}
        <div className="mx-auto max-w-7xl px-6 py-6">
          {activeTab === "overview" && (
            <OverviewSection
              health={health}
              expSummary={expSummary}
              onNavigate={(tab) => setActiveTab(tab as TabId)}
            />
          )}
          {activeTab === "discovery" && <DiscoveryLabSection />}
          {activeTab === "scm" && <ScmLabSection />}
          {activeTab === "counterfactual" && <CounterfactualLabSection />}
          {activeTab === "planning" && <PlanningLabSection />}
          {activeTab === "experiments" && <ExperimentLabSection />}
          {activeTab === "docs" && <DocsSection />}
        </div>
      </main>
    </div>
  );
}
