import React from "react";

export const DataOriginBadge: React.FC<{
  origin: "empirical" | "simulated" | "warning" | "identifiable" | "fallback";
  label?: string;
}> = ({ origin, label }) => {
  const styles: Record<typeof origin, { cls: string; text: string }> = {
    empirical: {
      cls: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
      text: label || "EMPIRICAL 10-SEED BENCHMARK (results/)",
    },
    simulated: {
      cls: "border-cyan-500/40 bg-cyan-500/10 text-cyan-300",
      text: label || "LIVE SIMULATED BACKEND RUN",
    },
    identifiable: {
      cls: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
      text: label || "IDENTIFIABLE SCM",
    },
    warning: {
      cls: "border-amber-500/40 bg-amber-500/10 text-amber-300",
      text: label || "PARTIALLY IDENTIFIABLE / UNCERTAIN",
    },
    fallback: {
      cls: "border-rose-500/40 bg-rose-500/10 text-rose-300",
      text: label || "NON-IDENTIFIABLE FALLBACK",
    },
  };
  const cfg = styles[origin];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[10px] font-medium tracking-wider uppercase ${cfg.cls}`}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" />
      {cfg.text}
    </span>
  );
};

export const MetricTile: React.FC<{
  label: string;
  value: string;
  sub?: string;
  accent?: "cyan" | "emerald" | "amber" | "violet" | "rose" | "slate";
}> = ({ label, value, sub, accent = "slate" }) => {
  const accentMap = {
    cyan: "text-cyan-300",
    emerald: "text-emerald-300",
    amber: "text-amber-300",
    violet: "text-violet-300",
    rose: "text-rose-300",
    slate: "text-slate-100",
  };
  return (
    <div className="rounded-md border border-slate-800/80 bg-[#0A0F18] px-3.5 py-2.5">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className={`mt-1 font-mono text-lg font-semibold ${accentMap[accent]}`}>{value}</div>
      {sub && <div className="mt-0.5 font-mono text-[11px] text-slate-500">{sub}</div>}
    </div>
  );
};

export const SectionHeader: React.FC<{
  code: string;
  title: string;
  subtitle: string;
  badge?: React.ReactNode;
}> = ({ code, title, subtitle, badge }) => (
  <div className="mb-5 flex flex-wrap items-start justify-between gap-3 border-b border-slate-800/80 pb-4">
    <div>
      <div className="flex items-center gap-2">
        <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cyan-300">
          {code}
        </span>
        <h2 className="text-xl font-semibold tracking-tight text-slate-100">{title}</h2>
      </div>
      <p className="mt-1 text-sm text-slate-400">{subtitle}</p>
    </div>
    {badge && <div>{badge}</div>}
  </div>
);
