import React, { useEffect, useState } from "react";
import { BookOpen, FileText } from "lucide-react";
import { api } from "../api/client";
import { DataOriginBadge, SectionHeader } from "../components/Badges";

function renderMarkdownBlocks(md: string): React.ReactNode {
  const lines = md.split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Code block
    if (line.trim().startsWith("```")) {
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      blocks.push(
        <pre
          key={`code-${i}`}
          className="my-3 overflow-x-auto rounded border border-slate-800 bg-[#070B12] p-3 font-mono text-xs text-cyan-200"
        >
          {codeLines.join("\n")}
        </pre>
      );
      i++;
      continue;
    }

    // Table block
    if (line.trim().startsWith("|") && i + 1 < lines.length && lines[i + 1].includes("---")) {
      const headerCells = line
        .split("|")
        .slice(1, -1)
        .map((c) => c.trim());
      i += 2;
      const bodyRows: string[][] = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        bodyRows.push(
          lines[i]
            .split("|")
            .slice(1, -1)
            .map((c) => c.trim())
        );
        i++;
      }
      blocks.push(
        <div key={`tbl-${i}`} className="my-3 overflow-x-auto rounded border border-slate-800">
          <table className="w-full text-left font-mono text-xs">
            <thead className="bg-[#0A0F18] text-[10px] uppercase text-slate-400">
              <tr>
                {headerCells.map((h, hi) => (
                  <th key={hi} className="px-3 py-2">
                    {h.replace(/\*\*/g, "")}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {bodyRows.map((row, ri) => (
                <tr key={ri} className="hover:bg-slate-900/40">
                  {row.map((cell, ci) => (
                    <td key={ci} className="px-3 py-1.5 text-slate-300">
                      {cell.replace(/\*\*/g, "").replace(/`/g, "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    if (line.startsWith("# ")) {
      blocks.push(
        <h1 key={i} className="mt-2 border-b border-slate-800 pb-2 text-xl font-bold text-slate-100">
          {line.slice(2)}
        </h1>
      );
    } else if (line.startsWith("## ")) {
      blocks.push(
        <h2 key={i} className="mt-5 text-base font-semibold text-cyan-300">
          {line.slice(3)}
        </h2>
      );
    } else if (line.startsWith("### ")) {
      blocks.push(
        <h3 key={i} className="mt-3 text-sm font-semibold text-slate-200">
          {line.slice(4)}
        </h3>
      );
    } else if (line.trim().startsWith("- ") || line.trim().startsWith("* ")) {
      blocks.push(
        <li key={i} className="ml-5 list-disc text-xs leading-relaxed text-slate-300">
          {line.trim().slice(2).replace(/\*\*/g, "")}
        </li>
      );
    } else if (line.trim().startsWith("> ")) {
      blocks.push(
        <blockquote
          key={i}
          className="my-2 border-l-2 border-cyan-500/50 bg-cyan-950/20 px-3 py-1.5 text-xs italic text-slate-300"
        >
          {line.trim().slice(2).replace(/\*\*/g, "")}
        </blockquote>
      );
    } else if (line.trim() === "---") {
      blocks.push(<hr key={i} className="my-4 border-slate-800" />);
    } else if (line.trim().length > 0) {
      blocks.push(
        <p key={i} className="my-1.5 text-xs leading-relaxed text-slate-300">
          {line.replace(/\*\*/g, "")}
        </p>
      );
    }
    i++;
  }
  return blocks;
}

export const DocsSection: React.FC = () => {
  const [docs, setDocs] = useState<{ slug: string; filename: string; title: string; bytes: number }[]>([]);
  const [activeSlug, setActiveSlug] = useState<string>("research_proposal");
  const [content, setContent] = useState<string>("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api
      .listDocs()
      .then((res) => {
        setDocs(res.documents);
        if (res.documents.length && !res.documents.some((d) => d.slug === activeSlug)) {
          setActiveSlug(res.documents[0].slug);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!activeSlug) return;
    setLoading(true);
    api
      .getDoc(activeSlug)
      .then((d) => setContent(d.content))
      .catch(() => setContent("Failed to load document from backend /api/docs."))
      .finally(() => setLoading(false));
  }, [activeSlug]);

  return (
    <div className="space-y-6">
      <SectionHeader
        code="SEC-G"
        title="Research Documentation Library"
        subtitle="Live markdown reader serving verified CAUSAL-PLAN scientific papers, protocols, benchmark results, causal analyses, and architecture specs directly from docs/."
        badge={<DataOriginBadge origin="empirical" label={`${docs.length} LIVE DOCS IN docs/`} />}
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lab-card h-fit p-3 lg:col-span-3">
          <div className="mb-2 flex items-center gap-1.5 px-2 font-mono text-[11px] uppercase text-slate-400">
            <BookOpen className="h-3.5 w-3.5 text-cyan-400" />
            Repository Documents
          </div>
          <div className="space-y-1">
            {docs.map((d) => (
              <button
                key={d.slug}
                onClick={() => setActiveSlug(d.slug)}
                className={`flex w-full items-center justify-between rounded px-2.5 py-2 text-left text-xs transition ${
                  activeSlug === d.slug
                    ? "bg-cyan-500/15 font-medium text-cyan-200"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                }`}
              >
                <span className="flex items-center gap-2 truncate">
                  <FileText className="h-3.5 w-3.5 shrink-0" />
                  <span className="truncate font-mono text-[11px]">{d.filename}</span>
                </span>
                <span className="ml-2 font-mono text-[10px] text-slate-600">
                  {(d.bytes / 1024).toFixed(0)}K
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="lab-card max-h-[75vh] overflow-y-auto p-6 lg:col-span-9">
          {loading ? (
            <div className="font-mono text-xs text-slate-500">Loading {activeSlug}.md...</div>
          ) : (
            <div>{renderMarkdownBlocks(content)}</div>
          )}
        </div>
      </div>
    </div>
  );
};
