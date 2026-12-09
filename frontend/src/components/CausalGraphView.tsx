import React, { useEffect, useMemo, useRef, useState } from "react";

export interface GraphEdgeInput {
  source: string;
  target: string;
  weight?: number;
  confidence?: number;
  edge_type?: "directed" | "undirected" | "bidirected";
}

interface CausalGraphViewProps {
  nodes: string[];
  edges: GraphEdgeInput[];
  mutilatedEdges?: [string, string][];
  intervenedNode?: string | null;
  flaggedNodes?: string[];
  selectedNode?: string | null;
  onSelectNode?: (node: string | null) => void;
  height?: number;
  title?: string;
}

interface Pos {
  x: number;
  y: number;
}

function computeInitialLayout(
  nodes: string[],
  edges: GraphEdgeInput[],
  width: number,
  height: number
): Record<string, Pos> {
  const pos: Record<string, Pos> = {};
  if (nodes.length === 0) return pos;

  // Compute topological depth layers cleanly (cycle-safe)
  const inDeg: Record<string, number> = {};
  const adj: Record<string, string[]> = {};
  for (const n of nodes) {
    inDeg[n] = 0;
    adj[n] = [];
  }
  for (const e of edges) {
    if (e.source === e.target) continue;
    if (adj[e.source] && inDeg[e.target] !== undefined) {
      adj[e.source].push(e.target);
      inDeg[e.target] += 1;
    }
  }
  const layer: Record<string, number> = {};
  const queue = nodes.filter((n) => inDeg[n] === 0);
  const visited = new Set<string>();
  for (const n of queue) layer[n] = 0;

  while (queue.length > 0) {
    const u = queue.shift()!;
    if (visited.has(u)) continue;
    visited.add(u);
    for (const v of adj[u] || []) {
      layer[v] = Math.max(layer[v] ?? 0, (layer[u] ?? 0) + 1);
      inDeg[v] -= 1;
      if (inDeg[v] <= 0) queue.push(v);
    }
  }
  // Fallback layer for any cyclic / unvisited nodes
  let fallbackLayer = Math.max(0, ...Object.values(layer));
  for (const n of nodes) {
    if (layer[n] === undefined) {
      layer[n] = fallbackLayer;
    }
  }

  const byLayer: Record<number, string[]> = {};
  for (const n of nodes) {
    const l = layer[n];
    byLayer[l] = byLayer[l] || [];
    byLayer[l].push(n);
  }
  const layerKeys = Object.keys(byLayer)
    .map(Number)
    .sort((a, b) => a - b);

  const padX = 85;
  const padY = 58;
  const usableW = Math.max(200, width - padX * 2);
  const usableH = Math.max(140, height - padY * 2);

  if (layerKeys.length === 1 && nodes.length > 3) {
    // Clean elliptical layout if single flat layer
    const cx = width / 2;
    const cy = height / 2;
    const rx = usableW * 0.42;
    const ry = usableH * 0.4;
    nodes.forEach((n, idx) => {
      const ang = (2 * Math.PI * idx) / nodes.length - Math.PI / 2;
      pos[n] = { x: cx + rx * Math.cos(ang), y: cy + ry * Math.sin(ang) };
    });
    return pos;
  }

  layerKeys.forEach((lk, colIdx) => {
    const colNodes = byLayer[lk];
    const x =
      layerKeys.length === 1
        ? width / 2
        : padX + (colIdx / (layerKeys.length - 1)) * usableW;
    colNodes.forEach((n, rowIdx) => {
      const y =
        colNodes.length === 1
          ? height / 2
          : padY + (rowIdx / (colNodes.length - 1)) * usableH;
      pos[n] = { x, y };
    });
  });

  return pos;
}

export const CausalGraphView: React.FC<CausalGraphViewProps> = ({
  nodes,
  edges,
  mutilatedEdges = [],
  intervenedNode = null,
  flaggedNodes = [],
  selectedNode = null,
  onSelectNode,
  height = 360,
  title,
}) => {
  const width = 680;
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [positions, setPositions] = useState<Record<string, Pos>>({});
  const [dragging, setDragging] = useState<string | null>(null);

  const layoutKey = useMemo(
    () => `${nodes.join(",")}|${edges.map((e) => `${e.source}->${e.target}`).join(",")}`,
    [nodes, edges]
  );

  useEffect(() => {
    setPositions(computeInitialLayout(nodes, edges, width, height));
  }, [layoutKey, height]);

  const mutilatedSet = useMemo(
    () => new Set(mutilatedEdges.map(([u, v]) => `${u}->${v}`)),
    [mutilatedEdges]
  );
  const flaggedSet = useMemo(() => new Set(flaggedNodes), [flaggedNodes]);

  const handlePointerMove = (ev: React.PointerEvent<SVGSVGElement>) => {
    if (!dragging || !svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * width;
    const y = ((ev.clientY - rect.top) / rect.height) * height;
    setPositions((prev) => ({
      ...prev,
      [dragging]: {
        x: Math.max(44, Math.min(width - 44, x)),
        y: Math.max(30, Math.min(height - 30, y)),
      },
    }));
  };

  return (
    <div className="lab-card lab-grid-bg relative overflow-hidden">
      {title && (
        <div className="flex items-center justify-between border-b border-slate-800/80 bg-[#0A0F18]/90 px-3.5 py-2">
          <span className="font-mono text-xs font-medium text-slate-300">{title}</span>
          <span className="font-mono text-[10px] text-slate-500">
            {nodes.length} nodes · {edges.filter((e) => e.source !== e.target).length} cross-edges · drag nodes to reposition
          </span>
        </div>
      )}
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full select-none"
        style={{ height }}
        onPointerMove={handlePointerMove}
        onPointerUp={() => setDragging(null)}
        onPointerLeave={() => setDragging(null)}
      >
        <defs>
          <marker id="arrow-cyan" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#22D3EE" />
          </marker>
          <marker id="arrow-rose" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#FB7185" />
          </marker>
          <marker id="arrow-amber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#F59E0B" />
          </marker>
          <marker id="arrow-slate" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
          </marker>
        </defs>

        {/* Directed Edges */}
        {edges.map((e, idx) => {
          if (e.source === e.target) return null;
          const p1 = positions[e.source];
          const p2 = positions[e.target];
          if (!p1 || !p2) return null;

          const key = `${e.source}->${e.target}`;
          const isMutilated = mutilatedSet.has(key);
          const isRelated =
            selectedNode !== null && (e.source === selectedNode || e.target === selectedNode);
          const conf = e.confidence ?? 1.0;

          const dx = p2.x - p1.x;
          const dy = p2.y - p1.y;
          const dist = Math.max(1, Math.hypot(dx, dy));
          const rStart = 28;
          const rEnd = 31;
          const sx = p1.x + (dx / dist) * rStart;
          const sy = p1.y + (dy / dist) * rStart;
          const ex = p2.x - (dx / dist) * rEnd;
          const ey = p2.y - (dy / dist) * rEnd;

          // Subtle curve offset to separate opposing or crowded arcs
          const curve = 14;
          const mx = (sx + ex) / 2 - (dy / dist) * curve;
          const my = (sy + ey) / 2 + (dx / dist) * curve;

          const stroke = isMutilated
            ? "#FB7185"
            : isRelated
            ? "#F59E0B"
            : selectedNode
            ? "#475569"
            : "#22D3EE";
          const marker =
            e.edge_type === "undirected"
              ? undefined
              : isMutilated
              ? "url(#arrow-rose)"
              : isRelated
              ? "url(#arrow-amber)"
              : selectedNode
              ? "url(#arrow-slate)"
              : "url(#arrow-cyan)";

          const labelText =
            e.weight !== undefined && Math.abs(e.weight) !== 1
              ? e.weight.toFixed(2)
              : e.confidence !== undefined && e.confidence < 0.999
              ? `${Math.round(e.confidence * 100)}%`
              : "";

          return (
            <g key={`${key}-${idx}`}>
              <path
                d={`M ${sx} ${sy} Q ${mx} ${my} ${ex} ${ey}`}
                fill="none"
                stroke={stroke}
                strokeWidth={isMutilated ? 2 : 1.2 + conf * 1.4}
                strokeDasharray={isMutilated ? "5 4" : e.edge_type === "undirected" ? "3 3" : undefined}
                strokeOpacity={isMutilated ? 0.85 : Math.max(0.35, conf)}
                markerEnd={marker}
              />
              {isMutilated && (
                <text
                  x={mx}
                  y={my - 4}
                  textAnchor="middle"
                  className="fill-rose-400 font-mono text-[9px] font-semibold"
                >
                  CUT (do)
                </text>
              )}
              {!isMutilated && labelText && (
                <text
                  x={mx}
                  y={my - 4}
                  textAnchor="middle"
                  className="fill-slate-400 font-mono text-[9px]"
                >
                  {labelText}
                </text>
              )}
            </g>
          );
        })}

        {/* Nodes */}
        {nodes.map((node) => {
          const p = positions[node];
          if (!p) return null;
          const isIntervened = intervenedNode === node;
          const isFlagged = flaggedSet.has(node);
          const isSelected = selectedNode === node;
          const fill = isIntervened
            ? "#1F1224"
            : isFlagged
            ? "#241B0E"
            : isSelected
            ? "#0E2233"
            : "#0F172A";
          const stroke = isIntervened
            ? "#FB7185"
            : isFlagged
            ? "#F59E0B"
            : isSelected
            ? "#22D3EE"
            : "#334155";

          return (
            <g
              key={node}
              transform={`translate(${p.x}, ${p.y})`}
              className="cursor-grab active:cursor-grabbing"
              onPointerDown={(ev) => {
                ev.stopPropagation();
                setDragging(node);
                onSelectNode?.(isSelected ? null : node);
              }}
            >
              {(isIntervened || isFlagged || isSelected) && (
                <circle r={30} fill="none" stroke={stroke} strokeOpacity={0.35} strokeWidth={2} />
              )}
              <circle r={24} fill={fill} stroke={stroke} strokeWidth={isIntervened || isSelected ? 2.2 : 1.5} />
              <text
                y={3}
                textAnchor="middle"
                className="fill-slate-100 font-mono text-[10px] font-semibold pointer-events-none"
              >
                {node.length > 9 ? `${node.slice(0, 8)}…` : node}
              </text>
              {isIntervened && (
                <text
                  y={-29}
                  textAnchor="middle"
                  className="fill-rose-400 font-mono text-[9px] font-bold"
                >
                  do({node})
                </text>
              )}
              {isFlagged && !isIntervened && (
                <text
                  y={-29}
                  textAnchor="middle"
                  className="fill-amber-300 font-mono text-[9px] font-semibold"
                >
                  SHIFT
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
};
