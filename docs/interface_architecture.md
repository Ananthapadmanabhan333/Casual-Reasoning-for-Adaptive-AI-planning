# CAUSAL-PLAN: Interactive Platform Interface Architecture

**Component Root:** [`frontend/`](../frontend/) (React 18, TypeScript 5.6, Vite 6, Tailwind CSS 3.4, Three.js 0.170, Recharts 2.13)  
**Backend Service:** [`src/causal_plan/api/app.py`](../src/causal_plan/api/app.py) (FastAPI + Pydantic v2)

---

## 1. Design Philosophy: Scientific Research Workbench

Rather than mimicking generic consumer chat or SaaS dashboards, the CAUSAL-PLAN interface is engineered as a **dark-mode scientific instrumentation workbench**:
- **Visual System:** Obsidian laboratory canvas (`#07090F`), recessed instrumentation surfaces (`#0D121C`), crisp 1px slate hairlines, and high-legibility sans (`Inter`) paired with tabular monospace (`JetBrains Mono`) for equations, confidence intervals, p-values, and causal traces.
- **Semantic Color Encoding:**
  - **Cyan (`#22D3EE`)** — Causal graph structure, Rung-2 interventions, and CAUSAL-PLAN trajectories.
  - **Violet (`#A78BFA`)** — Rung-3 counterfactual twin worlds and abducted exogenous states.
  - **Amber (`#F59E0B`)** — CUSUM surprise spikes, shifted mechanisms, epistemic uncertainty, and monolithic baselines.
  - **Emerald (`#34D399`)** — Verified 10-seed empirical benchmarks (`results/`), identifiable SCMs, and active step cursors.
  - **Rose (`#FB7185`)** — Graph mutilation cuts (`do()`), confounding bias, safety violations, and non-identifiable fallbacks.
- **Explicit Data-Origin Provenance:** Every workspace displays a `DataOriginBadge` clearly separating **LIVE SIMULATED BACKEND RUN** outputs from **EMPIRICAL 10-SEED BENCHMARK (`results/`)** artifacts.

---

## 2. High-Level System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   Browser — React + TypeScript + Tailwind                   │
│  ┌──────────────┐  ┌──────────────────────────────────────────────────────┐ │
│  │ Sidebar Nav  │  │ 7 Interactive Research Workspaces (Sections A – G)   │ │
│  │ (A–G + Live  │  │  A. Overview (3D Causal Hierarchy + 9-Stage Flow)    │ │
│  │  GPU Status) │  │  B. Causal Discovery Lab (CSV + PC/GES/NOTEARS)      │ │
│  │              │  │  C. SCM & Intervention Lab (Graph Mutilation)        │ │
│  │              │  │  D. Counterfactual Lab (6-Step Pearl Workflow)       │ │
│  │              │  │  E. Adaptive Planning Lab (Playback + 3D Phase Space)│ │
│  │              │  │  F. Experiment Laboratory (10-Seed Benchmarks)       │ │
│  │              │  │  G. Research Documentation (Live docs/*.md Reader)   │ │
│  └──────────────┘  └──────────────────────────┬───────────────────────────┘ │
│                                               │ Typed REST Client (client.ts)
└───────────────────────────────────────────────┼─────────────────────────────┘
                                                │ HTTP/JSON (Vite /api proxy)
┌───────────────────────────────────────────────▼─────────────────────────────┐
│               FastAPI Backend (src/causal_plan/api/app.py)                  │
│  ┌──────────────┐ ┌──────────────┐ ┌────────────────┐ ┌──────────────────┐  │
│  │ Discovery    │ │ SCM & Do-    │ │ Counterfactual │ │ Adaptive Planner │  │
│  │ (PC/GES/     │ │ Calculus     │ │ 6-Step Engine  │ │ & CUSUM Updater  │  │
│  │  NOTEARS)    │ │ (NetworkX)   │ │ (Gumbel/Add.)  │ │ (Gymnasium Envs) │  │
│  └──────────────┘ └──────────────┘ └────────────────┘ └──────────────────┘  │
│  ┌───────────────────────────────────┐ ┌─────────────────────────────────┐  │
│  │ Empirical Artifacts (results/)    │ │ Research Docs (docs/*.md)       │  │
│  │ + Platform History (JSON)         │ │                                 │  │
│  └───────────────────────────────────┘ └─────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Visualization Components

### 3.1 Interactive Directed Causal Graph (`frontend/src/components/CausalGraphView.tsx`)
- **Topological Layered Layout:** Automatically assigns DAG depth layers (with cycle-safe fallback for temporal transition graphs) so parent-to-child causality flows cleanly left-to-right.
- **Direct Manipulation:** Pointer-event dragging allows researchers to reposition any node interactively.
- **Graph Mutilation Overlay:** During `do(X = x)` interventions, incoming arrows into `X` render as **dashed crimson `CUT (do)` arcs** while preserving outgoing causal descendants.
- **Shift & Dependency Highlighting:** Clicking any node highlights incident edges in amber and reveals its parents, children, ancestors, and Markov blanket; nodes flagged by CUSUM surprise display amber shift halos.
- **Edge Confidence Encoding:** Edge stroke opacity and width scale with bootstrap selection stability ($0\text{–}100\%$).

### 3.2 Restrained 3D Scientific Viewport (`frontend/src/components/CausalManifold3D.tsx`)
Built directly on **Three.js + `OrbitControls`** (with full WebGL lifecycle cleanup and responsive resizing):
- **Architecture Mode (`Research Overview`):** Renders Pearl's three causal rungs (Rung 1 Observational, Rung 2 Interventional SCM, Rung 3 Counterfactual Twin-World) as translucent stacked causal graph manifolds linked by vertical causal-lifting arcs.
- **Trajectory Mode (`Adaptive Planning Lab`):** Plots real 3D phase-space state trajectories (e.g., `temp_a × temp_b × pressure`) contrasting **CAUSAL-PLAN (cyan)** against **Monolithic Baseline (amber)**, with crimson octahedra marking shift onset and an emerald cursor synchronized with the animated step scrubber.

### 3.3 Scientific Charts & Markdown Renderer
- **Recharts Visualizations:** Observational vs. interventional probability density overlays, per-variable interventional delta bars, actual vs. counterfactual vs. twin-world oracle bars, reward + CUSUM surprise timelines with shift reference lines, 5-system benchmark bars, 6-component ablation deltas, and sparsity sensitivity curves.
- **Live Documentation Renderer (`DocsSection.tsx`):** Parses and renders real repository markdown files (`docs/*.md`), including tables, code blocks, headings, and blockquotes directly from `/api/docs`.

---

## 4. Frontend Directory Layout

```
frontend/
├── index.html
├── package.json
├── postcss.config.js
├── tailwind.config.js
├── tsconfig.json
├── vite.config.ts
└── src/
    ├── main.tsx
    ├── index.css
    ├── vite-env.d.ts
    ├── App.tsx
    ├── api/
    │   └── client.ts                 # Strictly typed FastAPI client
    ├── components/
    │   ├── Badges.tsx                # DataOriginBadge, MetricTile, SectionHeader
    │   ├── CausalGraphView.tsx       # Interactive draggable SVG causal graph
    │   └── CausalManifold3D.tsx      # Three.js WebGL 3D manifold & trajectory view
    └── sections/
        ├── OverviewSection.tsx       # Section A: Research Overview
        ├── DiscoveryLabSection.tsx   # Section B: Causal Discovery Lab
        ├── ScmLabSection.tsx         # Section C: Structural Causal Model Lab
        ├── CounterfactualLabSection.tsx # Section D: Counterfactual Lab
        ├── PlanningLabSection.tsx    # Section E: Adaptive Planning Lab
        ├── ExperimentLabSection.tsx  # Section F: Experiment Laboratory
        └── DocsSection.tsx           # Section G: Research Documentation
```
