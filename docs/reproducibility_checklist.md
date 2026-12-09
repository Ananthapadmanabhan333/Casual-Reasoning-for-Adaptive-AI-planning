# CAUSAL-PLAN: Reproducibility Specification & Audit Checklist

This document provides complete, verifiable provenance for every experimental result reported in CAUSAL-PLAN, aligned with the NeurIPS / ML Reproducibility Checklist.

---

## 1. Verified Hardware & Software Environment

Captured programmatically in [`results/environment_manifest.json`](../results/environment_manifest.json):

| Dimension | Recorded Value |
| :--- | :--- |
| **Operating System** | Windows 11 AMD64 (`Windows-10-10.0.26200-SP0`) |
| **CPU** | 16 logical cores (AMD64) |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`8.0 GB` VRAM, Driver `592.82`, System CUDA `13.1`) |
| **Python** | `3.11.9` (isolated virtual environment `.venv/`) |
| **PyTorch** | `2.14.1+cu126` (`cuda_available: true`, CUDA runtime `12.6`, CPU fallback supported) |
| **Scientific Stack** | `numpy 2.2.6`, `scipy 1.15.3`, `pandas 3.1.2`, `scikit-learn 1.9.1`, `networkx 3.6.1`, `gymnasium 1.4.0`, `causal-learn 0.1.4.8`, `dowhy 0.14` |
| **API & Test Stack** | `fastapi 0.166.0`, `pydantic 2.14.4`, `uvicorn 0.56.0`, `httpx 0.29.0`, `pytest 9.2.0` |
| **Frontend Toolchain** | Node.js `v24.19.0`, npm `11.17.0`, React `18.3.1`, TypeScript `5.6.3`, Vite `6.4.6`, Tailwind CSS `3.4.17`, Three.js `0.170.0`, Recharts `2.15.4` |
| **Pinned Dependencies** | [`requirements.txt`](../requirements.txt), [`pyproject.toml`](../pyproject.toml), [`frontend/package.json`](../frontend/package.json), [`frontend/package-lock.json`](../frontend/package-lock.json) |

---

## 2. Dataset Provenance & Random Seed Protocol

- **Dataset Catalog:** Full source, license, assumptions, and limitations documented in [`datasets/catalog.py`](../datasets/catalog.py) and [`docs/benchmark_protocol.md`](benchmark_protocol.md).
- **Random Seeds:**
  - Main benchmarks (11 scenarios × 5 systems) and Discovery/ATE benchmarks: **`[1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009]`** ($N = 10$ paired seeds).
  - Ablation studies (6 scenarios × 7 variants): **`[1000..1009]`** ($N = 10$ paired seeds).
  - Sensitivity sweeps (sparsity $k/d$ and CVaR $\lambda$): **`[1000..1005]`** ($N = 6$ seeds).
  - Counterfactual stress tests: **`[1000..1004]`** ($N = 5$ seeds per noise × persistence cell).
  - Shared warmup transitions are generated deterministically per seed via `np.random.default_rng(seed)` so all compared systems start from identical experience.

---

## 3. Saved Experiment Artifacts (`experiments/` & `results/`)

| Artifact | Path | Purpose |
| :--- | :--- | :--- |
| Main Benchmark Config | [`experiments/main_benchmark_config.json`](../experiments/main_benchmark_config.json) | Exact seeds, scenarios, and systems for main run |
| Ablation Config | [`experiments/ablation_config.json`](../experiments/ablation_config.json) | Exact seeds, scenarios, and 7 variants for ablations |
| Raw Per-Seed Main CSV | [`results/main_benchmarks_raw.csv`](../results/main_benchmarks_raw.csv) | 550 raw episode rows (11 scenarios × 5 systems × 10 seeds) |
| Aggregated Main JSON | [`results/main_benchmarks_summary.json`](../results/main_benchmarks_summary.json) | 95% bootstrap CIs + Wilcoxon / Holm–Bonferroni / Cliff's $\delta$ |
| Raw Per-Seed Ablation CSV | [`results/ablation_study_raw.csv`](../results/ablation_study_raw.csv) | 420 raw ablation rows (6 scenarios × 7 variants × 10 seeds) |
| Aggregated Ablation JSON | [`results/ablation_study_summary.json`](../results/ablation_study_summary.json) | Paired statistical comparisons vs. Full CAUSAL-PLAN |
| Discovery, ATE & CF Stress | [`results/discovery_and_interventions.json`](../results/discovery_and_interventions.json) | PC/GES/NOTEARS (90 runs), ATE (10 seeds), CF stress (20 runs) |
| Sensitivity Sweeps | [`results/sensitivity_analysis.json`](../results/sensitivity_analysis.json) | Sparsity $k/d$ and CVaR $\lambda$ sweeps |
| Discovered Causal Graphs | [`results/main_benchmarks_causal_graphs.json`](../results/main_benchmarks_causal_graphs.json) | Initial discovered parent sets vs. ground-truth edges |
| Model Checkpoints | `results/checkpoints/*.json` (22 files) | Serialized post-episode SCM graphs, SHD, revised nodes & CF samples |
| Hardware/Software Manifest | [`results/environment_manifest.json`](../results/environment_manifest.json) | Complete machine/library/dataset provenance |

---

## 4. Exact End-to-End Reproduction Commands

```powershell
# 1. Create isolated Python environment and install dependencies
python -m venv .venv
.venv\Scripts\pip.exe install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\pip.exe install -r requirements.txt
.venv\Scripts\pip.exe install -e .

# 2. Verify all 30 unit & integration tests
.venv\Scripts\pytest.exe -v

# 3. Reproduce full 10-seed benchmarks, discovery/ATE tests, and sensitivity sweeps
.venv\Scripts\python.exe scripts\run_experiments.py

# 4. Reproduce full 10-seed 6-component ablation studies
.venv\Scripts\python.exe scripts\run_ablations.py

# 5. Regenerate exact summary tables & publication figures from saved results/
.venv\Scripts\python.exe scripts\summarize_results.py
.venv\Scripts\python.exe scripts\generate_figures.py

# 6. Build and verify the interactive frontend workbench
npm --prefix frontend install
npm --prefix frontend run build
```
