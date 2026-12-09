# CAUSAL-PLAN: Backend API Integration Specification

**Implementation:** [`src/causal_plan/api/app.py`](../src/causal_plan/api/app.py)  
**Frontend Client:** [`frontend/src/api/client.ts`](../frontend/src/api/client.ts)  
**Automated Tests:** [`tests/test_platform_api.py`](../tests/test_platform_api.py), [`tests/test_pipeline_and_api.py`](../tests/test_pipeline_and_api.py)

---

## 1. Architecture & Integration Guarantees

- **Zero Mocked Responses:** Every endpoint invokes live `causal_plan` Python/PyTorch modules or reads genuine serialized benchmark artifacts from `results/` and `docs/`.
- **Input Validation:** All request bodies are strictly validated with **Pydantic v2** schemas (enforcing numeric bounds, valid enum choices, and required fields); invalid requests return structured `HTTP 400` or `HTTP 422` JSON errors with human-readable `detail` messages surfaced directly in the UI.
- **CORS & Proxy:** FastAPI enables CORS middleware for local cross-origin access, while [`frontend/vite.config.ts`](../frontend/vite.config.ts) proxies `/api/*` and `/health` to `http://127.0.0.1:8000` (overridable via `VITE_API_BASE`).
- **Result Persistence & History:** Interactive executions in Discovery, Intervention, Counterfactual, and Adaptive Planning automatically append compact structured audit records (timestamp, module, `data_origin`, summary, key metrics) to `results/platform_history.json` (capped at the latest 50 interactive runs).

---

## 2. Complete Endpoint Reference

### System & Status
| Method | Endpoint | Purpose | Data Origin |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/health` (alias `/health`) | Live OS, Python, PyTorch, CUDA GPU/VRAM diagnostics, empirical artifact checklist, and doc count. | Live Hardware Inspection |

### Causal Discovery Lab
| Method | Endpoint | Purpose | Key Request Fields |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/discovery/presets` | List preset synthetic & environment observational datasets. | — |
| `POST` | `/api/discovery/run` (alias `/discover`) | Execute `pc`, `ges`, or PyTorch `notears` with optional bootstrap stability (`0..30`) and missing-data imputation. | `preset` OR `csv_text` OR (`data`, `node_names`), `method`, `n_bootstrap`, `min_confidence`, `missing_strategy`, `seed` |

**Response (`POST /api/discovery/run`):**
Returns `{ data_origin, dataset, n_samples, runtime_ms, report: DiscoveryReport, true_edges, ground_truth_metrics: { shd, precision, recall, f1 } }`.

### Structural Causal Model & Interventions
| Method | Endpoint | Purpose | Key Request Fields |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/scm/presets` | List interactive preset SCMs with structural equations and default interventions. | — |
| `POST` | `/api/scm/inspect` | Instantiate `StructuralCausalModel`, validate DAG acyclicity, compute topological order, ancestors/descendants/Markov blanket, and observational moments. | `equations: LinearEquationSpec[]`, `n_samples`, `seed` |
| `POST` | `/api/scm/intervene` (alias `/intervene`) | Execute graph-mutilated `hard` / `soft_shift` / `scale` intervention; contrast Rung-1 $E[Y \mid X=x]$ vs. Rung-2 $E[Y \mid \mathrm{do}(X=x)]$, ATE, mutilated edges, per-node deltas, and 16-bin density histograms. | `equations`, `variable`, `value`, `target`, `intervention_type`, `n_samples`, `seed` |

### Counterfactual Reasoning Lab
| Method | Endpoint | Purpose | Key Request Fields |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/counterfactual/presets` | List supported static & interactive environment counterfactual scenarios. | — |
| `POST` | `/counterfactual` | Execute 6-step Pearl counterfactual workflow on a static linear SCM with optional `identifiability_override`. | `equations`, `observed_values`, `interventions`, `identifiability_override` |
| `POST` | `/api/counterfactual/environment` | Fit live temporal SCM on `CausalChem` or `CausalGrid`, abduct observed transition, evaluate alternative actions, and verify against exact simulator `twin_world_step` oracle. | `scenario`, `alternative_actions`, `identifiability_override`, `seed` |

### Adaptive Planning Lab
| Method | Endpoint | Purpose | Key Request Fields |
| :---: | :--- | :--- | :--- |
| `POST` | `/api/planning/run` (alias `/pipeline/run`) | Execute live closed-loop `CausalPlanPipeline` on `causal_chem`, `cartpole_shift`, `causal_grid`, or `causal_med` with scheduled shifts, external interventions, optional side-by-side `MonolithicMBRLPlanner` comparison, and full step-by-step trajectory + CUSUM + causal traces. | `environment`, `warmup_steps`, `episode_steps`, `horizon`, `scheduled_shifts`, `scheduled_interventions`, `compare_baseline`, `exogenous_persistence`, `seed` |

### Empirical Experiment Laboratory & History
| Method | Endpoint | Source File | `data_origin` Tag |
| :---: | :--- | :--- | :--- |
| `GET` | `/api/experiments/summary` | `results/main_benchmarks_summary.json` | `empirical_10seed_benchmark` |
| `GET` | `/api/experiments/ablations` | `results/ablation_study_summary.json` | `empirical_10seed_ablation` |
| `GET` | `/api/experiments/discovery` | `results/discovery_and_interventions.json` | `empirical_10seed_benchmark` |
| `GET` | `/api/experiments/sensitivity` | `results/sensitivity_analysis.json` | `empirical_6seed_sensitivity` |
| `GET` | `/api/experiments/manifest` | `results/environment_manifest.json` | Hardware, software & dataset catalog |
| `GET` | `/api/experiments/history` | `results/platform_history.json` | `interactive_session_history` |
| `DELETE` | `/api/experiments/history` | Clears `results/platform_history.json` | — |

### Research Documentation
| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/docs` | Enumerate all markdown documentation files in `docs/` with titles and sizes. |
| `GET` | `/api/docs/{slug}` | Serve raw markdown content for `docs/{slug}.md` with path-traversal protection (`os.path.basename`). |

---

## 3. Error Handling Contract

- **Missing empirical artifacts:** Returns `HTTP 404` with actionable instructions to run `scripts/run_experiments.py` or `scripts/run_ablations.py`.
- **Cyclic SCM definitions / malformed CSVs / invalid parameters:** Returns `HTTP 400` with the exact underlying validation exception message.
- **Offline backend detection:** The frontend shell polls `/api/health` on mount and surfaces a prominent top banner if the FastAPI server is not running.
