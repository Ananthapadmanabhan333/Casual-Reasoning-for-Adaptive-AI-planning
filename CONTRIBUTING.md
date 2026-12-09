# Contributing to CAUSAL-PLAN

We welcome rigorous scientific and engineering contributions to **CAUSAL-PLAN**—including new causal planning environments, discovery algorithms, latent-confounder belief filters, formal safety shields, and benchmark analyses.

---

## Scientific Integrity Standards

1. **Zero Hardcoded or Fabricated Results:** All benchmark tables, charts, and claims must be generated programmatically from logged raw runs in `results/` with fixed seeds.
2. **Explicit Causal Assumptions:** Any new discovery, intervention, or counterfactual method must declare its exact identifiability assumptions (e.g., causal sufficiency, additive noise, Gumbel-Max stability) and handle assumption violations gracefully.
3. **Fair Baselines:** New planners must be evaluated against matched-warmup and matched-compute baselines using paired multi-seed statistical testing (`benchmarks/stats.py`).
4. **Honest Failure-Mode Reporting:** Negative results and degradation regimes must be documented in `docs/error_analysis.md`.

---

## Development Setup

```powershell
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
.venv\Scripts\pip.exe install -e .
npm --prefix frontend install
```

## Pre-PR Verification Checklist

Before opening a pull request, verify all checks pass locally:

1. **Python Unit & Integration Tests:** `.venv\Scripts\pytest.exe -v`
2. **Frontend TypeScript & Production Build:** `npm --prefix frontend run build`
3. **Reproducibility:** If modifying algorithms or environments, update `experiments/*.json` configs and document expected metric changes.
4. **Secret Hygiene:** Ensure no `.env` files, API tokens, or private keys are staged.
