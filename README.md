# Hybrid Velocity Framework — Reproducibility Package

Reproducibility artefacts for the paper:

> **HybridVelocity: A Physics-Inspired Framework for Estimating Software Development Effort with Generative AI Assistance**
>
> *Journal of Software: Evolution and Process (JSEP)*

## Repository Structure

```
├── reproduce_all.py          # Single script reproducing ALL empirical claims
├── requirements.txt          # Python dependencies
├── data/
│   ├── retrospective_projects.csv   # N = 20 retrospective projects
│   └── prospective_cases.csv        # N = 5 prospective validation cases
└── output/                   # Generated after running the script
    ├── all_results.json      # All numerical results
    └── fig_sobol.pdf/.png    # Sobol sensitivity figure
```

## Quick Start

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv && source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run full reproducibility suite
python reproduce_all.py
```

The script runs in under 60 seconds and requires no GPU.

## What It Reproduces

| Section | Claim | Key Result |
|---------|-------|------------|
| §5.1 | HVF accuracy | MAPE = 17.7%, Pred(25) = 0.70 |
| §5.2 | R² and model fit | LOOCV R² = 0.95, Adj. R² = 0.94 |
| §5.3 | Stratified analysis | Low/Med/High risk MAPEs |
| §5.4 | EL·HI interaction | ΔR² = 0.004, not significant |
| §5.5 | Wilcoxon tests | HVF vs Expert: W = 45, p = 0.024 |
| §5.6 | Error decomposition | Expert −26.1%, COCOMO −7.1%, HVF +3.6% |
| §5.7 | ML baselines | Ridge MAPE = 15.4% (beats HVF on MAPE) |
| §5.8 | Bootstrap CIs | HVF [11.5%, 24.3%] vs Expert [25.3%, 26.8%] |
| §5.9 | LOOCV diagnostic | Full-fit R² = 0.963 vs LOOCV 0.95 |
| §5.10 | Outlier sensitivity | Trimmed MAPE = 16.7% |
| §5.11 | Repeated k-fold | Mean = 20.0%, SD = 8.1% |
| §5.12 | Prospective validation | HVF 9.2% vs Expert 36.8% |
| §6 | Sobol sensitivity | Φ = 0.59, η = 0.34 |
| §7.1 | Paradox simulation | 139h AI vs 93h manual (+49%) |
| §7.2 | Adjustment forms | Mult 17.7% vs Add 21.3% vs Log-lin 24.8% |
| §7.4 | Ablation study | Top-1 18.0%, Top-2 16.6%, Full 17.7% |

## Dependencies

- Python ≥ 3.9
- numpy ≥ 1.24
- scipy ≥ 1.10
- scikit-learn ≥ 1.3
- pandas ≥ 2.0
- matplotlib ≥ 3.7
- SALib ≥ 1.4

## Output

All numerical results are saved to `output/all_results.json`. The Sobol sensitivity figure is saved to `output/fig_sobol.pdf` and `output/fig_sobol.png`.

Each claim printed to the console includes a `[PASS]` or `[FAIL]` indicator against the paper's reported value (tolerance ± 0.5 pp for percentages, ± 0.1 for other metrics).

## License

MIT — see [LICENSE](LICENSE).
