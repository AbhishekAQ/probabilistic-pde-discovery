# Probabilistic Treatment of PDE Discovery from Image Sequences

**M2 MLDM Project -- January 2026**
**Author: Abhishek Kumar**

A rigorous probabilistic framework for discovering Partial Differential Equations
from image sequences using Sparse Identification of Nonlinear Dynamics (SINDy),
with complete uncertainty quantification.

## Overview

Traditional PDE discovery gives single-point coefficient estimates with no
reliability assessment. This framework addresses that by providing:

- **Confidence intervals** for every discovered coefficient
- **Selection probabilities** quantifying how likely each term belongs in the PDE
- **Bayes factors** for statistical evidence strength
- **Multiple independent methods** (Bootstrap, Bayesian MAP, Ensemble) for cross-validation

The system handles both clean synthetic data and noisy, unregistered experimental
images through optical flow-based registration.

## Key Features

| Method | Purpose | Output |
|--------|---------|--------|
| Bootstrap SINDy | Non-parametric uncertainty | Confidence intervals, selection probability |
| Bayesian MAP | Principled probabilistic inference | Credible intervals, posterior estimates |
| Ensemble SINDy | Robustness to hyperparameters | Stability metrics, consensus model |
| Stability Selection | Conservative term selection | High-confidence terms only |

### Decision Rules

| Criteria | Decision |
|----------|----------|
| P(selected) > 0.75 AND BF > 10 | **Include** -- strong evidence |
| P(selected) > 0.50 AND BF > 3 | **Include** -- moderate evidence |
| P(selected) < 0.25 OR BF < 1 | **Exclude** -- insufficient evidence |

## Project Structure

```
.
├── src/                        # Core library
│   ├── probabilistic_utils.py      # UQ methods (Bootstrap, Bayesian, Ensemble)
│   ├── probabilistic_pde_discovery.py  # Main pipeline
│   ├── stage3_utils.py              # Shared utilities and metrics
│   ├── pde_generator.py             # Synthetic data generator
│   ├── pde_discovery_optical_flow.py   # Optical flow registration
│   ├── pde_discovery_flow_compensated.py
│   ├── pde_discovery_pairwise.py
│   ├── benchmark.py                 # Benchmark runner
│   └── run_suite.py                 # Automated experiment suite
├── scripts/                    # Executable scripts
│   ├── example_discovery.py         # Interactive tutorial
│   ├── run_real_images.py           # Real image analysis
│   ├── run_probabilistic_analysis.py   # Batch analysis
│   ├── generate_report.py           # LaTeX report generation
│   └── generate_figures.py          # Publication figure generation
├── tests/                      # Test suite
├── notebooks/                  # Jupyter notebooks (6)
├── docs/                       # Documentation
│   ├── methodology.md               # Full theoretical framework
│   └── data_guide.md                # Data generation & acquisition
├── report/                     # LaTeX report + figures
├── ks-project/                 # KS equation sub-project (OT registration)
├── research_ideas/             # Benchmarking experiments
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/<username>/probabilistic-pde-discovery.git
cd probabilistic-pde-discovery
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

### 1. Generate synthetic data

```bash
python src/pde_generator.py \
    --out_dir synthetic_data/C1_clean \
    --nx 128 --ny 128 --nt 50 --dt 0.01 \
    --coeffs uxx=0.1 uyy=0.1 u=-0.01 u2=0.05
```

Or generate all 9 test configurations:

```bash
python src/run_suite.py --output_dir synthetic_data --run_all
```

### 2. Run probabilistic PDE discovery

```bash
python src/probabilistic_pde_discovery.py --data_dir synthetic_data/C1_clean
```

### 3. Run the interactive example

```bash
python scripts/example_discovery.py
```

### 4. Generate report figures

```bash
python scripts/generate_figures.py
```

### 5. Compile the LaTeX report

```bash
cd report && pdflatex probabilistic_report.tex
```

## Example Output

```
Discovered PDE (Bootstrap, 95% CI):

u_t = -0.9847[-1.03, -0.95] * laplacian     (P=0.998, BF=499)
      -1.0123[-1.10, -0.92] * biharmonic    (P=0.987, BF=76)
      -0.5234[-0.69, -0.36] * u*u_x          (P=0.876, BF=7.1)

R2 = 0.9987   RMSE = 0.0023   BIC = -234.56
```

## Data

Large data files are excluded from the repository. See
[docs/data_guide.md](docs/data_guide.md) for instructions on generating
synthetic data and obtaining real experimental images.

## Methodology

See [docs/methodology.md](docs/methodology.md) for the complete theoretical
framework including Bootstrap resampling, Bayesian MAP estimation, Ensemble
methods, and model selection criteria.

## Sub-Projects

### KS Equation with Optimal Transport (`ks-project/`)

Explores alternative registration methods (optimal transport, domain adaptation)
for discovering the Kuramoto-Sivashinsky equation from unregistered image
sequences. See [ks-project/README.md](ks-project/README.md).

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Or run standalone
python tests/test_probabilistic_framework.py
```

## References

- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). Discovering governing
  equations from data by sparse identification of nonlinear dynamical systems.
  *PNAS*, 113(15), 3932-3937.

## License

MIT License. See [LICENSE](LICENSE).
