#!/usr/bin/env python3
"""
Example: probabilistic PDE discovery from synthetic image sequences.

Demonstrates the full pipeline:
1. Load synthetic image data
2. Run probabilistic PDE discovery (Bootstrap, Bayesian, Ensemble)
3. Interpret statistical results
4. Assess model reliability

Usage:
    python scripts/example_discovery.py
    python scripts/example_discovery.py --data_dir synthetic_data/C2a_blur
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from probabilistic_utils import BootstrapSINDy, BayesianSINDy
from probabilistic_pde_discovery import (
    load_all_frames, smooth_all_frames, probabilistic_pde_discovery
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def print_header(title):
    """Print a formatted section header."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print("=" * 70)


def interpret_results(results):
    """Provide human-readable interpretation of probabilistic PDE discovery results."""
    print_header("INTERPRETATION GUIDE")

    term_names = results["library"]["term_names"]
    probs = results["bootstrap"]["term_probabilities"]
    bfs = results["bootstrap"]["bayes_factors"]
    coeffs = results["bootstrap"]["coefficients_mean"]
    cis = results["bootstrap"]["confidence_intervals"]

    # Categorize terms by evidence strength
    strong, moderate, weak = [], [], []

    for i, term in enumerate(term_names):
        prob = probs[term]
        bf = bfs[term]
        coeff = coeffs[i]
        ci = cis[term]

        entry = (term, coeff, ci, prob, bf)
        if prob > 0.75 and bf > 10:
            strong.append(entry)
        elif prob > 0.5 and bf > 3:
            moderate.append(entry)
        elif prob > 0.25:
            weak.append(entry)

    for label, terms, symbol in [
        ("STRONG EVIDENCE (include with high confidence)", strong, "+"),
        ("MODERATE EVIDENCE (include with caution)", moderate, "~"),
        ("WEAK EVIDENCE (questionable)", weak, "?"),
    ]:
        if terms:
            print(f"\n{symbol} {label}:")
            for term, coeff, ci, prob, bf in terms:
                print(f"  {term:15s}: {coeff:8.4f}  CI=[{ci[0]:7.4f}, {ci[1]:7.4f}]  "
                      f"P={prob:.3f}  BF={bf:.1f}")

    # Model quality
    r2 = results["bootstrap"]["r2"]
    print(f"\n{'=' * 70}")
    print(f"MODEL QUALITY: R2 = {r2:.4f}", end="  ")
    if r2 > 0.95:
        print("(Excellent)")
    elif r2 > 0.85:
        print("(Good)")
    elif r2 > 0.70:
        print("(Moderate)")
    else:
        print("(Poor - consider adjusting preprocessing)")

    # Method agreement
    r2_values = [
        results["bootstrap"]["r2"],
        results["bayesian"]["r2"],
        results["ensemble"]["r2"],
        results["stability_selection"]["r2"],
    ]
    r2_std = np.std(r2_values)
    print(f"Method agreement: R2 std = {r2_std:.4f}", end="  ")
    if r2_std < 0.01:
        print("(Excellent - robust across methods)")
    elif r2_std < 0.05:
        print("(Good)")
    else:
        print("(Poor - results sensitive to method)")

    # Recommended PDE
    print(f"\n{'=' * 70}")
    print("RECOMMENDED PDE:")
    eq_terms = []
    for term, coeff, ci, prob, bf in strong + moderate:
        if abs(coeff) > 0.001:
            sign = "+" if coeff > 0 and eq_terms else ""
            eq_terms.append(f"{sign}{coeff:.4f}*{term}")
    print(f"  u_t = {' '.join(eq_terms) if eq_terms else '(no significant terms)'}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Example probabilistic PDE discovery")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Path to data directory (default: auto-detect)")
    parser.add_argument("--n_bootstrap", type=int, default=200,
                        help="Number of bootstrap samples (default: 200)")
    parser.add_argument("--n_ensemble", type=int, default=20,
                        help="Number of ensemble members (default: 20)")
    args = parser.parse_args()

    print_header("PROBABILISTIC PDE DISCOVERY - EXAMPLE")
    print("\nDemonstrates: data loading -> preprocessing -> "
          "probabilistic discovery -> interpretation")

    # Find data
    if args.data_dir:
        data_dir = Path(args.data_dir)
        if not data_dir.is_absolute():
            data_dir = PROJECT_ROOT / data_dir
    else:
        # Auto-detect available data
        candidates = [
            PROJECT_ROOT / "synthetic_data" / "C1_clean" / "frames",
            PROJECT_ROOT / "synthetic_data" / "C2a_blur" / "frames",
            PROJECT_ROOT / "Real-Images",
        ]
        data_dir = None
        for c in candidates:
            if c.exists():
                data_dir = c
                print(f"Auto-detected data: {c.relative_to(PROJECT_ROOT)}")
                break

        if data_dir is None:
            print("ERROR: No data found. Generate synthetic data first:")
            print("  python src/pde_generator.py --out_dir synthetic_data/C1_clean ...")
            return

    is_real = "Real-Images" in str(data_dir)
    case_name = data_dir.parent.name if not is_real else "Real-Images"

    # Step 1: Load
    print_header("STEP 1: LOADING DATA")
    n_frames = 51 if is_real else 50
    print(f"Loading {n_frames} frames from: {data_dir}")

    U = load_all_frames(str(data_dir), n_frames, frame_format="tif")
    print(f"Loaded: {U.shape} (frames x height x width)")

    # Step 2: Preprocess
    print_header("STEP 2: PREPROCESSING")
    sigma = 1.5 if is_real else 1.0
    U = smooth_all_frames(U, sigma=sigma)
    print(f"Applied Gaussian smoothing (sigma={sigma})")

    # Step 3: Probabilistic discovery
    print_header("STEP 3: PROBABILISTIC PDE DISCOVERY")
    print(f"  Bootstrap samples: {args.n_bootstrap}")
    print(f"  Ensemble members:  {args.n_ensemble}")
    print("Running... (this may take a few minutes)")

    output_dir = data_dir.parent / "probabilistic_results_example"
    output_dir.mkdir(exist_ok=True)

    results = probabilistic_pde_discovery(
        data_dir=str(data_dir),
        n_bootstrap=args.n_bootstrap,
        n_ensemble=args.n_ensemble,
        smooth_sigma=sigma,
        threshold=1e-6,
        alpha_level=0.05,
        output_dir=str(output_dir),
        case_name=f"{case_name}_example",
    )

    # Step 4: Interpret
    print_header("STEP 4: RESULTS")
    interpret_results(results)

    # Step 5: Output locations
    print(f"\nResults saved to: {output_dir}/")
    print(f"  JSON: {case_name}_example_probabilistic_results.json")
    print(f"  Plot: {case_name}_example_probabilistic_plots.png")
    print(f"\nTo generate a LaTeX report:")
    print(f"  python scripts/generate_report.py "
          f"--results_file {output_dir}/{case_name}_example_probabilistic_results.json")


if __name__ == "__main__":
    main()
