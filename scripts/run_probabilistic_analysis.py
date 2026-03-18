#!/usr/bin/env python3
"""
Batch probabilistic analysis across all synthetic datasets.

Applies Bootstrap, Bayesian, and Ensemble SINDy methods to each
synthetic test case and generates a summary of results.

Usage:
    python scripts/run_probabilistic_analysis.py
"""

import sys
import os
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from probabilistic_utils import BootstrapSINDy, BayesianSINDy, EnsembleSINDy
from stage3_utils import compute_r2, compute_rmse
import scipy.ndimage as ndimage


def convert_to_serializable(obj):
    """Convert numpy arrays and other non-serializable objects to JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj


def load_case_data(case_path):
    """Load data from a synthetic case or Real-Images."""
    case_path = Path(case_path)
    
    # Check if it's frames directory or has frames subdirectory
    if (case_path / "frames").exists():
        frames_dir = case_path / "frames"
    elif case_path.name == "Real-Images" or list(case_path.glob("*.tif")):
        frames_dir = case_path
    else:
        frames_dir = case_path
    
    # Load frames
    tif_files = sorted(frames_dir.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(f"No .tif files in {frames_dir}")
    
    from PIL import Image
    frames = []
    for f in tif_files:
        img = Image.open(f).convert('L')
        frames.append(np.array(img, dtype=np.float32) / 255.0)
    
    U = np.array(frames)
    print(f"  Loaded {U.shape[0]} frames of size {U.shape[1]}x{U.shape[2]}")
    
    return U


def probabilistic_analysis_single_case(case_path, output_dir, 
                                       n_bootstrap=200, n_ensemble=15,
                                       case_name=None):
    """
    Run complete probabilistic analysis on one dataset.
    
    Returns:
        dict: Results with uncertainty metrics
    """
    case_path = Path(case_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if case_name is None:
        case_name = case_path.name
    
    print(f"\n{'='*70}")
    print(f"Probabilistic Analysis: {case_name}")
    print(f"{'='*70}")
    
    # Load data
    print("[1/5] Loading data...")
    U = load_case_data(case_path)
    
    # Downsample if too large to save memory
    if U.shape[1] > 128 or U.shape[2] > 128:
        from scipy.ndimage import zoom
        print(f"  Downsampling from {U.shape} to reduce memory...")
        scale = min(128 / U.shape[1], 128 / U.shape[2])
        U = np.array([zoom(frame, scale) for frame in U])
        print(f"  New shape: {U.shape}")
    
    # Smooth slightly
    from scipy.ndimage import gaussian_filter
    print("[2/5] Smoothing...")
    for t in range(U.shape[0]):
        U[t] = gaussian_filter(U[t], sigma=1.0)
    
    # Compute derivatives
    print("[3/5] Computing derivatives...")
    dt, dx, dy = 1.0, 1.0, 1.0
    
    # Temporal derivative
    U_t = (U[1:] - U[:-1]) / dt
    
    # Spatial derivatives for interior frames
    U_mid = U[:-1]  # Match time dimension
    
    def spatial_derivs(u, dx, dy):
        """Compute spatial derivatives with central differences."""
        u_x = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dx)
        u_y = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dy)
        u_xx = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / (dx**2)
        u_yy = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / (dy**2)
        u_xy = (np.roll(np.roll(u, -1, axis=0), -1, axis=1) - 
                np.roll(np.roll(u, -1, axis=0), 1, axis=1) -
                np.roll(np.roll(u, 1, axis=0), -1, axis=1) +
                np.roll(np.roll(u, 1, axis=0), 1, axis=1)) / (4*dx*dy)
        return u_x, u_y, u_xx, u_yy, u_xy
    
    # Build library
    print("[4/5] Building PDE library...")
    features_list = []
    term_names = []
    
    for t in range(U_mid.shape[0]):
        u = U_mid[t]
        u_x, u_y, u_xx, u_yy, u_xy = spatial_derivs(u, dx, dy)
        
        if t == 0:
            # Build term names once
            term_names = ['u', 'u^2', 'u_x', 'u_y', 'u_xx', 'u_yy', 'u_xy',
                         'laplacian', '|grad_u|^2', 'u*u_x', 'u*u_y', 'u*u_xx', 'u*u_yy']
        
        # Features
        lap = u_xx + u_yy
        grad_sq = u_x**2 + u_y**2
        
        frame_feats = [
            u.flatten(),
            (u**2).flatten(),
            u_x.flatten(),
            u_y.flatten(),
            u_xx.flatten(),
            u_yy.flatten(),
            u_xy.flatten(),
            lap.flatten(),
            grad_sq.flatten(),
            (u*u_x).flatten(),
            (u*u_y).flatten(),
            (u*u_xx).flatten(),
            (u*u_yy).flatten()
        ]
        
        features_list.append(np.column_stack(frame_feats))
    
    Theta = np.vstack(features_list)
    b = U_t.flatten()
    
    print(f"  Library: {Theta.shape}, Terms: {len(term_names)}")
    print(f"  Terms: {term_names}")
    
    # Run probabilistic methods
    print(f"[5/5] Probabilistic discovery...")
    
    # Bootstrap
    print(f"  Bootstrap ({n_bootstrap} samples)...")
    boot = BootstrapSINDy(n_bootstrap=n_bootstrap, alpha_level=0.05, random_state=42)
    boot_prob_results = boot.fit(Theta, b, threshold=0.1, alpha=1e-6)
    
    # Extract to dict format
    boot_results = {
        'coefficients': boot_prob_results.coefficients_mean,
        'std': boot_prob_results.coefficients_std,
        'ci_lower': np.array([boot_prob_results.confidence_intervals[f"term_{i}"][0] for i in range(len(term_names))]),
        'ci_upper': np.array([boot_prob_results.confidence_intervals[f"term_{i}"][1] for i in range(len(term_names))]),
        'term_probabilities': {term_names[i]: boot_prob_results.term_probabilities[f"term_{i}"] for i in range(len(term_names))},
        'bayes_factors': {term_names[i]: boot_prob_results.bayes_factors[f"term_{i}"] for i in range(len(term_names))},
        'bic': boot_prob_results.bic,
        'aic': boot_prob_results.aic,
        'r2': compute_r2(b, Theta @ boot_prob_results.coefficients_mean),
        'rmse': compute_rmse(b, Theta @ boot_prob_results.coefficients_mean)
    }
    
    # Bayesian
    print(f"  Bayesian MAP...")
    bayes = BayesianSINDy(prior_mean=0.0, prior_std=1.0, noise_std=0.1)
    bayes_coeffs, bayes_std = bayes.fit_map(Theta, b, sparsity_prior=1.0)
    bayes_results = {
        'coefficients': bayes_coeffs,
        'std': bayes_std,
        'r2': compute_r2(b, Theta @ bayes_coeffs),
        'rmse': compute_rmse(b, Theta @ bayes_coeffs)
    }
    
    # Ensemble
    print(f"  Ensemble ({n_ensemble} members)...")
    ens = EnsembleSINDy(n_ensemble=n_ensemble, random_state=42)
    ens_prob_results = ens.fit(Theta, b, threshold_range=(0.05, 0.2), alpha_range=(1e-7, 1e-5))
    ens_results = {
        'coefficients': ens_prob_results['coefficients_mean'],
        'std': ens_prob_results['coefficients_std'],
        'selection_stability': ens_prob_results['selection_stability'],
        'r2': compute_r2(b, Theta @ ens_prob_results['coefficients_mean']),
        'rmse': compute_rmse(b, Theta @ ens_prob_results['coefficients_mean'])
    }
    
    # Compile results
    results = {
        'case_name': case_name,
        'data_shape': U.shape,
        'library_shape': Theta.shape,
        'term_names': term_names,
        'bootstrap': boot_results,
        'bayesian': bayes_results,
        'ensemble': ens_results,
        'parameters': {
            'n_bootstrap': n_bootstrap,
            'n_ensemble': n_ensemble,
            'threshold': 0.1,
            'alpha': 1e-6
        }
    }
    
    # Save results
    results_file = output_dir / f"{case_name}_probabilistic.json"
    with open(results_file, 'w') as f:
        json.dump(convert_to_serializable(results), f, indent=2)
    print(f"\n✓ Saved: {results_file}")
    
    # Generate plots (COMMENTED OUT - will plot from JSON later)
    # plot_file = output_dir / f"{case_name}_probabilistic.png"
    # generate_plots(results, plot_file)
    # print(f"✓ Saved: {plot_file}")
    
    return results


def generate_plots(results, save_path):
    """Generate comprehensive visualization."""
    term_names = results['term_names']
    n_terms = len(term_names)
    
    boot = results['bootstrap']
    bayes = results['bayesian']
    ens = results['ensemble']
    
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Coefficient comparison
    ax1 = plt.subplot(2, 3, 1)
    x = np.arange(n_terms)
    width = 0.25
    ax1.bar(x - width, boot['coefficients'], width, label='Bootstrap', alpha=0.7)
    ax1.bar(x, bayes['coefficients'], width, label='Bayesian', alpha=0.7)
    ax1.bar(x + width, ens['coefficients'], width, label='Ensemble', alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(term_names, rotation=45, ha='right')
    ax1.set_ylabel('Coefficient')
    ax1.set_title('Coefficient Estimates')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.axhline(0, color='k', linewidth=0.5)
    
    # 2. Bootstrap confidence intervals
    ax2 = plt.subplot(2, 3, 2)
    ci_lower = boot['ci_lower']
    ci_upper = boot['ci_upper']
    coefs = boot['coefficients']
    
    for i in range(n_terms):
        ax2.errorbar(i, coefs[i], 
                    yerr=[[coefs[i]-ci_lower[i]], [ci_upper[i]-coefs[i]]],
                    fmt='o', capsize=5, capthick=2)
    ax2.set_xticks(range(n_terms))
    ax2.set_xticklabels(term_names, rotation=45, ha='right')
    ax2.set_ylabel('Coefficient')
    ax2.set_title('Bootstrap 95% CI')
    ax2.grid(alpha=0.3)
    ax2.axhline(0, color='k', linewidth=0.5)
    
    # 3. Selection probability
    ax3 = plt.subplot(2, 3, 3)
    probs = [boot['term_probabilities'].get(t, 0) for t in term_names]
    bars = ax3.bar(range(n_terms), probs, color=['green' if p > 0.75 else 'orange' if p > 0.5 else 'red' for p in probs])
    ax3.set_xticks(range(n_terms))
    ax3.set_xticklabels(term_names, rotation=45, ha='right')
    ax3.set_ylabel('Probability')
    ax3.set_title('Term Selection Probability')
    ax3.set_ylim([0, 1])
    ax3.axhline(0.75, color='g', linestyle='--', alpha=0.5, label='High confidence')
    ax3.axhline(0.5, color='orange', linestyle='--', alpha=0.5, label='Moderate')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Bayes factors
    ax4 = plt.subplot(2, 3, 4)
    bf = [boot['bayes_factors'].get(t, 0) for t in term_names]
    colors = ['green' if b > 10 else 'orange' if b > 3 else 'gray' for b in bf]
    ax4.bar(range(n_terms), bf, color=colors)
    ax4.set_xticks(range(n_terms))
    ax4.set_xticklabels(term_names, rotation=45, ha='right')
    ax4.set_ylabel('Bayes Factor')
    ax4.set_title('Evidence for Term Inclusion')
    ax4.set_yscale('log')
    ax4.axhline(10, color='g', linestyle='--', alpha=0.5, label='Strong')
    ax4.axhline(3, color='orange', linestyle='--', alpha=0.5, label='Moderate')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Method agreement
    ax5 = plt.subplot(2, 3, 5)
    methods_coefs = np.array([boot['coefficients'], bayes['coefficients'], ens['coefficients']])
    std_across_methods = np.std(methods_coefs, axis=0)
    ax5.bar(range(n_terms), std_across_methods)
    ax5.set_xticks(range(n_terms))
    ax5.set_xticklabels(term_names, rotation=45, ha='right')
    ax5.set_ylabel('Std Dev')
    ax5.set_title('Method Disagreement')
    ax5.grid(alpha=0.3)
    
    # 6. Model quality
    ax6 = plt.subplot(2, 3, 6)
    metrics = {
        'R²': [boot['r2'], bayes['r2'], ens['r2']],
        'RMSE': [boot['rmse'], bayes['rmse'], ens['rmse']]
    }
    x_pos = np.arange(3)
    width = 0.35
    
    ax6.bar(x_pos - width/2, metrics['R²'], width, label='R²', alpha=0.7)
    ax6_twin = ax6.twinx()
    ax6_twin.bar(x_pos + width/2, metrics['RMSE'], width, label='RMSE', alpha=0.7, color='orange')
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(['Bootstrap', 'Bayesian', 'Ensemble'])
    ax6.set_ylabel('R² Score', color='blue')
    ax6_twin.set_ylabel('RMSE', color='orange')
    ax6.set_title('Model Quality')
    ax6.grid(alpha=0.3)
    
    plt.suptitle(f"Probabilistic PDE Discovery: {results['case_name']}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    """Main entry point."""
    print("\n" + "="*70)
    print("MLDM M2 - PROBABILISTIC TREATMENT OF PDE DISCOVERY")
    print("="*70)
    
    base_dir = Path(__file__).resolve().parent.parent
    
    # Configuration - Optimized for 16GB RAM
    n_bootstrap = 200  # Reduced for speed and memory
    n_ensemble = 15    # Reduced for speed
    
    print(f"\nConfiguration (optimized for your hardware):")
    print(f"  Bootstrap samples: {n_bootstrap}")
    print(f"  Ensemble members: {n_ensemble}")
    print(f"  Memory: Conservative mode")
    print(f"  Processing: One case at a time")
    print()
    
    # Find all cases - SKIP Real-Images (too large/complex)
    synthetic_dir = base_dir / "synthetic_data"
    
    cases = []
    
    # Synthetic cases only
    if synthetic_dir.exists():
        for case_dir in sorted(synthetic_dir.iterdir()):
            if case_dir.is_dir() and not case_dir.name.startswith('.'):
                cases.append(('synthetic', case_dir, case_dir.name))
    
    print(f"Found {len(cases)} synthetic datasets to analyze")
    print(f"Note: Skipping Real-Images (too large for probabilistic treatment)\n")
    

    # Process each case
    all_results = {}
    summary_file = base_dir / "probabilistic_summary.json"
    
    for i, (case_type, case_path, case_name) in enumerate(cases, 1):
        print(f"\n{'='*70}")
        print(f"Progress: {i}/{len(cases)} - {case_name}")
        print(f"{'='*70}")
        
        try:
            output_dir = case_path / "probabilistic_results"
            results = probabilistic_analysis_single_case(
                case_path, output_dir,
                n_bootstrap=n_bootstrap,
                n_ensemble=n_ensemble,
                case_name=case_name
            )
            all_results[case_name] = {
                'type': case_type,
                'r2_bootstrap': results['bootstrap']['r2'],
                'r2_bayesian': results['bayesian']['r2'],
                'r2_ensemble': results['ensemble']['r2'],
                'bic': results['bootstrap']['bic'],
                'n_terms_high_conf': sum(1 for p in results['bootstrap']['term_probabilities'].values() if p > 0.75)
            }
            
            # Save summary incrementally after each case
            with open(summary_file, 'w') as f:
                json.dump(convert_to_serializable(all_results), f, indent=2)
            print(f"  ✓ Summary updated: {summary_file}")
            
            # Force garbage collection to free memory
            import gc
            gc.collect()
            
        except Exception as e:
            print(f"\n✗ Error processing {case_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results[case_name] = {'error': str(e)}
            continue
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"\nProcessed {len([r for r in all_results.values() if 'error' not in r])}/{len(cases)} cases successfully")
    print(f"\nResults saved to: {summary_file}")
    
    # Print summary table
    print("\n" + "-"*70)
    print(f"{'Case':<25} {'Type':<10} {'R²':<10} {'BIC':<12} {'Terms'}")
    print("-"*70)
    for name, data in all_results.items():
        if 'error' in data:
            print(f"{name:<25} ERROR: {data['error'][:40]}...")
        else:
            print(f"{name:<25} {data['type']:<10} {data['r2_bootstrap']:<10.4f} "
                  f"{data['bic']:<12.2f} {data['n_terms_high_conf']}")
    print("-"*70)
    
    print("\n✓ Probabilistic analysis complete!")
    print("  Results in: */probabilistic_results/")


if __name__ == '__main__':
    main()
