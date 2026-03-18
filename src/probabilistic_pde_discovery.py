#!/usr/bin/env python3
"""
probabilistic_pde_discovery.py - Probabilistic PDE Discovery Pipeline

MLDM M2 Project: Probabilistic Treatment of PDE Discovery from Image Sequences
University Project - January 2026

Applies probabilistic treatment to PDE discovery from image sequences:
1. Bootstrap uncertainty quantification
2. Bayesian coefficient estimation
3. Ensemble methods for stability
4. Model selection with BIC/AIC
5. Prediction intervals
6. Comprehensive statistical reporting

Usage:
    # Activate venv first: source .venv/bin/activate
    python probabilistic_pde_discovery.py --data_dir synthetic_data/C1_clean
    python probabilistic_pde_discovery.py --data_dir Real-Images --real_images
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    raise ImportError("PIL/Pillow is required")

# Import our probabilistic utilities
from probabilistic_utils import (
    BootstrapSINDy, BayesianSINDy, EnsembleSINDy, ProbabilisticResults,
    prediction_intervals, model_selection_bic, stability_selection
)

# Import existing utilities
from stage3_utils import (
    save_json, load_json, compute_r2, compute_mse, compute_rmse, NumpyEncoder
)


# ============================================================
# Data Loading
# ============================================================

def load_frame(idx, frames_dir, frame_format='tif'):
    """Load a single frame as grayscale float image."""
    fname = os.path.join(frames_dir, f"{idx}.{frame_format}")
    if not os.path.exists(fname):
        raise FileNotFoundError(f"Frame not found: {fname}")
    img = Image.open(fname).convert("L")
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr


def load_all_frames(frames_dir, n_frames, frame_format='tif'):
    """Load all frames into a 3D array U of shape (T, H, W)."""
    frames = []
    for idx in range(n_frames):
        u = load_frame(idx, frames_dir, frame_format)
        frames.append(u)
    return np.stack(frames, axis=0)


def smooth_all_frames(U, sigma=1.0):
    """Apply Gaussian smoothing to each frame."""
    if sigma <= 0:
        return U
    U_smooth = np.empty_like(U)
    for t in range(U.shape[0]):
        U_smooth[t] = gaussian_filter(U[t], sigma=sigma)
    return U_smooth


# ============================================================
# Derivatives
# ============================================================

def temporal_derivative(U, dt=1.0):
    """Forward difference in time."""
    return (U[1:] - U[:-1]) / dt


def spatial_derivatives(u, dx=1.0, dy=1.0):
    """
    Compute spatial derivatives using finite differences.
    
    Returns:
        u_x, u_y, u_xx, u_yy, u_xy
    """
    # First derivatives
    u_x = np.gradient(u, dx, axis=1)
    u_y = np.gradient(u, dy, axis=0)
    
    # Second derivatives
    u_xx = np.gradient(u_x, dx, axis=1)
    u_yy = np.gradient(u_y, dy, axis=0)
    u_xy = np.gradient(u_x, dy, axis=0)
    
    return u_x, u_y, u_xx, u_yy, u_xy


# ============================================================
# Library Construction
# ============================================================

def build_2d_library(U, dx=1.0, dy=1.0, max_poly_order=2, 
                    include_laplacian=True, include_biharmonic=True):
    """
    Build PDE library for 2D field.
    
    Terms include:
    - Polynomial terms: u, u^2, u^3, ...
    - First derivatives: u_x, u_y
    - Second derivatives: u_xx, u_yy, u_xy, laplacian
    - Nonlinear combinations: u*u_x, u*u_y, u*laplacian, (grad u)^2
    - Biharmonic: u_xxxx + 2*u_xxyy + u_yyyy
    
    Args:
        U: Field values (T, H, W) or (H, W)
        dx, dy: Spatial step sizes
        max_poly_order: Maximum polynomial order
        include_laplacian: Include Laplacian term
        include_biharmonic: Include biharmonic term
        
    Returns:
        library: Feature matrix (n_points, n_features)
        term_names: List of term names
    """
    if U.ndim == 3:
        T, H, W = U.shape
    else:
        H, W = U.shape
        U = U[np.newaxis, ...]
        T = 1
    
    features_list = []
    term_names = []
    
    for t in range(T):
        u = U[t]
        u_x, u_y, u_xx, u_yy, u_xy = spatial_derivatives(u, dx, dy)
        
        # Compute biharmonic before flattening if needed
        if include_biharmonic:
            # Compute fourth derivatives on 2D arrays
            u_xxx = np.gradient(u_xx, dx, axis=1)
            u_xxxx = np.gradient(u_xxx, dx, axis=1)
            u_xxy = np.gradient(u_xx, dy, axis=0)
            u_xxyy = np.gradient(u_xxy, dy, axis=0)
            u_yyy = np.gradient(u_yy, dy, axis=0)
            u_yyyy = np.gradient(u_yyy, dy, axis=0)
            biharm_2d = u_xxxx + 2 * u_xxyy + u_yyyy
        
        # Flatten to vectors
        u_flat = u.flatten()
        u_x_flat = u_x.flatten()
        u_y_flat = u_y.flatten()
        u_xx_flat = u_xx.flatten()
        u_yy_flat = u_yy.flatten()
        u_xy_flat = u_xy.flatten()
        
        frame_features = []
        if t == 0:  # Build term names only once
            # Polynomial terms
            for order in range(1, max_poly_order + 1):
                frame_features.append(u_flat ** order)
                term_names.append(f"u^{order}" if order > 1 else "u")
            
            # First derivatives
            frame_features.extend([u_x_flat, u_y_flat])
            term_names.extend(["u_x", "u_y"])
            
            # Second derivatives
            frame_features.extend([u_xx_flat, u_yy_flat, u_xy_flat])
            term_names.extend(["u_xx", "u_yy", "u_xy"])
            
            # Laplacian
            if include_laplacian:
                lap = u_xx_flat + u_yy_flat
                frame_features.append(lap)
                term_names.append("laplacian")
            
            # Gradient squared
            grad_sq = u_x_flat**2 + u_y_flat**2
            frame_features.append(grad_sq)
            term_names.append("(grad_u)^2")
            
            # Nonlinear combinations
            frame_features.extend([
                u_flat * u_x_flat,
                u_flat * u_y_flat,
                u_flat * u_xx_flat,
                u_flat * u_yy_flat
            ])
            term_names.extend(["u*u_x", "u*u_y", "u*u_xx", "u*u_yy"])
            
            # Biharmonic
            if include_biharmonic:
                biharm_flat = biharm_2d.flatten()
                frame_features.append(biharm_flat)
                term_names.append("biharmonic")
        else:
            # Use same structure, just compute features
            for order in range(1, max_poly_order + 1):
                frame_features.append(u_flat ** order)
            
            frame_features.extend([u_x_flat, u_y_flat])
            frame_features.extend([u_xx_flat, u_yy_flat, u_xy_flat])
            
            if include_laplacian:
                lap = u_xx_flat + u_yy_flat
                frame_features.append(lap)
            
            grad_sq = u_x_flat**2 + u_y_flat**2
            frame_features.append(grad_sq)
            
            frame_features.extend([
                u_flat * u_x_flat,
                u_flat * u_y_flat,
                u_flat * u_xx_flat,
                u_flat * u_yy_flat
            ])
            
            if include_biharmonic:
                biharm_flat = biharm_2d.flatten()
                frame_features.append(biharm_flat)
        
        frame_features_array = np.column_stack(frame_features)
        features_list.append(frame_features_array)
    
    # Concatenate all time steps
    library = np.vstack(features_list)
    
    return library, term_names


# ============================================================
# Main Probabilistic Discovery
# ============================================================

def probabilistic_pde_discovery(U, dt=1.0, dx=1.0, dy=1.0,
                                n_bootstrap=1000, n_ensemble=50,
                                threshold=0.1, alpha=1e-6,
                                alpha_level=0.05,
                                output_dir=None,
                                case_name="pde_discovery"):
    """
    Complete probabilistic PDE discovery pipeline.
    
    Args:
        U: Field data (T, H, W)
        dt, dx, dy: Grid spacings
        n_bootstrap: Number of bootstrap samples
        n_ensemble: Number of ensemble members
        threshold: Sparsity threshold
        alpha: Regularization parameter
        alpha_level: Significance level (0.05 for 95% CI)
        output_dir: Output directory for results
        case_name: Name for output files
        
    Returns:
        results: Dictionary with all probabilistic results
    """
    print("\n" + "="*70)
    print("PROBABILISTIC PDE DISCOVERY")
    print("="*70)
    
    # Compute temporal derivative
    print("\n[1] Computing temporal derivatives...")
    U_t = temporal_derivative(U, dt)
    U_trimmed = U[:-1]  # Match time dimension
    
    # Build library
    print("[2] Building PDE library...")
    library, term_names = build_2d_library(U_trimmed, dx, dy, 
                                          max_poly_order=2,
                                          include_laplacian=True,
                                          include_biharmonic=True)
    
    target = U_t.flatten()
    
    print(f"    Library shape: {library.shape}")
    print(f"    Number of terms: {len(term_names)}")
    print(f"    Terms: {term_names}")
    
    # Bootstrap uncertainty quantification
    print(f"\n[3] Bootstrap UQ ({n_bootstrap} samples)...")
    bootstrap = BootstrapSINDy(n_bootstrap=n_bootstrap, 
                              alpha_level=alpha_level,
                              random_state=42)
    bootstrap_results = bootstrap.fit(library, target, 
                                     threshold=threshold, 
                                     alpha=alpha,
                                     method='stridge')
    
    # Update term names in results
    for i, name in enumerate(term_names):
        old_name = f"term_{i}"
        if old_name in bootstrap_results.confidence_intervals:
            bootstrap_results.confidence_intervals[name] = \
                bootstrap_results.confidence_intervals.pop(old_name)
        if old_name in bootstrap_results.term_probabilities:
            bootstrap_results.term_probabilities[name] = \
                bootstrap_results.term_probabilities.pop(old_name)
        if old_name in bootstrap_results.bayes_factors:
            bootstrap_results.bayes_factors[name] = \
                bootstrap_results.bayes_factors.pop(old_name)
    bootstrap_results.term_names = term_names
    
    # Bayesian estimation
    print("\n[4] Bayesian MAP estimation...")
    bayesian = BayesianSINDy(prior_mean=0.0, prior_std=1.0, noise_std=0.1)
    coeffs_map, coeffs_std_bayes = bayesian.fit_map(library, target, 
                                                     sparsity_prior=0.1)
    credible_intervals = bayesian.credible_intervals(coeffs_map, coeffs_std_bayes, 
                                                     alpha=alpha_level)
    
    # Ensemble methods
    print(f"\n[5] Ensemble methods ({n_ensemble} members)...")
    ensemble = EnsembleSINDy(n_ensemble=n_ensemble, 
                            subsample_ratio=0.8,
                            random_state=42)
    ensemble_results = ensemble.fit(library, target,
                                   threshold_range=(threshold/2, threshold*2),
                                   alpha_range=(alpha/10, alpha*10))
    
    # Stability selection
    print("\n[6] Stability selection...")
    coeffs_stable = stability_selection(library, target, 
                                       threshold=threshold,
                                       alpha=alpha,
                                       n_bootstrap=200,
                                       selection_threshold=0.75,
                                       random_state=42)
    
    # Prediction intervals
    print("\n[7] Computing prediction intervals...")
    # Use bootstrap coefficient distribution
    coeffs_bootstrap = np.zeros((n_bootstrap, len(term_names)))
    for i in range(n_bootstrap):
        indices = np.random.choice(len(target), size=len(target), replace=True)
        lib_boot = library[indices]
        tgt_boot = target[indices]
        coeffs_boot = bootstrap._sequential_threshold_ridge(
            lib_boot, tgt_boot, threshold, alpha
        )
        coeffs_bootstrap[i] = coeffs_boot
    
    pred_lower, pred_upper = prediction_intervals(library, coeffs_bootstrap, 
                                                  alpha=alpha_level)
    
    # Compute predictions with different methods
    pred_bootstrap = library @ bootstrap_results.coefficients_mean
    pred_bayes = library @ coeffs_map
    pred_ensemble = library @ ensemble_results['coefficients_mean']
    pred_stable = library @ coeffs_stable
    
    # Compute metrics
    r2_bootstrap = compute_r2(target, pred_bootstrap)
    r2_bayes = compute_r2(target, pred_bayes)
    r2_ensemble = compute_r2(target, pred_ensemble)
    r2_stable = compute_r2(target, pred_stable)
    
    rmse_bootstrap = compute_rmse(target, pred_bootstrap)
    rmse_bayes = compute_rmse(target, pred_bayes)
    rmse_ensemble = compute_rmse(target, pred_ensemble)
    rmse_stable = compute_rmse(target, pred_stable)
    
    # Package results
    results = {
        'metadata': {
            'case_name': case_name,
            'timestamp': datetime.now().isoformat(),
            'data_shape': list(U.shape),
            'dt': dt, 'dx': dx, 'dy': dy,
            'n_bootstrap': n_bootstrap,
            'n_ensemble': n_ensemble,
            'threshold': threshold,
            'alpha': alpha,
            'alpha_level': alpha_level
        },
        'library': {
            'n_features': len(term_names),
            'term_names': term_names,
            'library_shape': list(library.shape)
        },
        'bootstrap': {
            'coefficients_mean': bootstrap_results.coefficients_mean.tolist(),
            'coefficients_std': bootstrap_results.coefficients_std.tolist(),
            'coefficients_median': bootstrap_results.coefficients_median.tolist(),
            'confidence_intervals': bootstrap_results.confidence_intervals,
            'term_probabilities': bootstrap_results.term_probabilities,
            'bayes_factors': bootstrap_results.bayes_factors,
            'bic': float(bootstrap_results.bic),
            'aic': float(bootstrap_results.aic),
            'r2': float(r2_bootstrap),
            'rmse': float(rmse_bootstrap)
        },
        'bayesian': {
            'coefficients_map': coeffs_map.tolist(),
            'coefficients_std': coeffs_std_bayes.tolist(),
            'credible_intervals': [
                {'term': name, 'lower': ci[0], 'upper': ci[1]}
                for name, ci in zip(term_names, credible_intervals)
            ],
            'r2': float(r2_bayes),
            'rmse': float(rmse_bayes)
        },
        'ensemble': {
            'coefficients_mean': ensemble_results['coefficients_mean'].tolist(),
            'coefficients_std': ensemble_results['coefficients_std'].tolist(),
            'selection_stability': ensemble_results['selection_stability'].tolist(),
            'coefficient_variation': ensemble_results['coefficient_variation'].tolist(),
            'r2': float(r2_ensemble),
            'rmse': float(rmse_ensemble)
        },
        'stability_selection': {
            'coefficients': coeffs_stable.tolist(),
            'r2': float(r2_stable),
            'rmse': float(rmse_stable)
        },
        'comparison': {
            'methods': ['bootstrap', 'bayesian', 'ensemble', 'stability'],
            'r2_scores': [r2_bootstrap, r2_bayes, r2_ensemble, r2_stable],
            'rmse_scores': [rmse_bootstrap, rmse_bayes, rmse_ensemble, rmse_stable]
        }
    }
    
    # Print summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print("\n--- Significant Terms (Bootstrap, p < 0.05) ---")
    for i, name in enumerate(term_names):
        ci = bootstrap_results.confidence_intervals[name]
        prob = bootstrap_results.term_probabilities[name]
        bf = bootstrap_results.bayes_factors[name]
        coeff = bootstrap_results.coefficients_mean[i]
        
        if prob > 0.1:  # Show terms with >10% selection probability
            print(f"{name:20s}: {coeff:8.4f} ± {bootstrap_results.coefficients_std[i]:8.4f}")
            print(f"                    CI: [{ci[0]:8.4f}, {ci[1]:8.4f}]")
            print(f"                    P(selected): {prob:.3f}, BF: {bf:.2f}")
    
    print(f"\n--- Model Performance ---")
    print(f"Bootstrap:  R² = {r2_bootstrap:.4f}, RMSE = {rmse_bootstrap:.6f}")
    print(f"Bayesian:   R² = {r2_bayes:.4f}, RMSE = {rmse_bayes:.6f}")
    print(f"Ensemble:   R² = {r2_ensemble:.4f}, RMSE = {rmse_ensemble:.6f}")
    print(f"Stability:  R² = {r2_stable:.4f}, RMSE = {rmse_stable:.6f}")
    print(f"BIC: {bootstrap_results.bic:.2f}, AIC: {bootstrap_results.aic:.2f}")
    
    # Save results
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)
        
        json_path = output_path / f"{case_name}_probabilistic_results.json"
        save_json(results, json_path, indent=2)
        print(f"\n[✓] Results saved to: {json_path}")
        
        # Generate plots
        plot_path = output_path / f"{case_name}_probabilistic_plots.png"
        generate_plots(results, term_names, target, 
                      pred_bootstrap, pred_lower, pred_upper,
                      coeffs_bootstrap, plot_path)
        print(f"[✓] Plots saved to: {plot_path}")
    
    return results


# ============================================================
# Visualization
# ============================================================

def generate_plots(results, term_names, target, predictions, 
                  pred_lower, pred_upper, coeffs_bootstrap, save_path):
    """Generate comprehensive visualization of probabilistic results."""
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Coefficient comparison across methods
    ax1 = fig.add_subplot(gs[0, :])
    n_terms = len(term_names)
    x = np.arange(n_terms)
    width = 0.2
    
    coeffs_bootstrap_mean = results['bootstrap']['coefficients_mean']
    coeffs_bayes = results['bayesian']['coefficients_map']
    coeffs_ensemble = results['ensemble']['coefficients_mean']
    coeffs_stable = results['stability_selection']['coefficients']
    
    ax1.bar(x - 1.5*width, coeffs_bootstrap_mean, width, label='Bootstrap', alpha=0.8)
    ax1.bar(x - 0.5*width, coeffs_bayes, width, label='Bayesian MAP', alpha=0.8)
    ax1.bar(x + 0.5*width, coeffs_ensemble, width, label='Ensemble', alpha=0.8)
    ax1.bar(x + 1.5*width, coeffs_stable, width, label='Stability', alpha=0.8)
    
    ax1.set_xlabel('Terms')
    ax1.set_ylabel('Coefficient Value')
    ax1.set_title('Coefficient Estimates Across Methods')
    ax1.set_xticks(x)
    ax1.set_xticklabels(term_names, rotation=45, ha='right')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.axhline(0, color='k', linewidth=0.5)
    
    # 2. Confidence intervals (Bootstrap)
    ax2 = fig.add_subplot(gs[1, 0])
    ci_lower = [results['bootstrap']['confidence_intervals'][name][0] for name in term_names]
    ci_upper = [results['bootstrap']['confidence_intervals'][name][1] for name in term_names]
    ci_mean = results['bootstrap']['coefficients_mean']
    
    significant_terms = [i for i, name in enumerate(term_names) 
                        if results['bootstrap']['term_probabilities'][name] > 0.1]
    
    if significant_terms:
        y_pos = np.arange(len(significant_terms))
        sig_names = [term_names[i] for i in significant_terms]
        sig_mean = [ci_mean[i] for i in significant_terms]
        sig_lower = [ci_lower[i] for i in significant_terms]
        sig_upper = [ci_upper[i] for i in significant_terms]
        
        ax2.barh(y_pos, sig_mean, xerr=[[sig_mean[i] - sig_lower[i] for i in range(len(y_pos))],
                                        [sig_upper[i] - sig_mean[i] for i in range(len(y_pos))]],
                capsize=5, alpha=0.7)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(sig_names)
        ax2.set_xlabel('Coefficient Value')
        ax2.set_title('Bootstrap Confidence Intervals (95%)')
        ax2.axvline(0, color='k', linewidth=0.5)
        ax2.grid(alpha=0.3)
    
    # 3. Term selection probability
    ax3 = fig.add_subplot(gs[1, 1])
    probs = [results['bootstrap']['term_probabilities'][name] for name in term_names]
    colors = ['green' if p > 0.75 else 'orange' if p > 0.5 else 'red' for p in probs]
    ax3.barh(term_names, probs, color=colors, alpha=0.6)
    ax3.set_xlabel('Selection Probability')
    ax3.set_title('Term Selection Stability')
    ax3.axvline(0.75, color='g', linestyle='--', label='High (>0.75)')
    ax3.axvline(0.5, color='orange', linestyle='--', label='Medium (>0.5)')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. Bayes factors
    ax4 = fig.add_subplot(gs[1, 2])
    bfs = [results['bootstrap']['bayes_factors'][name] for name in term_names]
    bf_colors = ['darkgreen' if bf > 10 else 'green' if bf > 3 else 'gray' for bf in bfs]
    ax4.barh(term_names, bfs, color=bf_colors, alpha=0.6)
    ax4.set_xlabel('Bayes Factor')
    ax4.set_xscale('log')
    ax4.set_title('Evidence for Each Term')
    ax4.axvline(10, color='darkgreen', linestyle='--', label='Strong (>10)')
    ax4.axvline(3, color='green', linestyle='--', label='Positive (>3)')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Prediction vs actual
    ax5 = fig.add_subplot(gs[2, 0])
    sample_indices = np.random.choice(len(target), size=min(5000, len(target)), replace=False)
    ax5.scatter(target[sample_indices], predictions[sample_indices], 
               alpha=0.3, s=1)
    
    lim = [min(target.min(), predictions.min()), 
           max(target.max(), predictions.max())]
    ax5.plot(lim, lim, 'r--', label='Perfect prediction')
    ax5.set_xlabel('True u_t')
    ax5.set_ylabel('Predicted u_t')
    ax5.set_title(f"Predictions (R² = {results['bootstrap']['r2']:.4f})")
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    # 6. Prediction intervals
    ax6 = fig.add_subplot(gs[2, 1])
    sorted_indices = np.argsort(target)[:min(1000, len(target))]
    x_plot = np.arange(len(sorted_indices))
    ax6.fill_between(x_plot, pred_lower[sorted_indices], pred_upper[sorted_indices], 
                     alpha=0.3, label=f'{100*(1-results["metadata"]["alpha_level"]):.0f}% Prediction Interval')
    ax6.plot(x_plot, target[sorted_indices], 'k.', markersize=2, label='True', alpha=0.5)
    ax6.plot(x_plot, predictions[sorted_indices], 'r-', linewidth=1, label='Prediction', alpha=0.7)
    ax6.set_xlabel('Sample (sorted)')
    ax6.set_ylabel('u_t')
    ax6.set_title('Prediction Intervals')
    ax6.legend()
    ax6.grid(alpha=0.3)
    
    # 7. Coefficient distribution (histogram)
    ax7 = fig.add_subplot(gs[2, 2])
    # Show distribution for most significant term
    if significant_terms:
        most_sig = significant_terms[0]
        ax7.hist(coeffs_bootstrap[:, most_sig], bins=50, alpha=0.7, density=True)
        mean_val = results['bootstrap']['coefficients_mean'][most_sig]
        std_val = results['bootstrap']['coefficients_std'][most_sig]
        ax7.axvline(mean_val, color='r', linestyle='--', label=f'Mean: {mean_val:.4f}')
        ax7.axvline(ci_lower[most_sig], color='g', linestyle='--', alpha=0.7)
        ax7.axvline(ci_upper[most_sig], color='g', linestyle='--', alpha=0.7, label='95% CI')
        ax7.set_xlabel('Coefficient Value')
        ax7.set_ylabel('Density')
        ax7.set_title(f'Bootstrap Distribution: {term_names[most_sig]}')
        ax7.legend()
        ax7.grid(alpha=0.3)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Probabilistic PDE Discovery')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Directory containing frames or dataset')
    parser.add_argument('--real_images', action='store_true',
                       help='Use real image data (vs synthetic)')
    parser.add_argument('--n_frames', type=int, default=51,
                       help='Number of frames to load')
    parser.add_argument('--frame_format', type=str, default='tif',
                       help='Image format (tif, png, jpg)')
    parser.add_argument('--smooth_sigma', type=float, default=1.0,
                       help='Gaussian smoothing sigma')
    parser.add_argument('--dt', type=float, default=1.0,
                       help='Time step')
    parser.add_argument('--dx', type=float, default=1.0,
                       help='Spatial step x')
    parser.add_argument('--dy', type=float, default=1.0,
                       help='Spatial step y')
    parser.add_argument('--n_bootstrap', type=int, default=1000,
                       help='Number of bootstrap samples')
    parser.add_argument('--n_ensemble', type=int, default=50,
                       help='Number of ensemble members')
    parser.add_argument('--threshold', type=float, default=0.1,
                       help='Sparsity threshold')
    parser.add_argument('--alpha', type=float, default=1e-6,
                       help='Regularization parameter')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory')
    
    args = parser.parse_args()
    
    # Load data
    data_path = Path(args.data_dir)
    
    if args.real_images or not (data_path / 'frames').exists():
        # Real images or direct frame directory
        frames_dir = data_path
        case_name = data_path.name
    else:
        # Synthetic data with frames subdirectory
        frames_dir = data_path / 'frames'
        case_name = data_path.name
        
        # Load metadata if available
        meta_path = data_path / 'meta.json'
        if meta_path.exists():
            meta = load_json(meta_path)
            args.dt = meta.get('dt', args.dt)
            args.dx = meta.get('dx', args.dx)
            args.dy = meta.get('dy', args.dy)
    
    print(f"Loading frames from: {frames_dir}")
    U = load_all_frames(str(frames_dir), args.n_frames, args.frame_format)
    print(f"Loaded data shape: {U.shape}")
    
    # Smooth
    if args.smooth_sigma > 0:
        print(f"Applying Gaussian smoothing (sigma={args.smooth_sigma})...")
        U = smooth_all_frames(U, sigma=args.smooth_sigma)
    
    # Set output directory
    if args.output_dir is None:
        args.output_dir = data_path / 'probabilistic_results'
    
    # Run probabilistic discovery
    results = probabilistic_pde_discovery(
        U, 
        dt=args.dt, dx=args.dx, dy=args.dy,
        n_bootstrap=args.n_bootstrap,
        n_ensemble=args.n_ensemble,
        threshold=args.threshold,
        alpha=args.alpha,
        output_dir=args.output_dir,
        case_name=case_name
    )
    
    print("\n" + "="*70)
    print("PROBABILISTIC PDE DISCOVERY COMPLETE")
    print("="*70)
    

if __name__ == '__main__':
    main()
