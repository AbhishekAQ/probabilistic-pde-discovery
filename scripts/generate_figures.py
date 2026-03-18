#!/usr/bin/env python3
"""
Generate publication-quality figures for the probabilistic PDE discovery report.

Creates focused single-panel figures: R2 comparisons, selection heatmaps,
coefficient uncertainty, and method agreement plots.

Usage:
    python scripts/generate_figures.py [--base_dir PATH]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set publication style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10


def load_all_results(base_dir):
    """Load all probabilistic results."""
    cases = ['C1_clean', 'C2a_blur', 'C2b_noise', 'C2c_blur_noise',
             'C3a_translate_small', 'C3b_translate_medium', 'C3c_translate_noisy',
             'C4a_advection_x', 'C4b_advection_xy']
    
    all_results = {}
    for case in cases:
        results_file = base_dir / f"synthetic_data/{case}/probabilistic_results/{case}_probabilistic.json"
        with open(results_file, 'r') as f:
            all_results[case] = json.load(f)
    
    return all_results


def plot_r2_comparison(all_results, save_path):
    """R² comparison across datasets and methods."""
    cases = list(all_results.keys())
    x = np.arange(len(cases))
    
    r2_boot = [all_results[c]['bootstrap']['r2'] for c in cases]
    r2_bayes = [all_results[c]['bayesian']['r2'] for c in cases]
    r2_ens = [all_results[c]['ensemble']['r2'] for c in cases]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.25
    
    ax.bar(x - width, r2_boot, width, label='Bootstrap', alpha=0.85, color='steelblue')
    ax.bar(x, r2_bayes, width, label='Bayesian MAP', alpha=0.85, color='coral')
    ax.bar(x + width, r2_ens, width, label='Ensemble', alpha=0.85, color='seagreen')
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('R² Score', fontweight='bold')
    ax.set_title('Model Performance Across Datasets', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=45, ha='right')
    ax.legend(framealpha=0.95)
    ax.grid(alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path.name}")
    plt.close()


def plot_high_confidence_terms(all_results, save_path):
    """Number of high-confidence terms per dataset."""
    cases = list(all_results.keys())
    x = np.arange(len(cases))
    
    n_terms = []
    for case in cases:
        probs = all_results[case]['bootstrap']['term_probabilities']
        n_high = sum(1 for p in probs.values() if p > 0.75)
        n_terms.append(n_high)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['darkgreen' if n > 9 else 'orange' if n > 7 else 'steelblue' for n in n_terms]
    bars = ax.bar(x, n_terms, color=colors, alpha=0.85, edgecolor='black', linewidth=1)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, n_terms)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(val)}', ha='center', va='bottom', fontweight='bold')
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('Number of Terms', fontweight='bold')
    ax.set_title('High-Confidence Terms (Selection Probability > 0.75)', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=45, ha='right')
    ax.grid(alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path.name}")
    plt.close()


def plot_selection_heatmap(all_results, save_path):
    """Term selection probability heatmap."""
    cases = list(all_results.keys())
    term_names = all_results[cases[0]]['term_names']
    
    prob_matrix = []
    for case in cases:
        probs = [all_results[case]['bootstrap']['term_probabilities'][term] for term in term_names]
        prob_matrix.append(probs)
    
    prob_matrix = np.array(prob_matrix)
    
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(prob_matrix.T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    
    ax.set_xticks(np.arange(len(cases)))
    ax.set_yticks(np.arange(len(term_names)))
    ax.set_xticklabels(cases, rotation=45, ha='right')
    ax.set_yticklabels(term_names)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Selection Probability', rotation=270, labelpad=20, fontweight='bold')
    
    # Add text annotations
    for i in range(len(cases)):
        for j in range(len(term_names)):
            text = ax.text(i, j, f'{prob_matrix[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=8,
                          fontweight='bold' if prob_matrix[i, j] > 0.75 else 'normal')
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('PDE Terms', fontweight='bold')
    ax.set_title('Term Selection Probability Across Datasets', fontweight='bold', pad=15)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path.name}")
    plt.close()


def plot_coefficient_uncertainty(case_name, results, save_path):
    """Coefficient estimates with uncertainty (single case)."""
    term_names = results['term_names']
    x = np.arange(len(term_names))
    
    boot = results['bootstrap']
    coefs = boot['coefficients']
    ci_lower = boot['ci_lower']
    ci_upper = boot['ci_upper']
    
    errors_lower = [coefs[i] - ci_lower[i] for i in range(len(term_names))]
    errors_upper = [ci_upper[i] - coefs[i] for i in range(len(term_names))]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.errorbar(x, coefs, yerr=[errors_lower, errors_upper], 
                fmt='o', capsize=6, capthick=2.5, markersize=8, 
                color='steelblue', ecolor='lightblue', linewidth=2,
                label='Bootstrap Estimate (95% CI)')
    
    ax.axhline(0, color='red', linewidth=1.5, linestyle='--', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(term_names, rotation=45, ha='right')
    ax.set_ylabel('Coefficient Value', fontweight='bold')
    ax.set_xlabel('PDE Terms', fontweight='bold')
    ax.set_title(f'Coefficient Estimates with Uncertainty: {case_name}', fontweight='bold', pad=15)
    ax.legend(framealpha=0.95)
    ax.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path.name}")
    plt.close()


def plot_selection_probability(case_name, results, save_path):
    """Selection probability for single case."""
    term_names = results['term_names']
    x = np.arange(len(term_names))
    
    probs = [results['bootstrap']['term_probabilities'][term] for term in term_names]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['darkgreen' if p > 0.75 else 'orange' if p > 0.5 else 'lightcoral' for p in probs]
    bars = ax.bar(x, probs, color=colors, alpha=0.85, edgecolor='black', linewidth=1)
    
    # Add value labels
    for bar, val in zip(bars, probs):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    ax.axhline(0.75, color='green', linestyle='--', linewidth=2.5, 
               label='High Confidence (P > 0.75)', alpha=0.8)
    ax.axhline(0.5, color='orange', linestyle='--', linewidth=2, 
               label='Moderate (P > 0.5)', alpha=0.7)
    
    ax.set_xticks(x)
    ax.set_xticklabels(term_names, rotation=45, ha='right')
    ax.set_ylabel('Selection Probability', fontweight='bold')
    ax.set_xlabel('PDE Terms', fontweight='bold')
    ax.set_title(f'Term Selection Stability: {case_name}', fontweight='bold', pad=15)
    ax.set_ylim([0, 1.05])
    ax.legend(loc='upper right', framealpha=0.95)
    ax.grid(alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path.name}")
    plt.close()


def plot_method_comparison(case_name, results, save_path):
    """Compare coefficients across methods for single case."""
    term_names = results['term_names']
    x = np.arange(len(term_names))
    
    boot = results['bootstrap']['coefficients']
    bayes = results['bayesian']['coefficients']
    ens = results['ensemble']['coefficients']
    
    fig, ax = plt.subplots(figsize=(11, 6))
    width = 0.25
    
    ax.bar(x - width, boot, width, label='Bootstrap', alpha=0.85, color='steelblue')
    ax.bar(x, bayes, width, label='Bayesian MAP', alpha=0.85, color='coral')
    ax.bar(x + width, ens, width, label='Ensemble', alpha=0.85, color='seagreen')
    
    ax.axhline(0, color='black', linewidth=1, linestyle='-', alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(term_names, rotation=45, ha='right')
    ax.set_ylabel('Coefficient Value', fontweight='bold')
    ax.set_xlabel('PDE Terms', fontweight='bold')
    ax.set_title(f'Method Comparison: {case_name}', fontweight='bold', pad=15)
    ax.legend(framealpha=0.95)
    ax.grid(alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path.name}")
    plt.close()


def plot_rmse_comparison(all_results, save_path):
    """RMSE comparison across datasets."""
    cases = list(all_results.keys())
    x = np.arange(len(cases))
    
    rmse_boot = [all_results[c]['bootstrap']['rmse'] for c in cases]
    rmse_bayes = [all_results[c]['bayesian']['rmse'] for c in cases]
    rmse_ens = [all_results[c]['ensemble']['rmse'] for c in cases]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.25
    
    ax.bar(x - width, rmse_boot, width, label='Bootstrap', alpha=0.85, color='steelblue')
    ax.bar(x, rmse_bayes, width, label='Bayesian MAP', alpha=0.85, color='coral')
    ax.bar(x + width, rmse_ens, width, label='Ensemble', alpha=0.85, color='seagreen')
    
    ax.set_xlabel('Dataset', fontweight='bold')
    ax.set_ylabel('RMSE', fontweight='bold')
    ax.set_title('Prediction Error Across Datasets', fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(cases, rotation=45, ha='right')
    ax.legend(framealpha=0.95)
    ax.grid(alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path.name}")
    plt.close()


def main():
    base_dir = Path(__file__).parent
    output_dir = base_dir / "report_figures"
    output_dir.mkdir(exist_ok=True)
    
    # Remove old figures
    for old_fig in output_dir.glob("*.png"):
        old_fig.unlink()
    
    print("="*70)
    print("GENERATING CLEAN REPORT FIGURES FOR M2 MLDM")
    print("="*70)
    print()
    
    # Load all results
    print("Loading results...")
    all_results = load_all_results(base_dir)
    print(f"✓ {len(all_results)} cases loaded\n")
    
    print("Generating figures...\n")
    
    # Cross-case figures
    print("[1/10] R² comparison across datasets...")
    plot_r2_comparison(all_results, output_dir / "fig1_r2_comparison.png")
    
    print("[2/10] High-confidence terms count...")
    plot_high_confidence_terms(all_results, output_dir / "fig2_high_confidence_terms.png")
    
    print("[3/10] Selection probability heatmap...")
    plot_selection_heatmap(all_results, output_dir / "fig3_selection_heatmap.png")
    
    print("[4/10] RMSE comparison...")
    plot_rmse_comparison(all_results, output_dir / "fig4_rmse_comparison.png")
    
    # Representative single cases
    representative_cases = {
        'C1_clean': 'Clean',
        'C2b_noise': 'Noisy',
        'C4a_advection_x': 'Advection'
    }
    
    fig_num = 5
    for case, label in representative_cases.items():
        print(f"[{fig_num}/10] {case} - Coefficient uncertainty...")
        plot_coefficient_uncertainty(label, all_results[case], 
                                    output_dir / f"fig{fig_num}_{case}_coefficients.png")
        fig_num += 1
    
    for case, label in representative_cases.items():
        print(f"[{fig_num}/10] {case} - Selection probability...")
        plot_selection_probability(label, all_results[case], 
                                   output_dir / f"fig{fig_num}_{case}_selection.png")
        fig_num += 1
    
    # One method comparison
    print(f"[{fig_num}/10] C2b_noise - Method comparison...")
    plot_method_comparison('Noisy', all_results['C2b_noise'], 
                         output_dir / f"fig{fig_num}_C2b_noise_methods.png")
    
    print("\n" + "="*70)
    print("FIGURE GENERATION COMPLETE")
    print("="*70)
    print(f"\nAll figures saved to: {output_dir}/\n")
    print("Generated figures:")
    print("  Cross-case analysis:")
    print("    - fig1_r2_comparison.png")
    print("    - fig2_high_confidence_terms.png")
    print("    - fig3_selection_heatmap.png")
    print("    - fig4_rmse_comparison.png")
    print("  Case studies (coefficients with uncertainty):")
    print("    - fig5_C1_clean_coefficients.png")
    print("    - fig6_C2b_noise_coefficients.png")
    print("    - fig7_C4a_advection_x_coefficients.png")
    print("  Case studies (selection probability):")
    print("    - fig8_C1_clean_selection.png")
    print("    - fig9_C2b_noise_selection.png")
    print("    - fig10_C4a_advection_x_selection.png")
    print("  Method comparison:")
    print("    - fig11_C2b_noise_methods.png")
    print("\nReady for M2 MLDM report!")


if __name__ == "__main__":
    main()
