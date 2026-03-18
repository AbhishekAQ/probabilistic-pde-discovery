"""
stage3_utils.py - Shared utilities for Stage-3 PDE Discovery Validation

Provides common functions for:
- Data I/O and format conversion
- Metric computation
- Plotting and visualization
- JSON serialization helpers
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

# ============================================================
# JSON Serialization Helpers
# ============================================================

class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles NumPy types."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def save_json(data: Dict, path: Path, indent: int = 2):
    """Save dictionary to JSON with NumPy type handling."""
    with open(path, 'w') as f:
        json.dump(data, f, indent=indent, cls=NumpyEncoder)


def load_json(path: Path) -> Dict:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)


# ============================================================
# Metric Computation
# ============================================================

def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute R² (coefficient of determination)."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    
    if ss_tot < 1e-10:
        return 0.0
    return 1 - ss_res / ss_tot


def compute_mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Squared Error."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.mean((y_true - y_pred) ** 2))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error."""
    return float(np.sqrt(compute_mse(y_true, y_pred)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error."""
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_relative_error(true_val: float, pred_val: float, eps: float = 1e-10) -> float:
    """Compute relative error."""
    return abs(pred_val - true_val) / (abs(true_val) + eps)


# ============================================================
# Term Comparison Utilities
# ============================================================

def normalize_term_name(name: str) -> str:
    """
    Normalize term names for comparison between different representations.
    
    Examples:
        'u^2' -> 'u2'
        'u_x' -> 'ux'
        'u u_x' -> 'u_ux'
    """
    # Remove spaces and normalize
    name = name.strip()
    
    # Handle common transformations
    transformations = {
        'u^2': 'u2',
        'u^3': 'u3',
        'u_x': 'ux',
        'u_y': 'uy',
        'u_xx': 'uxx',
        'u_yy': 'uyy',
        'u_xy': 'uxy',
        'u u_x': 'u_ux',
        'u u_y': 'u_uy',
        'u u_xx': 'u_uxx',
        'u u_yy': 'u_uyy',
    }
    
    return transformations.get(name, name)


def terms_match(term1: str, term2: str) -> bool:
    """Check if two term names refer to the same mathematical term."""
    return normalize_term_name(term1) == normalize_term_name(term2)


def find_matching_term(target: str, candidates: List[str]) -> Optional[str]:
    """Find a matching term in a list of candidates."""
    target_norm = normalize_term_name(target)
    for cand in candidates:
        if normalize_term_name(cand) == target_norm:
            return cand
    return None


# ============================================================
# Coefficient Analysis
# ============================================================

def extract_active_terms(coefficients: Dict[str, float], threshold: float = 1e-6) -> Dict[str, float]:
    """Extract terms with coefficient magnitude above threshold."""
    return {k: v for k, v in coefficients.items() if abs(v) > threshold}


def compare_coefficient_sets(
    gt_coeffs: Dict[str, float],
    discovered_coeffs: Dict[str, float],
    threshold: float = 1e-6
) -> Dict[str, Any]:
    """
    Compare ground truth and discovered coefficient sets.
    
    Returns comprehensive comparison metrics.
    """
    # Get active terms
    gt_active = extract_active_terms(gt_coeffs, threshold)
    disc_active = extract_active_terms(discovered_coeffs, threshold)
    
    # Normalize term names for comparison
    gt_norm = {normalize_term_name(k): v for k, v in gt_active.items()}
    disc_norm = {normalize_term_name(k): v for k, v in disc_active.items()}
    
    gt_terms = set(gt_norm.keys())
    disc_terms = set(disc_norm.keys())
    
    # Set operations
    true_positives = gt_terms & disc_terms
    false_positives = disc_terms - gt_terms
    false_negatives = gt_terms - disc_terms
    
    # Metrics
    precision = len(true_positives) / len(disc_terms) if disc_terms else 0.0
    recall = len(true_positives) / len(gt_terms) if gt_terms else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # Coefficient errors for matched terms
    coef_errors = {}
    for term in true_positives:
        gt_val = gt_norm[term]
        disc_val = disc_norm[term]
        coef_errors[term] = {
            'gt': gt_val,
            'discovered': disc_val,
            'abs_error': abs(disc_val - gt_val),
            'rel_error': compute_relative_error(gt_val, disc_val)
        }
    
    # Summary statistics
    if coef_errors:
        abs_errors = [e['abs_error'] for e in coef_errors.values()]
        rel_errors = [e['rel_error'] for e in coef_errors.values()]
        error_summary = {
            'mean_abs_error': float(np.mean(abs_errors)),
            'max_abs_error': float(np.max(abs_errors)),
            'mean_rel_error': float(np.mean(rel_errors)),
            'max_rel_error': float(np.max(rel_errors))
        }
    else:
        error_summary = {
            'mean_abs_error': float('nan'),
            'max_abs_error': float('nan'),
            'mean_rel_error': float('nan'),
            'max_rel_error': float('nan')
        }
    
    return {
        'term_recovery': {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'true_positives': list(true_positives),
            'false_positives': list(false_positives),
            'false_negatives': list(false_negatives),
            'n_gt_terms': len(gt_terms),
            'n_discovered_terms': len(disc_terms)
        },
        'coefficient_errors': {
            'per_term': coef_errors,
            'summary': error_summary
        },
        'gt_active': dict(gt_norm),
        'discovered_active': dict(disc_norm)
    }


# ============================================================
# Data Validation
# ============================================================

def validate_metadata(meta: Dict) -> List[str]:
    """
    Validate metadata dictionary has required fields.
    Returns list of missing/invalid fields.
    """
    issues = []
    
    required_fields = [
        ('pde_coefficients', dict),
        ('grid', dict),
        ('time', dict)
    ]
    
    for field, expected_type in required_fields:
        if field not in meta:
            issues.append(f"Missing field: {field}")
        elif not isinstance(meta[field], expected_type):
            issues.append(f"Invalid type for {field}: expected {expected_type}")
    
    # Check grid fields
    if 'grid' in meta:
        for f in ['Nx', 'Ny', 'dx', 'dy']:
            if f not in meta['grid']:
                issues.append(f"Missing grid field: {f}")
    
    # Check time fields
    if 'time' in meta:
        for f in ['dt', 'steps_saved']:
            if f not in meta['time']:
                issues.append(f"Missing time field: {f}")
    
    return issues


def validate_dataset_structure(data_dir: Path) -> Tuple[bool, List[str]]:
    """
    Validate that a dataset directory has the expected structure.
    Returns (is_valid, list_of_issues).
    """
    issues = []
    
    # Check meta.json
    meta_path = data_dir / 'meta.json'
    if not meta_path.exists():
        issues.append("Missing meta.json")
    else:
        try:
            meta = load_json(meta_path)
            meta_issues = validate_metadata(meta)
            issues.extend(meta_issues)
        except json.JSONDecodeError as e:
            issues.append(f"Invalid meta.json: {e}")
    
    # Check frames directory
    frames_dir = data_dir / 'frames'
    if not frames_dir.exists():
        issues.append("Missing frames/ directory")
    else:
        # Check for at least some frames
        frame_files = list(frames_dir.glob('*.tif')) + list(frames_dir.glob('*.png'))
        if len(frame_files) == 0:
            issues.append("No frame files found in frames/")
        elif len(frame_files) < 10:
            issues.append(f"Only {len(frame_files)} frames found (expected more)")
    
    return len(issues) == 0, issues


# ============================================================
# Plotting Helpers
# ============================================================

def create_coefficient_comparison_table(
    gt_coeffs: Dict[str, float],
    baseline_coeffs: Dict[str, float],
    transport_coeffs: Optional[Dict[str, float]] = None
) -> str:
    """
    Create a formatted text table comparing coefficients.
    """
    # Collect all terms
    all_terms = set(gt_coeffs.keys()) | set(baseline_coeffs.keys())
    if transport_coeffs:
        all_terms |= set(transport_coeffs.keys())
    
    # Normalize and sort
    all_terms_norm = sorted(set(normalize_term_name(t) for t in all_terms))
    
    # Build table
    lines = []
    header = f"{'Term':<15} {'GT':<12} {'Baseline':<12}"
    if transport_coeffs:
        header += f" {'Transport':<12}"
    lines.append(header)
    lines.append("-" * len(header))
    
    gt_norm = {normalize_term_name(k): v for k, v in gt_coeffs.items()}
    base_norm = {normalize_term_name(k): v for k, v in baseline_coeffs.items()}
    trans_norm = {normalize_term_name(k): v for k, v in transport_coeffs.items()} if transport_coeffs else {}
    
    for term in all_terms_norm:
        gt_val = gt_norm.get(term, 0.0)
        base_val = base_norm.get(term, 0.0)
        
        row = f"{term:<15} {gt_val:<12.6f} {base_val:<12.6f}"
        if transport_coeffs:
            trans_val = trans_norm.get(term, 0.0)
            row += f" {trans_val:<12.6f}"
        lines.append(row)
    
    return "\n".join(lines)


def format_pde_equation(coefficients: Dict[str, float], threshold: float = 1e-6) -> str:
    """
    Format discovered PDE as a readable equation string.
    
    Example: "u_t = 0.10 u_xx + 0.10 u_yy - 0.01 u + 0.05 u²"
    """
    active = extract_active_terms(coefficients, threshold)
    
    if not active:
        return "u_t = 0"
    
    # Sort terms by type for readable ordering
    term_order = ['const', 'u', 'ux', 'uy', 'uxx', 'uyy', 'uxy', 
                  'u2', 'u3', 'u_ux', 'u_uy', 'u_uxx', 'u_uyy']
    
    def term_key(item):
        term = normalize_term_name(item[0])
        if term in term_order:
            return term_order.index(term)
        return len(term_order)
    
    sorted_terms = sorted(active.items(), key=term_key)
    
    # Build equation string
    parts = []
    for term, coef in sorted_terms:
        # Format coefficient
        if abs(coef) < 0.001:
            coef_str = f"{coef:.2e}"
        else:
            coef_str = f"{coef:.4f}"
        
        # Format term name nicely
        term_display = term.replace('_', ' ').replace('u2', 'u²').replace('u3', 'u³')
        
        if coef >= 0 and parts:
            parts.append(f"+ {coef_str} {term_display}")
        elif coef < 0:
            parts.append(f"- {abs(coef):.4f} {term_display}")
        else:
            parts.append(f"{coef_str} {term_display}")
    
    return "u_t = " + " ".join(parts)


# ============================================================
# Batch Processing Utilities
# ============================================================

def find_all_datasets(base_dir: Path) -> List[Path]:
    """Find all valid dataset directories under base_dir."""
    datasets = []
    
    for item in base_dir.iterdir():
        if item.is_dir():
            is_valid, _ = validate_dataset_structure(item)
            if is_valid:
                datasets.append(item)
    
    return sorted(datasets)


def aggregate_results(results_list: List[Dict]) -> Dict[str, Any]:
    """
    Aggregate results from multiple experiments into summary statistics.
    """
    if not results_list:
        return {}
    
    # Extract metrics
    r2_baseline = [r['baseline_model']['r2_test'] for r in results_list 
                   if r.get('baseline_model', {}).get('r2_test') is not None]
    f1_baseline = [r['baseline_model']['term_recovery']['f1'] for r in results_list
                   if 'baseline_model' in r]
    
    summary = {
        'n_experiments': len(results_list),
        'baseline': {
            'r2_test_mean': float(np.mean(r2_baseline)) if r2_baseline else None,
            'r2_test_std': float(np.std(r2_baseline)) if r2_baseline else None,
            'f1_mean': float(np.mean(f1_baseline)) if f1_baseline else None,
            'f1_std': float(np.std(f1_baseline)) if f1_baseline else None,
        }
    }
    
    # Transport metrics if available
    r2_transport = [r['transport_model']['r2_test'] for r in results_list 
                    if r.get('transport_model', {}).get('r2_test') is not None]
    f1_transport = [r['transport_model']['term_recovery']['f1'] for r in results_list
                    if 'transport_model' in r]
    
    if r2_transport:
        summary['transport'] = {
            'r2_test_mean': float(np.mean(r2_transport)),
            'r2_test_std': float(np.std(r2_transport)),
            'f1_mean': float(np.mean(f1_transport)) if f1_transport else None,
            'f1_std': float(np.std(f1_transport)) if f1_transport else None,
        }
    
    return summary
