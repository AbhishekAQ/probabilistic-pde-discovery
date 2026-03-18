#!/usr/bin/env python3
"""
run_stage3_suite.py - Automated Stage-3 Validation Suite

Generates multiple synthetic datasets with different configurations and
runs benchmarks on each, producing a summary comparison table.

Experiments:
  C1: Clean PDE (no noise, no warp) - baseline recovery
  C2: Observation blur + noise - robustness test
  C3: Translation warp - optical flow validation
  C4: PDE-level advection - transport term discovery

Usage:
    python run_stage3_suite.py --output_dir synthetic_data --run_all
    python run_stage3_suite.py --output_dir synthetic_data --cases C1 C2
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

# ============================================================
# Experiment Configurations
# ============================================================

# Base configuration (shared across experiments)
BASE_CONFIG = {
    'Nx': 128,
    'Ny': 128,
    'Lx': 100.0,
    'Ly': 100.0,
    'steps': 200,
    'dt': 0.5,
    'subsample_frames': 4,  # Save every 4th frame -> 50 frames
    'seed': 42,
    'ic_type': 'gaussian',
}

# Benchmark configuration
BENCHMARK_CONFIG = {
    'threshold': 0.02,
    'alpha': 1e-5,
    'degree': 2,
    'subsample_ratio': 0.1,
    'train_ratio': 0.7,
}

# Experiment definitions
EXPERIMENTS = {
    'C1_clean': {
        'name': 'C1: Clean PDE (diffusion + reaction)',
        'description': 'No noise, no warp - baseline recovery test',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'u=-0.01', 'u2=0.05'],
            'blur_sigma': 0.0,
            'noise_sigma': 0.0,
            'warp_mode': 'none',
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'compute_flow': False,  # No motion expected
        }
    },
    
    'C2a_blur': {
        'name': 'C2a: Observation blur only',
        'description': 'Blur σ=1.0, no noise',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'u=-0.01', 'u2=0.05'],
            'blur_sigma': 1.0,
            'noise_sigma': 0.0,
            'warp_mode': 'none',
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'smooth_sigma': 0.0,  # Data already blurred
            'compute_flow': False,
        }
    },
    
    'C2b_noise': {
        'name': 'C2b: Observation noise only',
        'description': 'Noise σ=0.02, no blur',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'u=-0.01', 'u2=0.05'],
            'blur_sigma': 0.0,
            'noise_sigma': 0.02,
            'warp_mode': 'none',
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'smooth_sigma': 1.0,  # Apply smoothing to denoise
            'compute_flow': False,
        }
    },
    
    'C2c_blur_noise': {
        'name': 'C2c: Blur + noise (realistic)',
        'description': 'Blur σ=1.0, noise σ=0.02',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'u=-0.01', 'u2=0.05'],
            'blur_sigma': 1.0,
            'noise_sigma': 0.02,
            'warp_mode': 'none',
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'smooth_sigma': 0.5,  # Light additional smoothing
            'compute_flow': False,
        }
    },
    
    'C3a_translate_small': {
        'name': 'C3a: Small translation warp',
        'description': 'Translation 0.5 px/frame in x',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'u=-0.01'],
            'blur_sigma': 0.0,
            'noise_sigma': 0.0,
            'warp_mode': 'translate',
            'shift_per_frame_x': 0.5,
            'shift_per_frame_y': 0.0,
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'compute_flow': True,
            'flow_smooth_spatial': 2.0,
            'flow_smooth_temporal': 1.0,
        }
    },
    
    'C3b_translate_medium': {
        'name': 'C3b: Medium translation warp',
        'description': 'Translation 1.0 px/frame in x, 0.5 in y',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'u=-0.01'],
            'blur_sigma': 0.0,
            'noise_sigma': 0.0,
            'warp_mode': 'translate',
            'shift_per_frame_x': 1.0,
            'shift_per_frame_y': 0.5,
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'compute_flow': True,
        }
    },
    
    'C3c_translate_noisy': {
        'name': 'C3c: Translation + noise',
        'description': 'Translation + observation noise',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'u=-0.01'],
            'blur_sigma': 0.5,
            'noise_sigma': 0.01,
            'warp_mode': 'translate',
            'shift_per_frame_x': 0.5,
            'shift_per_frame_y': 0.2,
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'compute_flow': True,
            'smooth_sigma': 0.5,
        }
    },
    
    'C4a_advection_x': {
        'name': 'C4a: PDE advection in x',
        'description': 'Advection term ux in PDE',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.1', 'uyy=0.1', 'ux=-0.5'],
            'blur_sigma': 0.0,
            'noise_sigma': 0.0,
            'warp_mode': 'none',
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'compute_flow': True,  # Should detect advection
        }
    },
    
    'C4b_advection_xy': {
        'name': 'C4b: PDE advection in x and y',
        'description': 'Advection terms ux, uy in PDE',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.05', 'uyy=0.05', 'ux=-0.3', 'uy=-0.2'],
            'blur_sigma': 0.0,
            'noise_sigma': 0.0,
            'warp_mode': 'none',
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'compute_flow': True,
        }
    },
    
    'C5_nonlinear': {
        'name': 'C5: Nonlinear reaction-diffusion',
        'description': 'Fisher-KPP style: uxx + uyy + u - u²',
        'generator': {
            **BASE_CONFIG,
            'coeffs': ['uxx=0.05', 'uyy=0.05', 'u=0.1', 'u2=-0.1'],
            'blur_sigma': 0.0,
            'noise_sigma': 0.0,
            'warp_mode': 'none',
        },
        'benchmark': {
            **BENCHMARK_CONFIG,
            'compute_flow': False,
        }
    },
}


# ============================================================
# Utility Functions
# ============================================================

def build_generator_command(case_name: str, config: Dict, output_dir: Path) -> List[str]:
    """Build command line for pde_generator_v2.py."""
    case_dir = output_dir / case_name
    
    cmd = [
        sys.executable, 'pde_generator_v2.py',
        '--out_dir', str(case_dir),
        '--Nx', str(config['Nx']),
        '--Ny', str(config['Ny']),
        '--Lx', str(config['Lx']),
        '--Ly', str(config['Ly']),
        '--steps', str(config['steps']),
        '--dt', str(config['dt']),
        '--subsample_frames', str(config['subsample_frames']),
        '--seed', str(config['seed']),
        '--ic_type', config['ic_type'],
        '--frame_format', 'tif',
    ]
    
    if config.get('blur_sigma', 0) > 0:
        cmd.extend(['--blur_sigma', str(config['blur_sigma'])])
    
    if config.get('noise_sigma', 0) > 0:
        cmd.extend(['--noise_sigma', str(config['noise_sigma'])])
    
    if config.get('warp_mode', 'none') != 'none':
        cmd.extend(['--warp_mode', config['warp_mode']])
        cmd.extend(['--shift_per_frame_x', str(config.get('shift_per_frame_x', 0))])
        cmd.extend(['--shift_per_frame_y', str(config.get('shift_per_frame_y', 0))])
    
    cmd.append('--save_gif')
    cmd.extend(['--coeffs'] + config['coeffs'])
    
    return cmd


def build_benchmark_command(case_name: str, config: Dict, output_dir: Path) -> List[str]:
    """Build command line for stage_3_benchmark.py."""
    case_dir = output_dir / case_name
    
    cmd = [
        sys.executable, 'stage_3_benchmark.py',
        '--data_dir', str(case_dir),
        '--threshold', str(config['threshold']),
        '--alpha', str(config['alpha']),
        '--degree', str(config['degree']),
        '--subsample_ratio', str(config['subsample_ratio']),
        '--train_ratio', str(config['train_ratio']),
    ]
    
    if config.get('smooth_sigma', 0) > 0:
        cmd.extend(['--smooth_sigma', str(config['smooth_sigma'])])
    
    if config.get('compute_flow', True):
        cmd.append('--compute_flow')
        if 'flow_smooth_spatial' in config:
            cmd.extend(['--flow_smooth_spatial', str(config['flow_smooth_spatial'])])
        if 'flow_smooth_temporal' in config:
            cmd.extend(['--flow_smooth_temporal', str(config['flow_smooth_temporal'])])
    else:
        cmd.append('--no_flow')
    
    return cmd


def run_command(cmd: List[str], description: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600  # 10 minute timeout
        )
        
        if result.returncode != 0:
            print(f"ERROR: {result.stderr}")
            return False
        
        print(result.stdout)
        return True
        
    except subprocess.TimeoutExpired:
        print("ERROR: Command timed out")
        return False
    except Exception as e:
        print(f"ERROR: {e}")
        return False


def collect_results(output_dir: Path, cases: List[str]) -> Dict[str, Any]:
    """Collect benchmark results from all cases."""
    summary = {
        'timestamp': datetime.now().isoformat(),
        'cases': {}
    }
    
    for case_name in cases:
        case_dir = output_dir / case_name
        report_path = case_dir / 'benchmark_report.json'
        
        if report_path.exists():
            with open(report_path) as f:
                report = json.load(f)
            
            summary['cases'][case_name] = {
                'name': EXPERIMENTS.get(case_name, {}).get('name', case_name),
                'description': EXPERIMENTS.get(case_name, {}).get('description', ''),
                'baseline_r2_train': report['baseline_model']['r2_train'],
                'baseline_r2_test': report['baseline_model']['r2_test'],
                'baseline_precision': report['baseline_model']['term_recovery']['precision'],
                'baseline_recall': report['baseline_model']['term_recovery']['recall'],
                'baseline_f1': report['baseline_model']['term_recovery']['f1'],
                'baseline_mean_coef_error': report['baseline_model']['coefficient_errors']['summary']['mean_rel_error'],
            }
            
            if 'transport_model' in report:
                summary['cases'][case_name].update({
                    'transport_r2_train': report['transport_model']['r2_train'],
                    'transport_r2_test': report['transport_model']['r2_test'],
                    'transport_precision': report['transport_model']['term_recovery']['precision'],
                    'transport_recall': report['transport_model']['term_recovery']['recall'],
                    'transport_f1': report['transport_model']['term_recovery']['f1'],
                    'transport_mean_coef_error': report['transport_model']['coefficient_errors']['summary']['mean_rel_error'],
                })
            
            if 'optical_flow' in report:
                summary['cases'][case_name].update({
                    'flow_mae_vx': report['optical_flow']['mae_vx'],
                    'flow_mae_vy': report['optical_flow']['mae_vy'],
                    'flow_gt_vx': report['optical_flow']['gt_vx'],
                    'flow_gt_vy': report['optical_flow']['gt_vy'],
                })
        else:
            summary['cases'][case_name] = {'error': 'Results not found'}
    
    return summary


def print_summary_table(summary: Dict[str, Any]):
    """Print a formatted summary table."""
    print("\n" + "=" * 100)
    print("STAGE-3 VALIDATION SUITE SUMMARY")
    print("=" * 100)
    
    # Header
    header = f"{'Case':<20} {'R²(test)':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'CoefErr':<10}"
    if any('transport_r2_test' in v for v in summary['cases'].values() if isinstance(v, dict)):
        header += f" {'R²_T(test)':<10} {'F1_T':<10}"
    if any('flow_mae_vx' in v for v in summary['cases'].values() if isinstance(v, dict)):
        header += f" {'FlowMAE':<10}"
    
    print(header)
    print("-" * len(header))
    
    for case_name, results in summary['cases'].items():
        if 'error' in results:
            print(f"{case_name:<20} ERROR: {results['error']}")
            continue
        
        row = f"{case_name:<20} "
        row += f"{results.get('baseline_r2_test', 'N/A'):<10.4f} " if isinstance(results.get('baseline_r2_test'), float) else f"{'N/A':<10} "
        row += f"{results.get('baseline_precision', 0):<10.3f} "
        row += f"{results.get('baseline_recall', 0):<10.3f} "
        row += f"{results.get('baseline_f1', 0):<10.3f} "
        row += f"{results.get('baseline_mean_coef_error', 0):<10.4f} "
        
        if 'transport_r2_test' in results:
            row += f"{results.get('transport_r2_test', 'N/A'):<10.4f} " if isinstance(results.get('transport_r2_test'), float) else f"{'N/A':<10} "
            row += f"{results.get('transport_f1', 0):<10.3f} "
        
        if 'flow_mae_vx' in results:
            flow_mae = (results['flow_mae_vx'] + results['flow_mae_vy']) / 2
            row += f"{flow_mae:<10.4f}"
        
        print(row)
    
    print("=" * 100)
    print("\nLegend:")
    print("  R²(test)   - Baseline model R² on holdout test set")
    print("  Precision  - Fraction of discovered terms that are true")
    print("  Recall     - Fraction of true terms that were discovered")
    print("  F1         - Harmonic mean of precision and recall")
    print("  CoefErr    - Mean relative coefficient error")
    print("  R²_T(test) - Transport-aware model R² on test set")
    print("  F1_T       - F1 score for transport model")
    print("  FlowMAE    - Mean absolute error of optical flow (px/frame)")


def save_summary(summary: Dict[str, Any], output_dir: Path):
    """Save summary to JSON file."""
    summary_path = output_dir / 'suite_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run Stage-3 validation experiment suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available experiment cases:
  C1_clean          - Clean PDE (no noise, no warp)
  C2a_blur          - Observation blur only
  C2b_noise         - Observation noise only
  C2c_blur_noise    - Blur + noise (realistic)
  C3a_translate_small - Small translation warp
  C3b_translate_medium - Medium translation warp
  C3c_translate_noisy - Translation + noise
  C4a_advection_x   - PDE advection in x
  C4b_advection_xy  - PDE advection in x and y
  C5_nonlinear      - Nonlinear reaction-diffusion

Examples:
  python run_stage3_suite.py --output_dir synthetic_data --run_all
  python run_stage3_suite.py --output_dir synthetic_data --cases C1_clean C3a_translate_small
  python run_stage3_suite.py --output_dir synthetic_data --benchmark_only --cases C1_clean
        """
    )
    
    parser.add_argument('--output_dir', type=str, default='synthetic_data',
                        help='Base output directory for all experiments')
    parser.add_argument('--run_all', action='store_true',
                        help='Run all defined experiments')
    parser.add_argument('--cases', nargs='+', default=[],
                        help='Specific cases to run')
    parser.add_argument('--generate_only', action='store_true',
                        help='Only generate data, skip benchmarking')
    parser.add_argument('--benchmark_only', action='store_true',
                        help='Only run benchmarks (assumes data exists)')
    parser.add_argument('--list_cases', action='store_true',
                        help='List available experiment cases and exit')
    
    args = parser.parse_args()
    
    # List cases and exit
    if args.list_cases:
        print("Available experiment cases:")
        for case_name, config in EXPERIMENTS.items():
            print(f"  {case_name:<25} - {config['name']}")
            print(f"    {config['description']}")
        return
    
    # Determine which cases to run
    if args.run_all:
        cases = list(EXPERIMENTS.keys())
    elif args.cases:
        cases = args.cases
        # Validate case names
        for c in cases:
            if c not in EXPERIMENTS:
                print(f"ERROR: Unknown case '{c}'")
                print(f"Available: {list(EXPERIMENTS.keys())}")
                return
    else:
        print("ERROR: Specify --run_all or --cases")
        parser.print_help()
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'#'*60}")
    print(f"# STAGE-3 VALIDATION SUITE")
    print(f"# Output: {output_dir}")
    print(f"# Cases: {cases}")
    print(f"{'#'*60}")
    
    # Track results
    results = {'generated': [], 'benchmarked': [], 'failed': []}
    
    # Run experiments
    for case_name in cases:
        config = EXPERIMENTS[case_name]
        print(f"\n{'*'*60}")
        print(f"* Case: {config['name']}")
        print(f"* {config['description']}")
        print(f"{'*'*60}")
        
        # Generate data
        if not args.benchmark_only:
            gen_cmd = build_generator_command(case_name, config['generator'], output_dir)
            success = run_command(gen_cmd, f"Generating {case_name}")
            
            if success:
                results['generated'].append(case_name)
            else:
                results['failed'].append((case_name, 'generation'))
                continue
        
        # Run benchmark
        if not args.generate_only:
            bench_cmd = build_benchmark_command(case_name, config['benchmark'], output_dir)
            success = run_command(bench_cmd, f"Benchmarking {case_name}")
            
            if success:
                results['benchmarked'].append(case_name)
            else:
                results['failed'].append((case_name, 'benchmark'))
    
    # Collect and display summary
    if not args.generate_only and results['benchmarked']:
        summary = collect_results(output_dir, results['benchmarked'])
        print_summary_table(summary)
        save_summary(summary, output_dir)
    
    # Final status
    print(f"\n{'='*60}")
    print("SUITE EXECUTION COMPLETE")
    print(f"{'='*60}")
    print(f"Generated: {len(results['generated'])} datasets")
    print(f"Benchmarked: {len(results['benchmarked'])} datasets")
    if results['failed']:
        print(f"Failed: {len(results['failed'])}")
        for case, stage in results['failed']:
            print(f"  - {case} ({stage})")


if __name__ == '__main__':
    main()
