"""
=============================================================================
PDE DISCOVERY FROM UNREGISTERED IMAGES - PROJECT BENCHMARK
=============================================================================

Based on MLDM Project 2025-2026: "PDE Discovery from Unregistered Images"

PROBLEM: In laser-matter interaction, images are not registered - pixels at 
two different time steps do not match.

NOISE TYPES (from project document):
  N0: Clean data (baseline validation)
  
  Spatial Shifts (unregistered images):
    N1a: Small shifts (0.5 px)
    N1b: Medium shifts (1.5 px)
    N1c: Large shifts (3.0 px)
  
  Gaussian Noise (perturbed initial conditions):
    N2a: Low noise (1% std)
    N2b: Medium noise (3% std)
    N2c: High noise (5% std)
  
  Combined (realistic scenario):
    N3a: Small shift + Low noise
    N3b: Medium shift + Medium noise
    N3c: Large shift + High noise

Ground Truth PDE (2D Kuramoto-Sivashinsky):
  du/dt = -Lap(u) - Biharm(u) - 0.5*|grad(u)|^2
  True coefficients: [-1, -1, -0.5]


Scenario	                Best Method	        Error	Discovered Coefficients
Clean	                    temporal_smooth	    5.0%	[-0.99, -1.07, -0.50]
Small shift (0.5px)	        dmd_r50	            165%	[-1.17, +0.03, -2.75]
Medium shift (1.5px)	    dmd_fourier	        287%	[-0.09, -0.24, +3.63]
Large shift (3px)	        dmd_fourier	        419%	[+4.93, +0.32, -2.09]
Low noise (1%)	            temporal_dmd	    40%	    [-0.89, -0.42, -0.38]
Medium noise (3%)	        smooth_dmd	        41%	    [-0.71, -0.45, -0.50]
High noise (5%)	            dmd_r50	            59%	    [-0.55, -0.25, -0.60]
Small shift + low noise	    temporal_dmd	    36%	    [-0.81, -0.64, -0.14]
Medium shift + noise	    dmd_fourier	        230%	[+0.49, -0.04, +2.46]
Large shift + high noise	dmd_r30	            301%	[+3.23, -0.32, +0.92]
Author: MLDM Research 2025
=============================================================================
"""

import numpy as np
import json
import time
from pathlib import Path
from scipy.ndimage import shift as ndshift, gaussian_filter, median_filter
from scipy.linalg import svd, lstsq
from sklearn.linear_model import Ridge, HuberRegressor, RANSACRegressor, LinearRegression
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================
TRUE_COEF = np.array([-1.0, -1.0, -0.5])  # [Lap(u), Biharm(u), |grad(u)|^2]

# Simulation parameters
Lx, Ly = 100, 100
Nx, Ny = 64, 64
dx = Lx / Nx
dy = Ly / Ny
dt = 0.0001
n_seconds = 1.0
save_every = 50
total_steps = int(n_seconds / dt)
n_frames = total_steps // save_every
dt_frame = dt * save_every

print("="*70)
print("PDE DISCOVERY FROM UNREGISTERED IMAGES - PROJECT BENCHMARK")
print("="*70)
print(f"\nGrid: {Nx}x{Ny}, Frames: {n_frames}, dt_frame: {dt_frame}")
print(f"True PDE: du/dt = {TRUE_COEF[0]}*Lap(u) + {TRUE_COEF[1]}*Biharm(u) + {TRUE_COEF[2]}*|grad(u)|^2")

# =============================================================================
# GENERATE CLEAN DATA
# =============================================================================
print("\n[1] Generating clean KS data...")

def get_laplacian(f, dx):
    return (np.roll(f, -1, axis=0) + np.roll(f, 1, axis=0) +
            np.roll(f, -1, axis=1) + np.roll(f, 1, axis=1) - 4*f) / (dx**2)

def get_gradients(f, dx, dy):
    gx = (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
    gy = (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
    return gx, gy

def compute_rhs(u, dx, dy):
    lap = get_laplacian(u, dx)
    lap_lap = get_laplacian(lap, dx)
    gx, gy = get_gradients(u, dx, dy)
    return -lap - lap_lap - 0.5*(gx**2 + gy**2)

np.random.seed(42)
x = np.linspace(0, Lx, Nx, endpoint=False)
y = np.linspace(0, Ly, Ny, endpoint=False)
X, Y = np.meshgrid(x, y)
u0 = 0.1 * (np.sin(2*np.pi*X/Lx) * np.cos(2*np.pi*Y/Ly) + 
            0.5 * np.sin(4*np.pi*X/Lx) * np.sin(4*np.pi*Y/Ly))

u_clean = np.zeros((n_frames, Nx, Ny))
current_u = u0.copy()
frame_idx = 0

for step in range(total_steps):
    rhs = compute_rhs(current_u, dx, dy)
    current_u = current_u + dt * rhs
    current_u = np.clip(current_u, -10, 10)
    if step % save_every == 0 and frame_idx < n_frames:
        u_clean[frame_idx] = current_u.copy()
        frame_idx += 1

print(f"   Done: {u_clean.shape}")

# =============================================================================
# NOISE FUNCTIONS (Project-specific)
# =============================================================================

def add_shifts(data, max_shift):
    """Apply slight translation to pixels between time steps (unregistered images)"""
    result = np.zeros_like(data)
    np.random.seed(123)
    for i in range(len(data)):
        shift = np.random.uniform(-max_shift, max_shift, 2) if i > 0 else [0, 0]
        result[i] = ndshift(data[i], shift, mode='wrap')
    return result

def add_gaussian_noise(data, noise_std):
    """Add gaussian noise to simulate perturbed initial conditions"""
    np.random.seed(456)
    data_std = np.std(data)
    return data + noise_std * data_std * np.random.randn(*data.shape)

# =============================================================================
# CREATE ALL NOISE CONFIGURATIONS
# =============================================================================
print("\n[2] Creating perturbed datasets...")

NOISE_CONFIGS = {
    # Clean
    'N0_clean': lambda d: d.copy(),
    
    # Spatial shifts only (unregistered images)
    'N1a_shift_small': lambda d: add_shifts(d, max_shift=0.5),
    'N1b_shift_medium': lambda d: add_shifts(d, max_shift=1.5),
    'N1c_shift_large': lambda d: add_shifts(d, max_shift=3.0),
    
    # Gaussian noise only (perturbed initial conditions)
    'N2a_noise_low': lambda d: add_gaussian_noise(d, noise_std=0.01),
    'N2b_noise_medium': lambda d: add_gaussian_noise(d, noise_std=0.03),
    'N2c_noise_high': lambda d: add_gaussian_noise(d, noise_std=0.05),
    
    # Combined (realistic)
    'N3a_shift_noise_low': lambda d: add_gaussian_noise(add_shifts(d, 0.5), 0.01),
    'N3b_shift_noise_med': lambda d: add_gaussian_noise(add_shifts(d, 1.5), 0.03),
    'N3c_shift_noise_high': lambda d: add_gaussian_noise(add_shifts(d, 3.0), 0.05),
}

noisy_datasets = {}
for name, noise_fn in NOISE_CONFIGS.items():
    noisy_datasets[name] = noise_fn(u_clean.copy())
    print(f"   {name}")

# =============================================================================
# PREPROCESSING METHODS
# =============================================================================

def preprocess_gaussian(data, sigma=1.0):
    result = np.zeros_like(data)
    for i in range(len(data)):
        result[i] = gaussian_filter(data[i], sigma=sigma)
    return result

def preprocess_median(data, size=3):
    result = np.zeros_like(data)
    for i in range(len(data)):
        result[i] = median_filter(data[i], size=size)
    return result

def preprocess_temporal(data, window=3):
    result = np.zeros_like(data)
    half = window // 2
    for i in range(len(data)):
        i_start = max(0, i - half)
        i_end = min(len(data), i + half + 1)
        result[i] = data[i_start:i_end].mean(axis=0)
    return result

# =============================================================================
# DMD METHODS
# =============================================================================

def standard_dmd(data, rank=None):
    """Standard DMD reconstruction"""
    n_frames = data.shape[0]
    X = data.reshape(n_frames, -1).T
    X1, X2 = X[:, :-1], X[:, 1:]
    
    U, s, Vh = svd(X1, full_matrices=False)
    r = min(rank or len(s), len(s), n_frames-2)
    U, s, Vh = U[:, :r], s[:r], Vh[:r, :]
    
    s_reg = np.where(s > 1e-10, s, 1e-10)
    Atilde = U.T @ X2 @ Vh.T @ np.diag(1/s_reg)
    eigenvalues, W = np.linalg.eig(Atilde)
    Phi = X2 @ Vh.T @ np.diag(1/s_reg) @ W
    
    b = lstsq(Phi, X[:, 0], cond=1e-10)[0]
    
    X_recon = np.zeros((X.shape[0], n_frames), dtype=complex)
    for t in range(n_frames):
        X_recon[:, t] = Phi @ (b * (eigenvalues ** t))
    
    return np.real(X_recon.T.reshape(data.shape))

def multiscale_dmd(data, low_rank=5, high_rank=15, cutoff=0.1):
    """Multi-scale DMD: separate low/high frequency"""
    n_frames, Ny, Nx = data.shape
    
    u_low = np.zeros_like(data)
    u_high = np.zeros_like(data)
    
    kx = np.fft.fftfreq(Ny)
    ky = np.fft.fftfreq(Nx)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K = np.sqrt(KX**2 + KY**2)
    low_mask = K < cutoff
    
    for t in range(n_frames):
        u_hat = np.fft.fft2(data[t])
        u_low[t] = np.real(np.fft.ifft2(u_hat * low_mask))
        u_high[t] = np.real(np.fft.ifft2(u_hat * ~low_mask))
    
    u_low_dmd = standard_dmd(u_low, rank=low_rank)
    u_high_dmd = standard_dmd(u_high, rank=high_rank)
    
    return u_low_dmd + u_high_dmd

# =============================================================================
# PDE DISCOVERY (SINDy)
# =============================================================================

def fourier_derivatives(u, dx, dy):
    Ny, Nx = u.shape
    kx = np.fft.fftfreq(Ny, dx) * 2 * np.pi
    ky = np.fft.fftfreq(Nx, dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    k2 = KX**2 + KY**2
    
    u_hat = np.fft.fft2(u)
    ux = np.real(np.fft.ifft2(1j * KX * u_hat))
    uy = np.real(np.fft.ifft2(1j * KY * u_hat))
    lap = np.real(np.fft.ifft2(-k2 * u_hat))
    biharm = np.real(np.fft.ifft2(k2**2 * u_hat))
    
    return ux, uy, lap, biharm

def fd_derivatives(u, dx, dy):
    ux = (np.roll(u, -1, 0) - np.roll(u, 1, 0)) / (2*dx)
    uy = (np.roll(u, -1, 1) - np.roll(u, 1, 1)) / (2*dy)
    lap = (np.roll(u, -1, 0) + np.roll(u, 1, 0) +
           np.roll(u, -1, 1) + np.roll(u, 1, 1) - 4*u) / dx**2
    biharm = get_laplacian(lap, dx)
    return ux, uy, lap, biharm

def sindy_discover(data, dx, dy, dt_frame, use_fourier=True, 
                   regressor='ridge', margin=3):
    lib_list, tgt_list = [], []
    inner = (slice(margin, -margin), slice(margin, -margin))
    
    for i in range(len(data) - 1):
        u = data[i]
        dudt = (data[i + 1] - u) / dt_frame
        
        if use_fourier:
            ux, uy, lap, biharm = fourier_derivatives(u, dx, dy)
        else:
            ux, uy, lap, biharm = fd_derivatives(u, dx, dy)
        
        grad_sq = ux**2 + uy**2
        
        lib_list.append(np.column_stack([
            lap[inner].flatten(),
            biharm[inner].flatten(),
            grad_sq[inner].flatten()
        ]))
        tgt_list.append(dudt[inner].flatten())
    
    lib = np.vstack(lib_list)
    tgt = np.concatenate(tgt_list)
    
    scales = np.std(lib, axis=0)
    scales[scales < 1e-10] = 1.0
    lib_norm = lib / scales
    
    n_samples = min(20000, len(tgt))
    idx = np.random.choice(len(tgt), n_samples, replace=False)
    
    if regressor == 'ridge':
        model = Ridge(alpha=1e-4)
        model.fit(lib_norm[idx], tgt[idx])
        coef = model.coef_ / scales
    elif regressor == 'huber':
        model = HuberRegressor(epsilon=1.35, max_iter=200)
        model.fit(lib_norm[idx], tgt[idx])
        coef = model.coef_ / scales
    else:
        model = Ridge(alpha=1e-4)
        model.fit(lib_norm[idx], tgt[idx])
        coef = model.coef_ / scales
    
    return coef

def weak_form_sindy(data, dx, dy, dt_frame, test_width=5, margin=5):
    from scipy.ndimage import convolve
    
    x = np.arange(-test_width, test_width+1)
    y = np.arange(-test_width, test_width+1)
    X, Y = np.meshgrid(x, y)
    sigma = test_width / 2
    phi = np.exp(-(X**2 + Y**2) / (2*sigma**2))
    phi /= phi.sum()
    
    lib_list, tgt_list = [], []
    
    for i in range(len(data) - 1):
        u = data[i]
        dudt = (data[i + 1] - u) / dt_frame
        
        ux, uy, lap, biharm = fd_derivatives(u, dx, dy)
        grad_sq = ux**2 + uy**2
        
        dudt_w = convolve(dudt, phi, mode='wrap')
        lap_w = convolve(lap, phi, mode='wrap')
        biharm_w = convolve(biharm, phi, mode='wrap')
        grad_sq_w = convolve(grad_sq, phi, mode='wrap')
        
        inner = (slice(margin, -margin), slice(margin, -margin))
        lib_list.append(np.column_stack([
            lap_w[inner].flatten(),
            biharm_w[inner].flatten(),
            grad_sq_w[inner].flatten()
        ]))
        tgt_list.append(dudt_w[inner].flatten())
    
    lib = np.vstack(lib_list)
    tgt = np.concatenate(tgt_list)
    
    scales = np.std(lib, axis=0)
    scales[scales < 1e-10] = 1.0
    
    model = Ridge(alpha=1e-4)
    model.fit(lib / scales, tgt)
    return model.coef_ / scales

# =============================================================================
# METHOD DEFINITIONS
# =============================================================================

METHODS = {
    # Baseline
    'M01_baseline': lambda d: sindy_discover(d, dx, dy, dt_frame),
    
    # Denoising
    'M02_gaussian_smooth': lambda d: sindy_discover(preprocess_gaussian(d), dx, dy, dt_frame),
    'M03_median_filter': lambda d: sindy_discover(preprocess_median(d), dx, dy, dt_frame),
    'M04_temporal_smooth': lambda d: sindy_discover(preprocess_temporal(d), dx, dy, dt_frame),
    
    # Robust regression
    'M05_huber': lambda d: sindy_discover(d, dx, dy, dt_frame, regressor='huber'),
    
    # DMD-based
    'M06_dmd_r30': lambda d: sindy_discover(standard_dmd(d, rank=30), dx, dy, dt_frame),
    'M07_dmd_r50': lambda d: sindy_discover(standard_dmd(d, rank=50), dx, dy, dt_frame),
    'M08_dmd_fourier': lambda d: sindy_discover(standard_dmd(d, rank=40), dx, dy, dt_frame, use_fourier=True),
    'M09_multiscale_dmd': lambda d: sindy_discover(multiscale_dmd(d), dx, dy, dt_frame),
    
    # Combined approaches
    'M10_smooth_dmd': lambda d: sindy_discover(standard_dmd(preprocess_gaussian(d, 0.5), rank=40), dx, dy, dt_frame),
    'M11_temporal_dmd': lambda d: sindy_discover(standard_dmd(preprocess_temporal(d), rank=40), dx, dy, dt_frame),
}

# =============================================================================
# RUN BENCHMARK
# =============================================================================

def compute_error(coef_discovered, coef_true):
    return np.linalg.norm(coef_discovered - coef_true) / np.linalg.norm(coef_true) * 100

print("\n" + "="*70)
print("RUNNING BENCHMARK")
print("="*70)

results = {}

for noise_name, noisy_data in noisy_datasets.items():
    print(f"\n--- {noise_name} ---")
    results[noise_name] = {}
    
    for method_name, method_fn in METHODS.items():
        try:
            start = time.time()
            coef = method_fn(noisy_data)
            elapsed = time.time() - start
            error = compute_error(coef, TRUE_COEF)
            
            results[noise_name][method_name] = {
                'error': float(error),
                'coef': coef.tolist(),
                'time': float(elapsed)
            }
            
            status = "OK" if error < 50 else "  "
            print(f"   {status} {method_name}: {error:>8.1f}% | coef=[{coef[0]:+.2f}, {coef[1]:+.2f}, {coef[2]:+.2f}]")
            
        except Exception as e:
            results[noise_name][method_name] = {
                'error': float('inf'),
                'coef': [0, 0, 0],
                'error_msg': str(e)
            }
            print(f"      {method_name}: FAILED")

# =============================================================================
# ANALYSIS
# =============================================================================

print("\n" + "="*70)
print("RESULTS SUMMARY")
print("="*70)

# Best method per noise type
print("\n[Best method per noise type]")
for noise_name in NOISE_CONFIGS.keys():
    if noise_name in results:
        best = min(results[noise_name].items(), 
                   key=lambda x: x[1]['error'] if x[1]['error'] != float('inf') else 1e10)
        coef = best[1]['coef']
        print(f"   {noise_name:20s}: {best[0]:20s} ({best[1]['error']:>6.1f}%) coef=[{coef[0]:+.2f}, {coef[1]:+.2f}, {coef[2]:+.2f}]")

# Average error per method (excluding clean)
print("\n[Average error per method (on perturbed data only)]")
method_avg = {}
noisy_only = [n for n in NOISE_CONFIGS.keys() if n != 'N0_clean']
for method_name in METHODS.keys():
    errors = []
    for noise_name in noisy_only:
        if noise_name in results and method_name in results[noise_name]:
            err = results[noise_name][method_name]['error']
            if err != float('inf'):
                errors.append(err)
    if errors:
        method_avg[method_name] = np.mean(errors)

sorted_methods = sorted(method_avg.items(), key=lambda x: x[1])
print("\n   RANK  METHOD                  AVG ERROR (perturbed)")
print("   " + "-"*50)
for rank, (method, avg_err) in enumerate(sorted_methods, 1):
    marker = " *" if rank <= 3 else "  "
    print(f"   {marker}{rank:2d}.  {method:<22} {avg_err:>10.1f}%")

# Results table
print("\n[Full results table - Error %]")
noise_list = list(NOISE_CONFIGS.keys())
header = " "*22 + "".join([f"{n[:10]:>12}" for n in noise_list])
print(header)
print("-"*len(header))

for method in METHODS.keys():
    row = f"{method:<22}"
    for noise in noise_list:
        if noise in results and method in results[noise]:
            err = results[noise][method]['error']
            if err < 1000:
                row += f"{err:>12.1f}"
            else:
                row += f"{err:>12.0f}"
        else:
            row += f"{'-':>12}"
    print(row)

# =============================================================================
# DETAILED COEFFICIENT ANALYSIS
# =============================================================================

print("\n" + "="*70)
print("COEFFICIENT ANALYSIS (True: [-1.00, -1.00, -0.50])")
print("="*70)

# Show best method's coefficients for each noise category
categories = {
    'Clean': ['N0_clean'],
    'Shifts only': ['N1a_shift_small', 'N1b_shift_medium', 'N1c_shift_large'],
    'Noise only': ['N2a_noise_low', 'N2b_noise_medium', 'N2c_noise_high'],
    'Combined': ['N3a_shift_noise_low', 'N3b_shift_noise_med', 'N3c_shift_noise_high'],
}

for cat_name, cat_noises in categories.items():
    print(f"\n{cat_name}:")
    for noise_name in cat_noises:
        if noise_name in results:
            best = min(results[noise_name].items(), 
                       key=lambda x: x[1]['error'] if x[1]['error'] != float('inf') else 1e10)
            coef = best[1]['coef']
            err = best[1]['error']
            print(f"   {noise_name:22s} -> [{coef[0]:+6.2f}, {coef[1]:+6.2f}, {coef[2]:+6.2f}] ({err:>6.1f}%) via {best[0]}")

# =============================================================================
# SAVE RESULTS
# =============================================================================

output = {
    'true_coef': TRUE_COEF.tolist(),
    'noise_configs': list(NOISE_CONFIGS.keys()),
    'methods': list(METHODS.keys()),
    'results': results,
    'rankings': {m: float(e) for m, e in sorted_methods},
    'best_overall': sorted_methods[0][0] if sorted_methods else None,
    'best_per_noise': {n: min(results[n].items(), key=lambda x: x[1]['error'])[0] 
                       for n in results.keys()}
}

with open(Path(__file__).parent / 'project_benchmark_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"\nTrue PDE: du/dt = -1.0*Lap(u) - 1.0*Biharm(u) - 0.5*|grad(u)|^2")
print(f"\nBest overall method: {sorted_methods[0][0]} ({sorted_methods[0][1]:.1f}% avg error)")
print(f"2nd place: {sorted_methods[1][0]} ({sorted_methods[1][1]:.1f}% avg error)")
print(f"3rd place: {sorted_methods[2][0]} ({sorted_methods[2][1]:.1f}% avg error)")

# Clean data performance
clean_best = min(results['N0_clean'].items(), key=lambda x: x[1]['error'])
print(f"\nOn clean data: {clean_best[0]} achieves {clean_best[1]['error']:.1f}% error")

print("\nResults saved to project_benchmark_results.json")
print("="*70)
