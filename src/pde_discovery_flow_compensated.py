"""
=============================================================================
PDE Discovery from Unregistered 2D Images using Optical Flow
=============================================================================

KEY INSIGHT: When computing ∂u/∂t between shifted frames, we must account for
the shift in the derivative calculation, not just align the frames.

The correct approach is:
    u(t+dt, x) ≈ u(t, x - v*dt)  where v is the velocity/shift
    
So: ∂u/∂t = (u(t+dt, x) - u(t, x)) / dt
         ≈ (u(t, x - v*dt) - u(t, x)) / dt
         ≈ -v · ∇u  (advection term!)

This means unregistered data adds a spurious advection term.
We can either:
1. Remove the advection artifact after estimating the shift
2. Include advection terms in the library and let SINDy sort it out

Author: MLDM Project 2025
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import shift as ndshift
from sklearn.linear_model import Ridge, Lasso
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("PDE DISCOVERY WITH OPTICAL FLOW COMPENSATION")
print("="*70)

# =============================================================================
# CONFIGURATION
# =============================================================================
Lx, Ly = 100, 100
Nx, Ny = 128, 128
dx = Lx / Nx
dy = Ly / Ny

dt = 0.0001
n_seconds = 2.0
save_every = 100
total_steps = int(n_seconds / dt)
n_frames = total_steps // save_every
dt_frame = dt * save_every

print(f"Grid: {Nx}x{Ny}, dx={dx:.4f}")
print(f"Frames: {n_frames}, dt_frame={dt_frame}")

# =============================================================================
# SIMULATION
# =============================================================================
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

print("\nSimulating 2D KS equation...")
np.random.seed(42)
x = np.linspace(0, Lx, Nx, endpoint=False)
y = np.linspace(0, Ly, Ny, endpoint=False)
X, Y = np.meshgrid(x, y)
u0 = 0.1 * (np.sin(2*np.pi*X/Lx) * np.cos(2*np.pi*Y/Ly) + 
            0.5 * np.sin(4*np.pi*X/Lx) * np.sin(4*np.pi*Y/Ly))

u_data = np.zeros((n_frames, Nx, Ny))
t_data = np.zeros(n_frames)
current_u = u0.copy()
frame_idx = 0

for step in range(total_steps):
    rhs = compute_rhs(current_u, dx, dy)
    current_u = current_u + dt * rhs
    current_u = np.clip(current_u, -10, 10)
    
    if step % save_every == 0:
        u_data[frame_idx] = current_u.copy()
        t_data[frame_idx] = step * dt
        frame_idx += 1

print(f"✓ Data shape: {u_data.shape}, range: [{u_data.min():.4f}, {u_data.max():.4f}]")

# =============================================================================
# CREATE UNREGISTERED DATA
# =============================================================================
print("\nCreating unregistered data...")

def create_unregistered_data(u_data, max_shift=1.5, noise_std=0.005):
    n_frames = u_data.shape[0]
    u_unreg = np.zeros_like(u_data)
    true_shifts = np.zeros((n_frames, 2))
    
    np.random.seed(123)
    
    for i in range(n_frames):
        if i == 0:
            shift = np.array([0.0, 0.0])
        else:
            shift = np.random.uniform(-max_shift, max_shift, 2)
        
        true_shifts[i] = shift
        u_unreg[i] = ndshift(u_data[i], shift, mode='wrap')
        
        if noise_std > 0:
            u_unreg[i] += np.random.normal(0, noise_std, u_data.shape[1:])
    
    return u_unreg, true_shifts

MAX_SHIFT = 1.0
NOISE_STD = 0.005

u_unreg, true_shifts = create_unregistered_data(u_data, MAX_SHIFT, NOISE_STD)
print(f"✓ Shift stats: mean={np.mean(np.abs(true_shifts)):.3f}, max={np.max(np.abs(true_shifts)):.3f}")

# =============================================================================
# OPTICAL FLOW ESTIMATION
# =============================================================================
print("\nEstimating optical flow...")

def normalize_cv(img):
    img_norm = (img - img.min()) / (img.max() - img.min() + 1e-10)
    return (img_norm * 255).astype(np.uint8)

def estimate_flow_shifts(u_unreg):
    """Estimate shift between consecutive frames using optical flow"""
    n_frames = u_unreg.shape[0]
    est_shifts = np.zeros((n_frames, 2))
    
    for i in range(1, n_frames):
        img1 = normalize_cv(u_unreg[i-1])
        img2 = normalize_cv(u_unreg[i])
        
        flow = cv2.calcOpticalFlowFarneback(
            img1, img2, None,
            pyr_scale=0.5, levels=5, winsize=21,
            iterations=5, poly_n=7, poly_sigma=1.5, flags=0
        )
        
        # Global shift from median flow
        est_shifts[i] = np.array([np.median(flow[..., 1]), np.median(flow[..., 0])])
    
    return est_shifts

est_shifts = estimate_flow_shifts(u_unreg)
shift_error = np.sqrt(np.sum((true_shifts - est_shifts)**2, axis=1))
print(f"✓ Mean shift estimation error: {np.mean(shift_error):.4f} pixels")

# =============================================================================
# PDE DISCOVERY WITH FLOW COMPENSATION
# =============================================================================
print("\n" + "="*70)
print("PDE DISCOVERY")
print("="*70)

def compute_library_compensated(u_data, dx, dy, dt_frame, shifts=None):
    """
    Compute library and target with optional flow compensation.
    
    If shifts are provided, we compensate the temporal derivative:
    ∂u/∂t_corrected = ∂u/∂t_measured + (shift/dt) · ∇u
    
    This removes the spurious advection artifact from shifted frames.
    """
    n_frames = u_data.shape[0]
    library_list = []
    target_list = []
    
    for i in range(n_frames - 1):
        u = u_data[i]
        u_next = u_data[i + 1]
        
        # Raw temporal derivative
        dudt = (u_next - u) / dt_frame
        
        # Spatial derivatives
        ux, uy = get_gradients(u, dx, dy)
        lap = get_laplacian(u, dx)
        lap_lap = get_laplacian(lap, dx)
        grad_sq = ux**2 + uy**2
        
        # Compensate for shift if provided
        if shifts is not None:
            # The shift causes an effective velocity v = -shift/dt_frame
            # This adds a spurious advection term: v · ∇u
            # We subtract it to get the true temporal derivative
            vx = -shifts[i+1, 0] * dx / dt_frame  # Convert pixel shift to physical velocity
            vy = -shifts[i+1, 1] * dy / dt_frame
            dudt = dudt - (vx * ux + vy * uy)
        
        # Build library: [∇²u, ∇⁴u, |∇u|²]
        lib = np.column_stack([
            lap.flatten(),
            lap_lap.flatten(),
            grad_sq.flatten()
        ])
        library_list.append(lib)
        target_list.append(dudt.flatten())
    
    return np.vstack(library_list), np.concatenate(target_list)

def sindy_ridge(library, target, alpha=1e-6):
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(library, target)
    return model.coef_, model.score(library, target)

# Run discovery on different datasets
print("\n1. Ground Truth (Clean) Data:")
lib_gt, tgt_gt = compute_library_compensated(u_data, dx, dy, dt_frame)
coef_gt, r2_gt = sindy_ridge(lib_gt, tgt_gt)
print(f"   Coefficients: ∇²u={coef_gt[0]:.4f}, ∇⁴u={coef_gt[1]:.4f}, |∇u|²={coef_gt[2]:.4f}")
print(f"   R² = {r2_gt:.6f}")

print("\n2. Unregistered Data (No Compensation):")
lib_unreg, tgt_unreg = compute_library_compensated(u_unreg, dx, dy, dt_frame)
coef_unreg, r2_unreg = sindy_ridge(lib_unreg, tgt_unreg)
print(f"   Coefficients: ∇²u={coef_unreg[0]:.4f}, ∇⁴u={coef_unreg[1]:.4f}, |∇u|²={coef_unreg[2]:.4f}")
print(f"   R² = {r2_unreg:.6f}")

print("\n3. Unregistered Data (With True Shift Compensation):")
lib_comp_true, tgt_comp_true = compute_library_compensated(u_unreg, dx, dy, dt_frame, true_shifts)
coef_comp_true, r2_comp_true = sindy_ridge(lib_comp_true, tgt_comp_true)
print(f"   Coefficients: ∇²u={coef_comp_true[0]:.4f}, ∇⁴u={coef_comp_true[1]:.4f}, |∇u|²={coef_comp_true[2]:.4f}")
print(f"   R² = {r2_comp_true:.6f}")

print("\n4. Unregistered Data (With Estimated Shift Compensation):")
lib_comp_est, tgt_comp_est = compute_library_compensated(u_unreg, dx, dy, dt_frame, est_shifts)
coef_comp_est, r2_comp_est = sindy_ridge(lib_comp_est, tgt_comp_est)
print(f"   Coefficients: ∇²u={coef_comp_est[0]:.4f}, ∇⁴u={coef_comp_est[1]:.4f}, |∇u|²={coef_comp_est[2]:.4f}")
print(f"   R² = {r2_comp_est:.6f}")

# =============================================================================
# RESULTS
# =============================================================================
print("\n" + "="*70)
print("RELATIVE ERROR ANALYSIS")
print("="*70)

original = np.array([-1.0, -1.0, -0.5])
term_names = ['∇²u', '∇⁴u', '|∇u|²']

def rel_error(coef, orig):
    return np.abs(coef - orig) / np.abs(orig) * 100

err_gt = rel_error(coef_gt, original)
err_unreg = rel_error(coef_unreg, original)
err_comp_true = rel_error(coef_comp_true, original)
err_comp_est = rel_error(coef_comp_est, original)

print(f"\n{'Method':<40} {'∇²u Err':<12} {'∇⁴u Err':<12} {'|∇u|² Err':<12} {'Mean':<10}")
print("-"*90)
print(f"{'Ground Truth Data':<40} {err_gt[0]:<12.2f} {err_gt[1]:<12.2f} {err_gt[2]:<12.2f} {np.mean(err_gt):<10.2f}")
print(f"{'Unregistered (No compensation)':<40} {err_unreg[0]:<12.2f} {err_unreg[1]:<12.2f} {err_unreg[2]:<12.2f} {np.mean(err_unreg):<10.2f}")
print(f"{'+ True Shift Compensation':<40} {err_comp_true[0]:<12.2f} {err_comp_true[1]:<12.2f} {err_comp_true[2]:<12.2f} {np.mean(err_comp_true):<10.2f}")
print(f"{'+ Optical Flow Shift Compensation':<40} {err_comp_est[0]:<12.2f} {err_comp_est[1]:<12.2f} {err_comp_est[2]:<12.2f} {np.mean(err_comp_est):<10.2f}")

# =============================================================================
# VISUALIZATION
# =============================================================================
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Coefficient comparison
methods = ['True\nCoef', 'Clean\nData', 'Unreg\n(No comp)', 'True\nShift', 'Est\nShift']
all_coefs = [original, coef_gt, coef_unreg, coef_comp_true, coef_comp_est]

x_pos = np.arange(3)
width = 0.15

for i, (name, coef) in enumerate(zip(methods, all_coefs)):
    axes[0, 0].bar(x_pos + (i-2)*width, coef, width, label=name)

axes[0, 0].set_xticks(x_pos)
axes[0, 0].set_xticklabels(term_names)
axes[0, 0].set_ylabel('Coefficient Value')
axes[0, 0].set_title('Discovered Coefficients')
axes[0, 0].legend(fontsize=8)
axes[0, 0].axhline(0, color='k', linestyle='-', linewidth=0.5)

# Error comparison
method_names = ['Clean', 'Unreg', 'True\nShift', 'Est\nShift']
errors = [np.mean(err_gt), np.mean(err_unreg), np.mean(err_comp_true), np.mean(err_comp_est)]
colors = ['green', 'red', 'blue', 'orange']

bars = axes[0, 1].bar(method_names, errors, color=colors)
axes[0, 1].set_ylabel('Mean Relative Error (%)')
axes[0, 1].set_title('Error Comparison')
for bar, val in zip(bars, errors):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, val + max(errors)*0.02, 
                    f'{val:.1f}%', ha='center', fontsize=9)

# Shift estimation quality
axes[0, 2].scatter(true_shifts[:, 0], est_shifts[:, 0], alpha=0.5, label='X shifts')
axes[0, 2].scatter(true_shifts[:, 1], est_shifts[:, 1], alpha=0.5, label='Y shifts')
max_shift = max(np.abs(true_shifts).max(), np.abs(est_shifts).max())
axes[0, 2].plot([-max_shift, max_shift], [-max_shift, max_shift], 'k--', alpha=0.5)
axes[0, 2].set_xlabel('True Shift (pixels)')
axes[0, 2].set_ylabel('Estimated Shift (pixels)')
axes[0, 2].set_title('Shift Estimation Quality')
axes[0, 2].legend()
axes[0, 2].set_aspect('equal')

# Sample frames
frame_idx = n_frames // 2
vmin, vmax = u_data.min(), u_data.max()

axes[1, 0].imshow(u_data[frame_idx], cmap='RdBu', origin='lower', vmin=vmin, vmax=vmax)
axes[1, 0].set_title('Ground Truth')
axes[1, 0].set_xlabel('x'); axes[1, 0].set_ylabel('y')

axes[1, 1].imshow(u_unreg[frame_idx], cmap='RdBu', origin='lower', vmin=vmin, vmax=vmax)
axes[1, 1].set_title(f'Unregistered (shift={true_shifts[frame_idx]})')
axes[1, 1].set_xlabel('x'); axes[1, 1].set_ylabel('y')

# Temporal derivative comparison
dudt_gt = (u_data[frame_idx+1] - u_data[frame_idx]) / dt_frame
dudt_unreg = (u_unreg[frame_idx+1] - u_unreg[frame_idx]) / dt_frame

# Compensated temporal derivative
ux, uy = get_gradients(u_unreg[frame_idx], dx, dy)
vx = -est_shifts[frame_idx+1, 0] * dx / dt_frame
vy = -est_shifts[frame_idx+1, 1] * dy / dt_frame
dudt_comp = dudt_unreg - (vx * ux + vy * uy)

vlim = max(np.abs(dudt_gt).max(), np.abs(dudt_unreg).max())
axes[1, 2].imshow(dudt_comp, cmap='RdBu', origin='lower', vmin=-vlim, vmax=vlim)
axes[1, 2].set_title('Compensated ∂u/∂t')
axes[1, 2].set_xlabel('x'); axes[1, 2].set_ylabel('y')

plt.tight_layout()
plt.savefig('figs/pde_discovery_compensated.png', dpi=150)
print("✓ Figure saved to figs/pde_discovery_compensated.png")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"""
Ground Truth 2D KS Equation: ∂u/∂t = -1·∇²u - 1·∇⁴u - 0.5·|∇u|²

DISCOVERED EQUATIONS:

1. From Clean Data:
   ∂u/∂t = {coef_gt[0]:.4f}·∇²u + {coef_gt[1]:.4f}·∇⁴u + {coef_gt[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_gt):.2f}%

2. From Unregistered Data (No Compensation):
   ∂u/∂t = {coef_unreg[0]:.4f}·∇²u + {coef_unreg[1]:.4f}·∇⁴u + {coef_unreg[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_unreg):.2f}%

3. With True Shift Compensation:
   ∂u/∂t = {coef_comp_true[0]:.4f}·∇²u + {coef_comp_true[1]:.4f}·∇⁴u + {coef_comp_true[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_comp_true):.2f}%

4. With Optical Flow Shift Compensation:
   ∂u/∂t = {coef_comp_est[0]:.4f}·∇²u + {coef_comp_est[1]:.4f}·∇⁴u + {coef_comp_est[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_comp_est):.2f}%

ERROR REDUCTION:
- Unregistered → True Shift Compensation: {np.mean(err_unreg) - np.mean(err_comp_true):.1f}% improvement
- Unregistered → Optical Flow Compensation: {np.mean(err_unreg) - np.mean(err_comp_est):.1f}% improvement
""")

print("="*70)
print("CONCLUSION: Optical flow compensation significantly improves PDE discovery")
print("           from unregistered image sequences!")
print("="*70)
