"""
=============================================================================
PDE Discovery from Unregistered 2D Images - CORRECT APPROACH
=============================================================================

The key insight: When images are shifted between frames, we need to:
1. Estimate the shift between consecutive frames using optical flow
2. Align frame N+1 to frame N before computing temporal derivative
3. Then compute spatial derivatives and run SINDy

This is different from cumulative registration - we align pairs of frames
for the temporal derivative calculation.

Author: MLDM Project 2025
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import shift as ndshift
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("PDE DISCOVERY WITH PAIRWISE FRAME ALIGNMENT")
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
current_u = u0.copy()
frame_idx = 0

for step in range(total_steps):
    rhs = compute_rhs(current_u, dx, dy)
    current_u = current_u + dt * rhs
    current_u = np.clip(current_u, -10, 10)
    
    if step % save_every == 0:
        u_data[frame_idx] = current_u.copy()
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
# OPTICAL FLOW ESTIMATION AND PAIRWISE ALIGNMENT
# =============================================================================
print("\nEstimating pairwise optical flow...")

def normalize_cv(img):
    img_norm = (img - img.min()) / (img.max() - img.min() + 1e-10)
    return (img_norm * 255).astype(np.uint8)

def estimate_shift_between_frames(img1, img2):
    """Estimate shift to align img2 to img1"""
    i1 = normalize_cv(img1)
    i2 = normalize_cv(img2)
    
    flow = cv2.calcOpticalFlowFarneback(
        i1, i2, None,
        pyr_scale=0.5, levels=5, winsize=21,
        iterations=5, poly_n=7, poly_sigma=1.5, flags=0
    )
    
    return np.array([np.median(flow[..., 1]), np.median(flow[..., 0])])

# Estimate pairwise shifts (shift from frame i to frame i+1)
pairwise_shifts = np.zeros((n_frames-1, 2))
for i in range(n_frames - 1):
    pairwise_shifts[i] = estimate_shift_between_frames(u_unreg[i], u_unreg[i+1])

# True pairwise shifts for comparison
true_pairwise = true_shifts[1:] - true_shifts[:-1]

print(f"✓ Pairwise shift estimation complete")
print(f"  Mean estimation error: {np.mean(np.abs(pairwise_shifts - true_pairwise)):.4f} pixels")

# =============================================================================
# PDE DISCOVERY WITH PAIRWISE ALIGNMENT
# =============================================================================
print("\n" + "="*70)
print("PDE DISCOVERY")
print("="*70)

def compute_library_with_alignment(u_data, dx, dy, dt_frame, pairwise_shifts=None):
    """
    Compute library and target with optional pairwise alignment.
    
    If pairwise_shifts are provided, align u_data[i+1] to u_data[i] before
    computing the temporal derivative.
    """
    n_frames = u_data.shape[0]
    library_list = []
    target_list = []
    
    for i in range(n_frames - 1):
        u = u_data[i]
        u_next = u_data[i + 1]
        
        # Align next frame to current frame if shifts provided
        if pairwise_shifts is not None:
            # Shift u_next to align with u
            u_next_aligned = ndshift(u_next, -pairwise_shifts[i], mode='wrap')
        else:
            u_next_aligned = u_next
        
        # Temporal derivative (now with aligned frames)
        dudt = (u_next_aligned - u) / dt_frame
        
        # Spatial derivatives on current frame
        ux, uy = get_gradients(u, dx, dy)
        lap = get_laplacian(u, dx)
        lap_lap = get_laplacian(lap, dx)
        grad_sq = ux**2 + uy**2
        
        # Build library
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

# Run discovery
print("\n1. Ground Truth (Clean) Data:")
lib_gt, tgt_gt = compute_library_with_alignment(u_data, dx, dy, dt_frame)
coef_gt, r2_gt = sindy_ridge(lib_gt, tgt_gt)
print(f"   Coefficients: ∇²u={coef_gt[0]:.4f}, ∇⁴u={coef_gt[1]:.4f}, |∇u|²={coef_gt[2]:.4f}")
print(f"   R² = {r2_gt:.6f}")

print("\n2. Unregistered Data (No Alignment):")
lib_unreg, tgt_unreg = compute_library_with_alignment(u_unreg, dx, dy, dt_frame)
coef_unreg, r2_unreg = sindy_ridge(lib_unreg, tgt_unreg)
print(f"   Coefficients: ∇²u={coef_unreg[0]:.4f}, ∇⁴u={coef_unreg[1]:.4f}, |∇u|²={coef_unreg[2]:.4f}")
print(f"   R² = {r2_unreg:.6f}")

print("\n3. Unregistered + True Pairwise Alignment:")
lib_true, tgt_true = compute_library_with_alignment(u_unreg, dx, dy, dt_frame, true_pairwise)
coef_true, r2_true = sindy_ridge(lib_true, tgt_true)
print(f"   Coefficients: ∇²u={coef_true[0]:.4f}, ∇⁴u={coef_true[1]:.4f}, |∇u|²={coef_true[2]:.4f}")
print(f"   R² = {r2_true:.6f}")

print("\n4. Unregistered + Optical Flow Alignment:")
lib_flow, tgt_flow = compute_library_with_alignment(u_unreg, dx, dy, dt_frame, pairwise_shifts)
coef_flow, r2_flow = sindy_ridge(lib_flow, tgt_flow)
print(f"   Coefficients: ∇²u={coef_flow[0]:.4f}, ∇⁴u={coef_flow[1]:.4f}, |∇u|²={coef_flow[2]:.4f}")
print(f"   R² = {r2_flow:.6f}")

# =============================================================================
# RESULTS
# =============================================================================
print("\n" + "="*70)
print("RESULTS")
print("="*70)

original = np.array([-1.0, -1.0, -0.5])
term_names = ['∇²u', '∇⁴u', '|∇u|²']

def rel_error(coef, orig):
    return np.abs(coef - orig) / np.abs(orig) * 100

err_gt = rel_error(coef_gt, original)
err_unreg = rel_error(coef_unreg, original)
err_true = rel_error(coef_true, original)
err_flow = rel_error(coef_flow, original)

print(f"\n{'Method':<40} {'∇²u':<10} {'∇⁴u':<10} {'|∇u|²':<10} {'Mean Err':<10} {'R²':<10}")
print("-"*95)
print(f"{'Original':<40} {-1.0:<10.4f} {-1.0:<10.4f} {-0.5:<10.4f} {'---':<10} {'---':<10}")
print(f"{'Ground Truth Data':<40} {coef_gt[0]:<10.4f} {coef_gt[1]:<10.4f} {coef_gt[2]:<10.4f} {np.mean(err_gt):<10.2f} {r2_gt:<10.4f}")
print(f"{'Unregistered (No Alignment)':<40} {coef_unreg[0]:<10.4f} {coef_unreg[1]:<10.4f} {coef_unreg[2]:<10.4f} {np.mean(err_unreg):<10.2f} {r2_unreg:<10.4f}")
print(f"{'+ True Pairwise Alignment':<40} {coef_true[0]:<10.4f} {coef_true[1]:<10.4f} {coef_true[2]:<10.4f} {np.mean(err_true):<10.2f} {r2_true:<10.4f}")
print(f"{'+ Optical Flow Alignment':<40} {coef_flow[0]:<10.4f} {coef_flow[1]:<10.4f} {coef_flow[2]:<10.4f} {np.mean(err_flow):<10.2f} {r2_flow:<10.4f}")

# =============================================================================
# VISUALIZATION
# =============================================================================
print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Coefficient bar chart
methods = ['True', 'Clean', 'Unreg', 'True\nAlign', 'Flow\nAlign']
all_coefs = [original, coef_gt, coef_unreg, coef_true, coef_flow]
x_pos = np.arange(3)
width = 0.15

colors = ['black', 'green', 'red', 'blue', 'orange']
for i, (name, coef, color) in enumerate(zip(methods, all_coefs, colors)):
    axes[0, 0].bar(x_pos + (i-2)*width, coef, width, label=name, color=color, alpha=0.8)

axes[0, 0].set_xticks(x_pos)
axes[0, 0].set_xticklabels(term_names)
axes[0, 0].set_ylabel('Coefficient')
axes[0, 0].set_title('Discovered Coefficients')
axes[0, 0].legend(fontsize=8, ncol=2)
axes[0, 0].axhline(0, color='k', linestyle='-', linewidth=0.5)

# Error bar chart
method_labels = ['Clean', 'Unreg', 'True\nAlign', 'Flow\nAlign']
mean_errors = [np.mean(err_gt), np.mean(err_unreg), np.mean(err_true), np.mean(err_flow)]
bar_colors = ['green', 'red', 'blue', 'orange']

bars = axes[0, 1].bar(method_labels, mean_errors, color=bar_colors, alpha=0.8)
axes[0, 1].set_ylabel('Mean Relative Error (%)')
axes[0, 1].set_title('PDE Discovery Error')
for bar, val in zip(bars, mean_errors):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2, val + max(mean_errors)*0.02, 
                    f'{val:.1f}%', ha='center', fontsize=9)

# Shift estimation
axes[0, 2].scatter(true_pairwise[:, 0], pairwise_shifts[:, 0], alpha=0.5, label='X')
axes[0, 2].scatter(true_pairwise[:, 1], pairwise_shifts[:, 1], alpha=0.5, label='Y')
lim = max(np.abs(true_pairwise).max(), np.abs(pairwise_shifts).max()) * 1.1
axes[0, 2].plot([-lim, lim], [-lim, lim], 'k--', alpha=0.5)
axes[0, 2].set_xlabel('True Pairwise Shift (pixels)')
axes[0, 2].set_ylabel('Estimated Shift (pixels)')
axes[0, 2].set_title('Shift Estimation Quality')
axes[0, 2].legend()
axes[0, 2].set_xlim(-lim, lim)
axes[0, 2].set_ylim(-lim, lim)
axes[0, 2].set_aspect('equal')

# Sample frames and derivatives
frame_idx = n_frames // 2
vmin, vmax = u_data.min(), u_data.max()

axes[1, 0].imshow(u_data[frame_idx], cmap='RdBu', origin='lower', vmin=vmin, vmax=vmax)
axes[1, 0].set_title(f'Ground Truth (frame {frame_idx})')
axes[1, 0].set_xlabel('x'); axes[1, 0].set_ylabel('y')

# Temporal derivatives
dudt_gt = (u_data[frame_idx+1] - u_data[frame_idx]) / dt_frame
dudt_unreg = (u_unreg[frame_idx+1] - u_unreg[frame_idx]) / dt_frame
u_next_aligned = ndshift(u_unreg[frame_idx+1], -pairwise_shifts[frame_idx], mode='wrap')
dudt_aligned = (u_next_aligned - u_unreg[frame_idx]) / dt_frame

vlim = max(np.abs(dudt_gt).max(), np.abs(dudt_unreg).max())

axes[1, 1].imshow(dudt_unreg, cmap='RdBu', origin='lower', vmin=-vlim, vmax=vlim)
axes[1, 1].set_title('∂u/∂t (Unregistered)')
axes[1, 1].set_xlabel('x'); axes[1, 1].set_ylabel('y')

axes[1, 2].imshow(dudt_aligned, cmap='RdBu', origin='lower', vmin=-vlim, vmax=vlim)
axes[1, 2].set_title('∂u/∂t (Flow Aligned)')
axes[1, 2].set_xlabel('x'); axes[1, 2].set_ylabel('y')

plt.tight_layout()
plt.savefig('figs/pde_discovery_pairwise.png', dpi=150)
print("✓ Figure saved to figs/pde_discovery_pairwise.png")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "="*70)
print("FINAL SUMMARY")
print("="*70)
print(f"""
Ground Truth 2D KS Equation: ∂u/∂t = -1·∇²u - 1·∇⁴u - 0.5·|∇u|²

DISCOVERED COEFFICIENTS:

1. From Clean Data (Baseline):
   ∂u/∂t = {coef_gt[0]:.4f}·∇²u + {coef_gt[1]:.4f}·∇⁴u + {coef_gt[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_gt):.2f}%

2. From Unregistered Data:
   ∂u/∂t = {coef_unreg[0]:.4f}·∇²u + {coef_unreg[1]:.4f}·∇⁴u + {coef_unreg[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_unreg):.2f}%

3. With True Shift Alignment:
   ∂u/∂t = {coef_true[0]:.4f}·∇²u + {coef_true[1]:.4f}·∇⁴u + {coef_true[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_true):.2f}%

4. With Optical Flow Alignment:
   ∂u/∂t = {coef_flow[0]:.4f}·∇²u + {coef_flow[1]:.4f}·∇⁴u + {coef_flow[2]:.4f}·|∇u|²
   Mean Error: {np.mean(err_flow):.2f}%

KEY RESULTS:
- Error reduction with True Alignment: {np.mean(err_unreg) - np.mean(err_true):.1f}% 
- Error reduction with Flow Alignment: {np.mean(err_unreg) - np.mean(err_flow):.1f}%
- Flow alignment achieves {100 - 100*np.mean(err_flow)/np.mean(err_unreg):.1f}% of possible improvement
""")

print("="*70)
print("CONCLUSION")
print("="*70)
if np.mean(err_flow) < np.mean(err_unreg):
    print("✓ Optical flow alignment IMPROVES PDE discovery from unregistered data!")
    print(f"  Error reduced from {np.mean(err_unreg):.1f}% to {np.mean(err_flow):.1f}%")
else:
    print("✗ Optical flow alignment did not improve results in this case.")
    print("  This may be due to:")
    print("  - Shift estimation errors")
    print("  - The dynamics being too slow to distinguish from noise")
print("="*70)
