#!/usr/bin/env python3
"""
pde_generator_v2.py - Synthetic PDE Data Generator for Stage-3 Validation

Generates synthetic image sequences from known PDEs with:
- Configurable grid, time stepping, and coefficients
- Optional observation noise, blur, and misregistration
- Exports frames (TIF/PNG), raw arrays, and metadata for downstream benchmarking

Usage:
    python pde_generator_v2.py --out_dir synthetic_data/case_001 \
        --steps 100 --dt 0.01 --Nx 128 --Ny 128 \
        --coeffs uxx=0.1 uyy=0.1 u=-0.01 u2=0.05
"""

import argparse
import json
import os
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift as scipy_shift

# Optional imports for frame saving
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


# ============================================================
# Finite Difference Operators (periodic boundary via np.roll)
# ============================================================

def d_x(f, dx):
    """First derivative in x (central difference).
    Note: axis=1 corresponds to x (columns) in image convention.
    """
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dx)

def d_y(f, dy):
    """First derivative in y (central difference).
    Note: axis=0 corresponds to y (rows) in image convention.
    """
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2 * dy)

def d_xx(f, dx):
    """Second derivative in x."""
    return (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dx**2

def d_yy(f, dy):
    """Second derivative in y."""
    return (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dy**2

def d_xy(f, dx, dy):
    """Mixed second derivative."""
    return (np.roll(np.roll(f, -1, axis=1), -1, axis=0)
            - np.roll(np.roll(f, -1, axis=1), 1, axis=0)
            - np.roll(np.roll(f, 1, axis=1), -1, axis=0)
            + np.roll(np.roll(f, 1, axis=1), 1, axis=0)) / (4 * dx * dy)

def d_xxx(f, dx):
    """Third derivative in x."""
    return (np.roll(f, -2, axis=1) - 2 * np.roll(f, -1, axis=1)
            + 2 * np.roll(f, 1, axis=1) - np.roll(f, 2, axis=1)) / (2 * dx**3)

def d_yyy(f, dy):
    """Third derivative in y."""
    return (np.roll(f, -2, axis=0) - 2 * np.roll(f, -1, axis=0)
            + 2 * np.roll(f, 1, axis=0) - np.roll(f, 2, axis=0)) / (2 * dy**3)

def d_xxy(f, dx, dy):
    """Third derivative: d²/dx² d/dy."""
    return d_xx(d_y(f, dy), dx)

def d_xyy(f, dx, dy):
    """Third derivative: d/dx d²/dy²."""
    return d_x(d_yy(f, dy), dx)

def d_xxxx(f, dx):
    """Fourth derivative in x (biharmonic component)."""
    return (np.roll(f, -2, axis=1) - 4 * np.roll(f, -1, axis=1)
            + 6 * f - 4 * np.roll(f, 1, axis=1) + np.roll(f, 2, axis=1)) / dx**4

def d_yyyy(f, dy):
    """Fourth derivative in y (biharmonic component)."""
    return (np.roll(f, -2, axis=0) - 4 * np.roll(f, -1, axis=0)
            + 6 * f - 4 * np.roll(f, 1, axis=0) + np.roll(f, 2, axis=0)) / dy**4

def d_xxxy(f, dx, dy):
    return d_xxx(d_y(f, dy), dx)

def d_xxyy(f, dx, dy):
    return d_xx(d_yy(f, dy), dx)

def d_xyyy(f, dx, dy):
    return d_x(d_yyy(f, dy), dx)


# ============================================================
# PDE Right-Hand Side Builder
# ============================================================

def compute_rhs(u, coef, dx, dy):
    """
    Compute RHS of PDE: u_t = RHS(u, u_x, u_y, u_xx, ...)
    
    Supported terms:
      Linear: const, u, ux, uy, uxx, uyy, uxy, uxxx, uyyy, ...
      Nonlinear: u2 (u²), u3 (u³), u_ux (u·u_x), u_uy (u·u_y), u_uxx, u_uyy, ...
    """
    rhs = np.zeros_like(u)
    
    # Precompute derivatives as needed
    derivs = {}
    
    def get_deriv(name):
        if name not in derivs:
            if name == 'ux':
                derivs[name] = d_x(u, dx)
            elif name == 'uy':
                derivs[name] = d_y(u, dy)
            elif name == 'uxx':
                derivs[name] = d_xx(u, dx)
            elif name == 'uyy':
                derivs[name] = d_yy(u, dy)
            elif name == 'uxy':
                derivs[name] = d_xy(u, dx, dy)
            elif name == 'uxxx':
                derivs[name] = d_xxx(u, dx)
            elif name == 'uyyy':
                derivs[name] = d_yyy(u, dy)
            elif name == 'uxxy':
                derivs[name] = d_xxy(u, dx, dy)
            elif name == 'uxyy':
                derivs[name] = d_xyy(u, dx, dy)
            elif name == 'uxxxx':
                derivs[name] = d_xxxx(u, dx)
            elif name == 'uyyyy':
                derivs[name] = d_yyyy(u, dy)
            elif name == 'uxxxy':
                derivs[name] = d_xxxy(u, dx, dy)
            elif name == 'uxxyy':
                derivs[name] = d_xxyy(u, dx, dy)
            elif name == 'uxyyy':
                derivs[name] = d_xyyy(u, dx, dy)
        return derivs.get(name)
    
    for term, c in coef.items():
        if c == 0:
            continue
        
        if term == 'const':
            rhs += c
        elif term == 'u':
            rhs += c * u
        elif term == 'u2':
            rhs += c * u * u
        elif term == 'u3':
            rhs += c * u * u * u
        elif term in ['ux', 'uy', 'uxx', 'uyy', 'uxy', 'uxxx', 'uyyy',
                      'uxxy', 'uxyy', 'uxxxx', 'uyyyy', 'uxxxy', 'uxxyy', 'uxyyy']:
            rhs += c * get_deriv(term)
        elif term.startswith('u_'):
            # Nonlinear terms: u_ux = u * u_x, etc.
            deriv_name = term[2:]  # remove "u_"
            d = get_deriv(deriv_name)
            if d is not None:
                rhs += c * u * d
        elif term == 'u2_ux':
            rhs += c * u * u * get_deriv('ux')
        elif term == 'u2_uy':
            rhs += c * u * u * get_deriv('uy')
    
    return rhs


# ============================================================
# Initial Condition Generators
# ============================================================

def initial_condition_random(Nx, Ny, seed=None, amplitude=0.1):
    """Random uniform initial condition."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-amplitude, amplitude, (Nx, Ny))


def initial_condition_gaussian_blobs(Nx, Ny, Lx, Ly, seed=None, n_blobs=3, sigma_range=(5, 15)):
    """Superposition of Gaussian blobs."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    u = np.zeros((Nx, Ny))
    for _ in range(n_blobs):
        x0 = rng.uniform(0.2 * Lx, 0.8 * Lx)
        y0 = rng.uniform(0.2 * Ly, 0.8 * Ly)
        sigma = rng.uniform(*sigma_range)
        amp = rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
        u += amp * np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))
    
    return u


def initial_condition_sinusoidal(Nx, Ny, Lx, Ly, seed=None, n_modes=3):
    """Superposition of sinusoidal modes."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, Lx, Nx)
    y = np.linspace(0, Ly, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    u = np.zeros((Nx, Ny))
    for _ in range(n_modes):
        kx = rng.integers(1, 5)
        ky = rng.integers(1, 5)
        amp = rng.uniform(0.2, 0.5)
        phase = rng.uniform(0, 2 * np.pi)
        u += amp * np.sin(2 * np.pi * kx * X / Lx + 2 * np.pi * ky * Y / Ly + phase)
    
    return u


# ============================================================
# Stability Estimation
# ============================================================

def estimate_stability(coef, dx, dy, dt):
    """
    Estimate stability conditions for explicit Euler.
    Returns warnings if timestep may be too large.
    """
    warnings_list = []
    
    # Diffusion stability: dt < dx² / (2 * D) in 1D, stricter in 2D
    D_x = abs(coef.get('uxx', 0))
    D_y = abs(coef.get('uyy', 0))
    
    if D_x > 0:
        dt_max_diff_x = 0.25 * dx**2 / D_x  # conservative for 2D
        if dt > dt_max_diff_x:
            warnings_list.append(f"dt={dt} may be unstable for uxx={D_x}; suggest dt < {dt_max_diff_x:.4e}")
    
    if D_y > 0:
        dt_max_diff_y = 0.25 * dy**2 / D_y
        if dt > dt_max_diff_y:
            warnings_list.append(f"dt={dt} may be unstable for uyy={D_y}; suggest dt < {dt_max_diff_y:.4e}")
    
    # Fourth-order (biharmonic) stability: dt < dx⁴ / K
    K_x = abs(coef.get('uxxxx', 0))
    K_y = abs(coef.get('uyyyy', 0))
    
    if K_x > 0:
        dt_max_bih_x = 0.1 * dx**4 / K_x
        if dt > dt_max_bih_x:
            warnings_list.append(f"dt={dt} may be unstable for uxxxx={K_x}; suggest dt < {dt_max_bih_x:.4e}")
    
    if K_y > 0:
        dt_max_bih_y = 0.1 * dy**4 / K_y
        if dt > dt_max_bih_y:
            warnings_list.append(f"dt={dt} may be unstable for uyyyy={K_y}; suggest dt < {dt_max_bih_y:.4e}")
    
    # Advection (CFL): dt < dx / |c|
    c_x = abs(coef.get('ux', 0))
    c_y = abs(coef.get('uy', 0))
    
    if c_x > 0:
        dt_max_cfl_x = dx / c_x
        if dt > dt_max_cfl_x:
            warnings_list.append(f"dt={dt} may violate CFL for ux={c_x}; suggest dt < {dt_max_cfl_x:.4e}")
    
    if c_y > 0:
        dt_max_cfl_y = dy / c_y
        if dt > dt_max_cfl_y:
            warnings_list.append(f"dt={dt} may violate CFL for uy={c_y}; suggest dt < {dt_max_cfl_y:.4e}")
    
    return warnings_list


# ============================================================
# Observation Transformations (Noise, Blur, Warp)
# ============================================================

def apply_gaussian_blur(frame, sigma):
    """Apply Gaussian blur to a single frame."""
    if sigma <= 0:
        return frame
    return gaussian_filter(frame, sigma=sigma)


def apply_gaussian_noise(frame, sigma, rng):
    """Add Gaussian noise to a single frame."""
    if sigma <= 0:
        return frame
    noise = rng.normal(0, sigma, frame.shape)
    return frame + noise


def apply_translation_warp(frame, shift_x, shift_y, mode='cv2'):
    """
    Apply subpixel translation to a frame.
    shift_x, shift_y: translation in pixels (can be fractional)
    """
    if shift_x == 0 and shift_y == 0:
        return frame
    
    if mode == 'cv2' and HAS_CV2:
        h, w = frame.shape
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        # Use BORDER_WRAP for periodic boundary
        warped = cv2.warpAffine(frame.astype(np.float32), M, (w, h),
                                borderMode=cv2.BORDER_WRAP)
        return warped
    else:
        # Fallback to scipy
        return scipy_shift(frame, (shift_y, shift_x), mode='wrap')


def normalize_frame(frame, method='minmax'):
    """
    Normalize frame to [0, 1] range.
    method: 'minmax' or 'percentile'
    """
    if method == 'minmax':
        fmin, fmax = frame.min(), frame.max()
        if fmax - fmin > 1e-10:
            return (frame - fmin) / (fmax - fmin)
        return frame - fmin
    elif method == 'percentile':
        p_low, p_high = np.percentile(frame, [1, 99])
        frame_clipped = np.clip(frame, p_low, p_high)
        return (frame_clipped - p_low) / (p_high - p_low + 1e-10)
    return frame


# ============================================================
# Frame Export
# ============================================================

def save_frame_as_image(frame, path, format='tif', normalize=True, dtype='uint8'):
    """
    Save a single frame as an image file.
    """
    if normalize:
        frame_norm = normalize_frame(frame, method='minmax')
    else:
        frame_norm = np.clip(frame, 0, 1)
    
    if dtype == 'uint8':
        frame_out = (frame_norm * 255).astype(np.uint8)
    elif dtype == 'uint16':
        frame_out = (frame_norm * 65535).astype(np.uint16)
    else:
        frame_out = frame_norm.astype(np.float32)
    
    if HAS_PIL:
        img = Image.fromarray(frame_out)
        img.save(path)
    elif HAS_IMAGEIO:
        imageio.imwrite(path, frame_out)
    else:
        # Fallback: save as npy
        np.save(path.replace(f'.{format}', '.npy'), frame_out)
        warnings.warn(f"PIL/imageio not available, saved as .npy instead of .{format}")


def save_gif(u_traj, path, fps=10, skip_step=1, normalize=True):
    """
    Save trajectory as animated GIF.
    """
    if not HAS_IMAGEIO:
        warnings.warn("imageio not available, skipping GIF export")
        return False
    
    frames = []
    for i in range(0, len(u_traj), skip_step):
        frame = u_traj[i]
        if normalize:
            frame = normalize_frame(frame, method='minmax')
        frame_uint8 = (frame * 255).astype(np.uint8)
        frames.append(frame_uint8)
    
    imageio.mimsave(path, frames, fps=fps)
    return True


# ============================================================
# Main Simulation
# ============================================================

def run_simulation(args, coef):
    """
    Run PDE simulation and save outputs.
    """
    # Grid setup
    Nx, Ny = args.Nx, args.Ny
    Lx, Ly = args.Lx, args.Ly
    dx = Lx / (Nx - 1) if Nx > 1 else Lx
    dy = Ly / (Ny - 1) if Ny > 1 else Ly
    dt = args.dt
    steps = args.steps
    
    # Stability check
    stability_warnings = estimate_stability(coef, dx, dy, dt)
    for w in stability_warnings:
        print(f"⚠️  STABILITY WARNING: {w}")
    
    # Output directory
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / 'frames'
    frames_dir.mkdir(exist_ok=True)
    
    # Initial condition
    rng = np.random.default_rng(args.seed)
    if args.ic_type == 'random':
        u = initial_condition_random(Nx, Ny, seed=args.seed, amplitude=args.ic_amplitude)
    elif args.ic_type == 'gaussian':
        u = initial_condition_gaussian_blobs(Nx, Ny, Lx, Ly, seed=args.seed)
    elif args.ic_type == 'sinusoidal':
        u = initial_condition_sinusoidal(Nx, Ny, Lx, Ly, seed=args.seed)
    else:
        u = initial_condition_random(Nx, Ny, seed=args.seed, amplitude=args.ic_amplitude)
    
    # Subsample factor for saving
    subsample = args.subsample_frames if args.subsample_frames > 0 else 1
    n_frames_saved = (steps + subsample - 1) // subsample
    
    # Pre-allocate trajectory storage
    u_traj = np.zeros((n_frames_saved, Nx, Ny), dtype=np.float32)
    u_traj[0] = u.copy()
    
    # Warp parameters for misregistration
    warp_mode = args.warp_mode
    shift_x_per_frame = args.shift_per_frame_x
    shift_y_per_frame = args.shift_per_frame_y
    cumulative_shift_x = 0.0
    cumulative_shift_y = 0.0
    
    # Ground truth velocities (for translation warp)
    gt_velocity_x = shift_x_per_frame if warp_mode == 'translate' else 0.0
    gt_velocity_y = shift_y_per_frame if warp_mode == 'translate' else 0.0
    
    # Time stepping
    print(f"Running simulation: {steps} steps, dt={dt}, grid={Nx}x{Ny}")
    save_idx = 1
    blowup_detected = False
    
    for step in range(1, steps):
        # Compute RHS and advance
        rhs = compute_rhs(u, coef, dx, dy)
        u = u + dt * rhs
        
        # Check for blowup
        if np.isnan(u).any() or np.abs(u).max() > args.blowup_threshold:
            print(f"⚠️  BLOWUP detected at step {step}! Max |u| = {np.abs(u).max():.2e}")
            blowup_detected = True
            break
        
        # Save at subsample intervals
        if step % subsample == 0 and save_idx < n_frames_saved:
            u_traj[save_idx] = u.copy()
            save_idx += 1
    
    # Truncate if blowup
    if blowup_detected:
        u_traj = u_traj[:save_idx]
        n_frames_saved = save_idx
    
    print(f"Saved {n_frames_saved} frames to trajectory")
    
    # Apply observation transforms and save frames
    print("Applying observation transforms and saving frames...")
    
    # Track statistics for metadata
    raw_min, raw_max = u_traj.min(), u_traj.max()
    
    for i in range(n_frames_saved):
        frame = u_traj[i].copy()
        
        # Apply blur (observation effect)
        if args.blur_sigma > 0:
            frame = apply_gaussian_blur(frame, args.blur_sigma)
        
        # Apply noise (observation effect)
        if args.noise_sigma > 0:
            frame = apply_gaussian_noise(frame, args.noise_sigma, rng)
        
        # Apply translation warp (misregistration)
        if warp_mode == 'translate':
            cumulative_shift_x = shift_x_per_frame * i
            cumulative_shift_y = shift_y_per_frame * i
            frame = apply_translation_warp(frame, cumulative_shift_x, cumulative_shift_y)
        
        # Save frame
        if args.save_frames:
            frame_path = frames_dir / f"{i}.{args.frame_format}"
            save_frame_as_image(frame, str(frame_path), 
                              format=args.frame_format,
                              normalize=args.normalize_frames)
    
    # Save raw trajectory
    if args.save_npy:
        np.save(out_dir / 'u_traj.npy', u_traj)
        print(f"Saved u_traj.npy: shape {u_traj.shape}")
    
    # Save GIF if requested
    if args.save_gif:
        gif_path = out_dir / 'simulation.gif'
        if save_gif(u_traj, str(gif_path), fps=args.gif_fps, skip_step=args.gif_skip):
            print(f"Saved animation: {gif_path}")
    
    # Build and save metadata
    metadata = {
        'generator': 'pde_generator_v2.py',
        'timestamp': datetime.now().isoformat(),
        'pde_coefficients': coef,
        'grid': {
            'Nx': Nx,
            'Ny': Ny,
            'Lx': Lx,
            'Ly': Ly,
            'dx': dx,
            'dy': dy
        },
        'time': {
            'dt': dt,
            'steps_total': steps,
            'subsample_factor': subsample,
            'steps_saved': n_frames_saved,
            't_final': (n_frames_saved - 1) * subsample * dt
        },
        'initial_condition': {
            'type': args.ic_type,
            'seed': args.seed,
            'amplitude': args.ic_amplitude
        },
        'observation': {
            'blur_sigma': args.blur_sigma,
            'noise_sigma': args.noise_sigma,
            'normalize_frames': args.normalize_frames,
            'frame_format': args.frame_format
        },
        'misregistration': {
            'warp_mode': warp_mode,
            'shift_per_frame_x': shift_x_per_frame,
            'shift_per_frame_y': shift_y_per_frame,
            'gt_velocity_x_px_per_frame': gt_velocity_x,
            'gt_velocity_y_px_per_frame': gt_velocity_y,
            'gt_velocity_x_physical': gt_velocity_x * dx / dt if dt > 0 else 0,
            'gt_velocity_y_physical': gt_velocity_y * dy / dt if dt > 0 else 0
        },
        'statistics': {
            'raw_min': float(raw_min),
            'raw_max': float(raw_max),
            'blowup_detected': blowup_detected
        },
        'stability_warnings': stability_warnings
    }
    
    meta_path = out_dir / 'meta.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata: {meta_path}")
    
    return metadata


# ============================================================
# CLI Parsing
# ============================================================

def parse_coefficients(coeff_strings):
    """Parse coefficient strings like 'uxx=0.1 u=-0.01 u2=0.05'."""
    coef = {}
    for s in coeff_strings:
        if '=' in s:
            key, val = s.split('=', 1)
            coef[key.strip()] = float(val.strip())
    return coef


def main():
    parser = argparse.ArgumentParser(
        description="Synthetic PDE data generator for Stage-3 validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple diffusion
  python pde_generator_v2.py --out_dir data/diffusion --coeffs uxx=0.1 uyy=0.1

  # Reaction-diffusion
  python pde_generator_v2.py --out_dir data/rxn_diff --coeffs uxx=0.05 uyy=0.05 u=-0.01 u2=0.1

  # With translation warp (misregistration)
  python pde_generator_v2.py --out_dir data/warped --warp_mode translate \\
      --shift_per_frame_x 0.5 --shift_per_frame_y 0.2 --coeffs uxx=0.1 uyy=0.1

  # With observation noise and blur
  python pde_generator_v2.py --out_dir data/noisy --blur_sigma 1.0 --noise_sigma 0.02 \\
      --coeffs uxx=0.1 uyy=0.1
        """
    )
    
    # Output
    parser.add_argument('--out_dir', type=str, required=True,
                        help='Output directory for frames, arrays, and metadata')
    
    # Grid
    parser.add_argument('--Nx', type=int, default=128, help='Grid points in x')
    parser.add_argument('--Ny', type=int, default=128, help='Grid points in y')
    parser.add_argument('--Lx', type=float, default=100.0, help='Domain length in x')
    parser.add_argument('--Ly', type=float, default=100.0, help='Domain length in y')
    
    # Time
    parser.add_argument('--steps', type=int, default=500, help='Total time steps')
    parser.add_argument('--dt', type=float, default=0.1, help='Time step size')
    parser.add_argument('--subsample_frames', type=int, default=1,
                        help='Save every N-th frame (default: 1, save all)')
    
    # Initial condition
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--ic_type', type=str, default='gaussian',
                        choices=['random', 'gaussian', 'sinusoidal'],
                        help='Initial condition type')
    parser.add_argument('--ic_amplitude', type=float, default=0.1,
                        help='Amplitude for random IC')
    
    # Saving options
    parser.add_argument('--save_npy', action='store_true', default=True,
                        help='Save raw trajectory as .npy')
    parser.add_argument('--no_save_npy', action='store_false', dest='save_npy')
    parser.add_argument('--save_frames', action='store_true', default=True,
                        help='Export frames as images')
    parser.add_argument('--no_save_frames', action='store_false', dest='save_frames')
    parser.add_argument('--frame_format', type=str, default='tif',
                        choices=['tif', 'png'], help='Frame image format')
    parser.add_argument('--normalize_frames', action='store_true', default=True,
                        help='Normalize frames to [0,1] before saving')
    parser.add_argument('--no_normalize_frames', action='store_false', dest='normalize_frames')
    parser.add_argument('--save_gif', action='store_true', default=False,
                        help='Save animated GIF')
    parser.add_argument('--gif_fps', type=int, default=15, help='GIF frames per second')
    parser.add_argument('--gif_skip', type=int, default=1, help='Skip frames in GIF')
    
    # Observation effects
    parser.add_argument('--blur_sigma', type=float, default=0.0,
                        help='Gaussian blur sigma for observation frames')
    parser.add_argument('--noise_sigma', type=float, default=0.0,
                        help='Gaussian noise sigma for observation frames')
    
    # Misregistration / warp
    parser.add_argument('--warp_mode', type=str, default='none',
                        choices=['none', 'translate'],
                        help='Misregistration mode')
    parser.add_argument('--shift_per_frame_x', type=float, default=0.0,
                        help='Translation per frame in x (pixels)')
    parser.add_argument('--shift_per_frame_y', type=float, default=0.0,
                        help='Translation per frame in y (pixels)')
    
    # Stability
    parser.add_argument('--blowup_threshold', type=float, default=1e6,
                        help='Stop if |u| exceeds this threshold')
    
    # PDE coefficients (positional, multiple allowed)
    parser.add_argument('--coeffs', nargs='*', default=[],
                        help='PDE coefficients: e.g., uxx=0.1 uyy=0.1 u=-0.01')
    
    args = parser.parse_args()
    
    # Parse coefficients
    coef = parse_coefficients(args.coeffs)
    if not coef:
        print("Warning: No PDE coefficients specified. Using default diffusion: uxx=0.1, uyy=0.1")
        coef = {'uxx': 0.1, 'uyy': 0.1}
    
    print("\n" + "=" * 60)
    print("PDE Generator v2 - Synthetic Data for Stage-3 Validation")
    print("=" * 60)
    print(f"Output: {args.out_dir}")
    print(f"Grid: {args.Nx} x {args.Ny}, Domain: {args.Lx} x {args.Ly}")
    print(f"Time: {args.steps} steps, dt={args.dt}")
    print(f"Coefficients: {coef}")
    if args.warp_mode != 'none':
        print(f"Warp: {args.warp_mode}, shift=({args.shift_per_frame_x}, {args.shift_per_frame_y}) px/frame")
    if args.blur_sigma > 0 or args.noise_sigma > 0:
        print(f"Observation: blur_σ={args.blur_sigma}, noise_σ={args.noise_sigma}")
    print("=" * 60 + "\n")
    
    # Run simulation
    metadata = run_simulation(args, coef)
    
    print("\n✓ Generation complete!")
    print(f"  Frames: {args.out_dir}/frames/")
    print(f"  Metadata: {args.out_dir}/meta.json")
    if args.save_npy:
        print(f"  Trajectory: {args.out_dir}/u_traj.npy")


if __name__ == '__main__':
    main()
