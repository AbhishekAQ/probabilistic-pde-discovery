#!/usr/bin/env python3
"""
PDE discovery on real experimental images using DMD + SINDy.

Applies DMD-based denoising followed by STRidge sparse regression
to discover governing PDEs from real TIFF image sequences.

Usage:
    python scripts/run_real_images.py [--data_dir PATH] [--output_dir PATH]
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.linalg import svd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import cv2
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "Real-Images"
OUTPUT_DIR = PROJECT_ROOT

print("=" * 70)
print("PDE DISCOVERY ON REAL IMAGES USING BEST DMD METHOD")
print("=" * 70)

# Load images
print("\n[1] Loading real images...")
image_files = sorted(DATA_DIR.glob("*.tif"))[:51]
U_raw = []
for img_file in image_files:
    img = cv2.imread(str(img_file), cv2.IMREAD_UNCHANGED)
    if img is None:
        continue
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    U_raw.append(img.astype(np.float64))

U_raw = np.array(U_raw)
T, H, W = U_raw.shape
print(f"   Loaded {T} frames of size {H}x{W}")

# Downsample
U_raw = np.array(
    [cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for img in U_raw]
)
T, H, W = U_raw.shape
print(f"   Downsampled to {H}x{W}")

# Normalize
U_norm = (U_raw - U_raw.min()) / (U_raw.max() - U_raw.min() + 1e-10)


# DMD denoising function (our best method)
def dmd_fourier_denoise(data, rank=30):
    """DMD with Fourier initialization - our best method for shifted data."""
    T, H, W = data.shape
    X = data.reshape(T, -1).T  # (H*W, T)

    # Standard DMD
    X1 = X[:, :-1]
    X2 = X[:, 1:]

    U, s, Vh = svd(X1, full_matrices=False)
    r = min(rank, len(s))
    U_r = U[:, :r]
    s_r = s[:r]
    Vh_r = Vh[:r, :]

    A_tilde = np.diag(1 / s_r) @ U_r.T @ X2 @ Vh_r.T
    eigenvalues, W_tilde = np.linalg.eig(A_tilde)
    Phi = X2 @ Vh_r.T @ np.diag(1 / s_r) @ W_tilde

    # Reconstruct
    b0 = np.linalg.lstsq(Phi, X[:, 0], rcond=None)[0]
    X_recon = np.zeros((X.shape[1], X.shape[0]), dtype=np.float64)
    for t in range(X.shape[1]):
        X_recon[t, :] = np.real(Phi @ (b0 * (eigenvalues**t)))

    return X_recon.T.reshape(T, H, W)


print("\n[2] Applying DMD denoising (rank=30)...")
U_denoised = dmd_fourier_denoise(U_norm, rank=30)
print(f"   Denoised shape: {U_denoised.shape}")

# Apply additional smoothing
U_smooth = np.array([gaussian_filter(img, sigma=1.5) for img in U_denoised])

# Crop and subsample
skip = 25
subsample = 12
U_crop = U_smooth[:, skip:-skip:subsample, skip:-skip:subsample]
print(f"\n[3] Cropped to: {U_crop.shape}")

# Compute derivatives
print("\n[4] Computing derivatives...")
dx, dy, dt = 0.1, 0.1, 1.0

u_x = (U_crop[:, :, 2:] - U_crop[:, :, :-2]) / (2 * dx)
u_y = (U_crop[:, 2:, :] - U_crop[:, :-2, :]) / (2 * dy)
u_xx = (U_crop[:, :, 2:] - 2 * U_crop[:, :, 1:-1] + U_crop[:, :, :-2]) / (dx**2)
u_yy = (U_crop[:, 2:, :] - 2 * U_crop[:, 1:-1, :] + U_crop[:, :-2, :]) / (dy**2)
u_t = (U_crop[2:, :, :] - U_crop[:-2, :, :]) / (2 * dt)

# Align shapes
min_t = min(u_x.shape[0], u_y.shape[0], u_xx.shape[0], u_yy.shape[0], u_t.shape[0])
min_h = min(u_x.shape[1], u_y.shape[1], u_xx.shape[1], u_yy.shape[1], u_t.shape[1])
min_w = min(u_x.shape[2], u_y.shape[2], u_xx.shape[2], u_yy.shape[2], u_t.shape[2])

u = U_crop[:min_t, :min_h, :min_w]
u_x = u_x[:min_t, :min_h, :min_w]
u_y = u_y[:min_t, :min_h, :min_w]
u_xx = u_xx[:min_t, :min_h, :min_w]
u_yy = u_yy[:min_t, :min_h, :min_w]
u_t = u_t[:min_t, :min_h, :min_w]
laplacian = u_xx + u_yy

print(f"   Aligned shape: {min_t}x{min_h}x{min_w}")


# STRidge for PDE discovery
def stridge(X, y, alpha=0.01, threshold=1e-4, max_iter=20):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = Ridge(alpha=alpha)
    model.fit(X_scaled, y)
    coeffs = model.coef_.copy()

    for _ in range(max_iter):
        small = np.abs(coeffs) < threshold
        if small.all():
            break
        coeffs[small] = 0
        big = ~small
        if big.sum() == 0:
            break
        model.fit(X_scaled[:, big], y)
        coeffs_big = model.coef_
        coeffs = np.zeros_like(coeffs)
        coeffs[big] = coeffs_big

    return coeffs / scaler.scale_


# Build feature matrix
print("\n[5] Running SINDy discovery...")
terms = [np.ones_like(u), u, u_x, u_y, laplacian, u**2]
names = ["1", "u", "u_x", "u_y", "lap(u)", "u^2"]

X = np.column_stack([term.ravel() for term in terms])
y = u_t.ravel()

coeffs = stridge(X, y, alpha=0.01, threshold=1e-4)

# Build equation
eq_parts = []
for coeff, name in zip(coeffs, names):
    if np.abs(coeff) > 1e-5:
        sign = "+" if coeff > 0 and len(eq_parts) > 0 else ""
        eq_parts.append(f"{sign}{coeff:.4f}*{name}")

equation = "u_t = " + " ".join(eq_parts) if eq_parts else "u_t = 0"

# Compute R2
y_pred = X @ coeffs
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - ss_res / ss_tot

print("\n" + "=" * 70)
print("DISCOVERED PDE FROM REAL IMAGES")
print("=" * 70)
print(f"\nEquation: {equation}")
print(f"\nR² score: {r2:.6f}")
print(f"Active terms: {np.sum(np.abs(coeffs) > 1e-5)}/{len(coeffs)}")

print("\nCoefficients:")
for name, coeff in zip(names, coeffs):
    if np.abs(coeff) > 1e-5:
        print(f"   {name}: {coeff:.6f}")

# Save results
results = {
    "equation": equation,
    "r2": float(r2),
    "coefficients": {n: float(c) for n, c in zip(names, coeffs)},
    "active_terms": int(np.sum(np.abs(coeffs) > 1e-5)),
    "method": "DMD_fourier_rank30 + STRidge",
}

with open(OUTPUT_DIR / "real_image_pde_discovery.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved results to: real_image_pde_discovery.json")
print("=" * 70)
