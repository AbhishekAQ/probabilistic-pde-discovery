"""
Diagnostic script to understand why u_xx has positive coefficient in SINDy
"""
import numpy as np
import h5py
from pathlib import Path

def compute_derivatives(u, dx):
    """Compute spatial derivatives using finite differences"""
    u_x = np.gradient(u, dx, axis=1)
    u_xx = np.gradient(u_x, dx, axis=1)
    u_xxxx = np.gradient(np.gradient(u_xx, dx, axis=1), dx, axis=1)
    return u_x, u_xx, u_xxxx

def compute_time_derivative(u, dt):
    """Compute time derivative using finite differences"""
    u_t = np.gradient(u, dt, axis=0)
    return u_t

# Load one clean data file
data_file = Path("data/simulated/clean_gaussian_002.h5")
with h5py.File(data_file, 'r') as f:
    u = f['u'][:]
    x = f['x'][:]
    t = f['t'][:]

print(f"Data shape: {u.shape}")
print(f"Time range: [{t[0]:.2f}, {t[-1]:.2f}]")
print(f"Space range: [{x[0]:.2f}, {x[-1]:.2f}]")
print(f"Has NaN: {np.any(np.isnan(u))}")
print()

# Compute derivatives
dx = x[1] - x[0]
dt = t[1] - t[0]
print(f"dx = {dx:.6f}, dt = {dt:.6f}")
print()

u_x, u_xx, u_xxxx = compute_derivatives(u, dx)
u_t = compute_time_derivative(u, dt)

# Flatten for correlation analysis
u_flat = u.flatten()
u_t_flat = u_t.flatten()
u_x_flat = u_x.flatten()
u_xx_flat = u_xx.flatten()
u_xxxx_flat = u_xxxx.flatten()
u_ux_flat = (u * u_x).flatten()

print("=== CORRELATION ANALYSIS ===")
print(f"Corr(u_t, u):       {np.corrcoef(u_t_flat, u_flat)[0,1]:.6f}")
print(f"Corr(u_t, u_x):     {np.corrcoef(u_t_flat, u_x_flat)[0,1]:.6f}")
print(f"Corr(u_t, u_xx):    {np.corrcoef(u_t_flat, u_xx_flat)[0,1]:.6f}  <-- KEY!")
print(f"Corr(u_t, u_xxxx):  {np.corrcoef(u_t_flat, u_xxxx_flat)[0,1]:.6f}")
print(f"Corr(u_t, u*u_x):   {np.corrcoef(u_t_flat, u_ux_flat)[0,1]:.6f}")
print()

# Check mean values
print("=== MEAN VALUES ===")
print(f"Mean(u):     {u_flat.mean():.10f}")
print(f"Mean(u_t):   {u_t_flat.mean():.10f}")
print(f"Mean(u_xx):  {u_xx_flat.mean():.10f}")
print()

# Check the KS equation residual
# True equation: u_t = -u*u_x - u_xx - u_xxxx
residual = u_t + u_ux_flat.reshape(u.shape) + u_xx + u_xxxx
print(f"KS equation residual (should be ~0): {np.abs(residual).mean():.6f}")
print()

# Try simple regression to see what coefficients we get
from sklearn.linear_model import LinearRegression

# Build feature matrix
X = np.column_stack([u_flat, u_x_flat, u_xx_flat, u_xxxx_flat, u_ux_flat])
y = u_t_flat

# Fit without regularization
model = LinearRegression(fit_intercept=False)
model.fit(X, y)

print("=== SIMPLE LINEAR REGRESSION ===")
print(f"Coefficient u:      {model.coef_[0]:.6f}")
print(f"Coefficient u_x:    {model.coef_[1]:.6f}")
print(f"Coefficient u_xx:   {model.coef_[2]:.6f}  <-- This is POSITIVE!")
print(f"Coefficient u_xxxx: {model.coef_[3]:.6f}")
print(f"Coefficient u*u_x:  {model.coef_[4]:.6f}")
print(f"R² score: {model.score(X, y):.6f}")
print()

# Check what happens if we enforce the true equation
print("=== CHECKING TRUE EQUATION ===")
# If u_t = -u*u_x - u_xx - u_xxxx, then:
u_t_predicted = -u_ux_flat.reshape(u.shape) - u_xx - u_xxxx
error = np.abs(u_t - u_t_predicted).mean()
print(f"Mean absolute error with true coefficients: {error:.6f}")
print()

# Let's check if the issue is with collinearity
print("=== FEATURE CORRELATIONS ===")
feature_names = ['u', 'u_x', 'u_xx', 'u_xxxx', 'u*u_x']
for i in range(5):
    for j in range(i+1, 5):
        corr = np.corrcoef(X[:, i], X[:, j])[0, 1]
        if abs(corr) > 0.3:
            print(f"Corr({feature_names[i]}, {feature_names[j]}): {corr:.4f}")
