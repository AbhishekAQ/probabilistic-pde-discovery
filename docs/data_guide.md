# Data Guide

This project works with both synthetic and real experimental image data.
Large data files are excluded from the repository via `.gitignore` and
must be generated or obtained separately.

## Synthetic Data

Generate synthetic test datasets using the PDE generator:

```bash
# Basic reaction-diffusion (clean baseline)
python src/pde_generator.py \
    --out_dir synthetic_data/C1_clean \
    --nx 128 --ny 128 --nt 50 --dt 0.01 \
    --coeffs uxx=0.1 uyy=0.1 u=-0.01 u2=0.05

# With observation blur
python src/pde_generator.py \
    --out_dir synthetic_data/C2a_blur \
    --nx 128 --ny 128 --nt 50 --dt 0.01 \
    --coeffs uxx=0.1 uyy=0.1 u=-0.01 u2=0.05 \
    --blur_sigma 1.0

# With Gaussian noise
python src/pde_generator.py \
    --out_dir synthetic_data/C2b_noise \
    --nx 128 --ny 128 --nt 50 --dt 0.01 \
    --coeffs uxx=0.1 uyy=0.1 u=-0.01 u2=0.05 \
    --noise_sigma 0.02

# With translation warp (simulating unregistered images)
python src/pde_generator.py \
    --out_dir synthetic_data/C3a_translate_small \
    --nx 128 --ny 128 --nt 50 --dt 0.01 \
    --coeffs uxx=0.1 uyy=0.1 u=-0.01 u2=0.05 \
    --warp_px 0.5
```

Or run the full experiment suite to generate all 9 test configurations:

```bash
python src/run_suite.py --output_dir synthetic_data --run_all
```

### Test Configurations

| Case | Description | Parameters |
|------|-------------|------------|
| C1_clean | Clean baseline (no noise/warp) | -- |
| C2a_blur | Observation blur only | blur_sigma=1.0 |
| C2b_noise | Gaussian noise only | noise_sigma=0.02 |
| C2c_blur_noise | Combined blur + noise | blur=1.0, noise=0.02 |
| C3a_translate_small | Small translation warp | warp_px=0.5 |
| C3b_translate_medium | Medium translation warp | warp_px=1.0 |
| C3c_translate_noisy | Noisy translation warp | warp_px=1.0, noise=0.02 |
| C4a_advection_x | PDE-level x-advection | ux=-0.5 |
| C4b_advection_xy | PDE-level xy-advection | ux=-0.3, uy=-0.2 |

### Generated Data Structure

```
synthetic_data/C1_clean/
    frames/          # TIFF images (one per timestep)
    meta.json        # PDE coefficients, grid parameters, time info
    u_traj.npy       # Raw numpy trajectory array
    simulation.gif   # Animation
```

Approximate size: ~5 MB per case, ~45 MB total for all 9 cases.

## Real Experimental Images

The project includes analysis of real laser-induced plasma images.
These must be obtained separately and placed in `Real-Images/`.

### Expected Format

- 51 TIFF images numbered `0.tif` through `50.tif`
- High-resolution grayscale experimental images
- Approximate size: 7.2 MB each, ~366 MB total

### Directory Structure

```
Real-Images/
    0.tif
    1.tif
    ...
    50.tif
```

## KS Sub-Project Data

The `ks-project/` sub-project uses HDF5 data files for Kuramoto-Sivashinsky
equation simulations. Generate them using the notebooks:

```bash
cd ks-project
jupyter notebook notebooks/01_generate_data.ipynb
```

This creates `ks-project/data/` with simulated and perturbed HDF5 files
(~704 MB total). See `ks-project/README.md` for details.
