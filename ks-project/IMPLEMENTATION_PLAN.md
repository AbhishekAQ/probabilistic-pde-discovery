# MLDM Project: Fresh Implementation Plan
## PDE Discovery from Unregistered Images using Advanced ML

**Deadline:** January 13, 2026 (Report) | January 8-13, 2026 (Pitch)
**Approach:** Clean, self-contained implementation from scratch
**Last Updated:** November 2025 (after OT baseline tests)
**Status:** 🧪 **BASELINE VERIFIED, OT NEEDS WORK** - Clean data OK, OT currently reduces F1 on perturbed data.

---

## 🚨 CRITICAL ISSUES FOUND & FIXED (Nov 14, 2025)

### Current Status Summary:
- ✅ **Data generation implemented and regenerated** - KS operator fixed, zero-mean ICs, dt=0.10 (stable, no NaNs)
- ✅ **Baseline SINDy implemented** - F1 ≈ **1.0** on clean data; perturbed data now shows expected degradation (F1 ≈ 0.5–0.85)
- ✅ **OT registration implemented and tested** - With corrected data, OT currently **hurts** performance (F1 drops from ≈0.77 → ≈0.56)
- ⚠️ **OT-registered results not yet usable** - Need to debug OT normalization, transport application, and hyperparameters

### Issues Discovered:

#### 🔴 Issue #1: KS Solver Had Wrong Sign (FIXED)
**Problem:**
- Linear operator was `L = -k² - k⁴` (WRONG!)
- Should be `L = k² - k⁴`
- This solved a DIFFERENT equation than intended

**Impact:**
- Baseline SINDy got **F1 = 0.857** instead of 1.0
- Coefficient u_xx had **wrong sign** (+0.96 instead of -1.0)
- All downstream results invalid

**Fix Applied:**
- Changed line in notebook 01: `L_op = k**2 - k**4`
- Added detailed comments explaining Fourier transform conventions

#### 🔴 Issue #2: Non-Zero Mean ICs (FIXED)
**Problem:**
- Gaussian ICs were all-positive (range [0, 1])
- Created persistent non-zero mean in solution
- Broke SINDy correlation structure

**Fix Applied:**
- All ICs now normalized: `u0 = u0 - u0.mean()`
- Solutions now oscillate around zero properly

#### 🔴 Issue #3: No Performance Degradation from Perturbations (FIXED)
**Problem:**
- Expected: Clean F1 ≈ 1.0, Perturbed F1 < 0.7
- Actual: Both ≈ 0.857 (no difference!)
- Spatial shifts don't seem to affect SINDy performance

**Updated Status (after regenerated data and fixed KS operator):**
- Clean datasets (dt=0.10, T=50): **F1 ≈ 1.0** (perfect recovery; small u_x term correctly treated as zero)
- Perturbed datasets (shift=0.5–5.0 pixels): **F1 ≈ 0.5–0.85**, clearly worse than clean → **registration problem is now visible**

**Status:** ✅ **Resolved as expected** – perturbations now cause measurable degradation in SINDy performance

#### 🔴 Issue #4: OT Registration Makes Things WORSE
**Problem:**
- F1 drops from 0.857 → 0.4 after OT (catastrophic!)
- Expected improvement, got massive degradation

**Possible Causes:**
1. `normalize_to_distribution()` loses information
2. Transport application is wrong
3. Sequential alignment accumulates errors
4. Cost matrix inappropriate

**Updated Observations (with corrected data):**
- Baseline on perturbed data (no OT): mean F1 ≈ **0.77**
- After OT registration: mean F1 ≈ **0.56** (≈ −0.21 absolute, ≈ −27% relative)
- Degradation is consistent across shift levels (0.5–5.0 pixels)

**Status:** ⏳ **Active debugging required** – OT pipeline is implemented but currently degrades PDE recovery

---

## 📋 IMMEDIATE ACTION PLAN - START HERE!

### ⏭️ Step 1: Regenerate All Data (5 min)
**Files fixed:** ✅ `notebooks/01_generate_data.ipynb`

**Action:**
```bash
cd ks-project/notebooks
jupyter notebook 01_generate_data.ipynb
# OR: Run all cells in your IDE
```

**What to verify:**
- [x] Kernel restarted before running
- [x] Output shows: "Testing CORRECTED KS solver..."
- [x] "✅ Solution is zero-mean - GOOD!"
- [x] Data files saved to `data/simulated/` and `data/perturbed/`
- [x] Check: mean ≈ 0, range symmetric around zero

---

### ⏭️ Step 2: Verify Baseline SINDy (5 min) - **CRITICAL TEST**
**Files fixed:** ✅ `notebooks/02_baseline_sindy.ipynb`

**Action:**
```bash
jupyter notebook 02_baseline_sindy.ipynb
# OR: Run all cells in your IDE
```

**Expected Results (and what we currently observe):**
- [x] **F1 Score ≈ 1.0** on clean data (not 0.857)
- [x] Discovered coefficients on clean data:
  - u_x: 0.0000 (up to small numerical noise, treated as zero in support) ✓
  - u_xx: **-1.0000** ✓
  - u_xxxx: -1.0000 ✓
  - u*u_x: -1.0000 ✓
- [x] Perturbed datasets (shift=0.5–5.0) show **lower F1** than clean (≈0.5–0.85) → perturbations now clearly hurt SINDy

**If F1 on clean < 0.95:** ❌ Something still wrong - report immediately!

---

### ⏭️ Step 3: Test OT Registration (After Steps 1-2 work)
**Files:** `notebooks/03_optimal_transport_registration.ipynb`

**Action:**
```bash
jupyter notebook 03_optimal_transport_registration.ipynb
```

**What to check (current status):**
- [x] Does OT still make things worse with corrected data? → **Yes** (mean F1 drops from ≈0.77 to ≈0.56)
- [x] Confirm that OT implementation runs without NaNs and produces reasonable transport plans
- [ ] Debug and improve OT so that F1 on perturbed data **increases** instead of decreases

**Target (still to achieve):** F1 > 0.80 on perturbed data after OT

---

### 📊 Expected Results Summary

| Metric | Before Fix | After Fix (Current) |
|--------|-----------|---------------------|
| Clean F1 | 0.857 ❌ | **≈1.0** ✅ |
| u_xx coeff | +0.96 ❌ | **-1.0** ✅ |
| Data mean | 0.177 ❌ | **~0.0** ✅ |
| All signs correct | No ❌ | **Yes** ✅ |
| Perturbed F1 vs Clean | No degradation ❌ | **Perturbed F1 ≈ 0.5–0.85 < clean** ✅ |
| OT F1 vs Baseline | N/A | **OT F1 ≈ 0.56 < baseline ≈ 0.77** ⚠️ |

---

## 📈 Progress Tracker

### Week 1 (Nov 14-20): Theory + Setup + **BUG FIXES**
- [x] Setup environment
- [x] Create theory notebooks (partially done)
- [x] **Found critical bugs in KS solver** ⚠️
- [x] **Fixed KS solver linear operator**
- [x] **Fixed IC zero-mean issue**
- [x] **Regenerate ALL data** (done; dt=0.10, T=50 → 500 time steps)
- [x] **Verify baseline SINDy F1 = 1.0** (clean data)
- [ ] **Debug OT registration** (in progress – current OT reduces F1)

**Status:** ON TRACK for baseline; **OT debugging ongoing** (current OT pipeline does not yet improve F1)

---

## 🎯 Problem Statement (Simple Version)

### What We're Trying to Do

Imagine you're doing laser experiments on a material. You take pictures at different times to see how the material changes. But there's a problem:

**The Challenge:**
- Each laser pulse hits a *slightly different location* (nano-scale displacement)
- You can't hit the exact same spot twice (physical limitation)
- This means pixels in your images don't match up between time steps
- Traditional methods assume pixels match → they FAIL

**Our Goal:**
We want to discover the hidden equation (PDE) that describes how the material evolves, even though our data is "messy" (unregistered).

**Real Data:** We have 51 real experimental images (TIFF files) from actual laser experiments!

---

## 📚 Background: What You Need to Know

### 1. What is a PDE (Partial Differential Equation)?

A PDE describes how things change in both **space** and **time**.

**Example - The equation we'll discover:**

```
∂u/∂t = -u·∂u/∂x - ∂²u/∂x² - ∂⁴u/∂x⁴
```

This is the **Kuramoto-Sivashinsky (KS) equation** - it describes chaotic dynamics.

**In plain English:**
- `u(x,t)` = value at position x and time t (like temperature, density, etc.)
- `∂u/∂t` = how fast it changes over time
- `∂u/∂x` = how fast it changes over space (gradient)
- `∂²u/∂x²` = curvature (second derivative)
- `∂⁴u/∂x⁴` = fourth derivative (smoothness)

The equation says: "The rate of change depends on the current value, its gradient, curvature, and smoothness."

### 2. What is SINDy (Sparse Identification of Nonlinear Dynamics)?

**Simple Idea:** Discover equations from data using regression!

**How it works:**

1. **Measure** your system: Get snapshots u(x,t) at different times
2. **Compute derivatives**: Calculate ∂u/∂t, ∂u/∂x, ∂²u/∂x², etc.
3. **Build library**: Create a "dictionary" of possible terms:
   ```
   Library = [1, u, u², ∂u/∂x, ∂²u/∂x², u·∂u/∂x, ...]
   ```
4. **Sparse regression**: Find which terms best explain ∂u/∂t
   ```
   ∂u/∂t = ξ₁·1 + ξ₂·u + ξ₃·u² + ξ₄·∂u/∂x + ...
   ```
5. **Sparsity**: Most ξᵢ = 0, only a few matter (that's your equation!)

**Why "Sparse"?** Real physics equations have only a few terms, not hundreds!

### 3. What is "Registration"?

**Problem:** Your images are shifted/rotated between time steps.

**Goal:** Align them so pixels correspond.

**Traditional approach:**
```
Image at t=0:  [  *  ]
Image at t=1:  [    * ] ← shifted right!
After registration: [  *  ]
                    [  *  ] ← now aligned!
```

**Why it fails for us:** Dynamic systems EVOLVE - features don't just shift, they change shape!

### 4. What is "Optimal Transport"?

**Analogy:** You have piles of dirt at locations A, B, C and holes at X, Y, Z. What's the minimum effort to move dirt to fill holes?

**Mathematical Version:**
- You have a probability distribution μ (source)
- You have another distribution ν (target)
- Find the cheapest way to transform μ into ν

**Wasserstein Distance:** The minimum cost to transport mass from μ to ν.

**Why it helps us:** Instead of matching pixels, we match *distributions* - perfect for shifted data!

---

## 🗂️ New Clean File Structure

```
ks-project/
├── IMPLEMENTATION_PLAN.md (this file)
├── README.md (NEW - quick start guide)
├── requirements.txt (NEW - all dependencies)
│
├── Real-Images/                  # 51 experimental TIFF files
│   └── 0.tif, 1.tif, ..., 50.tif
│
├── data/                         # All our data (generated fresh)
│   ├── simulated/                # NEW: Clean simulated KS data
│   ├── perturbed/                # NEW: Perturbed (shifted) data
│   └── real_processed/           # NEW: Processed real images
│
├── src/                          # Reusable Python modules
│   ├── __init__.py
│   ├── pde_solver.py             # NEW: Solve KS equation (clean implementation)
│   ├── data_generation.py        # NEW: Generate datasets
│   ├── sindy.py                  # NEW: SINDy algorithm from scratch
│   ├── optimal_transport.py      # NEW: OT registration
│   ├── domain_adaptation.py      # NEW: Domain-adaptive methods
│   ├── visualization.py          # NEW: Plotting utilities
│   └── evaluation.py             # NEW: Metrics and evaluation
│
├── notebooks/                    # Self-contained notebooks
│   ├── 00_quick_start.ipynb                    # NEW: 5-min intro
│   ├── 01_theory_pde_basics.ipynb              # NEW: PDE theory (simple!)
│   ├── 02_theory_sindy.ipynb                   # NEW: SINDy explained
│   ├── 03_theory_optimal_transport.ipynb       # NEW: OT explained
│   ├── 04_theory_domain_adaptation.ipynb       # NEW: DA explained
│   │
│   ├── 10_data_generation.ipynb                # NEW: Create all datasets
│   ├── 11_baseline_sindy.ipynb                 # NEW: SINDy on clean data
│   ├── 12_problem_demonstration.ipynb          # NEW: Show registration problem
│   │
│   ├── 20_optimal_transport_registration.ipynb # NEW: OT implementation
│   ├── 21_domain_adaptive_sindy.ipynb          # NEW: DA implementation
│   ├── 22_ensemble_methods.ipynb               # NEW: Combine approaches
│   │
│   ├── 30_real_images_preprocessing.ipynb      # NEW: Process TIFF files
│   ├── 31_real_images_analysis.ipynb           # NEW: Apply our methods
│   │
│   └── 40_comprehensive_evaluation.ipynb       # NEW: Final results
│
├── results/                      # All results
│   └── final_results.csv
│
├── figs/                         # All figures
│   ├── theory/                   # Theory explanations
│   ├── methods/                  # Method visualizations
│   ├── results/                  # Result plots
│   └── publication/              # Polished final figures
│
└── report/                       # NEW: Report drafts
    ├── draft.md
    ├── final_report.pdf
    └── presentation.pdf
```

---

## 📖 Learning Path: Theory Notebooks (Simple Explanations)

### Notebook 01: PDE Basics

**Goal:** Understand PDEs without advanced math

**Contents:**
1. What is a derivative? (with animations)
2. Spatial vs temporal derivatives
3. The KS equation explained visually
4. Interactive simulation demo

**Teaching approach:** Visual, intuitive, code-based

---

### Notebook 02: SINDy Explained

**Goal:** Understand sparse regression for equation discovery

**Contents:**
1. **Linear regression review** (y = mx + b)
2. **Multiple regression** (y = a·x₁ + b·x₂ + c·x₃)
3. **Sparsity:** Why most coefficients should be zero
4. **STLSQ algorithm** (Sequential Thresholded Least Squares)
5. **Build your own SINDy** step-by-step

**Teaching approach:** From simple regression to SINDy

---

### Notebook 03: Optimal Transport Explained

**Goal:** Understand Wasserstein distance and OT theory

**Contents:**
1. **The dirt-moving analogy** (with animations)
2. **1D example:** Align two bumpy functions
3. **Cost matrix:** What does "cost" mean?
4. **Sinkhorn algorithm:** Fast approximate OT
5. **Why it helps registration:** Distribution alignment

**Teaching approach:** Intuitive examples, then math

---

### Notebook 04: Domain Adaptation Explained

**Goal:** Understand transfer learning for PDEs

**Contents:**
1. **Domain shift problem:** Clean data ≠ messy data
2. **Invariant features:** What stays the same?
3. **Adversarial training:** Fool the discriminator
4. **MMD (Maximum Mean Discrepancy):** Align distributions
5. **Why it helps SINDy:** Robust to perturbations

**Teaching approach:** Real-world analogies, clear diagrams

---

## 🛠️ Implementation Notebooks (Clean Code)

### Notebook 10: Data Generation

**Self-contained, runs from scratch**

```python
# Everything needed is in this notebook or src/
# No dependencies on old Phase 1-4 code!

# 1. Implement KS solver (simple, well-commented)
# 2. Generate clean datasets
# 3. Generate perturbed datasets (shifts, noise)
# 4. Visualize the problem
# 5. Save to data/
```

**Output:**
- 50 clean datasets
- 100 perturbed datasets (various shift levels)
- Visualization of the registration challenge

---

### Notebook 11: Baseline SINDy

**Establish what "perfect" looks like**

```python
# 1. Implement SINDy from scratch (clean, simple)
# 2. Test on clean data
# 3. Expected result: F1 = 1.0 (perfect recovery)
# 4. This is our target to beat!
```

**Output:**
- Baseline performance metrics
- Visualizations of discovered equations

---

### Notebook 12: Problem Demonstration

**Show why registration is hard**

```python
# 1. Apply SINDy to perturbed data
# 2. Show performance collapse
# 3. Visualize why pixel-wise methods fail
# 4. Motivate need for OT and DA
```

**Output:**
- Performance degradation plots
- Visual explanation of the problem

---

### Notebook 20: Optimal Transport Registration ⭐

**MAIN CONTRIBUTION #1**

**Structure:**
```python
### Part 1: Theory Recap (5 min)
# - Quick review of OT basics
# - Show toy example

### Part 2: Implementation
# Step 1: Normalize signals to distributions
def normalize_to_distribution(u):
    """Convert signal u to probability distribution."""
    u_positive = u - u.min() + 1e-10
    return u_positive / u_positive.sum()

# Step 2: Compute Wasserstein distance
def wasserstein_1d(u, v, x):
    """Compute W₁ distance between two 1D signals."""
    import ot
    mu = normalize_to_distribution(u)
    nu = normalize_to_distribution(v)
    M = ot.dist(x.reshape(-1,1), x.reshape(-1,1))
    return ot.emd2(mu, nu, M)

# Step 3: OT-based registration
def ot_register_sequence(u_sequence, x):
    """
    Register time series using optimal transport.

    Args:
        u_sequence: (T, N) array - time series
        x: (N,) array - spatial grid

    Returns:
        u_registered: (T, N) - aligned sequence
    """
    T, N = u_sequence.shape
    u_reg = np.zeros_like(u_sequence)
    u_reg[0] = u_sequence[0]  # Reference frame

    M = ot.dist(x.reshape(-1,1), x.reshape(-1,1))
    M = M / M.max()  # Normalize

    for t in range(1, T):
        # Convert to distributions
        mu = normalize_to_distribution(u_reg[t-1])
        nu = normalize_to_distribution(u_sequence[t])

        # Compute transport plan
        transport = ot.sinkhorn(nu, mu, M, reg=0.01)

        # Apply transport
        u_reg[t] = transport.T @ u_sequence[t]

    return u_reg

### Part 3: Apply to our data
# - Load perturbed dataset
# - Apply OT registration
# - Run SINDy
# - Measure improvement

### Part 4: Comprehensive evaluation
# - Test on all perturbation levels
# - Compare with baseline
# - Visualize results
```

**Expected outcome:** F1 > 0.80 on perturbed data

---

### Notebook 21: Domain Adaptive SINDy ⭐

**MAIN CONTRIBUTION #2**

**Structure:**
```python
### Part 1: Theory Recap
# - Domain shift problem
# - Adversarial training concept
# - MMD explanation

### Part 2: Feature Extraction
class FeatureExtractor(nn.Module):
    """Extract features from spatial-temporal data."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5)
        self.fc = nn.Linear(32*..., 64)

    def forward(self, x):
        # Extract domain-invariant features
        ...

### Part 3: Domain Discriminator
class DomainDiscriminator(nn.Module):
    """Classify whether features are from clean or perturbed data."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, features):
        # Output: probability of being from source domain
        ...

### Part 4: Domain-Adversarial Training
def train_domain_adaptive_sindy(
    X_clean, y_clean,  # Clean data
    X_perturbed         # Perturbed data (no labels)
):
    """
    Train SINDy with domain adaptation.

    Loss = SINDy_loss(clean) + λ * Domain_loss

    Goal: Learn features that:
    1. Predict PDE coefficients well on clean data
    2. Look the same for clean and perturbed data
    """
    ...

### Part 5: Evaluation
# - Compare with vanilla SINDy
# - Compare with OT registration
# - Ensemble: OT + DA
```

**Expected outcome:** F1 > 0.85, robust to various perturbations

---

### Notebook 22: Ensemble Methods

**Combine best of both worlds**

```python
### Ensemble Strategy 1: OT then DA
# 1. Apply OT registration
# 2. Extract DA features
# 3. Run SINDy

### Ensemble Strategy 2: Multiple Initializations
# 1. Run SINDy with different random seeds
# 2. Aggregate coefficients (median, voting)
# 3. Uncertainty quantification

### Ensemble Strategy 3: Bootstrap
# 1. Resample data
# 2. Run SINDy on each sample
# 3. Consensus-based coefficient selection
```

**Expected outcome:** F1 > 0.90, very robust

---

### Notebook 30: Real Images Preprocessing

**Process the 51 TIFF files**

```python
### Part 1: Load and explore
# - Read TIFF files
# - Visualize raw data
# - Understand experimental setup

### Part 2: Extract 1D profiles
# - Reduce 2D images to 1D signals
# - Multiple extraction strategies
# - Validate physical meaning

### Part 3: Quality control
# - Remove outliers
# - Normalize
# - Align time scales

### Part 4: Save processed data
# - HDF5 format
# - Metadata documentation
```

---

### Notebook 31: Real Images Analysis ⭐

**THE BIG VALIDATION**

```python
### Apply our methods to real data!

# Method 1: Vanilla SINDy (baseline)
# Method 2: OT Registration + SINDy
# Method 3: Domain-Adaptive SINDy
# Method 4: Ensemble

### Compare discovered coefficients
# - Do we get physically meaningful equations?
# - How do methods compare?
# - Uncertainty quantification

### Validation
# - Simulate discovered equation
# - Compare with actual data
# - Physical interpretation
```

**Success metric:** Discover meaningful PDE from real experimental data!

---

## 📊 Timeline (9 Weeks)

### Week 1 (Nov 14-20): Theory + Setup ✅

**Mon-Tue:** Setup, read theory
- Install libraries (POT, torch, etc.)
- Read OT and DA papers (skim, focus on intuition)
- Create theory notebooks 01-04 (simple explanations)

**Wed-Fri:** Data generation
- Implement KS solver (clean, simple code)
- Generate datasets (Notebook 10)
- Visualize problem (Notebook 12)

**Weekend:** Review
- Check data quality
- Plan implementation details

**Deliverable:**
- Theory notebooks with simple explanations
- Clean datasets ready

---

### Week 2 (Nov 21-27): Optimal Transport 🚀

**Mon-Tue:** OT fundamentals
- Implement toy examples
- Test POT library
- Understand Sinkhorn algorithm

**Wed-Thu:** OT registration
- Implement `ot_register_sequence()`
- Test on simulated data
- Debug and optimize

**Fri:** Integration with SINDy
- Apply SINDy to OT-registered data
- Measure performance
- Visualize results

**Weekend:** Analysis
- Comprehensive evaluation
- Create result tables/plots

**Deliverable:** Notebook 20 complete, F1 > 0.80

---

### Week 3 (Nov 28 - Dec 4): Domain Adaptation 🚀

**Mon-Tue:** DA fundamentals
- Implement feature extractor
- Implement domain discriminator
- Test on toy data

**Wed-Thu:** Training loop
- Adversarial training implementation
- Hyperparameter tuning
- Convergence analysis

**Fri:** Evaluation
- Compare with OT
- Identify when DA works better

**Weekend:** Refinement
- Improve performance
- Create visualizations

**Deliverable:** Notebook 21 complete, F1 > 0.85

---

### Week 4 (Dec 5-11): Ensemble + Real Data 🎯

**Mon-Tue:** Ensemble methods
- Combine OT + DA
- Multiple initialization strategies
- Consensus algorithms

**Wed:** Real image preprocessing
- Process 51 TIFF files
- Extract 1D profiles
- Quality control

**Thu-Fri:** Real data analysis
- Apply all methods
- Discover equations
- Validate results

**Weekend:** Interpretation
- Physical meaning of coefficients
- Uncertainty quantification

**Deliverable:** Real data results, meaningful PDE discovered

---

### Week 5 (Dec 12-18): Comprehensive Evaluation 📊

**All week:**
- Run all methods on all datasets
- Statistical analysis (t-tests, confidence intervals)
- Ablation studies (what components matter?)
- Failure mode analysis
- Create all result tables
- Create all figures (publication quality)

**Deliverable:** Notebook 40 complete, all results documented

---

### Week 6 (Dec 19-25): Buffer & Polishing 🎨

**Mon-Wed:** Polish notebooks
- Add explanations
- Clean up code
- Add docstrings
- Create visualizations

**Thu-Fri:** Early report draft
- Introduction
- Methods overview

**Weekend:** Break (Christmas) 🎄

**Deliverable:** Draft report outline

---

### Week 7-8 (Dec 26 - Jan 8): Report Writing ✍️

**Structure (ICML format, ≤10 pages):**

1. **Introduction** (1 page)
   - Problem: PDE discovery from unregistered images
   - Challenge: Pixel correspondence lost
   - Approach: Optimal Transport + Domain Adaptation
   - Contributions:
     - First application of OT to PDE registration
     - Domain-adaptive SINDy algorithm
     - Validation on real laser experiments

2. **Background** (1 page)
   - SINDy basics
   - Registration problem
   - Why traditional methods fail

3. **Methods** (3 pages)
   - **Section 3.1: Optimal Transport Registration**
     - Wasserstein distance
     - Sequential alignment algorithm
     - Computational considerations

   - **Section 3.2: Domain-Adaptive SINDy**
     - Feature extraction
     - Adversarial training
     - Ensemble strategies

   - **Section 3.3: Implementation**
     - Datasets
     - Hyperparameters
     - Evaluation metrics

4. **Results** (3 pages)
   - **Section 4.1: Simulated Data**
     - Baseline performance
     - OT registration results
     - DA results
     - Ensemble results
     - Comparison table

   - **Section 4.2: Real Experimental Data**
     - Preprocessing
     - Discovered equations
     - Validation
     - Physical interpretation

   - **Section 4.3: Ablation Studies**
     - Effect of OT regularization
     - Effect of DA architecture
     - Failure modes

5. **Discussion** (1 page)
   - Key insights
   - When does each method work?
   - Limitations
   - Broader impact

6. **Conclusion** (0.5 page)
   - Summary
   - Future work

7. **Team Contributions** (0.5 page)
   - Member A: X%
   - Member B: Y%
   - Breakdown by task

**Daily goals:**
- Dec 26-28: Introduction + Background
- Dec 29-31: Methods
- Jan 1-3: Results
- Jan 4-5: Discussion + Conclusion
- Jan 6-7: Polish, proofread, format
- Jan 8: Final review, submit early

**Deliverable:** Final report PDF (Jan 8)

---

### Week 9 (Jan 9-13): Presentation 🎤

**Jan 9-10:** Create slides
- 15-minute presentation
- Clear narrative
- Key results highlighted
- Impressive visualizations

**Jan 11:** Practice
- Timing
- Transitions
- Q&A preparation

**Jan 12:** Final rehearsal

**Jan 13:** Pitch session! 🎯

**Deliverable:** Successful presentation, report submitted

---

## 🎯 Success Metrics

### Minimum Success (MUST ACHIEVE):
- ✅ Optimal Transport registration implemented
- ✅ Works on simulated data: F1 > 0.75
- ✅ Applied to real images: some meaningful equation
- ✅ Report completed on time (≤10 pages, ICML format)
- ✅ All code clean and documented

### Target Success (GOAL):
- ✅ OT + Domain Adaptation both working
- ✅ F1 > 0.85 on perturbed data
- ✅ Real data: physically meaningful PDE discovered
- ✅ Publication-quality figures
- ✅ Strong presentation

### Exceptional Success (STRETCH):
- ✅ F1 > 0.90 (ensemble methods)
- ✅ Theoretical analysis (generalization bounds)
- ✅ Real data: validation against known physics
- ✅ Conference-ready paper quality
- ✅ Open-source release

---

## 🛠️ Technical Setup

### Required Libraries

```bash
# Create fresh environment
conda create -n mldm python=3.10
conda activate mldm

# Core scientific computing
pip install numpy scipy matplotlib pandas

# PDE solving
pip install jax jaxlib  # For fast KS solver

# Optimal Transport
pip install POT  # Python Optimal Transport

# Deep Learning (for Domain Adaptation)
pip install torch torchvision

# Image processing
pip install Pillow tifffile scikit-image opencv-python

# SINDy (optional, we'll implement from scratch)
pip install pysindy  # For reference/comparison only

# Visualization
pip install seaborn plotly ipywidgets

# Jupyter
pip install jupyter notebook ipykernel

# Save environment
pip freeze > requirements.txt
```

### Recommended Resources

**Optimal Transport:**
- POT documentation: https://pythonot.github.io/
- Peyré & Cuturi (2019): "Computational Optimal Transport" (free PDF)
- Interactive tutorial: https://optimaltransport.github.io/

**Domain Adaptation:**
- PyTorch tutorials
- Transfer Learning guide

**SINDy:**
- Brunton et al. (2016) original paper
- PySINDy documentation (for inspiration)

---

## 📝 Notebook Template Structure

Every notebook should follow this clean structure:

```python
# ============================================
# NOTEBOOK TITLE
# ============================================

"""
Purpose: [One sentence]

What you'll learn:
1. [Concept 1]
2. [Concept 2]
3. [Practical skill]

Prerequisites: [None / Notebook XX]

Estimated time: [XX minutes]
"""

# ============================================
# 1. IMPORTS & SETUP
# ============================================

import numpy as np
import matplotlib.pyplot as plt
# ... all imports here

# Set random seed for reproducibility
np.random.seed(42)

# Plotting defaults
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

# ============================================
# 2. THEORY (SIMPLE EXPLANATION)
# ============================================

"""
[Visual, intuitive explanation with diagrams]
[No dense math unless necessary]
[Code examples to illustrate concepts]
"""

# ============================================
# 3. IMPLEMENTATION
# ============================================

def function_name(args):
    """
    Clear docstring explaining:
    - What it does
    - Parameters
    - Returns
    - Example usage
    """
    # Well-commented code
    pass

# ============================================
# 4. DEMONSTRATION
# ============================================

# Apply to toy example
# Visualize results
# Explain what we see

# ============================================
# 5. REAL APPLICATION
# ============================================

# Apply to our actual problem
# Measure performance
# Save results

# ============================================
# 6. SUMMARY
# ============================================

"""
Key takeaways:
- [Point 1]
- [Point 2]

Next steps:
- [Next notebook / next concept]
"""
```

---

## 🚨 Risk Management

### Risk 1: Optimal Transport is too slow
**Mitigation:**
- Use Sinkhorn (entropic regularization) instead of exact EMD
- Subsample data if needed
- Implement on GPU using torch
- **Fallback:** Use only on subset of data, focus on methodology

### Risk 2: Domain Adaptation doesn't improve results
**Mitigation:**
- Try different architectures
- Tune hyperparameters carefully
- Use simpler MMD instead of adversarial
- **Fallback:** Focus on OT, describe DA as future work

### Risk 3: Real images don't match KS equation
**Mitigation:**
- Realistic expectation: real physics might be more complex
- Focus on methodology demonstration
- Show qualitative improvements
- **Fallback:** Use as validation of method robustness, not equation discovery

### Risk 4: Time pressure
**Mitigation:**
- Weekly milestones with buffer
- Submit report early (Jan 8, not Jan 13)
- Prioritize: OT > DA > Ensemble
- **Fallback:** Cut ensemble methods if needed

### Risk 5: Hardware limitations
**Mitigation:**
- Use Google Colab (free GPU)
- Optimize code before scaling up
- Reduce dataset size for deep learning experiments
- **Fallback:** Use CPU-friendly methods (Sinkhorn is fast)

---

## ✅ Daily Checklist Template

**Week X, Day Y:**

Morning (3-4 hours):
- [ ] Task 1
- [ ] Task 2

Afternoon (3-4 hours):
- [ ] Task 3
- [ ] Task 4

Evening:
- [ ] Document progress
- [ ] Push to git
- [ ] Plan tomorrow

**End of day:** Save everything, commit code!

---

## 🎓 Learning Resources (Self-Contained)

You don't need previous knowledge! These notebooks will teach you:

### Notebook 01: PDEs from Scratch
- What is a derivative? (visual explanation)
- From ODEs to PDEs
- The KS equation explained
- Interactive simulation

### Notebook 02: SINDy from Scratch
- Linear regression review
- Sparse regression concept
- STLSQ algorithm step-by-step
- Implement your own SINDy

### Notebook 03: Optimal Transport from Scratch
- Intuitive analogy (moving dirt)
- 1D Wasserstein distance
- Cost matrices explained
- Sinkhorn algorithm walkthrough

### Notebook 04: Domain Adaptation from Scratch
- What is a "domain"?
- Transfer learning basics
- Adversarial training explained
- Simple PyTorch implementation

**Teaching philosophy:**
- Visual first, math second
- Code alongside theory
- Build intuition before formalism

---

## 🎯 Key Principles

1. **Self-Contained:** Every notebook runs independently
2. **Simple First:** Explain like teaching a beginner
3. **Clean Code:** Well-commented, modular, reusable
4. **Reproducible:** Random seeds, saved configs
5. **Visual:** Plots for everything
6. **Documented:** README, docstrings, comments

---

**Last Updated:** November 14, 2025
**Status:** Ready to start fresh implementation
**Next Action:** Create Notebook 00 (Quick Start Guide)

---

## 🚀 Quick Start (Tomorrow Morning)

1. **Install libraries** (1 hour)
2. **Create Notebook 00** - Quick overview (1 hour)
3. **Start Notebook 01** - PDE theory (2 hours)
4. **Weekend:** Notebooks 02-04 theory + data generation

**By Monday Nov 18:** Ready to start OT implementation!

Let's build this clean and simple! 💪
