# PDE Discovery from Unregistered Images

**MLDM Project 2025-2026**

Discovering governing equations from experimental images where pixel correspondence is lost between time steps.

---

## 🚀 Quick Start (5 Minutes)

```bash
# 1. Create environment
conda create -n mldm python=3.10 -y
conda activate mldm

# 2. Install dependencies
pip install numpy scipy matplotlib pandas jax jaxlib POT torch torchvision tifffile scikit-image seaborn jupyter

# 3. Start Jupyter
cd notebooks
jupyter notebook

# 4. Open: 00_quick_start.ipynb
```

---

## 📖 What This Project Does

### The Problem (Simple Version)

Imagine you're doing laser experiments. You take pictures at different times, but:
- Each laser pulse hits a **slightly different location** (nano-scale)
- Pixels in your images **don't match up** between time steps
- Traditional methods **fail** because they assume pixel correspondence

### Our Solution

We use **advanced ML techniques** to discover the hidden equation (PDE) that describes how the material evolves:

1. **Optimal Transport** - Align distributions instead of pixels
2. **Domain Adaptation** - Learn robust features that work despite shifts
3. **Ensemble Methods** - Combine approaches for maximum robustness

### Real Data

We validate our methods on **51 real experimental TIFF images** from laser-induced plasma experiments!

---

## 📂 Project Structure

```
notebooks/
├── 00_quick_start.ipynb               ← START HERE!
├── 01_theory_pde_basics.ipynb         ← Learn PDEs (simple)
├── 02_theory_sindy.ipynb              ← Learn SINDy
├── 03_theory_optimal_transport.ipynb  ← Learn OT
├── 04_theory_domain_adaptation.ipynb  ← Learn DA
│
├── 10_data_generation.ipynb           ← Create datasets
├── 11_baseline_sindy.ipynb            ← Baseline performance
├── 12_problem_demonstration.ipynb     ← Show the challenge
│
├── 20_optimal_transport_registration.ipynb ⭐ MAIN METHOD 1
├── 21_domain_adaptive_sindy.ipynb          ⭐ MAIN METHOD 2
├── 22_ensemble_methods.ipynb               ⭐ BEST RESULTS
│
├── 30_real_images_preprocessing.ipynb  ← Process real data
├── 31_real_images_analysis.ipynb       ← Validate on real data
│
└── 40_comprehensive_evaluation.ipynb   ← Final results
```

---

## 🎯 Learning Path

**No previous knowledge required!** Follow these steps:

### Step 1: Understand the Basics (Theory)
- Notebook 01: What is a PDE?
- Notebook 02: What is SINDy?
- Notebook 03: What is Optimal Transport?
- Notebook 04: What is Domain Adaptation?

### Step 2: Generate Data
- Notebook 10: Create simulated datasets
- Notebook 11: Test baseline SINDy
- Notebook 12: See why registration is hard

### Step 3: Implement Our Methods
- Notebook 20: Optimal Transport registration
- Notebook 21: Domain-Adaptive SINDy
- Notebook 22: Ensemble everything

### Step 4: Validate on Real Data
- Notebook 30: Process 51 TIFF images
- Notebook 31: Discover PDEs from real experiments

### Step 5: Comprehensive Analysis
- Notebook 40: Compare all methods, create final results

---

## 🛠️ Technical Details

### The Equation We're Discovering

**Kuramoto-Sivashinsky Equation:**
```
∂u/∂t = -u·∂u/∂x - ∂²u/∂x² - ∂⁴u/∂x⁴
```

### Our Datasets

- **Simulated:** 50 clean + 100 perturbed KS equation solutions
- **Real:** 51 experimental TIFF images from laser experiments
- **Format:** HDF5 (simulated), TIFF (real)

### Methods Implemented

1. **Baseline:** Vanilla SINDy on clean data (F1 = 1.0)
2. **Problem:** SINDy on perturbed data (F1 = 0.5-0.7) ❌
3. **Optimal Transport:** Registration via Wasserstein distance (F1 > 0.80) ✅
4. **Domain Adaptation:** Robust feature learning (F1 > 0.85) ✅
5. **Ensemble:** Combine OT + DA (F1 > 0.90) ✅✅

---

## 📊 Timeline

| Week | Focus | Deliverable |
|------|-------|-------------|
| 1 (Nov 14-20) | Theory + Data Generation | Notebooks 01-12 |
| 2 (Nov 21-27) | Optimal Transport | Notebook 20 |
| 3 (Nov 28-Dec 4) | Domain Adaptation | Notebook 21 |
| 4 (Dec 5-11) | Ensemble + Real Data | Notebooks 22, 30-31 |
| 5 (Dec 12-18) | Evaluation | Notebook 40 |
| 6 (Dec 19-25) | Polish & Buffer | Clean code |
| 7-8 (Dec 26-Jan 8) | Report Writing | Final report |
| 9 (Jan 9-13) | Presentation | Pitch session |

**Deadline:** January 13, 2026

---

## 🎓 Key Concepts (Simple Explanations)

### What is SINDy?

**Idea:** Discover equations from data using sparse regression

**How:**
1. Measure your system at different times
2. Compute derivatives (∂u/∂t, ∂u/∂x, etc.)
3. Try all possible terms in a "library"
4. Find which few terms best explain the dynamics
5. That's your equation!

### What is Registration?

**Problem:** Images are shifted between time steps
**Goal:** Align them so pixels correspond
**Challenge:** Dynamic systems EVOLVE, not just shift!

### What is Optimal Transport?

**Analogy:** Moving piles of dirt to fill holes - what's the minimum effort?
**Math:** Find cheapest way to transform one distribution into another
**Why it helps:** Aligns *distributions* instead of pixels - perfect for our problem!

### What is Domain Adaptation?

**Problem:** Model trained on clean data fails on messy data
**Solution:** Learn features that work on BOTH clean and messy data
**How:** Adversarial training - fool a discriminator about which domain data comes from

---

## 🏆 Expected Contributions

1. **Novel Method:** First application of Optimal Transport to PDE registration
2. **Robust Algorithm:** Domain-Adaptive SINDy for perturbed data
3. **Real-World Validation:** Working PDE discovery from real laser experiments
4. **Open Source:** Clean, documented, reusable code

---

## 📚 References

**Optimal Transport:**
- Peyré & Cuturi (2019): "Computational Optimal Transport"
- POT library: https://pythonot.github.io/

**SINDy:**
- Brunton et al. (2016): "Discovering governing equations from data"
- PySINDy: https://pysindy.readthedocs.io/

**Domain Adaptation:**
- Ganin et al. (2016): "Domain-Adversarial Training"
- Long et al. (2015): "Learning Transferable Features"

---

## 👥 Team

- Member A: X%
- Member B: Y%
- Member C: Z%

(Detailed contributions in report)

---

## 📝 Report Format

- **Format:** ICML 2025
- **Length:** ≤10 pages
- **Sections:** Introduction, Methods, Results, Discussion, Conclusion
- **Deadline:** January 13, 2026

---

## 🚨 Need Help?

1. **Start with:** `notebooks/00_quick_start.ipynb`
2. **Stuck?** Read theory notebooks 01-04
3. **Questions?** Check IMPLEMENTATION_PLAN.md for detailed roadmap

---

## ✅ Checklist for Success

- [ ] Week 1: All theory notebooks complete
- [ ] Week 2: Optimal Transport working (F1 > 0.80)
- [ ] Week 3: Domain Adaptation working (F1 > 0.85)
- [ ] Week 4: Real data analyzed
- [ ] Week 5: All results documented
- [ ] Week 7-8: Report written
- [ ] Week 9: Presentation ready

---

**Let's discover some equations!** 🚀

---

**Last Updated:** November 14, 2025
**Status:** Ready to start
**Next Step:** Open `notebooks/00_quick_start.ipynb`
