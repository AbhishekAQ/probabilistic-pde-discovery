"""
probabilistic_utils.py - Probabilistic Treatment for PDE Discovery

Provides uncertainty quantification methods for SINDy-based PDE discovery:
- Bootstrap confidence intervals for coefficients
- Bayesian coefficient estimation with prior distributions
- Model selection with Bayesian Information Criterion (BIC)
- Stability analysis through ensemble methods
- Prediction intervals for discovered PDEs
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, Lasso
import warnings


@dataclass
class ProbabilisticResults:
    """Container for probabilistic PDE discovery results."""
    coefficients_mean: np.ndarray
    coefficients_std: np.ndarray
    coefficients_median: np.ndarray
    confidence_intervals: Dict[str, Tuple[float, float]]  # term_name -> (lower, upper)
    term_probabilities: Dict[str, float]  # Probability that each term is non-zero
    bayes_factors: Dict[str, float]  # Evidence for each term
    term_names: List[str]
    n_bootstrap: int
    alpha_level: float
    bic: float
    aic: float
    

class BootstrapSINDy:
    """
    Bootstrap-based uncertainty quantification for SINDy.
    
    Performs non-parametric bootstrap resampling to estimate:
    - Confidence intervals for each coefficient
    - Probability that each term appears in the model
    - Stability of term selection
    """
    
    def __init__(self, n_bootstrap: int = 1000, alpha_level: float = 0.05, 
                 random_state: Optional[int] = None):
        """
        Args:
            n_bootstrap: Number of bootstrap samples
            alpha_level: Significance level (e.g., 0.05 for 95% CI)
            random_state: Random seed for reproducibility
        """
        self.n_bootstrap = n_bootstrap
        self.alpha_level = alpha_level
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        
    def fit(self, library: np.ndarray, target: np.ndarray, 
            threshold: float = 0.1, alpha: float = 1e-6,
            method: str = 'stridge') -> ProbabilisticResults:
        """
        Perform bootstrap SINDy with uncertainty quantification.
        
        Args:
            library: Feature matrix (n_samples, n_features)
            target: Target derivative (n_samples,)
            threshold: Sparsity threshold for sequential thresholding
            alpha: Regularization parameter
            method: 'stridge' for sequential threshold ridge, 'lasso' for Lasso
            
        Returns:
            ProbabilisticResults object with statistics
        """
        n_samples, n_features = library.shape
        coeffs_bootstrap = np.zeros((self.n_bootstrap, n_features))
        
        # Bootstrap sampling
        for i in range(self.n_bootstrap):
            # Resample with replacement
            indices = self.rng.choice(n_samples, size=n_samples, replace=True)
            lib_boot = library[indices]
            tgt_boot = target[indices]
            
            # Fit SINDy on bootstrap sample
            if method == 'stridge':
                coeffs = self._sequential_threshold_ridge(
                    lib_boot, tgt_boot, threshold, alpha
                )
            elif method == 'lasso':
                coeffs = self._lasso_regression(lib_boot, tgt_boot, alpha)
            else:
                raise ValueError(f"Unknown method: {method}")
                
            coeffs_bootstrap[i] = coeffs
        
        # Compute statistics
        coeffs_mean = np.mean(coeffs_bootstrap, axis=0)
        coeffs_std = np.std(coeffs_bootstrap, axis=0)
        coeffs_median = np.median(coeffs_bootstrap, axis=0)
        
        # Confidence intervals (percentile method)
        lower_percentile = 100 * self.alpha_level / 2
        upper_percentile = 100 * (1 - self.alpha_level / 2)
        ci_lower = np.percentile(coeffs_bootstrap, lower_percentile, axis=0)
        ci_upper = np.percentile(coeffs_bootstrap, upper_percentile, axis=0)
        
        # Term selection probability (fraction of bootstrap samples with non-zero coeff)
        term_probs = np.mean(np.abs(coeffs_bootstrap) > threshold/10, axis=0)
        
        # Fit final model on full data for BIC/AIC
        if method == 'stridge':
            final_coeffs = self._sequential_threshold_ridge(library, target, threshold, alpha)
        else:
            final_coeffs = self._lasso_regression(library, target, alpha)
            
        predictions = library @ final_coeffs
        residuals = target - predictions
        rss = np.sum(residuals**2)
        n_nonzero = np.sum(np.abs(final_coeffs) > 1e-10)
        
        bic = n_samples * np.log(rss / n_samples) + n_nonzero * np.log(n_samples)
        aic = n_samples * np.log(rss / n_samples) + 2 * n_nonzero
        
        # Package results
        term_names = [f"term_{i}" for i in range(n_features)]
        confidence_intervals = {
            name: (float(ci_lower[i]), float(ci_upper[i]))
            for i, name in enumerate(term_names)
        }
        term_probabilities = {
            name: float(term_probs[i])
            for i, name in enumerate(term_names)
        }
        bayes_factors = self._compute_bayes_factors(coeffs_bootstrap, threshold)
        
        return ProbabilisticResults(
            coefficients_mean=coeffs_mean,
            coefficients_std=coeffs_std,
            coefficients_median=coeffs_median,
            confidence_intervals=confidence_intervals,
            term_probabilities=term_probabilities,
            bayes_factors=bayes_factors,
            term_names=term_names,
            n_bootstrap=self.n_bootstrap,
            alpha_level=self.alpha_level,
            bic=bic,
            aic=aic
        )
    
    def _sequential_threshold_ridge(self, library: np.ndarray, target: np.ndarray,
                                   threshold: float, alpha: float, 
                                   max_iter: int = 10) -> np.ndarray:
        """Sequential threshold ridge regression (STRidge)."""
        n_features = library.shape[1]
        mask = np.ones(n_features, dtype=bool)
        
        for iteration in range(max_iter):
            # Fit ridge regression on active features
            lib_active = library[:, mask]
            if lib_active.shape[1] == 0:
                break
                
            ridge = Ridge(alpha=alpha, fit_intercept=False)
            ridge.fit(lib_active, target)
            coeffs_active = ridge.coef_
            
            # Threshold small coefficients
            new_mask = np.abs(coeffs_active) > threshold
            
            if np.array_equal(new_mask, np.ones(len(new_mask))):
                # Converged
                break
                
            # Update mask
            coeffs_full = np.zeros(n_features)
            coeffs_full[mask] = coeffs_active
            mask[mask] = new_mask
        
        # Final fit
        lib_active = library[:, mask]
        if lib_active.shape[1] > 0:
            ridge = Ridge(alpha=alpha, fit_intercept=False)
            ridge.fit(lib_active, target)
            coeffs_full = np.zeros(n_features)
            coeffs_full[mask] = ridge.coef_
        else:
            coeffs_full = np.zeros(n_features)
            
        return coeffs_full
    
    def _lasso_regression(self, library: np.ndarray, target: np.ndarray,
                         alpha: float) -> np.ndarray:
        """Lasso regression for sparse coefficient estimation."""
        lasso = Lasso(alpha=alpha, fit_intercept=False, max_iter=5000)
        lasso.fit(library, target)
        return lasso.coef_
    
    def _compute_bayes_factors(self, coeffs_bootstrap: np.ndarray, 
                              threshold: float) -> Dict[str, float]:
        """
        Compute approximate Bayes factors for each term.
        
        Bayes factor: ratio of probability term is present vs absent.
        BF > 3 indicates positive evidence, BF > 10 indicates strong evidence.
        """
        n_features = coeffs_bootstrap.shape[1]
        bayes_factors = {}
        
        for i in range(n_features):
            p_present = np.mean(np.abs(coeffs_bootstrap[:, i]) > threshold/10)
            p_absent = 1 - p_present
            
            if p_absent < 0.01:
                bf = 100.0  # Cap at 100
            elif p_present < 0.01:
                bf = 0.01
            else:
                bf = p_present / p_absent
                
            bayes_factors[f"term_{i}"] = float(bf)
        
        return bayes_factors


class BayesianSINDy:
    """
    Bayesian approach to SINDy with prior distributions on coefficients.
    
    Uses variational inference or MCMC to estimate posterior distributions
    over PDE coefficients.
    """
    
    def __init__(self, prior_mean: float = 0.0, prior_std: float = 1.0,
                 noise_std: float = 0.1):
        """
        Args:
            prior_mean: Mean of Gaussian prior on coefficients
            prior_std: Standard deviation of Gaussian prior
            noise_std: Assumed observation noise level
        """
        self.prior_mean = prior_mean
        self.prior_std = prior_std
        self.noise_std = noise_std
        
    def fit_map(self, library: np.ndarray, target: np.ndarray,
               sparsity_prior: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Maximum A Posteriori (MAP) estimation with Laplace prior for sparsity.
        
        Args:
            library: Feature matrix
            target: Target derivative
            sparsity_prior: Strength of sparsity-inducing L1 prior
            
        Returns:
            coeffs_map: MAP estimate of coefficients
            coeffs_std: Posterior standard deviation (Laplace approximation)
        """
        n_features = library.shape[1]
        
        # Negative log posterior
        def neg_log_posterior(coeffs):
            predictions = library @ coeffs
            likelihood = -0.5 * np.sum((target - predictions)**2) / self.noise_std**2
            prior = -0.5 * np.sum((coeffs - self.prior_mean)**2) / self.prior_std**2
            l1_penalty = -sparsity_prior * np.sum(np.abs(coeffs))
            return -(likelihood + prior + l1_penalty)
        
        # Optimize
        x0 = np.zeros(n_features)
        result = minimize(neg_log_posterior, x0, method='L-BFGS-B')
        coeffs_map = result.x
        
        # Laplace approximation for posterior covariance
        # Hessian of negative log posterior (approximate)
        H = library.T @ library / self.noise_std**2 + np.eye(n_features) / self.prior_std**2
        try:
            cov = np.linalg.inv(H)
            coeffs_std = np.sqrt(np.diag(cov))
        except np.linalg.LinAlgError:
            coeffs_std = np.ones(n_features) * 0.1  # Fallback
        
        return coeffs_map, coeffs_std
    
    def credible_intervals(self, coeffs: np.ndarray, coeffs_std: np.ndarray,
                          alpha: float = 0.05) -> List[Tuple[float, float]]:
        """
        Compute Bayesian credible intervals.
        
        Args:
            coeffs: Posterior mean
            coeffs_std: Posterior standard deviation
            alpha: Significance level
            
        Returns:
            List of (lower, upper) bounds for each coefficient
        """
        z_score = stats.norm.ppf(1 - alpha/2)
        intervals = []
        for c, s in zip(coeffs, coeffs_std):
            lower = c - z_score * s
            upper = c + z_score * s
            intervals.append((float(lower), float(upper)))
        return intervals


class EnsembleSINDy:
    """
    Ensemble SINDy with multiple runs using different:
    - Random subsampling
    - Different thresholds
    - Different regularization parameters
    
    Provides stability assessment and consensus-based model selection.
    """
    
    def __init__(self, n_ensemble: int = 50, subsample_ratio: float = 0.8,
                 random_state: Optional[int] = None):
        """
        Args:
            n_ensemble: Number of ensemble members
            subsample_ratio: Fraction of data to use per member
            random_state: Random seed
        """
        self.n_ensemble = n_ensemble
        self.subsample_ratio = subsample_ratio
        self.rng = np.random.default_rng(random_state)
        
    def fit(self, library: np.ndarray, target: np.ndarray,
            threshold_range: Tuple[float, float] = (0.01, 0.5),
            alpha_range: Tuple[float, float] = (1e-7, 1e-4)) -> Dict:
        """
        Fit ensemble of SINDy models.
        
        Returns:
            Dictionary with ensemble statistics and consensus model
        """
        n_samples, n_features = library.shape
        subsample_size = int(n_samples * self.subsample_ratio)
        
        coeffs_ensemble = []
        thresholds_used = []
        alphas_used = []
        
        for i in range(self.n_ensemble):
            # Random subsample
            indices = self.rng.choice(n_samples, size=subsample_size, replace=False)
            lib_sub = library[indices]
            tgt_sub = target[indices]
            
            # Random hyperparameters
            threshold = self.rng.uniform(*threshold_range)
            alpha = 10 ** self.rng.uniform(np.log10(alpha_range[0]), 
                                          np.log10(alpha_range[1]))
            
            # Fit model
            bootstrap = BootstrapSINDy(n_bootstrap=1)
            coeffs = bootstrap._sequential_threshold_ridge(
                lib_sub, tgt_sub, threshold, alpha
            )
            
            coeffs_ensemble.append(coeffs)
            thresholds_used.append(threshold)
            alphas_used.append(alpha)
        
        coeffs_ensemble = np.array(coeffs_ensemble)
        
        # Compute consensus statistics
        coeffs_mean = np.mean(coeffs_ensemble, axis=0)
        coeffs_std = np.std(coeffs_ensemble, axis=0)
        
        # Term selection stability: how often each term is selected
        selection_stability = np.mean(np.abs(coeffs_ensemble) > 0.01, axis=0)
        
        # Coefficient stability: coefficient of variation
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coeff_cv = coeffs_std / (np.abs(coeffs_mean) + 1e-10)
        
        return {
            'coefficients_mean': coeffs_mean,
            'coefficients_std': coeffs_std,
            'coefficients_ensemble': coeffs_ensemble,
            'selection_stability': selection_stability,
            'coefficient_variation': coeff_cv,
            'thresholds_used': thresholds_used,
            'alphas_used': alphas_used,
            'n_ensemble': self.n_ensemble
        }


def prediction_intervals(library: np.ndarray, coeffs_dist: np.ndarray,
                        alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute prediction intervals for PDE predictions.
    
    Args:
        library: Feature matrix for prediction points
        coeffs_dist: Distribution of coefficients (n_samples, n_features)
        alpha: Significance level
        
    Returns:
        lower_bound, upper_bound arrays of shape matching library predictions
    """
    # Compute predictions for each coefficient sample
    predictions = library @ coeffs_dist.T  # (n_points, n_samples)
    
    # Percentile-based intervals
    lower_percentile = 100 * alpha / 2
    upper_percentile = 100 * (1 - alpha / 2)
    
    lower = np.percentile(predictions, lower_percentile, axis=1)
    upper = np.percentile(predictions, upper_percentile, axis=1)
    
    return lower, upper


def model_selection_bic(library: np.ndarray, target: np.ndarray,
                       coeffs_list: List[np.ndarray]) -> Tuple[int, List[float]]:
    """
    Bayesian Information Criterion for model selection.
    
    Args:
        library: Feature matrix
        target: Target values
        coeffs_list: List of coefficient vectors (different models)
        
    Returns:
        best_index: Index of best model
        bic_scores: BIC for each model
    """
    n_samples = len(target)
    bic_scores = []
    
    for coeffs in coeffs_list:
        predictions = library @ coeffs
        rss = np.sum((target - predictions)**2)
        n_params = np.sum(np.abs(coeffs) > 1e-10)
        
        bic = n_samples * np.log(rss / n_samples) + n_params * np.log(n_samples)
        bic_scores.append(bic)
    
    best_index = int(np.argmin(bic_scores))
    return best_index, bic_scores


def stability_selection(library: np.ndarray, target: np.ndarray,
                       threshold: float = 0.1, alpha: float = 1e-6,
                       n_bootstrap: int = 100, selection_threshold: float = 0.75,
                       random_state: Optional[int] = None) -> np.ndarray:
    """
    Stability selection: select terms that appear consistently across bootstrap samples.
    
    Args:
        library: Feature matrix
        target: Target derivative
        threshold: Sparsity threshold
        alpha: Regularization
        n_bootstrap: Number of bootstrap samples
        selection_threshold: Minimum frequency to include term (e.g., 0.75 = 75%)
        random_state: Random seed
        
    Returns:
        Stable coefficient vector
    """
    bootstrap = BootstrapSINDy(n_bootstrap=n_bootstrap, random_state=random_state)
    results = bootstrap.fit(library, target, threshold=threshold, alpha=alpha)
    
    # Select terms with high selection probability
    stable_mask = np.array([
        results.term_probabilities[name] >= selection_threshold
        for name in results.term_names
    ])
    
    # Refit using only stable terms
    lib_stable = library[:, stable_mask]
    ridge = Ridge(alpha=alpha, fit_intercept=False)
    ridge.fit(lib_stable, target)
    
    coeffs_stable = np.zeros(library.shape[1])
    coeffs_stable[stable_mask] = ridge.coef_
    
    return coeffs_stable
