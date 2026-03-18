#!/usr/bin/env python3
"""
Automated LaTeX report generation for probabilistic PDE discovery.

Generates a comprehensive report with methodology, statistical tables,
figures, comparative analysis, and interpretation of results.

Usage:
    python scripts/generate_report.py --results_file results.json --output report.tex
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import argparse
import json
from datetime import datetime
import numpy as np


LATEX_TEMPLATE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{float}
\usepackage{hyperref}
\usepackage{caption}
\usepackage{subcaption}

\title{Probabilistic Treatment of PDE Discovery from Image Sequences}
\author{%AUTHORS%}
\date{%DATE%}

\begin{document}

\maketitle

\begin{abstract}
We present a comprehensive probabilistic treatment of sparse identification of nonlinear dynamics (SINDy) applied to partial differential equation (PDE) discovery from image sequences. Our approach quantifies uncertainty in discovered PDEs through multiple methods: bootstrap confidence intervals, Bayesian coefficient estimation, ensemble methods, and stability selection. We apply these techniques to %DATA_DESCRIPTION% and provide rigorous statistical assessment of model reliability.
\end{abstract}

\section{Introduction}

Discovering governing equations from observational data is a fundamental challenge in scientific machine learning. The SINDy framework provides a data-driven approach to identify sparse dynamical systems, but traditional applications lack rigorous uncertainty quantification. This report addresses this gap by implementing and comparing multiple probabilistic methods for PDE discovery.

\subsection{Objectives}

\begin{enumerate}
    \item Quantify uncertainty in discovered PDE coefficients
    \item Assess stability of term selection across different conditions
    \item Compare multiple probabilistic inference methods
    \item Provide statistical evidence for discovered dynamics
\end{enumerate}

\section{Methodology}

\subsection{Problem Formulation}

Given a sequence of images representing a scalar field $u(x,y,t)$ at discrete time points $t_0, t_1, \ldots, t_T$, we seek to discover a PDE of the form:

\begin{equation}
    u_t = F(u, \nabla u, \nabla^2 u, \ldots)
\end{equation}

where $F$ is a sparse linear combination of basis functions (library terms).

\subsection{Library Construction}

We construct a library $\Theta(U)$ containing candidate terms:

\begin{itemize}
    \item \textbf{Polynomial terms:} $u, u^2, u^3, \ldots$
    \item \textbf{First derivatives:} $u_x, u_y$
    \item \textbf{Second derivatives:} $u_{xx}, u_{yy}, u_{xy}$
    \item \textbf{Laplacian:} $\Delta u = u_{xx} + u_{yy}$
    \item \textbf{Gradient squared:} $|\nabla u|^2 = u_x^2 + u_y^2$
    \item \textbf{Nonlinear combinations:} $u \cdot u_x, u \cdot u_y, u \cdot \Delta u$
    \item \textbf{Biharmonic:} $\nabla^4 u = u_{xxxx} + 2u_{xxyy} + u_{yyyy}$
\end{itemize}

The sparse regression problem becomes:
\begin{equation}
    u_t = \Theta(U) \xi + \epsilon
\end{equation}
where $\xi$ is the coefficient vector and $\epsilon$ represents noise.

\subsection{Probabilistic Methods}

\subsubsection{Bootstrap Confidence Intervals}

We employ non-parametric bootstrap with $N_{boot} = %N_BOOTSTRAP%$ samples to estimate:
\begin{itemize}
    \item Mean and standard deviation of coefficients
    \item $(1-\alpha)$ confidence intervals using percentile method
    \item Term selection probability: $P(\text{term selected}) = \frac{1}{N_{boot}} \sum_{i=1}^{N_{boot}} \mathbb{1}(|\xi_i| > \tau)$
\end{itemize}

where $\tau$ is a small threshold and $\mathbb{1}$ is the indicator function.

\subsubsection{Bayesian Estimation}

We use Maximum A Posteriori (MAP) estimation with:
\begin{itemize}
    \item Gaussian prior: $p(\xi) = \mathcal{N}(0, \sigma_{prior}^2 I)$
    \item Laplace prior for sparsity: $p(\xi) \propto \exp(-\lambda \|\xi\|_1)$
    \item Likelihood: $p(u_t | \xi, U) = \mathcal{N}(\Theta(U)\xi, \sigma_{noise}^2 I)$
\end{itemize}

Credible intervals are computed using the Laplace approximation to the posterior.

\subsubsection{Ensemble Methods}

We generate $N_{ensemble} = %N_ENSEMBLE%$ models using:
\begin{itemize}
    \item Random subsampling (%SUBSAMPLE_RATIO%\% of data)
    \item Randomized hyperparameters (threshold, regularization)
    \item Consensus averaging for robust coefficients
\end{itemize}

\subsubsection{Stability Selection}

Terms are selected if they appear in at least 75\% of bootstrap samples, ensuring robustness to sampling variability.

\subsection{Model Selection}

We use Bayesian Information Criterion (BIC) and Akaike Information Criterion (AIC):
\begin{align}
    \text{BIC} &= n \log(\text{RSS}/n) + k \log(n) \\
    \text{AIC} &= n \log(\text{RSS}/n) + 2k
\end{align}
where $n$ is sample size, $k$ is number of non-zero coefficients, and RSS is residual sum of squares.

\section{Results}

\subsection{Data Description}

%DATA_INFO%

\subsection{Discovered PDE}

The discovered PDE with %ALPHA_LEVEL%\% confidence intervals is:

\begin{equation}
    u_t = %DISCOVERED_EQUATION%
\end{equation}

%COEFFICIENT_TABLE%

\subsection{Statistical Assessment}

\subsubsection{Model Performance}

\begin{table}[H]
\centering
\caption{Performance metrics across different probabilistic methods}
\begin{tabular}{lccc}
\toprule
Method & $R^2$ & RMSE & Active Terms \\
\midrule
%PERFORMANCE_TABLE%
\bottomrule
\end{tabular}
\end{table}

\subsubsection{Model Selection Criteria}

\begin{itemize}
    \item BIC: %BIC%
    \item AIC: %AIC%
\end{itemize}

Lower values indicate better model fit with appropriate complexity penalty.

\subsection{Uncertainty Quantification}

\subsubsection{Term Selection Stability}

Table~\ref{tab:term_stability} shows the probability that each term is selected across bootstrap samples, providing a measure of feature importance and stability.

%STABILITY_TABLE%

\subsubsection{Bayes Factors}

Bayes factors quantify evidence for each term:
\begin{itemize}
    \item BF $>$ 10: Strong evidence
    \item BF $>$ 3: Positive evidence
    \item BF $<$ 1: Evidence against inclusion
\end{itemize}

%BAYES_FACTORS_TABLE%

\subsection{Visualization}

\begin{figure}[H]
\centering
\includegraphics[width=\textwidth]{%PLOT_FILE%}
\caption{Comprehensive probabilistic analysis: (a) Coefficient comparison across methods, (b) Bootstrap confidence intervals, (c) Term selection probability, (d) Bayes factors, (e) Prediction accuracy, (f) Prediction intervals, (g) Bootstrap coefficient distribution.}
\label{fig:results}
\end{figure}

\section{Discussion}

\subsection{Key Findings}

%DISCUSSION_KEY_FINDINGS%

\subsection{Coefficient Interpretation}

%COEFFICIENT_INTERPRETATION%

\subsection{Model Reliability}

The probabilistic treatment provides several indicators of model reliability:

\begin{enumerate}
    \item \textbf{Narrow confidence intervals} indicate well-determined coefficients
    \item \textbf{High selection probability} ($>0.75$) suggests stable term selection
    \item \textbf{Large Bayes factors} ($>10$) provide strong evidence for term inclusion
    \item \textbf{Agreement across methods} (Bootstrap, Bayesian, Ensemble) validates robustness
\end{enumerate}

%RELIABILITY_ASSESSMENT%

\subsection{Comparison with Deterministic SINDy}

Traditional SINDy provides point estimates without uncertainty quantification. Our probabilistic approach reveals:

\begin{itemize}
    \item Confidence intervals that capture estimation uncertainty
    \item Terms with marginal evidence that might be false positives
    \item Sensitivity to hyperparameter choices through ensemble analysis
    \item Prediction intervals for forward simulations
\end{itemize}

\section{Conclusion}

We have demonstrated a comprehensive probabilistic framework for PDE discovery from image sequences. The approach provides:

\begin{enumerate}
    \item Rigorous uncertainty quantification through multiple independent methods
    \item Statistical evidence for discovered dynamics via Bayes factors
    \item Robustness assessment through ensemble and stability selection
    \item Prediction intervals for model validation
\end{enumerate}

This probabilistic treatment transforms PDE discovery from a point estimation problem into a full inference framework, enabling scientific conclusions with quantified confidence.

\subsection{Future Work}

Potential extensions include:
\begin{itemize}
    \item Full Bayesian inference via MCMC or variational methods
    \item Hierarchical models for multi-experiment data
    \item Active learning for optimal data collection
    \item Uncertainty propagation to forward simulations
\end{itemize}

\section*{Appendix: Hyperparameters}

\begin{table}[H]
\centering
\caption{Hyperparameters used in probabilistic PDE discovery}
\begin{tabular}{ll}
\toprule
Parameter & Value \\
\midrule
%HYPERPARAMETERS_TABLE%
\bottomrule
\end{tabular}
\end{table}

\end{document}
"""


def load_results(results_path: Path) -> dict:
    """Load probabilistic results JSON."""
    with open(results_path) as f:
        return json.load(f)


def format_equation(term_names, coefficients, confidence_intervals, threshold=0.01):
    """Format discovered PDE equation with confidence intervals."""
    equation_parts = []
    
    for term, coeff, ci in zip(term_names, coefficients, confidence_intervals.values()):
        if abs(coeff) > threshold:
            # Format coefficient with CI
            sign = '+' if coeff > 0 else ''
            term_str = f"{sign}{coeff:.4f}_{{\,[{ci[0]:.4f}, {ci[1]:.4f}]}}" + r" \cdot " + term.replace('_', r'\_')
            equation_parts.append(term_str)
    
    if not equation_parts:
        return "0"
    
    equation = ' '.join(equation_parts)
    # Clean up first plus sign
    equation = equation.lstrip('+')
    
    return equation


def generate_coefficient_table(results):
    """Generate LaTeX table of coefficients with statistics."""
    bootstrap = results['bootstrap']
    bayesian = results['bayesian']
    ensemble = results['ensemble']
    
    term_names = results['library']['term_names']
    
    table = r"""
\begin{table}[H]
\centering
\caption{Discovered PDE coefficients with uncertainty quantification}
\label{tab:coefficients}
\begin{tabular}{lcccccc}
\toprule
Term & Bootstrap & Bootstrap & Bayesian & Ensemble & Selection & Bayes \\
     & Mean & 95\% CI & MAP & Mean & Prob. & Factor \\
\midrule
"""
    
    for i, term in enumerate(term_names):
        coeff_boot = bootstrap['coefficients_mean'][i]
        ci = bootstrap['confidence_intervals'][term]
        coeff_bayes = bayesian['coefficients_map'][i]
        coeff_ens = ensemble['coefficients_mean'][i]
        prob = bootstrap['term_probabilities'][term]
        bf = bootstrap['bayes_factors'][term]
        
        # Only show significant terms
        if prob > 0.1 or abs(coeff_boot) > 0.01:
            term_latex = term.replace('_', r'\_')
            ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            table += f"{term_latex} & {coeff_boot:.4f} & {ci_str} & {coeff_bayes:.4f} & {coeff_ens:.4f} & {prob:.2f} & {bf:.2f} \\\\\n"
    
    table += r"""\bottomrule
\end{tabular}
\end{table}
"""
    return table


def generate_stability_table(results):
    """Generate term stability table."""
    term_names = results['library']['term_names']
    probs = results['bootstrap']['term_probabilities']
    stability = results['ensemble']['selection_stability']
    
    table = r"""
\begin{table}[H]
\centering
\caption{Term selection stability across different methods}
\label{tab:term_stability}
\begin{tabular}{lccc}
\toprule
Term & Bootstrap Prob. & Ensemble Stability & Classification \\
\midrule
"""
    
    for i, term in enumerate(term_names):
        prob = probs[term]
        stab = stability[i]
        
        if prob > 0.75:
            classification = "Highly Stable"
        elif prob > 0.5:
            classification = "Moderately Stable"
        elif prob > 0.25:
            classification = "Weakly Stable"
        else:
            classification = "Unstable"
        
        if prob > 0.1:
            term_latex = term.replace('_', r'\_')
            table += f"{term_latex} & {prob:.3f} & {stab:.3f} & {classification} \\\\\n"
    
    table += r"""\bottomrule
\end{tabular}
\end{table}
"""
    return table


def generate_bayes_factors_table(results):
    """Generate Bayes factors interpretation table."""
    term_names = results['library']['term_names']
    bfs = results['bootstrap']['bayes_factors']
    
    table = r"""
\begin{table}[H]
\centering
\caption{Bayes factors for evidence assessment}
\label{tab:bayes_factors}
\begin{tabular}{lcc}
\toprule
Term & Bayes Factor & Evidence \\
\midrule
"""
    
    for term in term_names:
        bf = bfs[term]
        
        if bf > 10:
            evidence = "Strong"
        elif bf > 3:
            evidence = "Positive"
        elif bf > 1:
            evidence = "Weak"
        else:
            evidence = "Against"
        
        if bf > 1 or bfs[term] > 0.5:
            term_latex = term.replace('_', r'\_')
            table += f"{term_latex} & {bf:.2f} & {evidence} \\\\\n"
    
    table += r"""\bottomrule
\end{tabular}
\end{table}
"""
    return table


def generate_performance_table(results):
    """Generate performance comparison table."""
    methods = ['bootstrap', 'bayesian', 'ensemble', 'stability_selection']
    method_names = ['Bootstrap', 'Bayesian MAP', 'Ensemble', 'Stability Selection']
    
    table_rows = []
    for method, name in zip(methods, method_names):
        r2 = results[method]['r2']
        rmse = results[method]['rmse']
        
        # Count active terms
        if method == 'stability_selection':
            coeffs = results[method]['coefficients']
        elif method == 'bayesian':
            coeffs = results[method]['coefficients_map']
        else:
            coeffs = results[method]['coefficients_mean']
        
        n_active = sum(1 for c in coeffs if abs(c) > 0.01)
        
        table_rows.append(f"{name} & {r2:.4f} & {rmse:.6f} & {n_active} \\\\")
    
    return '\n'.join(table_rows)


def generate_discussion(results):
    """Generate discussion text based on results."""
    term_names = results['library']['term_names']
    probs = results['bootstrap']['term_probabilities']
    bfs = results['bootstrap']['bayes_factors']
    
    # Find significant terms
    significant = [(term, probs[term], bfs[term]) 
                  for term in term_names 
                  if probs[term] > 0.5]
    
    significant.sort(key=lambda x: x[1], reverse=True)
    
    key_findings = "The probabilistic analysis reveals the following key findings:\n\n\\begin{itemize}\n"
    
    if significant:
        key_findings += f"    \\item {len(significant)} terms show strong evidence (selection probability $>$ 0.5):\n"
        key_findings += "    \\begin{itemize}\n"
        for term, prob, bf in significant[:5]:  # Top 5
            term_latex = term.replace('_', r'\_')
            key_findings += f"        \\item {term_latex}: P(selected) = {prob:.3f}, BF = {bf:.2f}\n"
        key_findings += "    \\end{itemize}\n"
    
    # Model agreement
    r2_vals = [results[m]['r2'] for m in ['bootstrap', 'bayesian', 'ensemble', 'stability_selection']]
    r2_std = np.std(r2_vals)
    
    if r2_std < 0.01:
        key_findings += f"    \\item Strong agreement across methods ($R^2$ std = {r2_std:.4f}), indicating robust discovery\n"
    else:
        key_findings += f"    \\item Moderate variability across methods ($R^2$ std = {r2_std:.4f}), suggesting sensitivity to method choice\n"
    
    key_findings += "\\end{itemize}"
    
    # Coefficient interpretation
    interpretation = "\\subsubsection{Physical Interpretation}\n\n"
    
    if any('laplacian' in term and probs[term] > 0.5 for term in term_names):
        interpretation += "The strong presence of the Laplacian term suggests diffusive dynamics. "
    
    if any('biharmonic' in term and probs[term] > 0.5 for term in term_names):
        interpretation += "The biharmonic term indicates fourth-order smoothing, common in thin-film and phase-field models. "
    
    if any(('u*u_x' in term or 'u*u_y' in term) and probs[term] > 0.5 for term in term_names):
        interpretation += "Nonlinear advection terms ($u \\cdot \\nabla u$) suggest transport or wave-like behavior. "
    
    # Reliability assessment
    reliability = "The model demonstrates "
    
    high_prob_terms = sum(1 for p in probs.values() if p > 0.75)
    if high_prob_terms >= 3:
        reliability += "\\textbf{high reliability} with multiple terms showing selection probability $>$ 0.75. "
    else:
        reliability += "\\textbf{moderate reliability} with limited high-confidence terms. "
    
    strong_bf = sum(1 for bf in bfs.values() if bf > 10)
    if strong_bf >= 2:
        reliability += f"{strong_bf} terms have strong Bayes factor evidence (BF $>$ 10). "
    
    return key_findings, interpretation, reliability


def generate_report(results_path: Path, output_path: Path, 
                   authors: str = "Research Team",
                   data_description: str = "image sequence data"):
    """Generate complete LaTeX report."""
    
    # Load results
    results = load_results(results_path)
    
    # Get metadata
    metadata = results['metadata']
    
    # Start with template
    report = LATEX_TEMPLATE
    
    # Fill in basic info
    report = report.replace('%AUTHORS%', authors)
    report = report.replace('%DATE%', datetime.now().strftime('%B %d, %Y'))
    report = report.replace('%DATA_DESCRIPTION%', data_description)
    
    # Methodology parameters
    report = report.replace('%N_BOOTSTRAP%', str(metadata['n_bootstrap']))
    report = report.replace('%N_ENSEMBLE%', str(metadata['n_ensemble']))
    report = report.replace('%SUBSAMPLE_RATIO%', '80')
    report = report.replace('%ALPHA_LEVEL%', str(int((1 - metadata['alpha_level']) * 100)))
    
    # Data info
    data_info = f"""The dataset consists of {metadata['data_shape'][0]} frames of size {metadata['data_shape'][1]} × {metadata['data_shape'][2]} pixels. 
Temporal resolution: $\\Delta t = {metadata['dt']}$. 
Spatial resolution: $\\Delta x = {metadata['dx']}$, $\\Delta y = {metadata['dy']}$.
Case: {metadata['case_name']}."""
    report = report.replace('%DATA_INFO%', data_info)
    
    # Discovered equation
    term_names = results['library']['term_names']
    coeffs = results['bootstrap']['coefficients_mean']
    cis = results['bootstrap']['confidence_intervals']
    equation = format_equation(term_names, coeffs, cis)
    report = report.replace('%DISCOVERED_EQUATION%', equation)
    
    # Tables
    report = report.replace('%COEFFICIENT_TABLE%', generate_coefficient_table(results))
    report = report.replace('%PERFORMANCE_TABLE%', generate_performance_table(results))
    report = report.replace('%STABILITY_TABLE%', generate_stability_table(results))
    report = report.replace('%BAYES_FACTORS_TABLE%', generate_bayes_factors_table(results))
    
    # Model selection
    report = report.replace('%BIC%', f"{results['bootstrap']['bic']:.2f}")
    report = report.replace('%AIC%', f"{results['bootstrap']['aic']:.2f}")
    
    # Plot file (assume same directory)
    plot_file = str(results_path).replace('_probabilistic_results.json', '_probabilistic_plots.png')
    report = report.replace('%PLOT_FILE%', plot_file)
    
    # Discussion
    key_findings, interpretation, reliability = generate_discussion(results)
    report = report.replace('%DISCUSSION_KEY_FINDINGS%', key_findings)
    report = report.replace('%COEFFICIENT_INTERPRETATION%', interpretation)
    report = report.replace('%RELIABILITY_ASSESSMENT%', reliability)
    
    # Hyperparameters table
    hyper_table = f"""Threshold & {metadata['threshold']} \\\\
Regularization ($\\alpha$) & {metadata['alpha']} \\\\
Bootstrap samples & {metadata['n_bootstrap']} \\\\
Ensemble members & {metadata['n_ensemble']} \\\\
Significance level & {metadata['alpha_level']} \\\\
Time step ($\\Delta t$) & {metadata['dt']} \\\\
Spatial step ($\\Delta x$) & {metadata['dx']} \\\\
Spatial step ($\\Delta y$) & {metadata['dy']} \\\\"""
    report = report.replace('%HYPERPARAMETERS_TABLE%', hyper_table)
    
    # Write output
    with open(output_path, 'w') as f:
        f.write(report)
    
    print(f"Report generated: {output_path}")
    print(f"Compile with: pdflatex {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate probabilistic PDE discovery report')
    parser.add_argument('--results_file', type=str, required=True,
                       help='Path to probabilistic results JSON')
    parser.add_argument('--output', type=str, default=None,
                       help='Output LaTeX file path')
    parser.add_argument('--authors', type=str, default='Research Team',
                       help='Author names')
    parser.add_argument('--data_description', type=str, 
                       default='synthetic image sequence data',
                       help='Description of the dataset')
    
    args = parser.parse_args()
    
    results_path = Path(args.results_file)
    
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = results_path.parent / results_path.name.replace('.json', '_report.tex')
    
    generate_report(results_path, output_path, 
                   authors=args.authors,
                   data_description=args.data_description)


if __name__ == '__main__':
    main()
