"""Main experiment script for Modified PPC Algorithm

Modifications to original paper:
1. Long-only + budget constraint (instead of unit norm)
2. Sparsity path analysis with bootstrap confidence intervals
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ppc_algorithm import PPCAlgorithm
from src.metrics import (compute_all_metrics, bootstrap_metrics,
                         sparsity_path_analysis)
from src.data_utils import get_sp500_data

RESULTS_DIR = Path(__file__).resolve().parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)


def experiment_1_algorithm_comparison(returns):
    """Compare original vs modified PPC on the same data"""
    print("=" * 60)
    print("Experiment 1: Original vs Modified PPC Algorithm")
    print("=" * 60)

    configs = {
        'Original (unit norm)': {
            'proxy': 'crossing', 'gamma': 0.001, 'q_lags': 3,
            'k_sparsity': 10, 'use_long_only': False, 'use_budget': False
        },
        'Modified (budget + long-only)': {
            'proxy': 'crossing', 'gamma': 0.001, 'q_lags': 3,
            'k_sparsity': 10, 'use_long_only': True, 'use_budget': True
        },
    }

    results = {}
    for name, kwargs in configs.items():
        print(f"\nRunning: {name}")
        model = PPCAlgorithm(**kwargs)
        model.fit(returns)

        weights = model.portfolio_weights()
        port_ret = np.asarray(returns) @ weights
        metrics = compute_all_metrics(port_ret)
        boot = bootstrap_metrics(port_ret, 500)

        results[name] = {
            'weights': weights,
            'portfolio_returns': port_ret,
            'metrics': metrics,
            'bootstrap': boot,
            'converged': model.converged_,
            'n_iter': model.n_iterations_,
            'nnz': np.sum(np.abs(weights) > 1e-6),
        }

        print(f"  Converged: {model.converged_} ({model.n_iterations_} iterations)")
        print(f"  Sharpe: {metrics['sharpe_ratio']:.4f}")
        print(f"  Sharpe CI95: [{boot['sharpe_ci95'][0]:.4f}, {boot['sharpe_ci95'][1]:.4f}]")
        print(f"  #Assets (nnz): {results[name]['nnz']}")
        print(f"  Max DD: {metrics['max_drawdown']:.4f}")
        print(f"  Hit Ratio: {metrics['hit_ratio']:.4f}")

    # --- Plot: 3-panel figure (no table - table goes in LaTeX) ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    # Left: Cumulative PnL
    ax = axes[0]
    for name, res in results.items():
        cum_pnl = np.cumsum(res['portfolio_returns'])
        ax.plot(cum_pnl, label=name)
    ax.set_title('Cumulative P&L')
    ax.set_xlabel('Trading Day')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Center: Weights bar chart
    ax = axes[1]
    x_idx = np.arange(len(next(iter(results.values()))['weights']))
    width = 0.35
    for i, (name, res) in enumerate(results.items()):
        ax.bar(x_idx + i * width, res['weights'], width, label=name, alpha=0.7)
    ax.set_title('Portfolio Weights')
    ax.set_xlabel('Asset Index')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Right: Sharpe ratio with CI
    ax = axes[2]
    names = list(results.keys())
    sharpe_vals = [results[n]['metrics']['sharpe_ratio'] for n in names]
    ci_low = [results[n]['bootstrap']['sharpe_ci95'][0] for n in names]
    ci_high = [results[n]['bootstrap']['sharpe_ci95'][1] for n in names]
    yerr_low = np.array(sharpe_vals) - np.array(ci_low)
    yerr_high = np.array(ci_high) - np.array(sharpe_vals)
    ax.bar(names, sharpe_vals, yerr=[yerr_low, yerr_high], capsize=10, alpha=0.7)
    ax.set_title('Sharpe Ratio with 95% CI')
    ax.set_ylabel('Sharpe Ratio')
    ax.grid(alpha=0.3)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha='right')

    plt.tight_layout()
    path = RESULTS_DIR / 'experiment1_comparison.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"\nSaved: {path}")

    return results


def experiment_3_bootstrap_stability(returns):
    """Bootstrap analysis of portfolio stability"""
    print("\n" + "=" * 60)
    print("Experiment 3: Bootstrap Stability Analysis")
    print("=" * 60)

    base_kwargs = {
        'proxy': 'crossing', 'gamma': 0.001, 'q_lags': 3,
        'k_sparsity': 10, 'use_long_only': True, 'use_budget': True
    }

    rng = np.random.default_rng(42)
    T = len(returns)
    n_boot = 50

    all_sharpes = []
    all_weights = []

    for i in range(n_boot):
        idx = rng.integers(0, T, int(T * 0.8))
        boot_returns = returns.iloc[idx] if isinstance(returns, pd.DataFrame) else returns[idx]
        try:
            model = PPCAlgorithm(**base_kwargs)
            model.fit(boot_returns)
            w = model.portfolio_weights()
            port_ret = np.asarray(boot_returns) @ w
            sr = compute_all_metrics(port_ret)['sharpe_ratio']
            all_sharpes.append(sr)
            all_weights.append(w)
        except Exception as e:
            print(f"Bootstrap {i}: {e}")

    all_sharpes = np.array(all_sharpes)
    all_weights = np.array(all_weights)

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Sharpe distribution
    ax = axes[0]
    ax.hist(all_sharpes, bins=30, alpha=0.7, edgecolor='black')
    ax.axvline(np.mean(all_sharpes), color='red', linestyle='--',
               label=f"Mean: {np.mean(all_sharpes):.3f}")
    ax.axvline(np.percentile(all_sharpes, 2.5), color='gray', linestyle=':',
               label=f"95% CI: [{np.percentile(all_sharpes, 2.5):.3f}, "
                     f"{np.percentile(all_sharpes, 97.5):.3f}]")
    ax.axvline(np.percentile(all_sharpes, 97.5), color='gray', linestyle=':')
    ax.set_title(f'Sharpe Ratio Distribution (n_boot={n_boot})')
    ax.set_xlabel('Sharpe Ratio')
    ax.set_ylabel('Frequency')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Weight stability
    ax = axes[1]
    mean_w = np.mean(all_weights, axis=0)
    std_w = np.std(all_weights, axis=0)
    x_idx = np.arange(len(mean_w))
    ax.bar(x_idx, mean_w, yerr=std_w, capsize=5, alpha=0.7)
    ax.set_title('Portfolio Weights (mean +/- std over bootstrap)')
    ax.set_xlabel('Asset Index')
    ax.set_ylabel('Weight')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = RESULTS_DIR / 'experiment3_bootstrap_stability.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

    print(f"\nBootstrap Results (n={n_boot}):")
    print(f"  Mean Sharpe: {np.mean(all_sharpes):.4f}")
    print(f"  Std Sharpe:  {np.std(all_sharpes):.4f}")
    print(f"  95% CI:      [{np.percentile(all_sharpes, 2.5):.4f}, "
          f"{np.percentile(all_sharpes, 97.5):.4f}]")
    print(f"  Weight stability (mean std): {np.mean(std_w):.4f}")

    return all_sharpes, all_weights, mean_w, std_w


def main():
    print("=" * 60)
    print("PPC Algorithm: Original vs Modified (Long-Only + Budget Constraint)")
    print("Course Project: Large-Scale Optimization in Finance")
    print("=" * 60)

    # Load data
    print("\n[Loading data...]")
    returns = get_sp500_data(n_stocks=20)
    print(f"  Shape: {returns.shape}")
    print(f"  Date range: {returns.index[0].date()} to {returns.index[-1].date()}")

    # Experiment 1: Algorithm comparison
    exp1_results = experiment_1_algorithm_comparison(returns)

    # Experiment 2: Sparsity path
    k_range = list(range(1, min(11, returns.shape[1] + 1)))
    base_kwargs = {
        'proxy': 'crossing', 'gamma': 0.001, 'q_lags': 3,
        'use_long_only': True, 'use_budget': True
    }
    exp2_df = sparsity_path_analysis(
        returns, PPCAlgorithm, base_kwargs, k_range, n_bootstrap=100
    )
    # Sparsity path plot
    fig, ax = plt.subplots(figsize=(8, 5))
    if isinstance(exp2_df, list):
        df = pd.DataFrame(exp2_df)
    else:
        df = exp2_df
    valid = df['sharpe_ratio'].notna() if 'sharpe_ratio' in df.columns else pd.Series([True]*len(df))
    if valid.any():
        ax.errorbar(df.loc[valid, 'k'], df.loc[valid, 'sharpe_ratio'],
                    yerr=df.loc[valid, 'sharpe_std'], capsize=5, marker='o')
        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax.set_title('Sharpe Ratio vs Sparsity Level k (Modified PPC)')
    ax.set_xlabel('k (max #assets)')
    ax.set_ylabel('Sharpe Ratio')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = RESULTS_DIR / 'experiment2_sparsity_path.png'
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved: {path}")

    # Experiment 3: Bootstrap stability
    exp3_sharpes, exp3_weights, _, _ = experiment_3_bootstrap_stability(returns)

    # Save numerical results
    summary = {
        'experiment1': {
            name: {
                'sharpe': res['metrics']['sharpe_ratio'],
                'sharpe_ci95': list(res['bootstrap']['sharpe_ci95']),
                'ann_return': res['metrics']['annualized_return'],
                'ann_vol': res['metrics']['annualized_vol'],
                'max_dd': res['metrics']['max_drawdown'],
                'hit_ratio': res['metrics']['hit_ratio'],
                'nnz': int(res['nnz']),
                'converged': res['converged'],
            }
            for name, res in exp1_results.items()
        },
        'experiment3_bootstrap': {
            'mean_sharpe': float(np.mean(exp3_sharpes)),
            'std_sharpe': float(np.std(exp3_sharpes)),
            'ci95': [float(np.percentile(exp3_sharpes, 2.5)),
                     float(np.percentile(exp3_sharpes, 97.5))],
        }
    }
    json_path = RESULTS_DIR / 'numerical_results.json'
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved numerical results: {json_path}")
    print(f"\nAll results saved to: {RESULTS_DIR}")


if __name__ == '__main__':
    main()
