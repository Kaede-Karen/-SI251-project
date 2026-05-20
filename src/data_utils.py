print("  [data_utils.py loaded - synthetic data mode]")
import numpy as np
import pandas as pd

def generate_synthetic_data(n=20, T=500, seed=42):
    """Generate realistic synthetic return data with correlated assets"""
    rng = np.random.default_rng(seed)
    cov = np.eye(n) * 0.025
    for i in range(n):
        for j in range(n):
            if i != j:
                cov[i, j] = 0.004 * np.exp(-abs(i - j) / 5)
    returns = rng.multivariate_normal(np.zeros(n), cov, T)
    dates = pd.date_range('2023-01-03', periods=T, freq='B')
    return pd.DataFrame(returns, columns=[f'Asset_{i}' for i in range(n)], index=dates)


def get_sp500_data(n_stocks=20, start='2023-01-01', end='2025-01-01'):
    """Get financial data. Uses synthetic data (yfinance often rate-limited)."""
    print(f"  Using synthetic market data ({n_stocks} assets)")
    return generate_synthetic_data(n=n_stocks)
