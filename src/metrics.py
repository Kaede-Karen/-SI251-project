import numpy as np
import pandas as pd

def compute_portfolio_returns(returns, weights):
    """Compute portfolio return series from asset returns and weights"""
    return returns @ weights

def cumulative_pnl(portfolio_returns):
    """Cumulative profit and loss"""
    return np.cumsum(portfolio_returns)

def annualized_sharpe(portfolio_returns, rf=0.0, periods_per_year=252):
    """Annualized Sharpe ratio"""
    excess = portfolio_returns - rf / periods_per_year
    if np.std(excess) < 1e-12:
        return 0.0
    return np.sqrt(periods_per_year) * np.mean(excess) / np.std(excess)

def max_drawdown(portfolio_returns):
    """Maximum drawdown"""
    cum = np.cumprod(1 + portfolio_returns)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    return dd.min()

def hit_ratio(portfolio_returns):
    """Fraction of positive return days"""
    return np.mean(portfolio_returns > 0)

def compute_all_metrics(portfolio_returns):
    """Compute all performance metrics"""
    return {
        'total_return': np.sum(portfolio_returns),
        'annualized_return': np.mean(portfolio_returns) * 252,
        'annualized_vol': np.std(portfolio_returns) * np.sqrt(252),
        'sharpe_ratio': annualized_sharpe(portfolio_returns),
        'max_drawdown': max_drawdown(portfolio_returns),
        'hit_ratio': hit_ratio(portfolio_returns),
    }

def bootstrap_metrics(portfolio_returns, n_bootstrap=1000, seed=42):
    """Bootstrap confidence intervals for Sharpe ratio and other metrics"""
    rng = np.random.default_rng(seed)
    n = len(portfolio_returns)
    sharpe_samples = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        sample = portfolio_returns[idx]
        sharpe_samples.append(annualized_sharpe(sample))
    sharpe_samples = np.array(sharpe_samples)
    return {
        'sharpe_mean': np.mean(sharpe_samples),
        'sharpe_std': np.std(sharpe_samples),
        'sharpe_ci95': (np.percentile(sharpe_samples, 2.5),
                        np.percentile(sharpe_samples, 97.5)),
    }

def trading_strategy(spread_values, entry_z=1.0, exit_z=0.0):
    """Simple mean-reversion trading strategy

    Returns positions: +1 (long), -1 (short), 0 (neutral)
    """
    normalized = (spread_values - np.mean(spread_values)) / np.std(spread_values)
    position = np.zeros_like(normalized)
    in_position = 0
    for i in range(1, len(normalized)):
        if in_position == 0:
            if normalized[i] > entry_z:
                position[i] = -1  # short
                in_position = -1
            elif normalized[i] < -entry_z:
                position[i] = 1   # long
                in_position = 1
        elif in_position == 1:
            if normalized[i] > -exit_z:
                position[i] = 0
                in_position = 0
            else:
                position[i] = 1
        elif in_position == -1:
            if normalized[i] < exit_z:
                position[i] = 0
                in_position = 0
            else:
                position[i] = -1
    return position

def rolling_window_backtest(returns, window_size, model_class, model_kwargs,
                            step=63, n_bootstrap=100):
    """Rolling window backtesting with rebalancing

    Args:
        returns: T x n DataFrame of returns
        window_size: training window size (days)
        model_class: PPCAlgorithm class
        model_kwargs: dict of kwargs for model
        step: rebalancing frequency (days)
        n_bootstrap: number of bootstrap samples for CI

    Returns:
        dict of results
    """
    T, n = returns.shape
    dates = returns.index if isinstance(returns, pd.DataFrame) else np.arange(T)
    ret_array = np.asarray(returns)

    all_portfolio_returns = []
    all_weights = []
    all_spreads = []
    all_metrics_by_window = []

    for start in range(0, T - window_size - step, step):
        train_end = start + window_size
        test_end = min(train_end + step, T)

        train_returns = ret_array[start:train_end]
        test_returns = ret_array[train_end:test_end]

        if len(test_returns) == 0:
            break

        # Train
        model = model_class(**model_kwargs)
        try:
            model.fit(train_returns)
            weights = model.portfolio_weights()
        except Exception as e:
            print(f"Window {start}-{train_end}: training failed: {e}")
            continue

        # Test
        port_ret = test_returns @ weights
        all_portfolio_returns.append(port_ret)

        # Compute spread for trading strategy
        spread = test_returns @ model.x_
        all_spreads.append(spread)

        all_weights.append(weights)

        # Per-window metrics
        metrics = compute_all_metrics(port_ret)
        metrics['window_start'] = dates[start]
        metrics['window_end'] = dates[train_end]
        all_metrics_by_window.append(metrics)

    all_portfolio_returns = np.concatenate(all_portfolio_returns) if all_portfolio_returns else np.array([])
    all_spreads = np.concatenate(all_spreads) if all_spreads else np.array([])

    # Overall metrics
    if len(all_portfolio_returns) > 0:
        overall_metrics = compute_all_metrics(all_portfolio_returns)
        boot = bootstrap_metrics(all_portfolio_returns, n_bootstrap)
        overall_metrics.update(boot)
    else:
        overall_metrics = {}

    return {
        'portfolio_returns': all_portfolio_returns,
        'weights': all_weights,
        'spreads': all_spreads,
        'window_metrics': all_metrics_by_window,
        'overall_metrics': overall_metrics,
        'n_windows': len(all_weights),
    }

def sparsity_path_analysis(returns, model_class, model_kwargs_base,
                           k_range, n_bootstrap=100):
    """Sweep over sparsity levels k and compute metrics"""
    results = []
    for k in k_range:
        kwargs = {**model_kwargs_base, 'k_sparsity': k}
        model = model_class(**kwargs)
        try:
            model.fit(returns)
            weights = model.portfolio_weights()

            # In-sample portfolio returns
            port_ret = np.asarray(returns) @ weights
            metrics = compute_all_metrics(port_ret)
            boot = bootstrap_metrics(port_ret, n_bootstrap)
            metrics.update(boot)
            metrics['k'] = k
            metrics['nnz'] = np.sum(np.abs(weights) > 1e-6)
            metrics['converged'] = model.converged_
            metrics['n_iter'] = model.n_iterations_
            results.append(metrics)
        except Exception as e:
            print(f"k={k}: failed: {e}")
            results.append({'k': k, 'sharpe_ratio': np.nan, 'error': str(e)})

    return results
