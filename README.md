# Modified PPC Algorithm for Mean-Reverting Portfolios

**SI251: Convex Optimization — Course Project**

Implementation of a modified PPC (Predictability, Portmanteau criterion, Crossing statistics) algorithm for constructing mean-reverting portfolios with sparsity and volatility constraints. Extends the original framework by Mousavi & Michailidis (2024) with two modifications:

1. **Long-only and budget constraints** — replaces the unit-norm constraint $x^\top x = 1$ with $\mathbf{1}^\top x = 1$ and $x \ge 0$, changing the $y$-subproblem to a sparse simplex projection.
2. **Sparsity path analysis** — systematic sweep over $k = 1,\dots,n$ with bootstrap 95\% confidence intervals to guide selection of the sparsity parameter.

## File Structure

```
├── experiment.py              # Entry point: runs 4 experiments
├── src/
│   ├── ppc_algorithm.py       # PPC penalty decomposition algorithm
│   ├── simplex_projection.py  # Sparse simplex projection operator
│   ├── metrics.py             # Sharpe ratio, drawdown, bootstrap
│   └── data_utils.py          # Synthetic market data generator
└── results/                   # Generated figures and numerical data
```

## Module Descriptions

### `src/ppc_algorithm.py`
Core algorithm implementing the penalty decomposition framework with block coordinate descent. The `PPCAlgorithm` class supports both the original ($x^\top x = 1$) and modified ($\mathbf{1}^\top x = 1$, $x \ge 0$) formulations via the `use_long_only` and `use_budget` flags. The $x$-subproblem QCQP is solved via SDP dual (1D golden-section search).

### `src/simplex_projection.py`
Euclidean projection onto the probability simplex, and its $k$-sparse variant that searches over candidate support sizes $1,\dots,k$ to minimize projection error.

### `src/metrics.py`
Performance evaluation: annualized Sharpe ratio, maximum drawdown, hit rate, cumulative P&L. Bootstrap confidence intervals are computed via the percentile method with $B$ resamples.

### `src/data_utils.py`
Generates synthetic return data with a decaying correlation structure calibrated to match typical equity market covariances.

## Dependencies

```
numpy, scipy, pandas, matplotlib
```

## Usage

```bash
pip install numpy scipy pandas matplotlib
python experiment.py
```

Output figures and metrics are saved to `results/`.

## References

- Mousavi, A. & Michailidis, G. (2024). Statistical proxy based mean-reverting portfolios with sparsity and volatility constraints. *arXiv:2305.00203*.
- Cuturi, M. & d'Aspremont, A. (2013). Mean reversion with a variance threshold. *ICML*.
- Zhao, Z. & Palomar, D. P. (2018). Mean-reverting portfolio with budget constraint. *IEEE Trans. Signal Processing*.
