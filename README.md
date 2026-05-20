# Modified PPC Algorithm for Mean-Reverting Portfolios

**SI251: Convex Optimization — Course Project**  
**Author:** Jian Luo  

## Overview

Modifies the PPC algorithm [Mousavi & Michailidis, 2024] with:
- **Long-only + budget constraints** (sparse simplex projection)
- **Sparsity path analysis** with bootstrap confidence intervals

## Files

```
experiment.py            # Run all experiments
src/
├── ppc_algorithm.py     # PPC algorithm (original + modified)
├── simplex_projection.py# Sparse simplex projection
├── metrics.py           # Performance metrics + bootstrap
└── data_utils.py        # Synthetic data generation
results/                 # Output figures + numerical data
```

## Usage

```bash
pip install numpy scipy pandas matplotlib
python experiment.py
```
