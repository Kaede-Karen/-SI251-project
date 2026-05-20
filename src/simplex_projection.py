import numpy as np

def project_simplex(v):
    """Project v onto the probability simplex {w | w >= 0, sum(w) = 1}"""
    n = len(v)
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.where(u * np.arange(1, n+1) > (cssv - 1))[0][-1]
    theta = (cssv[rho] - 1) / (rho + 1)
    return np.maximum(v - theta, 0)

def sparse_simplex_projection(x, k):
    """Project x onto {w | w >= 0, 1^T w = 1, ||w||_0 <= k}

    Tries support sizes 1..k using the largest entries of max(x,0).
    Returns the projection and the chosen support size.
    """
    n = len(x)
    if k >= n:
        return project_simplex(np.maximum(x, 0)), n

    x_pos = np.maximum(x, 0)
    idx = np.argsort(-x_pos)

    best_y = None
    best_obj = np.inf
    best_m = 0

    for m in range(1, k + 1):
        support = idx[:m]
        v = x_pos[support]
        y_s = project_simplex(v)
        y = np.zeros(n)
        y[support] = y_s
        obj = np.sum((y - x) ** 2)
        if obj < best_obj:
            best_obj = obj
            best_y = y
            best_m = m

    return best_y, best_m
