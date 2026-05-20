import numpy as np
from scipy import linalg
from src.simplex_projection import sparse_simplex_projection

def compute_autocovariance(returns, max_lag):
    """Compute empirical autocovariance matrices for lags 0..max_lag"""
    if hasattr(returns, 'values'):
        returns = returns.values
    T, n = returns.shape
    mu = returns.mean(axis=0)
    centered = returns - mu
    Gamma = []
    for s in range(max_lag + 1):
        G = (centered[:T-s].T @ centered[s:]) / (T - s - 1)
        Gamma.append(G)
    return Gamma

def solve_qcqp_one_constraint(Q, q, A, phi, reg=1e-8):
    """Solve min x^T Q x + q^T x  s.t.  x^T A x >= phi

    Q is PSD, A is PSD, phi > 0.
    Uses SDP relaxation -> tight via dual 1D search over lambda >= 0.
    Returns optimal x.
    """
    n = len(q)
    Q_reg = Q + reg * np.eye(n)

    def g(lambda_):
        M = Q_reg - lambda_ * A
        eigvals = linalg.eigvalsh(M)
        if eigvals.min() <= 0:
            return -np.inf
        Minv = linalg.inv(M)
        x_lambda = -0.5 * Minv @ q
        val = -0.25 * q @ Minv @ q + lambda_ * phi
        return val

    # Find the upper bound of lambda (where Q - lambda*A becomes singular)
    # Solve det(Q - lambda*A) = 0 -> generalized eigenvalues
    try:
        eigs = linalg.eigh(A, Q_reg, eigvals_only=True)
        valid = eigs > 1e-10
        if valid.any():
            lambda_max = 1.0 / eigs[valid].max()
        else:
            lambda_max = 1e6
    except np.linalg.LinAlgError:
        lambda_max = 1e6

    lambda_max = min(lambda_max, 1e6)

    if not np.isfinite(lambda_max) or lambda_max <= 1e-12:
        lambda_max = 1e6

    # Golden section search for lambda in [0, lambda_max * 0.9999]
    lam_ub = lambda_max * 0.9999
    phi_ratio = (np.sqrt(5) - 1) / 2
    a, b = 0.0, lam_ub
    for _ in range(50):
        c = b - phi_ratio * (b - a)
        d = a + phi_ratio * (b - a)
        if g(c) > g(d):
            b = d
        else:
            a = c
    lambda_opt = (a + b) / 2

    M_opt = Q_reg - lambda_opt * A
    try:
        x_opt = -0.5 * linalg.solve(M_opt, q)
    except np.linalg.LinAlgError:
        x_opt = -0.5 * linalg.lstsq(M_opt, q)[0]

    return x_opt, lambda_opt

class PPCAlgorithm:
    """PPC: Predictability, Portmanteau, Crossing statistics"""

    def __init__(self, proxy='predictability', gamma=0.001, q_lags=3,
                 phi=None, k_sparsity=10, rho0=1.0, r=1.5,
                 tol_inner=1e-4, tol_outer=1e-3, max_inner=100, max_outer=50,
                 use_long_only=False, use_budget=True):
        self.proxy = proxy
        self.gamma = gamma
        self.q_lags = q_lags
        self.phi = phi
        self.k_sparsity = k_sparsity
        self.rho0 = rho0
        self.r = r
        self.tol_inner = tol_inner
        self.tol_outer = tol_outer
        self.max_inner = max_inner
        self.max_outer = max_outer
        self.use_long_only = use_long_only
        self.use_budget = use_budget

    def _get_proxy_params(self):
        if self.proxy == 'predictability':
            return 1, 0  # alpha, gamma
        elif self.proxy == 'portmanteau':
            return 0, 1  # alpha, gamma
        elif self.proxy == 'crossing':
            return 1, self.gamma  # alpha, gamma
        raise ValueError(f"Unknown proxy: {self.proxy}")

    def _solve_y_subproblem(self, x, k):
        if self.use_long_only and self.use_budget:
            y, _ = sparse_simplex_projection(x, k)
            return y
        else:
            # Original: y = T_k(x) - keep top k in abs, normalize to unit norm
            abs_x = np.abs(x)
            idx = np.argsort(-abs_x)[:k]
            y = np.zeros_like(x)
            y[idx] = x[idx]
            norm = np.linalg.norm(y)
            if norm > 1e-12:
                y /= norm
            return y

    def _solve_x_subproblem(self, Q, q, A0, phi):
        x, _ = solve_qcqp_one_constraint(Q, q, A0, phi)
        return x

    def _solve_z_subproblem(self, x, A_list, gamma, rho):
        n = len(x)
        M = gamma * sum((x @ A @ x) * A for A in A_list[2:self.q_lags+1]) + rho * np.eye(n)
        try:
            z = rho * linalg.solve(M, x)
        except np.linalg.LinAlgError:
            z = rho * linalg.lstsq(M, x)[0]
        return z

    def _build_autocovariance_data(self, Gamma):
        A0 = Gamma[0]
        A_list = Gamma
        phi = self.phi if self.phi is not None else 0.3 * np.median(np.linalg.eigvalsh(A0))
        return A0, A_list, phi

    def fit(self, returns, x0=None):
        """Run PPC algorithm on return data"""
        T, n = returns.shape

        Gamma = compute_autocovariance(returns, self.q_lags)
        A0, A_list, phi = self._build_autocovariance_data(Gamma)
        alpha, gamma = self._get_proxy_params()

        # Initial feasible point
        if x0 is None:
            x0 = np.ones(n) / np.sqrt(n)

        rho = self.rho0
        y = x0.copy()
        z = x0.copy()
        x = x0.copy()

        Y_set = lambda v: self._solve_y_subproblem(v, self.k_sparsity)

        outer_conv = False
        for j in range(self.max_outer):
            # Inner BCD loop
            for l in range(self.max_inner):
                x_old = x.copy()
                y_old = y.copy()
                z_old = z.copy()

                # x-subproblem
                Q = alpha * A_list[1] + gamma * sum(
                    (z @ A_list[i] @ z) * A_list[i]
                    for i in range(2, self.q_lags + 1)
                ) + 2 * rho * np.eye(n)
                q_vec = -2 * rho * (y + z)
                x = self._solve_x_subproblem(Q, q_vec, A0, phi)

                # y-subproblem
                y = Y_set(x)

                # z-subproblem
                z = self._solve_z_subproblem(x, A_list, gamma, rho)

                # Check inner convergence
                dx = np.linalg.norm(x - x_old) / max(np.linalg.norm(x_old), 1)
                dy = np.linalg.norm(y - y_old) / max(np.linalg.norm(y_old), 1)
                dz = np.linalg.norm(z - z_old) / max(np.linalg.norm(z_old), 1)
                if max(dx, dy, dz) < self.tol_inner:
                    break

            # Outer loop convergence check
            err = np.linalg.norm(x - y) + np.linalg.norm(x - z)
            if err < self.tol_outer:
                outer_conv = True
                break

            rho *= self.r
            # Reset initial points for next penalty iteration if needed
            feas_val = alpha * x @ A_list[1] @ x + gamma * sum(
                (z @ A_list[i] @ z) * (x @ A_list[i] @ x)
                for i in range(2, self.q_lags + 1)
            )
            if feas_val > 0:
                pass  # keep current y, z for warm start

        self.x_ = x
        self.y_ = y
        self.z_ = z
        self.Gamma_ = Gamma
        self.A0_ = A0
        self.A_list_ = A_list
        self.phi_ = phi
        self.alpha_ = alpha
        self.gamma_ = gamma
        self.converged_ = outer_conv
        self.n_iterations_ = j + 1

        return self

    def portfolio_weights(self):
        """Return the portfolio weight vector"""
        x = self.x_.copy()
        if self.use_long_only and self.use_budget:
            x = np.maximum(x, 0)
            if x.sum() > 0:
                x /= x.sum()
        elif not self.use_long_only and self.use_budget:
            if np.abs(x).sum() > 0:
                x /= np.abs(x).sum()
        return x
