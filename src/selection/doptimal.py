"""
src/selection/doptimal.py

D-Optimal data selection via convex optimisation.

The D-optimal program (P') in convex minimisation form:

    minimise    -log det ( X^T diag(w) X )
    subject to  sum(w) = 1
                w_i >= 0   for all i

This is a concave maximisation of log det F(w) over the standard
simplex, which is a convex program solvable in polynomial time via
semidefinite programming. CVXPY automatically verifies DCP compliance
and dispatches to the SCS or MOSEK solver.
"""

import time
import numpy as np
import cvxpy as cp
from typing import Optional, Literal

from .utils import build_fim, discrete_select, compute_leverage_scores


class DOptimalSelector:
    """
    Selects a subset of documents by solving the D-optimal convex
    program in embedding space.

    Selection is entirely label-agnostic: the FIM
    F(w) = X^T diag(w) X captures geometric diversity of the
    selected corpus without using any class label information.

    Parameters
    ==========
    solver:
        CVXPY backend solver. SCS is the default (fast, first-order).
        MOSEK provides higher precision if a licence is available.
    eps:
        Solver convergence tolerance.
    max_iters:
        Maximum solver iterations.
    verbose:
        Print solver diagnostics during fitting.
    """

    def __init__(
        self,
        solver: str = "SCS",
        eps: float = 1e-4,
        max_iters: int = 10000,
        verbose: bool = True,
    ):
        self.solver    = solver
        self.eps       = eps
        self.max_iters = max_iters
        self.verbose   = verbose

        self.w_opt_: Optional[np.ndarray] = None
        self.logdet_: Optional[float]     = None
        self.solve_time_: Optional[float] = None
        self.status_: Optional[str]       = None
        self._X: Optional[np.ndarray]     = None

    def fit(self, X: np.ndarray) -> "DOptimalSelector":
        """
        Solve the D-optimal program on the feature matrix X.

        Parameters
        ==========
        X:
            Feature matrix of shape (n, d). Should be standardised
            (zero mean, unit variance) before calling fit.

        Returns
        =======
        self
        """
        n, d = X.shape
        self._X = X

        if self.verbose:
            print(f"D-optimal solver | n={n:,} documents | d={d} features")
            print(f"FIM: {d}x{d} | Variables: {n:,} | Solver: {self.solver}")

        w = cp.Variable(n, nonneg=True)

        F = X.T @ cp.diag(w) @ X

        objective   = cp.Minimize(-cp.log_det(F))
        constraints = [cp.sum(w) == 1]
        prob        = cp.Problem(objective, constraints)

        solver_kwargs = dict(verbose=False, eps=self.eps, max_iters=self.max_iters)
        if self.solver == "MOSEK":
            solver_kwargs = dict(verbose=False)

        t0 = time.time()
        prob.solve(solver=getattr(cp, self.solver), **solver_kwargs)
        self.solve_time_ = time.time() - t0
        self.status_     = prob.status

        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"Solver failed with status: {prob.status}")

        w_raw       = np.maximum(w.value, 0)
        self.w_opt_ = w_raw / w_raw.sum()
        self.logdet_ = -prob.value

        if self.verbose:
            n_support = (self.w_opt_ > 1e-4).sum()
            print(f"Status: {self.status_} | Time: {self.solve_time_:.1f}s")
            print(f"log det F*: {self.logdet_:.4f} | Support size: {n_support}/{n}")

        return self

    def select(
        self,
        k: int,
        method: Literal["top_k", "sample"] = "top_k",
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Convert the continuous optimal weights into a discrete
        selection of k document indices.

        Parameters
        ==========
        k:
            Number of documents to select.
        method:
            'top_k' (default): deterministic, highest-weight documents.
            'sample': stochastic, sample proportional to w_opt.
        seed:
            Random seed for the 'sample' method.

        Returns
        =======
        indices:
            Integer array of shape (k,).
        """
        self._check_fitted()
        return discrete_select(self.w_opt_, k, method=method, seed=seed)

    def leverage_scores(self) -> np.ndarray:
        """
        Compute leverage scores d_i(w*) = x_i^T F(w*)^{-1} x_i
        for all documents in the pool.

        At the D-optimal solution, scores of selected documents
        should equal d (the feature dimension).
        """
        self._check_fitted()
        return compute_leverage_scores(self._X, self.w_opt_)

    def get_fim(self) -> np.ndarray:
        """Return the optimal Fisher Information Matrix F(w*)."""
        self._check_fitted()
        return build_fim(self._X, self.w_opt_)

    def _check_fitted(self) -> None:
        if self.w_opt_ is None:
            raise RuntimeError("DOptimalSelector must be fitted before calling this method.")
