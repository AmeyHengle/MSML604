"""
src/selection/utils.py

Shared utilities for the selection module.

Functions
=========
build_fim           : Compute the weighted Fisher Information Matrix.
compute_leverage_scores : Compute leverage scores for all pool documents.
verify_kkt_certificate  : Check whether the equivalence theorem holds.
discrete_select     : Convert continuous weights to a discrete index set.
"""

import numpy as np
from typing import Literal, Tuple


def build_fim(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Compute the weighted Fisher Information Matrix.

    F(w) = X^T diag(w) X  =  sum_i  w_i * x_i x_i^T

    This vectorised form is equivalent to the sum of outer products
    but is far faster to compute for large n.

    Parameters
    ==========
    X:
        Feature matrix of shape (n, d).
    w:
        Weight vector of shape (n,). Must be non-negative.

    Returns
    =======
    F:
        Symmetric PSD matrix of shape (d, d).
    """
    Xw = X * w[:, None]
    return Xw.T @ X


def compute_leverage_scores(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Compute the leverage score of each document with respect to
    the current design w.

    d_i(w) = x_i^T F(w)^{-1} x_i

    At the D-optimal solution w*, selected documents (w_i > 0) should
    all have leverage score equal to d (the feature dimension), while
    unselected documents should have leverage score <= d.
    This is the KKT equivalence theorem (Kiefer, 1959).

    Parameters
    ==========
    X:
        Feature matrix of shape (n, d).
    w:
        Optimal weight vector of shape (n,).

    Returns
    =======
    scores:
        Leverage scores of shape (n,).
    """
    F = build_fim(X, w)
    try:
        F_inv = np.linalg.inv(F)
    except np.linalg.LinAlgError:
        F_inv = np.linalg.pinv(F)

    scores = np.einsum("ij,jk,ik->i", X, F_inv, X)
    return scores


def verify_kkt_certificate(
    X: np.ndarray,
    w: np.ndarray,
    tol: float = 0.1,
    support_thresh: float = 1e-4,
) -> Tuple[bool, str]:
    """
    Verify the D-optimality KKT certificate (equivalence theorem).

    A design w* is D-optimal iff:
      d_i(w*) <= d   for all i
      d_i(w*) = d    for all i where w_i* > 0

    Parameters
    ==========
    X:
        Feature matrix of shape (n, d).
    w:
        Candidate optimal weights of shape (n,).
    tol:
        Tolerance for checking equality on the support.
    support_thresh:
        Threshold below which weights are treated as zero.

    Returns
    =======
    is_valid:
        True if the certificate passes within tolerance.
    message:
        Human-readable diagnostic string.
    """
    d = X.shape[1]
    scores = compute_leverage_scores(X, w)
    is_selected = w > support_thresh

    scores_on    = scores[is_selected]
    scores_off   = scores[~is_selected]

    max_violation_on  = np.abs(scores_on - d).max() if len(scores_on) > 0 else 0.0
    max_violation_off = (scores_off - d).max()       if len(scores_off) > 0 else 0.0

    on_ok  = max_violation_on  < tol
    off_ok = max_violation_off < tol

    msg = (
        f"KKT certificate | d={d} | support size={is_selected.sum()}\n"
        f"  Selected docs: mean leverage={scores_on.mean():.3f} "
        f"(expected {d}) | max deviation={max_violation_on:.3f}\n"
        f"  Unselected:    max leverage={scores_off.max():.3f} "
        f"(expected <={d}) | max violation={max_violation_off:.3f}\n"
        f"  Certificate: {'PASS' if (on_ok and off_ok) else 'FAIL'}"
    )
    return on_ok and off_ok, msg


def discrete_select(
    w: np.ndarray,
    k: int,
    method: Literal["top_k", "sample"] = "top_k",
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Convert the continuous optimal weight vector into a discrete
    selection of k document indices.

    Parameters
    ==========
    w:
        Optimal weights of shape (n,).
    k:
        Number of documents to select.
    method:
        'top_k'  - deterministic: select the k highest-weight documents.
        'sample' - stochastic: sample k documents proportional to w.
    seed:
        Random seed for the 'sample' method.

    Returns
    =======
    indices:
        Integer indices of shape (k,).
    """
    if method == "top_k":
        return np.argsort(w)[::-1][:k]
    elif method == "sample":
        rng = np.random.default_rng(seed)
        p   = w / w.sum()
        return rng.choice(len(w), size=k, replace=False, p=p)
    else:
        raise ValueError(f"Unknown selection method: {method}")


from typing import Optional
