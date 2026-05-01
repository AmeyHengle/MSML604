"""
src/selection/baselines.py

Baseline document selection methods.

Both classes expose a select() method with the same interface as
DOptimalSelector.select() so they can be used interchangeably
inside the evaluation loop.

RandomSelector       - uniform sampling, no content signal.
UncertaintySampler   - selects the most uncertain documents
                       according to a seed logistic regression model.
"""

import numpy as np
from typing import Optional
from sklearn.linear_model import LogisticRegression


class RandomSelector:
    """
    Selects k documents uniformly at random from the pool.

    This is the simplest possible baseline and reflects common
    practice when no information about document content is available.
    It requires zero computation and serves as the lower-bound benchmark.
    """

    def select(
        self,
        n_pool: int,
        k: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Parameters
        ==========
        n_pool:
            Total number of candidate documents.
        k:
            Number of documents to select.
        seed:
            Random seed for reproducibility.

        Returns
        =======
        indices:
            Integer array of shape (k,) with selected document indices.
        """
        rng = np.random.default_rng(seed)
        return rng.choice(n_pool, size=k, replace=False)


class UncertaintySampler:
    """
    Selects the k most uncertain documents according to a seed model.

    A logistic regression model is trained on a small random seed set
    of labeled documents. The predictive entropy of this model is then
    used to rank the remaining pool, and the top-k most uncertain
    documents are selected.

    Unlike DOptimalSelector, this method uses labels during selection
    (for the seed model). It serves as a supervised comparison point
    that represents the most widely used active learning heuristic.

    Parameters
    ==========
    seed_size:
        Number of randomly sampled labeled documents used to train
        the seed model.
    clf_kwargs:
        Keyword arguments passed to LogisticRegression.
    """

    def __init__(
        self,
        seed_size: int = 30,
        clf_kwargs: Optional[dict] = None,
    ):
        self.seed_size  = seed_size
        self.clf_kwargs = clf_kwargs or {
            "max_iter": 300,
            "C": 1.0,
            "solver": "lbfgs",
            "multi_class": "multinomial",
            "random_state": 42,
        }

    def select(
        self,
        X_pool: np.ndarray,
        y_pool: np.ndarray,
        k: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Parameters
        ==========
        X_pool:
            Feature matrix of shape (n, d).
        y_pool:
            Class labels of shape (n,). Used only to train the seed model.
        k:
            Number of documents to select.
        seed:
            Random seed for reproducibility.

        Returns
        =======
        indices:
            Integer array of shape (k,) with selected document indices.
        """
        rng    = np.random.default_rng(seed)
        n_pool = len(X_pool)

        seed_idx  = rng.choice(n_pool, size=self.seed_size, replace=False)
        remaining = np.setdiff1d(np.arange(n_pool), seed_idx)

        clf = LogisticRegression(**self.clf_kwargs)
        clf.fit(X_pool[seed_idx], y_pool[seed_idx])

        probs   = clf.predict_proba(X_pool[remaining])
        entropy = self._predictive_entropy(probs)

        top_k = remaining[np.argsort(entropy)[::-1][:k]]
        return top_k

    @staticmethod
    def _predictive_entropy(probs: np.ndarray) -> np.ndarray:
        """H(y|x) = -sum_c p(y=c|x) log p(y=c|x)"""
        probs   = np.clip(probs, 1e-10, 1.0)
        return -np.sum(probs * np.log(probs), axis=1)
