"""
src/evaluation/metrics.py

Training and evaluation of the downstream classifier.

The evaluation protocol is strictly label-agnostic during selection:
labels are revealed only at training time, after the subset has been
chosen. This mirrors the real-world pretraining corpus curation
scenario where downstream task labels are unavailable at selection time.
"""

import numpy as np
from typing import Dict, List, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    max_iter: int = 1000,
    C: float = 1.0,
    random_state: int = 42,
) -> LogisticRegression:
    """
    Train a multinomial logistic regression classifier on the
    selected subset.

    Parameters
    ==========
    X_train:
        Feature vectors of selected documents, shape (k, d).
    y_train:
        Class labels for selected documents, shape (k,).
    max_iter, C, random_state:
        Logistic regression hyperparameters.

    Returns
    =======
    clf:
        Fitted LogisticRegression instance.
    """
    clf = LogisticRegression(
        max_iter=max_iter,
        C=C,
        solver="lbfgs",
        multi_class="multinomial",
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def evaluate(
    clf: LogisticRegression,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """
    Evaluate a fitted classifier on the held-out test set.

    Parameters
    ==========
    clf:
        Fitted LogisticRegression.
    X_test:
        Test feature matrix of shape (n_test, d).
    y_test:
        Test class labels of shape (n_test,).

    Returns
    =======
    metrics:
        Dictionary with keys: accuracy, macro_f1, weighted_f1.
    """
    y_pred = clf.predict(X_test)
    return {
        "accuracy":    accuracy_score(y_test, y_pred),
        "macro_f1":    f1_score(y_test, y_pred, average="macro",    zero_division=0),
        "weighted_f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "per_class_f1": f1_score(y_test, y_pred, average=None,     zero_division=0),
    }


def run_trial(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selector,
    k: int,
    select_kwargs: Optional[dict] = None,
) -> Dict[str, float]:
    """
    Run a single trial: select k documents, train classifier,
    and evaluate on the test set.

    Parameters
    ==========
    X_pool, y_pool:
        Full training pool features and labels.
    X_test, y_test:
        Held-out test set.
    selector:
        Any object with a select() method (DOptimalSelector,
        RandomSelector, or UncertaintySampler).
    k:
        Number of documents to select.
    select_kwargs:
        Extra keyword arguments forwarded to selector.select().

    Returns
    =======
    metrics:
        Dictionary of evaluation metrics for this trial.
    """
    select_kwargs = select_kwargs or {}
    indices = selector.select(k=k, **select_kwargs)
    clf     = train_classifier(X_pool[indices], y_pool[indices])
    return evaluate(clf, X_test, y_test)


def run_experiment(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    selectors: Dict[str, object],
    k_values: List[int],
    n_trials: int = 50,
    seed_base: int = 0,
    verbose: bool = True,
) -> Dict:
    """
    Run the full comparison experiment across all methods and budgets.

    For each method and each budget k, we run n_trials independent
    trials and record accuracy and macro F1. Results are returned as
    a nested dictionary: results[k][method_name] = list of metric dicts.

    Parameters
    ==========
    X_pool, y_pool:
        Full training pool.
    X_test, y_test:
        Held-out test set.
    selectors:
        Dictionary mapping method name to selector instance.
        Example: {"doptimal": dopt, "random": rand, "uncertainty": unc}
    k_values:
        List of labeling budgets to evaluate.
    n_trials:
        Number of independent trials per (method, k) combination.
    seed_base:
        Base random seed. Trial t uses seed seed_base + t.
    verbose:
        Print progress updates.

    Returns
    =======
    results:
        Nested dict: results[k][method_name] = list of metric dicts.
    """
    results = {k: {name: [] for name in selectors} for k in k_values}

    for trial in range(n_trials):
        if verbose and (trial + 1) % 10 == 0:
            print(f"  Trial {trial + 1}/{n_trials}")

        seed = seed_base + trial

        for k in k_values:
            for name, selector in selectors.items():
                if name == "doptimal":
                    kwargs = {"k": k}
                elif name == "random":
                    kwargs = {"n_pool": len(X_pool), "k": k, "seed": seed}
                else:
                    kwargs = {"X_pool": X_pool, "y_pool": y_pool, "k": k, "seed": seed}

                indices = selector.select(**kwargs)
                clf     = train_classifier(X_pool[indices], y_pool[indices])
                metrics = evaluate(clf, X_test, y_test)
                results[k][name].append(metrics)

    return results


def summarise_results(
    results: Dict,
    k_values: List[int],
    method_names: List[str],
) -> None:
    """Print a formatted summary table of mean and std results."""
    header = f"{'k':>8}"
    for name in method_names:
        header += f"  {name:>20}"
    print(header)
    print("-" * len(header))

    for k in k_values:
        row = f"{k:>8}"
        for name in method_names:
            trials = results[k][name]
            accs   = [t["accuracy"] for t in trials]
            row   += f"  acc={np.mean(accs)*100:.1f}+/-{np.std(accs)*100:.1f}%"
        print(row)
