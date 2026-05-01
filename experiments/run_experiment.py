"""
experiments/run_experiment.py

End-to-end experiment runner for D-optimal data selection
on the 20 Newsgroups corpus.

Usage
=====
Run from the repository root:

    python experiments/run_experiment.py
    python experiments/run_experiment.py configs/config.yaml

The script reads all hyperparameters from configs/config.yaml,
runs the full pipeline, saves results to results/, and generates
all figures in results/figures/.
"""

import os
import sys
import time
import json
import pickle
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import yaml

from src.data.loader       import load_20newsgroups, dataset_summary
from src.embeddings.encoder import SentenceEmbedder, PCAReducer
from src.selection.doptimal import DOptimalSelector
from src.selection.baselines import RandomSelector, UncertaintySampler
from src.selection.utils     import verify_kkt_certificate
from src.evaluation.metrics  import run_experiment, summarise_results
from src.visualization.plots import (
    plot_class_distribution,
    plot_pca_variance,
    plot_leverage_scores,
    plot_performance_vs_budget,
    plot_boxplots,
    plot_per_class_f1,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(config_path: str = "configs/config.yaml") -> None:
    cfg = load_config(config_path)
    np.random.seed(cfg["seed"])

    os.makedirs("results/embeddings", exist_ok=True)
    os.makedirs("results/figures",    exist_ok=True)

    print("=" * 60)
    print("D-OPTIMAL DATA SELECTION  |  20 Newsgroups")
    print("=" * 60)

    # ── Step 1: Load dataset ─────────────────────────────────────
    print("\n[1/5] Loading 20 Newsgroups dataset...")
    dcfg = cfg["data"]
    docs_train, docs_test, y_train, y_test, class_names = load_20newsgroups(
        remove=tuple(dcfg["remove"]),
        shuffle=dcfg["shuffle"],
        random_state=dcfg["random_state"],
    )
    dataset_summary(docs_train, docs_test, y_train, class_names)
    plot_class_distribution(
        y_train, class_names,
        save_path="results/figures/class_distribution.png"
    )

    # ── Step 2: Embeddings ────────────────────────────────────────
    ecfg   = cfg["embeddings"]
    train_cache = ecfg["cache_dir"] + "/X_train_raw.npy"
    test_cache  = ecfg["cache_dir"] + "/X_test_raw.npy"

    print("\n[2/5] Generating sentence embeddings...")
    if os.path.exists(train_cache) and os.path.exists(test_cache):
        print("  Loading cached embeddings from disk...")
        X_train_raw = np.load(train_cache)
        X_test_raw  = np.load(test_cache)
    else:
        embedder    = SentenceEmbedder(
            model_name=ecfg["model_name"],
            batch_size=ecfg["batch_size"],
            normalize=ecfg["normalize"],
        )
        X_train_raw = embedder.encode(docs_train)
        X_test_raw  = embedder.encode(docs_test)
        np.save(train_cache, X_train_raw)
        np.save(test_cache,  X_test_raw)

    print(f"  Embeddings: train={X_train_raw.shape} | test={X_test_raw.shape}")

    # ── Step 3: PCA reduction ─────────────────────────────────────
    pcacfg = cfg["pca"]
    print(f"\n[3/5] Reducing to {pcacfg['n_components']} PCA dimensions...")
    reducer     = PCAReducer(
        n_components=pcacfg["n_components"],
        random_state=pcacfg["random_state"],
    )
    X_train = reducer.fit_transform(X_train_raw)
    X_test  = reducer.transform(X_test_raw)
    plot_pca_variance(
        reducer.explained_variance_ratio(),
        save_path="results/figures/pca_variance.png",
    )

    # ── Step 4: D-optimal selection ───────────────────────────────
    scfg   = cfg["selection"]
    doptcfg = scfg["doptimal"]
    print("\n[4/5] Solving D-optimal program...")
    t0      = time.time()
    dopt    = DOptimalSelector(
        solver=doptcfg["solver"],
        eps=doptcfg["eps"],
        max_iters=doptcfg["max_iters"],
        verbose=True,
    )
    dopt.fit(X_train)
    print(f"  Solve time: {time.time() - t0:.1f}s")

    np.save("results/w_optimal.npy", dopt.w_opt_)

    print("\n  Verifying KKT certificate...")
    is_valid, msg = verify_kkt_certificate(X_train, dopt.w_opt_)
    print(msg)

    lev_scores = dopt.leverage_scores()
    plot_leverage_scores(
        lev_scores, dopt.w_opt_,
        d=X_train.shape[1],
        save_path="results/figures/leverage_scores.png",
    )

    # ── Step 5: Experiment ────────────────────────────────────────
    evcfg = cfg["evaluation"]
    ucfg  = scfg["uncertainty"]
    print(f"\n[5/5] Running experiment ({evcfg['n_trials']} trials x {len(scfg['k_values'])} budgets x 3 methods)...")

    rand_sel = RandomSelector()
    unc_sel  = UncertaintySampler(seed_size=ucfg["seed_size"])

    selectors = {
        "doptimal":    dopt,
        "random":      rand_sel,
        "uncertainty": unc_sel,
    }

    results = run_experiment(
        X_pool=X_train,
        y_pool=y_train,
        X_test=X_test,
        y_test=y_test,
        selectors=selectors,
        k_values=scfg["k_values"],
        n_trials=evcfg["n_trials"],
        verbose=True,
    )

    with open("results/experiment_results.pkl", "wb") as f:
        pickle.dump(results, f)

    print("\nResults summary:")
    summarise_results(results, scfg["k_values"], list(selectors.keys()))

    # ── Figures ───────────────────────────────────────────────────
    plot_performance_vs_budget(
        results, scfg["k_values"], metric="accuracy",
        save_path="results/figures/accuracy_vs_budget.png",
    )
    plot_performance_vs_budget(
        results, scfg["k_values"], metric="macro_f1",
        save_path="results/figures/f1_vs_budget.png",
    )
    plot_boxplots(
        results, scfg["k_values"], metric="accuracy",
        save_path="results/figures/accuracy_boxplots.png",
    )

    k_report = scfg["k_values"][-2]
    per_class_f1s = {}
    for name, selector in selectors.items():
        if name == "doptimal":
            idx = dopt.select(k=k_report)
        elif name == "random":
            idx = rand_sel.select(n_pool=len(X_train), k=k_report, seed=42)
        else:
            idx = unc_sel.select(X_pool=X_train, y_pool=y_train, k=k_report, seed=42)
        from sklearn.metrics import f1_score
        from src.evaluation.metrics import train_classifier
        clf = train_classifier(X_train[idx], y_train[idx])
        y_pred = clf.predict(X_test)
        per_class_f1s[name] = f1_score(y_test, y_pred, average=None, zero_division=0)

    plot_per_class_f1(
        per_class_f1s, class_names,
        save_path=f"results/figures/per_class_f1_k{k_report}.png",
    )

    print("\nAll results saved to results/")
    print("All figures saved to results/figures/")
    print("Done.")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/config.yaml"
    main(config_path)
