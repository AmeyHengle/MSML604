# D-Optimal Data Selection for Sample-Efficient Learning

**MSML 604: Introduction to Optimization — Spring 2026**
University of Maryland, College Park

[![Overleaf Report](https://img.shields.io/badge/Overleaf-Report-brightgreen)](https://www.overleaf.com/project/69d076869b2a895f474657aa)
[![GitHub Repo](https://img.shields.io/badge/GitHub-MSML604-blue)](https://github.com/AmeyHengle/MSML604)



## Problem Statement

A central bottleneck in supervised machine learning is the cost of acquiring labeled training data. In many real-world settings, labeling every available document is infeasible. This raises a fundamental question:

> **Given a fixed labeling budget k, which k data points carry the most information for training a model?**

Rather than answering this with heuristics, we formulate data selection as a principled convex optimisation problem rooted in classical **optimal experimental design (OED)** theory. Specifically, we assign a continuous weight w_i to each candidate document and solve:

```
minimise    -log det ( sum_i  w_i * x_i * x_i^T )
subject to  sum_i w_i = 1
            w_i >= 0    for all i
```

The matrix `F(w) = sum_i w_i x_i x_i^T` is the **Fisher Information Matrix (FIM)** — a d x d matrix summarising the total statistical information the selected documents carry about the model parameters. Maximising its log-determinant is the **D-optimal criterion**: it minimises the volume of the confidence ellipsoid for parameter estimates, ensuring the selected subset is maximally informative across all parameter directions simultaneously.

This objective is **concave in w**, making the problem a convex program with a guaranteed global optimum solvable in polynomial time via semidefinite programming.

### Connection to LLM Pretraining

This project is motivated by a practical challenge in large language model training: when curating a pretraining corpus under compute constraints, one cannot train on all available documents. A principled approach should select a subset that maximises the **semantic diversity** of the corpus, ensuring the model is exposed to as wide a range of topics and information as possible rather than repeatedly processing near-duplicate content.

D-optimality formalises this intuition: documents with nearly identical embedding vectors contribute almost zero new information to the FIM, and the solver naturally down-weights them. The result is a selection that is **provably maximally diverse** in the geometric sense, without requiring any task-specific label signal during selection.




## Method

We formalise corpus subset selection as a **D-optimal convex optimisation** problem. Each document is encoded into a dense semantic embedding using a pretrained sentence encoder, reduced via PCA, and standardised. We then solve the convex program:

```
minimise    -log det ( X^T diag(w) X )
subject to  sum(w) = 1,   w_i >= 0
```

Selection is entirely **label-agnostic**: class labels are hidden from the solver and revealed only at evaluation time. The diagram below shows the full pipeline.

![D-optimal selection pipeline](assets/pipeline.svg)

The key advantage of D-optimal selection over random sampling is geometric diversity. Random sampling reflects the pool distribution and wastes the labeling budget on redundant, overlapping topic clusters. D-optimal selection detects this redundancy through the Fisher Information Matrix and selects documents that collectively span as many semantic directions as possible.

![Random vs D-optimal in embedding space](assets/comparison.svg)


## Dataset: 20 Newsgroups

We use the **20 Newsgroups** corpus, a standard NLP benchmark.

| Property | Value |
| | |
| Training pool | 11,314 documents |
| Test set | 7,532 documents |
| Number of classes | 20 newsgroup topics |
| Topics | comp, rec, sci, talk, misc (5 super-categories) |
| Source | sklearn.datasets.fetch_20newsgroups |

The dataset spans 20 newsgroup topics. Several topic pairs share significant vocabulary overlap — for instance `comp.sys.ibm.pc.hardware` and `comp.sys.mac.hardware`, or `talk.politics.guns` and `talk.politics.misc`. Random sampling reflects this pool distribution and wastes budget on redundant clusters. D-optimal selection detects this geometric redundancy in embedding space and actively avoids it.

### Featurisation Pipeline

Our convex program requires fixed-length feature vectors. We embed each document as follows:

```
Raw text document
      |
      v
all-MiniLM-L6-v2  (sentence-transformers, 384-dimensional output)
      |
      v
PCA reduction  (d = 50 principal components, retains >90% variance)
      |
      v
StandardScaler  (zero mean, unit variance)
      |
      v
x_i in R^50  used in D-optimal solver
```

**Key design choice:** The D-optimal solver receives only the feature matrix X, never class labels y. Labels are revealed only after selection, at training time. This mirrors the real-world pretraining scenario where downstream task labels are unavailable during corpus curation.



## What We Are Evaluating

We test whether **geometric diversity in embedding space** — a purely unsupervised signal — is a reliable proxy for downstream classification utility.

### Baselines

**Random sampling** selects k documents uniformly at random. This is the most common default and serves as the lower-bound benchmark.

**Uncertainty sampling** trains a seed model on a small labeled set, then selects the k most uncertain documents by predictive entropy. This is the most widely used active learning heuristic and serves as a supervised comparison point.

### Evaluation Protocol

For each method and each labeling budget k:

1. Select k documents (labels hidden for D-optimal selection)
2. Reveal labels and train a multinomial logistic regression classifier
3. Evaluate on the full held-out test set (7,532 documents)
4. Repeat across 50 independent trials and report mean +/- std

**Labeling budgets:** k in {50, 100, 200, 500}

**Metrics:** test accuracy, macro F1-score, per-class F1, class coverage (how many of 20 classes are represented in the selection), and coefficient estimation variance across trials.

### KKT Optimality Certificate

We also verify the **equivalence theorem** (Kiefer, 1959) — the KKT optimality condition:

```
d_i(w*) = x_i^T F(w*)^{-1} x_i <= d    for all i
with equality for all i where w_i* > 0
```

where d_i is the leverage score of document i and d = 50 is the feature dimension. This is a provable certificate that the solver found the global optimum.



## Repository Structure

```
MSML604/
  src/
    data/
      loader.py              20 Newsgroups loading and inspection
    embeddings/
      encoder.py             SentenceEmbedder + PCAReducer classes
    selection/
      doptimal.py            DOptimalSelector: CVXPY solver + select()
      baselines.py           RandomSelector + UncertaintySampler
      utils.py               FIM, leverage scores, KKT verification
    evaluation/
      metrics.py             Classifier training, evaluation, experiment loop
    visualization/
      plots.py               All matplotlib figures as standalone functions
  experiments/
    run_experiment.py        End-to-end runner
  configs/
    config.yaml              All hyperparameters in one place
  notebooks/
    doptimal_20newsgroups.ipynb    Interactive Colab notebook
  report/
    main.tex                 IEEE two-column LaTeX driver
    abstract.tex
    introduction.tex
    formulation.tex
    experiment_plan.tex
  results/                   Generated outputs (gitignored)
```



## Setup

```bash
git clone https://github.com/AmeyHengle/MSML604
cd MSML604
pip install -r requirements.txt
pip install -e .
```



## Running the Experiment

```bash
python experiments/run_experiment.py
```

All hyperparameters are in `configs/config.yaml`. Results and figures are saved to `results/`.

To run with a custom config file:

```bash
python experiments/run_experiment.py path/to/custom_config.yaml
```



## Interactive Notebook

Open `notebooks/doptimal_20newsgroups.ipynb` in Google Colab. Enable GPU runtime for faster embedding generation — the MiniLM encoding step uses CUDA automatically when available.



## Results

| Budget k | D-optimal accuracy | Random accuracy | Improvement |
| | | | |
| 50  | TBD | TBD | TBD |
| 100 | TBD | TBD | TBD |
| 200 | TBD | TBD | TBD |
| 500 | TBD | TBD | TBD |



## References

- Kiefer, J. (1959). Optimum experimental designs. *JRSS-B*, 21(2), 272-304.
- Vandenberghe, L. and Boyd, S. (1996). Semidefinite programming. *SIAM Review*, 38(1), 49-95.
- Sener, O. and Savarese, S. (2018). Active learning for CNNs: A core-set approach. *ICLR 2018*.
- Diamond, S. and Boyd, S. (2016). CVXPY: A Python-embedded modeling language for convex optimization. *JMLR*, 17(83), 1-5.
- Rainforth, T. et al. (2024). Modern Bayesian experimental design. *Statistical Science*, 39(1), 100-124.
