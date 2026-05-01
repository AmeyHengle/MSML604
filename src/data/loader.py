"""
src/data/loader.py

Handles loading and splitting the 20 Newsgroups dataset.
All dataset-specific logic is isolated here so that swapping
datasets only requires modifying this file.
"""

import numpy as np
from sklearn.datasets import fetch_20newsgroups
from typing import Tuple, List


def load_20newsgroups(
    remove: Tuple[str, ...] = ("headers", "footers", "quotes"),
    shuffle: bool = True,
    random_state: int = 42,
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray, List[str]]:
    """
    Load the 20 Newsgroups train and test splits.

    Parameters
    ==========
    remove:
        Metadata fields to strip from documents. Removing headers,
        footers and quotes forces the model to rely on document content
        rather than metadata artefacts.
    shuffle:
        Whether to shuffle documents within each split.
    random_state:
        Random seed for reproducibility.

    Returns
    =======
    docs_train, docs_test:
        Raw text documents for train and test splits.
    y_train, y_test:
        Integer class labels (0 to 19).
    class_names:
        Human-readable label strings for all 20 classes.
    """
    train_data = fetch_20newsgroups(
        subset="train",
        remove=remove,
        shuffle=shuffle,
        random_state=random_state,
    )
    test_data = fetch_20newsgroups(
        subset="test",
        remove=remove,
        shuffle=shuffle,
        random_state=random_state,
    )

    docs_train  = train_data.data
    docs_test   = test_data.data
    y_train     = np.array(train_data.target)
    y_test      = np.array(test_data.target)
    class_names = train_data.target_names

    return docs_train, docs_test, y_train, y_test, class_names


def dataset_summary(
    docs_train: List[str],
    docs_test: List[str],
    y_train: np.ndarray,
    class_names: List[str],
) -> None:
    """Print a concise summary of the loaded dataset."""
    n_classes = len(class_names)
    print(f"20 Newsgroups dataset")
    print(f"  Training pool : {len(docs_train):,} documents")
    print(f"  Test set      : {len(docs_test):,} documents")
    print(f"  Classes       : {n_classes}")
    counts = np.bincount(y_train, minlength=n_classes)
    print(f"  Docs per class: min={counts.min()} | max={counts.max()} | mean={counts.mean():.0f}")
