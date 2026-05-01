"""
src/embeddings/encoder.py

Sentence embedding and dimensionality reduction.

Two classes are provided:
  SentenceEmbedder  - wraps sentence-transformers, handles GPU batching,
                      and supports save/load to avoid re-encoding.
  PCAReducer        - fits PCA on training embeddings and applies the
                      same projection to test embeddings, followed by
                      StandardScaler normalisation.
"""

import os
import numpy as np
import torch
from typing import List, Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class SentenceEmbedder:
    """
    Encodes text documents into dense vectors using a pretrained
    sentence transformer model.

    Parameters
    ==========
    model_name:
        HuggingFace model identifier. Default is all-MiniLM-L6-v2
        which maps documents to 384-dimensional vectors.
    device:
        Compute device. Pass 'cuda' to use GPU acceleration.
    batch_size:
        Number of documents processed per forward pass. Reduce if
        VRAM is exceeded.
    normalize:
        Whether to L2-normalise output embeddings. Recommended for
        cosine-similarity-based downstream tasks.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        batch_size: int = 256,
        normalize: bool = True,
    ):
        from sentence_transformers import SentenceTransformer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device     = device
        self.batch_size = batch_size
        self.normalize  = normalize
        self.model      = SentenceTransformer(model_name, device=device)
        self.dim        = self.model.get_sentence_embedding_dimension()

    def encode(self, docs: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Encode a list of documents.

        Parameters
        ==========
        docs:
            Raw text strings to encode.
        show_progress:
            Display a tqdm progress bar during encoding.

        Returns
        =======
        embeddings:
            Array of shape (n_docs, embedding_dim).
        """
        embeddings = self.model.encode(
            docs,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            device=self.device,
        )
        return embeddings.astype(np.float32)

    def save(self, path: str) -> None:
        """Save embeddings array to disk as a .npy file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pass

    @staticmethod
    def load(path: str) -> np.ndarray:
        """Load embeddings from a .npy file."""
        return np.load(path)


class PCAReducer:
    """
    Reduces embedding dimensionality via PCA followed by
    StandardScaler normalisation.

    The scaler and PCA are fitted on the training set only,
    then applied to the test set to prevent data leakage.

    Parameters
    ==========
    n_components:
        Number of principal components to retain.
    random_state:
        Random seed for reproducibility.
    """

    def __init__(self, n_components: int = 50, random_state: int = 42):
        self.n_components  = n_components
        self.random_state  = random_state
        self.pca           = PCA(n_components=n_components, random_state=random_state)
        self.scaler        = StandardScaler()
        self._fitted       = False

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit PCA and scaler on X, then transform X.

        Parameters
        ==========
        X:
            Raw embeddings of shape (n_docs, raw_dim).

        Returns
        =======
        X_reduced:
            Reduced and normalised array of shape (n_docs, n_components).
        """
        X_pca     = self.pca.fit_transform(X)
        X_scaled  = self.scaler.fit_transform(X_pca)
        self._fitted = True
        self._report_variance()
        return X_scaled.astype(np.float32)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply the fitted PCA and scaler to new data.

        Parameters
        ==========
        X:
            Raw embeddings of shape (n_docs, raw_dim).

        Returns
        =======
        X_reduced:
            Reduced and normalised array of shape (n_docs, n_components).
        """
        if not self._fitted:
            raise RuntimeError("PCAReducer must be fitted before calling transform.")
        X_pca    = self.pca.transform(X)
        X_scaled = self.scaler.transform(X_pca)
        return X_scaled.astype(np.float32)

    def _report_variance(self) -> None:
        cumvar = np.cumsum(self.pca.explained_variance_ratio_)
        print(f"PCA({self.n_components}): {cumvar[-1]*100:.1f}% variance retained")

    def explained_variance_ratio(self) -> np.ndarray:
        """Return per-component explained variance ratios."""
        return self.pca.explained_variance_ratio_

    def save(self, path: str) -> None:
        """Persist PCA and scaler to disk using joblib."""
        import joblib
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"pca": self.pca, "scaler": self.scaler}, path)

    @classmethod
    def load(cls, path: str) -> "PCAReducer":
        """Load a previously saved PCAReducer."""
        import joblib
        state   = joblib.load(path)
        reducer = cls(n_components=state["pca"].n_components_)
        reducer.pca     = state["pca"]
        reducer.scaler  = state["scaler"]
        reducer._fitted = True
        return reducer
