"""Implicit ALS collaborative model for i2i candidates and pair/user features."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _least_squares_step(extra: sparse.csr_matrix, fixed: np.ndarray, reg: float) -> np.ndarray:
    """Solve weighted implicit ALS normal equations for binary positive targets p_ui = 1."""
    n_rows = extra.shape[0]
    dim = fixed.shape[1]
    out = np.zeros((n_rows, dim), dtype=np.float64)
    gram = fixed.T @ fixed + reg * np.eye(dim, dtype=np.float64)
    for row in range(n_rows):
        lo, hi = extra.indptr[row], extra.indptr[row + 1]
        if lo == hi:
            continue
        ids = extra.indices[lo:hi]
        y = fixed[ids]
        w = extra.data[lo:hi]
        a = gram + (y.T * w) @ y
        b = y.T @ (1.0 + w)
        out[row] = np.linalg.solve(a, b)
    return out


class ImplicitALS:
    """Implicit ALS on binary positive interactions with confidence c_ui = 1 + alpha."""

    def __init__(self, factors: int = 48, alpha: float = 15.0, reg: float = 10.0, iterations: int = 10, seed: int = 42):
        self.factors = factors
        self.alpha = alpha
        self.reg = reg
        self.iterations = iterations
        self.seed = seed
        self.user_embeddings_: np.ndarray | None = None
        self.item_embeddings_: np.ndarray | None = None
        self.item_embeddings_norm_: np.ndarray | None = None
        self.loss_history: list[float] = []

    def fit(self, pos_matrix: sparse.csr_matrix) -> "ImplicitALS":
        mat = sparse.csr_matrix(pos_matrix, dtype=np.float64)
        mat.data[:] = self.alpha
        mat.eliminate_zeros()
        mat.sort_indices()
        mat_t = mat.T.tocsr()
        mat_t.sort_indices()

        rng = np.random.default_rng(self.seed)
        items = rng.normal(0.0, 0.05, size=(mat.shape[1], self.factors))
        users = np.zeros((mat.shape[0], self.factors), dtype=np.float64)
        self.loss_history = []

        u_idx, i_idx = mat.nonzero()
        c_vals = 1.0 + mat.data

        for _ in range(self.iterations):
            users = _least_squares_step(mat, items, self.reg)
            items = _least_squares_step(mat_t, users, self.reg)

            pred = np.einsum("ij,ij->i", users[u_idx], items[i_idx])
            all_sq = float(np.sum((users.T @ users) * (items.T @ items)))
            loss = (
                all_sq
                + float(np.sum(c_vals * (1.0 - pred) ** 2 - pred**2))
                + self.reg * float(np.sum(users**2) + np.sum(items**2))
            )
            self.loss_history.append(loss)

        self.user_embeddings_ = users.astype(np.float32)
        self.item_embeddings_ = items.astype(np.float32)
        norms = np.linalg.norm(self.item_embeddings_, axis=1, keepdims=True)
        self.item_embeddings_norm_ = self.item_embeddings_ / np.maximum(norms, 1e-12)
        return self

    def topk_i2i(self, k: int = 50, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Return top-k cosine neighbors (indices, scores) for every item."""
        assert self.item_embeddings_norm_ is not None
        emb = self.item_embeddings_norm_
        n_items = emb.shape[0]
        top_idx = np.zeros((n_items, k), dtype=np.int32)
        top_sim = np.zeros((n_items, k), dtype=np.float32)
        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            sims = emb[start:end] @ emb.T
            for row_i, item_i in enumerate(range(start, end)):
                sims[row_i, item_i] = -np.inf
            part = np.argpartition(-sims, kth=min(k, n_items - 1), axis=1)[:, :k]
            row_vals = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-row_vals, axis=1, kind="stable")
            top_idx[start:end] = np.take_along_axis(part, order, axis=1)
            top_sim[start:end] = np.take_along_axis(row_vals, order, axis=1)
        return top_idx, top_sim
