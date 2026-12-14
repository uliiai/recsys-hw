"""Co-occurrence ItemKNN model with shrinkage, PMI, and Jaccard statistics."""
from __future__ import annotations

import numpy as np
from scipy import sparse


class ItemCooccurrence:
    """Computes sparse item-item co-occurrence, cosine-shrunk KNN, PMI, and Jaccard."""

    def __init__(self, shrink: float = 10.0):
        self.shrink = shrink
        self.n_users_: int = 0
        self.item_counts_: np.ndarray | None = None
        self.cooc_csr_: sparse.csr_matrix | None = None
        self.sim_csr_: sparse.csr_matrix | None = None

    def fit(self, pos_matrix: sparse.csr_matrix) -> "ItemCooccurrence":
        mat = sparse.csr_matrix(pos_matrix, dtype=np.float32)
        mat.data[:] = 1.0
        mat.eliminate_zeros()
        self.n_users_ = mat.shape[0]
        self.item_counts_ = np.asarray(mat.sum(axis=0)).ravel().astype(np.float32)

        cooc = (mat.T @ mat).tocsr()
        cooc.setdiag(0.0)
        cooc.eliminate_zeros()
        self.cooc_csr_ = cooc

        coo = cooc.tocoo()
        denom = np.sqrt(np.maximum(self.item_counts_[coo.row] * self.item_counts_[coo.col], 1e-12))
        cos = coo.data / denom
        shrunk = cos * (coo.data / (coo.data + self.shrink))
        self.sim_csr_ = sparse.csr_matrix((shrunk.astype(np.float32), (coo.row, coo.col)), shape=cooc.shape)
        return self

    def topk_i2i(self, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        """Return top-k shrunk cosine neighbors for every item."""
        assert self.sim_csr_ is not None
        n_items = self.sim_csr_.shape[0]
        top_idx = np.full((n_items, k), -1, dtype=np.int32)
        top_sim = np.zeros((n_items, k), dtype=np.float32)
        indptr = self.sim_csr_.indptr
        indices = self.sim_csr_.indices
        data = self.sim_csr_.data

        for item in range(n_items):
            lo, hi = indptr[item], indptr[item + 1]
            if lo == hi:
                continue
            row_idx = indices[lo:hi]
            row_val = data[lo:hi]
            if len(row_val) > k:
                part = np.argpartition(-row_val, k)[:k]
                row_idx = row_idx[part]
                row_val = row_val[part]
            order = np.argsort(-row_val, kind="stable")
            take = min(k, len(order))
            top_idx[item, :take] = row_idx[order[:take]]
            top_sim[item, :take] = row_val[order[:take]]
        return top_idx, top_sim

    def pair_features(self, anchors: np.ndarray, candidates: np.ndarray) -> dict[str, np.ndarray]:
        """Extract exact co-occurrence count, shrunk cosine, Jaccard, and PMI for pairs."""
        assert self.cooc_csr_ is not None and self.item_counts_ is not None
        cooc_vals = np.asarray(self.cooc_csr_[anchors, candidates]).ravel().astype(np.float32)
        cnt_a = self.item_counts_[anchors]
        cnt_c = self.item_counts_[candidates]

        denom_cos = np.sqrt(np.maximum(cnt_a * cnt_c, 1e-12))
        raw_cos = cooc_vals / denom_cos
        shrunk_cos = raw_cos * (cooc_vals / (cooc_vals + self.shrink))
        union = np.maximum(cnt_a + cnt_c - cooc_vals, 1.0)
        jaccard = cooc_vals / union

        # Smoothed PMI: log((cooc * N) / (cnt_a * cnt_c))
        p_joint = (cooc_vals + 0.5) / (self.n_users_ + 1.0)
        p_indep = np.maximum((cnt_a + 0.5) * (cnt_c + 0.5) / ((self.n_users_ + 1.0) ** 2), 1e-12)
        pmi = np.where(cooc_vals > 0, np.log(p_joint / p_indep), -5.0).astype(np.float32)

        return {
            "cooc_count": cooc_vals,
            "cooc_log1p": np.log1p(cooc_vals).astype(np.float32),
            "itemknn_cos": raw_cos.astype(np.float32),
            "itemknn_shrunk": shrunk_cos.astype(np.float32),
            "cooc_jaccard": jaccard.astype(np.float32),
            "cooc_pmi": pmi,
        }
