"""LightGCN collaborative filtering model (PyTorch) for i2i candidate generation and embeddings.

Implements multi-layer normalized graph convolution on the bipartite user-item
positive interaction graph (He et al., SIGIR 2020) trained with BPR loss.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy import sparse


def build_normalized_adjacency(pos_matrix: sparse.csr_matrix) -> torch.Tensor:
    """Build symmetric normalized adjacency D^{-1/2} A D^{-1/2} for bipartite graph."""
    n_users, n_items = pos_matrix.shape
    n_nodes = n_users + n_items
    coo = pos_matrix.tocoo()
    u = coo.row.astype(np.int64)
    i = coo.col.astype(np.int64) + n_users

    rows = np.concatenate([u, i])
    cols = np.concatenate([i, u])
    deg = np.bincount(rows, minlength=n_nodes).astype(np.float32)
    inv_sqrt_deg = np.zeros_like(deg)
    nz = deg > 0
    inv_sqrt_deg[nz] = 1.0 / np.sqrt(deg[nz])
    vals = inv_sqrt_deg[rows] * inv_sqrt_deg[cols]

    indices = torch.from_numpy(np.vstack([rows, cols]))
    values = torch.from_numpy(vals.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes)).coalesce()


class LightGCN(nn.Module):
    """Lightweight Graph Convolution Network for bipartite user-item graphs."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        n_layers: int = 2,
        lr: float = 1e-2,
        reg: float = 1e-4,
        epochs: int = 25,
        batch_size: int = 4096,
        seed: int = 42,
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        torch.manual_seed(seed)
        self.user_emb = nn.Embedding(n_users, embedding_dim)
        self.item_emb = nn.Embedding(n_items, embedding_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)

        self.loss_history: list[float] = []
        self.user_embeddings_: np.ndarray | None = None
        self.item_embeddings_: np.ndarray | None = None
        self.item_embeddings_norm_: np.ndarray | None = None

    def propagate(self, adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        all_emb = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        embs = [all_emb]
        cur = all_emb
        for _ in range(self.n_layers):
            cur = torch.sparse.mm(adj, cur)
            embs.append(cur)
        final = torch.stack(embs, dim=0).mean(dim=0)
        return final[: self.n_users], final[self.n_users :]

    def fit(self, pos_matrix: sparse.csr_matrix) -> "LightGCN":
        """Train LightGCN with BPR loss on positive user-item interactions."""
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        pos_csr = sparse.csr_matrix(pos_matrix, dtype=np.float32)
        pos_csr.data[:] = 1.0
        pos_csr.eliminate_zeros()
        adj = build_normalized_adjacency(pos_csr)

        coo = pos_csr.tocoo()
        pos_users = coo.row.astype(np.int64)
        pos_items = coo.col.astype(np.int64)
        n_edges = len(pos_users)

        # Build fast per-user positive sets for negative sampling rejection
        user_pos_sets = [set(pos_csr.indices[pos_csr.indptr[u] : pos_csr.indptr[u + 1]]) for u in range(self.n_users)]

        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        self.loss_history = []

        for _ in range(self.epochs):
            perm = rng.permutation(n_edges)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_edges, self.batch_size):
                idx = perm[start : start + self.batch_size]
                bu = pos_users[idx]
                bpos = pos_items[idx]
                bneg = rng.integers(0, self.n_items, size=len(idx))
                # One fast resampling pass for accidental collisions
                for k_i in range(len(idx)):
                    if int(bneg[k_i]) in user_pos_sets[int(bu[k_i])]:
                        cand = int(rng.integers(0, self.n_items))
                        tries = 0
                        while cand in user_pos_sets[int(bu[k_i])] and tries < 5:
                            cand = int(rng.integers(0, self.n_items))
                            tries += 1
                        bneg[k_i] = cand

                u_t = torch.from_numpy(bu)
                p_t = torch.from_numpy(bpos)
                n_t = torch.from_numpy(bneg)

                u_all, i_all = self.propagate(adj)
                u_e = u_all[u_t]
                pos_e = i_all[p_t]
                neg_e = i_all[n_t]

                pos_scores = (u_e * pos_e).sum(dim=1)
                neg_scores = (u_e * neg_e).sum(dim=1)
                bpr_loss = -torch.nn.functional.logsigmoid(pos_scores - neg_scores).mean()

                # L2 regularization on ego (layer-0) embeddings as in original LightGCN
                reg_loss = (
                    self.user_emb(u_t).pow(2).sum()
                    + self.item_emb(p_t).pow(2).sum()
                    + self.item_emb(n_t).pow(2).sum()
                ) / (2.0 * len(idx))

                loss = bpr_loss + self.reg * reg_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.detach())
                n_batches += 1

            self.loss_history.append(epoch_loss / max(n_batches, 1))

        with torch.no_grad():
            u_final, i_final = self.propagate(adj)
            self.user_embeddings_ = u_final.cpu().numpy().astype(np.float32)
            self.item_embeddings_ = i_final.cpu().numpy().astype(np.float32)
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
