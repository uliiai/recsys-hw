"""Multi-source i2i candidate generation and pairwise feature extraction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .content import ContentModels
from .ials import ImplicitALS
from .item_knn import ItemCooccurrence
from .lightgcn import LightGCN


def build_i2i_candidates(
    item_knn: ItemCooccurrence,
    ials: ImplicitALS,
    lightgcn: LightGCN,
    content: ContentModels,
    item_stats: pd.DataFrame,
    k_per_source: int = 25,
    rrf_k: float = 20.0,
) -> pd.DataFrame:
    """Merge top-K i2i candidates from 4 diverse sources and compute pairwise features.

    Sources:
      1. ItemKNN (co-occurrence shrunk cosine)
      2. ImplicitALS (matrix factorization cosine)
      3. LightGCN (graph neural network cosine — Part 2 algorithm)
      4. TitleTFIDF (lexical title content cosine)
    """
    n_items = len(item_stats)

    knn_idx, _ = item_knn.topk_i2i(k=k_per_source)
    ials_idx, _ = ials.topk_i2i(k=k_per_source)
    lgcn_idx, _ = lightgcn.topk_i2i(k=k_per_source)
    cnt_idx, _ = content.topk_i2i_title(k=k_per_source)

    anchors_list: list[int] = []
    cands_list: list[int] = []
    rank_knn_list: list[int] = []
    rank_ials_list: list[int] = []
    rank_lgcn_list: list[int] = []
    rank_cnt_list: list[int] = []

    miss_rank = k_per_source + 10

    for a in range(n_items):
        cand_ranks: dict[int, list[int]] = {}

        for src_i, arr in enumerate((knn_idx[a], ials_idx[a], lgcn_idx[a], cnt_idx[a])):
            for r, c in enumerate(arr):
                ci = int(c)
                if ci < 0 or ci == a:
                    continue
                if ci not in cand_ranks:
                    cand_ranks[ci] = [miss_rank, miss_rank, miss_rank, miss_rank]
                if r + 1 < cand_ranks[ci][src_i]:
                    cand_ranks[ci][src_i] = r + 1

        for ci, ranks in cand_ranks.items():
            anchors_list.append(a)
            cands_list.append(ci)
            rank_knn_list.append(ranks[0])
            rank_ials_list.append(ranks[1])
            rank_lgcn_list.append(ranks[2])
            rank_cnt_list.append(ranks[3])

    anchors = np.asarray(anchors_list, dtype=np.int32)
    cands = np.asarray(cands_list, dtype=np.int32)
    r_knn = np.asarray(rank_knn_list, dtype=np.float32)
    r_ials = np.asarray(rank_ials_list, dtype=np.float32)
    r_lgcn = np.asarray(rank_lgcn_list, dtype=np.float32)
    r_cnt = np.asarray(rank_cnt_list, dtype=np.float32)

    in_knn = (r_knn <= k_per_source).astype(np.float32)
    in_ials = (r_ials <= k_per_source).astype(np.float32)
    in_lgcn = (r_lgcn <= k_per_source).astype(np.float32)
    in_cnt = (r_cnt <= k_per_source).astype(np.float32)

    # Reciprocal Rank Fusion score across the 4 candidate generators (unsupervised baseline)
    rrf_score = (
        in_knn / (rrf_k + r_knn)
        + in_ials / (rrf_k + r_ials)
        + in_lgcn / (rrf_k + r_lgcn)
        + in_cnt / (rrf_k + r_cnt)
    ).astype(np.float32)

    # Collaborative & graph model pair similarities
    assert ials.item_embeddings_ is not None and ials.item_embeddings_norm_ is not None
    assert lightgcn.item_embeddings_ is not None and lightgcn.item_embeddings_norm_ is not None

    ials_cos = np.einsum("ij,ij->i", ials.item_embeddings_norm_[anchors], ials.item_embeddings_norm_[cands]).astype(np.float32)
    ials_dot = np.einsum("ij,ij->i", ials.item_embeddings_[anchors], ials.item_embeddings_[cands]).astype(np.float32)

    lgcn_cos = np.einsum("ij,ij->i", lightgcn.item_embeddings_norm_[anchors], lightgcn.item_embeddings_norm_[cands]).astype(np.float32)
    lgcn_dot = np.einsum("ij,ij->i", lightgcn.item_embeddings_[anchors], lightgcn.item_embeddings_[cands]).astype(np.float32)

    cooc_feats = item_knn.pair_features(anchors, cands)
    content_feats = content.pair_student_features(anchors, cands)

    # Historical item stats (strictly computed on history split)
    impr = item_stats["hist_impressions"].to_numpy(dtype=np.float32)
    pos = item_stats["hist_positives"].to_numpy(dtype=np.float32)
    ctr = item_stats["hist_ctr_smooth"].to_numpy(dtype=np.float32)

    data = {
        "anchor_idx": anchors,
        "candidate_idx": cands,
        "rrf_score": rrf_score,
        "n_sources": (in_knn + in_ials + in_lgcn + in_cnt).astype(np.float32),
        "in_knn": in_knn,
        "in_ials": in_ials,
        "in_lightgcn": in_lgcn,
        "in_content": in_cnt,
        "inv_rank_knn": (in_knn / r_knn).astype(np.float32),
        "inv_rank_ials": (in_ials / r_ials).astype(np.float32),
        "inv_rank_lightgcn": (in_lgcn / r_lgcn).astype(np.float32),
        "inv_rank_content": (in_cnt / r_cnt).astype(np.float32),
        "ials_cos": ials_cos,
        "ials_dot": ials_dot,
        "lightgcn_cos": lgcn_cos,
        "lightgcn_dot": lgcn_dot,
        **cooc_feats,
        **content_feats,
        "anchor_hist_impr_log": np.log1p(impr[anchors]).astype(np.float32),
        "anchor_hist_pos_log": np.log1p(pos[anchors]).astype(np.float32),
        "anchor_hist_ctr": ctr[anchors].astype(np.float32),
        "cand_hist_impr_log": np.log1p(impr[cands]).astype(np.float32),
        "cand_hist_pos_log": np.log1p(pos[cands]).astype(np.float32),
        "cand_hist_ctr": ctr[cands].astype(np.float32),
        "pop_ratio_log": (np.log1p(pos[cands]) - np.log1p(pos[anchors])).astype(np.float32),
        "ctr_diff": (ctr[cands] - ctr[anchors]).astype(np.float32),
    }
    return pd.DataFrame(data)
