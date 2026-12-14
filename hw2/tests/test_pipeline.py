"""Unit tests for HW2 Zen recommender pipeline (independent of full dataset download)."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from data_utils import _stratified_user_split
from evaluation import (
    evaluate_candidate_recall,
    evaluate_group_ndcg,
    evaluate_recommendations,
    ndcg_at_k_binary,
    paired_bootstrap,
)
from models import (
    AttractivenessModel,
    DCNRanker,
    GBDTRanker,
    ImplicitALS,
    ItemCooccurrence,
    LightGCN,
    RelevanceModel,
    aggregate_i2i_recommendations,
    build_attractiveness_dataset,
    build_i2i_lookup,
    evaluate_relevance_threshold,
    label_relevance_silver,
)


class PipelineUnitTests(unittest.TestCase):
    def test_stratified_split_disjoint_and_reproducible(self):
        ratings = {i: (1 if i < 20 else 0) for i in range(100)}
        h1, a1, v1 = _stratified_user_split(ratings, np.random.default_rng(42))
        h2, a2, v2 = _stratified_user_split(ratings, np.random.default_rng(42))
        self.assertEqual(h1, h2)
        self.assertEqual(a1, a2)
        self.assertEqual(v1, v2)
        self.assertEqual(len(set(h1) & set(a1)), 0)
        self.assertEqual(len(set(h1) & set(v1)), 0)
        self.assertEqual(len(set(a1) & set(v1)), 0)
        self.assertEqual(len(h1) + len(a1) + len(v1), 100)
        self.assertEqual(sum(h1.values()), 12)
        self.assertEqual(sum(a1.values()), 4)
        self.assertEqual(sum(v1.values()), 4)

    def test_metrics_exact_values(self):
        # Relevant items {0, 10}; ranked [0, 1, 2, ...]
        ndcg = ndcg_at_k_binary(list(range(10)), {0, 10}, k=10)
        expected = 1.0 / (1.0 + 1.0 / np.log2(3.0))
        self.assertAlmostEqual(ndcg, expected, places=10)

        summary, _ = evaluate_recommendations(
            recommendations={0: list(range(10))},
            users=[0],
            truth={0: {0, 10}},
            catalog_size=100,
            k=10,
        )
        self.assertAlmostEqual(summary["NDCG@10"], expected, places=10)
        self.assertAlmostEqual(summary["Recall@10"], 0.5, places=10)
        self.assertAlmostEqual(summary["Precision@10"], 0.1, places=10)
        self.assertAlmostEqual(summary["Coverage@10"], 0.1, places=10)

    def test_group_ndcg_prefers_better_ranking(self):
        df = pd.DataFrame(
            {
                "user_idx": [0, 0, 0, 1, 1, 1],
                "anchor_idx": [5, 5, 5, 7, 7, 7],
                "candidate_idx": [1, 2, 3, 4, 5, 6],
                "label": [1, 0, 0, 0, 1, 0],
                "rel_score": [0.1, 0.9, 0.5, 0.9, 0.1, 0.5],
                "attr_score": [0.9, 0.2, 0.1, 0.2, 0.95, 0.1],
            }
        )
        ndcg_rel, _ = evaluate_group_ndcg(df, ["user_idx", "anchor_idx"], "rel_score", k=10)
        ndcg_attr, _ = evaluate_group_ndcg(df, ["user_idx", "anchor_idx"], "attr_score", k=10)
        self.assertAlmostEqual(ndcg_attr, 1.0, places=10)
        self.assertLess(ndcg_rel, 0.6)

    def test_ials_and_lightgcn_and_knn_smoke(self):
        rng = np.random.default_rng(7)
        mat = sparse.csr_matrix((rng.random((25, 20)) < 0.25).astype(np.float32))
        ials = ImplicitALS(factors=4, alpha=5.0, reg=1.0, iterations=5, seed=42).fit(mat)
        self.assertTrue(np.all(np.diff(ials.loss_history) <= 1e-6))
        idx_i, _ = ials.topk_i2i(k=5)
        self.assertEqual(idx_i.shape, (20, 5))

        lgcn = LightGCN(25, 20, embedding_dim=8, n_layers=2, epochs=4, batch_size=64, seed=42).fit(mat)
        idx_g, _ = lgcn.topk_i2i(k=5)
        self.assertEqual(idx_g.shape, (20, 5))
        # No self-neighbors
        for i in range(20):
            self.assertNotIn(i, idx_g[i])
            self.assertNotIn(i, idx_i[i])

        knn = ItemCooccurrence(shrink=5.0).fit(mat)
        feats = knn.pair_features(np.array([0, 1]), np.array([1, 2]))
        self.assertIn("cooc_pmi", feats)
        self.assertEqual(len(feats["itemknn_shrunk"]), 2)

    def test_candidate_recall_and_seen_exclusion(self):
        pairs = pd.DataFrame(
            {
                "anchor_idx": [0, 0, 0, 1, 1],
                "candidate_idx": [2, 3, 4, 3, 5],
                "score": [0.9, 0.8, 0.7, 0.95, 0.6],
            }
        )
        lookup = build_i2i_lookup(pairs, "score")
        cands = aggregate_i2i_recommendations(
            lookup=lookup,
            users=[10],
            user_anchors={10: [0, 1]},
            user_seen={10: {0, 1, 2}},
            top_m=3,
        )
        # Item 2 is seen -> must be excluded; item 3 is supported by both anchors -> first
        self.assertNotIn(2, cands[10])
        self.assertEqual(cands[10][0], 3)
        rec = evaluate_candidate_recall(cands, [10], {10: {3, 99}}, m=3)
        self.assertAlmostEqual(rec["Recall@3"], 0.5, places=10)

    def test_silver_labeling_and_threshold_eval(self):
        teacher = {
            "teacher_encoder_cos": np.array([0.80, 0.65, 0.65, 0.30], dtype=np.float32),
            "teacher_full_tfidf_cos": np.array([0.02, 0.15, 0.01, 0.01], dtype=np.float32),
            "teacher_full_jaccard": np.array([0.01, 0.06, 0.01, 0.00], dtype=np.float32),
        }
        y, _ = label_relevance_silver(teacher)
        self.assertEqual(y.tolist(), [1, 1, 0, 0])
        pairs = pd.DataFrame({"anchor_idx": [0, 0, 0, 0], "candidate_idx": [1, 2, 3, 4]})
        res = evaluate_relevance_threshold(
            pairs, y, np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float32), np.ones(4, dtype=bool), 0.5, min_keep_per_anchor=1
        )
        self.assertAlmostEqual(res["linked_share_before"], 0.5, places=6)
        self.assertAlmostEqual(res["linked_share_after"], 1.0, places=6)

    def test_bootstrap_direction(self):
        res = paired_bootstrap(np.array([0.3, 0.4, 0.5, 0.6]), np.array([0.1, 0.2, 0.2, 0.3]), repetitions=500, seed=42)
        self.assertGreater(res["difference"], 0.0)
        self.assertGreater(res["ci_low"], 0.0)


if __name__ == "__main__":
    unittest.main()
