"""Attractiveness Model for re-ranking filtered i2i lists using user 1/0 ratings."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ATTRACTIVENESS_FEATURES = [
    "relevance_score",
    "rrf_score",
    "n_sources",
    "in_knn",
    "in_ials",
    "in_lightgcn",
    "in_content",
    "inv_rank_knn",
    "inv_rank_ials",
    "inv_rank_lightgcn",
    "inv_rank_content",
    "ials_cos",
    "ials_dot",
    "lightgcn_cos",
    "lightgcn_dot",
    "itemknn_cos",
    "itemknn_shrunk",
    "cooc_count",
    "cooc_log1p",
    "cooc_jaccard",
    "cooc_pmi",
    "title_tfidf_cos",
    "title_char_tfidf_cos",
    "title_svd_cos",
    "title_jaccard",
    "title_len_a",
    "title_len_c",
    "content_len_a_log",
    "content_len_c_log",
    "content_len_ratio",
    "anchor_hist_impr_log",
    "anchor_hist_pos_log",
    "anchor_hist_ctr",
    "cand_hist_impr_log",
    "cand_hist_pos_log",
    "cand_hist_ctr",
    "pop_ratio_log",
    "ctr_diff",
]


def build_attractiveness_dataset(
    filtered_pairs: pd.DataFrame,
    user_history_pos: dict[int, list[int]],
    user_target_ratings: dict[int, dict[int, int]],
    max_anchors_per_user: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Build (user_idx, anchor_idx, candidate_idx, label) examples on filtered i2i lists.

    For each user u:
      - take u's liked anchors from history (deterministic cap if > max_anchors_per_user)
      - intersect each anchor's filtered i2i candidates with items rated (0 or 1) in user_target_ratings[u]
      - assign label = user_target_ratings[u][candidate] in {0, 1}.
    """
    # Map anchor_idx -> (candidate_idx array, row index in filtered_pairs)
    anchor_to_cands: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    anchor_vals = filtered_pairs["anchor_idx"].to_numpy()
    cand_vals = filtered_pairs["candidate_idx"].to_numpy()
    order = np.argsort(anchor_vals, kind="mergesort")
    sorted_a = anchor_vals[order]
    sorted_c = cand_vals[order]
    uniq_a, starts, counts = np.unique(sorted_a, return_index=True, return_counts=True)
    for a, st, cnt in zip(uniq_a, starts, counts):
        anchor_to_cands[int(a)] = (sorted_c[st : st + cnt], order[st : st + cnt])

    rng = np.random.default_rng(seed)
    u_out: list[int] = []
    pair_row_out: list[int] = []
    y_out: list[int] = []

    for u in sorted(user_target_ratings):
        ratings = user_target_ratings[u]
        if not ratings:
            continue
        anchors = user_history_pos.get(u, [])
        if not anchors:
            continue
        if len(anchors) > max_anchors_per_user:
            anchors = sorted(rng.choice(anchors, size=max_anchors_per_user, replace=False).tolist())

        rated_keys = set(ratings.keys())
        for a in anchors:
            entry = anchor_to_cands.get(int(a))
            if entry is None:
                continue
            cands, rows = entry
            for c, r_idx in zip(cands, rows):
                ci = int(c)
                if ci in rated_keys:
                    u_out.append(int(u))
                    pair_row_out.append(int(r_idx))
                    y_out.append(int(ratings[ci]))

    if not u_out:
        return pd.DataFrame(columns=["user_idx", "pair_row", "anchor_idx", "candidate_idx", "label"])

    pair_row_arr = np.asarray(pair_row_out, dtype=np.int64)
    out = pd.DataFrame(
        {
            "user_idx": np.asarray(u_out, dtype=np.int32),
            "pair_row": pair_row_arr,
            "anchor_idx": anchor_vals[pair_row_arr],
            "candidate_idx": cand_vals[pair_row_arr],
            "label": np.asarray(y_out, dtype=np.int8),
        }
    )
    return out


class AttractivenessModel:
    """LightGBM attractiveness scorer predicting P(user likes candidate | user liked anchor).

    Uses only (anchor, candidate) pair features so that every filtered i2i list
    can be scored and pre-sorted offline prior to test-time serving.
    """

    def __init__(self, feature_cols: list[str] | None = None, seed: int = 42, n_jobs: int = 4):
        self.feature_cols = feature_cols or list(ATTRACTIVENESS_FEATURES)
        self.seed = seed
        self.n_jobs = n_jobs
        self.model_: lgb.LGBMClassifier | None = None
        self.val_metrics_: dict[str, float] = {}

    def fit(
        self,
        filtered_pairs: pd.DataFrame,
        train_examples: pd.DataFrame,
        val_examples: pd.DataFrame,
    ) -> "AttractivenessModel":
        feat_matrix = filtered_pairs[self.feature_cols].to_numpy(dtype=np.float32)

        # Aggregate (anchor, candidate) empirical observations in train_examples as weighted rows
        # to keep training fast and exact without duplicating identical feature vectors.
        tr_agg = (
            train_examples.groupby("pair_row", sort=False)["label"]
            .agg(n_obs="count", n_pos="sum")
            .reset_index()
        )
        tr_rows_pos = tr_agg[tr_agg["n_pos"] > 0]
        tr_rows_neg = tr_agg[tr_agg["n_obs"] > tr_agg["n_pos"]]

        row_idx = np.concatenate(
            [tr_rows_pos["pair_row"].to_numpy(dtype=np.int64), tr_rows_neg["pair_row"].to_numpy(dtype=np.int64)]
        )
        y_tr = np.concatenate(
            [np.ones(len(tr_rows_pos), dtype=np.int8), np.zeros(len(tr_rows_neg), dtype=np.int8)]
        )
        w_tr = np.concatenate(
            [
                tr_rows_pos["n_pos"].to_numpy(dtype=np.float32),
                (tr_rows_neg["n_obs"] - tr_rows_neg["n_pos"]).to_numpy(dtype=np.float32),
            ]
        )
        x_tr = pd.DataFrame(feat_matrix[row_idx], columns=self.feature_cols)

        va_rows = val_examples["pair_row"].to_numpy(dtype=np.int64)
        x_va = pd.DataFrame(feat_matrix[va_rows], columns=self.feature_cols)
        y_va = val_examples["label"].to_numpy(dtype=np.int8)

        model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=100,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        model.fit(
            x_tr,
            y_tr,
            sample_weight=w_tr,
            eval_X=x_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
        )
        self.model_ = model

        va_pred = model.predict_proba(x_va)[:, 1]
        self.val_metrics_ = {
            "roc_auc": float(roc_auc_score(y_va, va_pred)),
            "pr_auc": float(average_precision_score(y_va, va_pred)),
            "positive_rate_val": float(y_va.mean()),
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
        }
        return self

    def predict_pairs(self, filtered_pairs: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict_proba(filtered_pairs[self.feature_cols])[:, 1].astype(np.float32)

    def feature_importance(self) -> pd.DataFrame:
        assert self.model_ is not None
        return pd.DataFrame(
            {
                "feature": self.feature_cols,
                "gain": self.model_.booster_.feature_importance(importance_type="gain"),
                "split": self.model_.booster_.feature_importance(importance_type="split"),
            }
        ).sort_values("gain", ascending=False, ignore_index=True)
