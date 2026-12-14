"""Automatic relevance labeling and LightGBM Relevance Model for i2i filtering."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


RELEVANCE_FEATURES = [
    "ials_cos",
    "ials_dot",
    "lightgcn_cos",
    "lightgcn_dot",
    "itemknn_cos",
    "itemknn_shrunk",
    "cooc_log1p",
    "cooc_jaccard",
    "cooc_pmi",
    "n_sources",
    "in_knn",
    "in_ials",
    "in_lightgcn",
    "in_content",
    "inv_rank_knn",
    "inv_rank_ials",
    "inv_rank_lightgcn",
    "inv_rank_content",
    "title_tfidf_cos",
    "title_char_tfidf_cos",
    "title_svd_cos",
    "title_jaccard",
    "title_token_overlap",
    "title_len_a",
    "title_len_c",
    "content_len_a_log",
    "content_len_c_log",
    "content_len_ratio",
]


def label_relevance_silver(
    teacher_signals: dict[str, np.ndarray],
    encoder_thresh: float = 0.62,
    lexical_tfidf_thresh: float = 0.08,
    strong_encoder_thresh: float = 0.72,
) -> tuple[np.ndarray, np.ndarray]:
    """Build automatic silver relevance labels from full-text lexical + encoder similarity.

    A pair is labeled relevant (1) when:
      - pretrained Russian text encoder cosine >= strong_encoder_thresh, OR
      - encoder cosine >= encoder_thresh AND full-text lexical TF-IDF cosine >= lexical_tfidf_thresh.
    Also returns a continuous teacher relevance score for diagnostics.
    """
    enc = np.asarray(teacher_signals["teacher_encoder_cos"], dtype=np.float32)
    ftf = np.asarray(teacher_signals["teacher_full_tfidf_cos"], dtype=np.float32)
    fj = np.asarray(teacher_signals["teacher_full_jaccard"], dtype=np.float32)

    y_rel = (
        (enc >= strong_encoder_thresh)
        | ((enc >= encoder_thresh) & ((ftf >= lexical_tfidf_thresh) | (fj >= 0.04)))
    ).astype(np.int8)
    teacher_score = (0.7 * enc + 0.2 * ftf + 0.1 * fj).astype(np.float32)
    return y_rel, teacher_score


class RelevanceModel:
    """LightGBM binary classifier predicting full-text item-item relevance from fast pair features."""

    def __init__(self, feature_cols: list[str] | None = None, seed: int = 42, n_jobs: int = 4):
        self.feature_cols = feature_cols or list(RELEVANCE_FEATURES)
        self.seed = seed
        self.n_jobs = n_jobs
        self.model_: lgb.LGBMClassifier | None = None
        self.val_metrics_: dict[str, float] = {}

    def fit(
        self,
        pairs_df: pd.DataFrame,
        y_rel: np.ndarray,
        train_mask: np.ndarray,
        val_mask: np.ndarray,
    ) -> "RelevanceModel":
        x_tr = pairs_df.loc[train_mask, self.feature_cols]
        y_tr = y_rel[train_mask]
        x_va = pairs_df.loc[val_mask, self.feature_cols]
        y_va = y_rel[val_mask]

        model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )
        model.fit(
            x_tr,
            y_tr,
            eval_X=x_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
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

    def predict(self, pairs_df: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict_proba(pairs_df[self.feature_cols])[:, 1].astype(np.float32)

    def feature_importance(self) -> pd.DataFrame:
        assert self.model_ is not None
        return pd.DataFrame(
            {
                "feature": self.feature_cols,
                "gain": self.model_.booster_.feature_importance(importance_type="gain"),
                "split": self.model_.booster_.feature_importance(importance_type="split"),
            }
        ).sort_values("gain", ascending=False, ignore_index=True)


def evaluate_relevance_threshold(
    pairs_df: pd.DataFrame,
    y_rel: np.ndarray,
    scores: np.ndarray,
    eval_mask: np.ndarray,
    threshold: float,
    min_keep_per_anchor: int = 5,
) -> dict[str, float]:
    """Evaluate how relevance filtering changes linked-item share and list length on held-out anchors."""
    sub = pd.DataFrame(
        {
            "anchor_idx": pairs_df.loc[eval_mask, "anchor_idx"].to_numpy(),
            "y_rel": y_rel[eval_mask],
            "score": scores[eval_mask],
        }
    )
    sub["rank_in_anchor"] = sub.groupby("anchor_idx")["score"].rank(method="first", ascending=False)
    keep = (sub["score"] >= threshold) | (sub["rank_in_anchor"] <= min_keep_per_anchor)

    before_share = float(sub["y_rel"].mean())
    after_share = float(sub.loc[keep, "y_rel"].mean()) if keep.any() else 0.0
    before_len = float(sub.groupby("anchor_idx").size().mean())
    after_len = float(sub.loc[keep].groupby("anchor_idx").size().mean()) if keep.any() else 0.0

    y_hat = keep.to_numpy(dtype=np.int8)
    y_true = sub["y_rel"].to_numpy(dtype=np.int8)
    return {
        "threshold": float(threshold),
        "linked_share_before": before_share,
        "linked_share_after": after_share,
        "linked_share_lift": after_share - before_share,
        "mean_list_len_before": before_len,
        "mean_list_len_after": after_len,
        "retained_pair_frac": float(keep.mean()),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "f1": float(f1_score(y_true, y_hat, zero_division=0)),
    }
