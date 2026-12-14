"""Metrics and statistical comparisons for HW2 Zen recommender pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd


def dcg_at_k(relevances: np.ndarray, k: int = 10) -> float:
    rel = np.asarray(relevances[:k], dtype=np.float64)
    if rel.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    return float(np.dot(rel, discounts))


def ndcg_at_k_binary(ranked_items: list[int] | np.ndarray, relevant: set[int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    top = ranked_items[:k]
    hits = np.array([1.0 if int(item) in relevant else 0.0 for item in top], dtype=np.float64)
    ideal_len = min(k, len(relevant))
    ideal = float(np.sum(1.0 / np.log2(np.arange(2, ideal_len + 2, dtype=np.float64))))
    if ideal <= 0.0:
        return 0.0
    return dcg_at_k(hits, k=k) / ideal


def recall_at_k(ranked_items: list[int] | np.ndarray, relevant: set[int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    top = ranked_items[:k]
    hits = sum(1 for item in top if int(item) in relevant)
    return float(hits / len(relevant))


def precision_at_k(ranked_items: list[int] | np.ndarray, relevant: set[int], k: int = 10) -> float:
    if k <= 0:
        return 0.0
    top = ranked_items[:k]
    hits = sum(1 for item in top if int(item) in relevant)
    return float(hits / k)


def evaluate_recommendations(
    recommendations: dict[int, list[int]],
    users: list[int],
    truth: dict[int, set[int]],
    catalog_size: int,
    k: int = 10,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate top-K personal recommendations on all eligible test targets.

    Targets missed during candidate generation remain in ``truth[u]``, so both
    NDCG@K and Recall@K penalize candidate-generation misses honestly.
    """
    rows = []
    unique_recommended: set[int] = set()
    for user in users:
        rel = truth[int(user)]
        ranked = recommendations.get(int(user), [])[:k]
        unique_recommended.update(int(x) for x in ranked)
        rows.append(
            {
                "user": int(user),
                f"NDCG@{k}": ndcg_at_k_binary(ranked, rel, k=k),
                f"Recall@{k}": recall_at_k(ranked, rel, k=k),
                f"Precision@{k}": precision_at_k(ranked, rel, k=k),
                f"HitRate@{k}": 1.0 if any(int(x) in rel for x in ranked) else 0.0,
            }
        )
    per_user = pd.DataFrame(rows)
    summary = per_user.drop(columns=["user"]).mean().to_dict()
    summary[f"Coverage@{k}"] = float(len(unique_recommended) / max(catalog_size, 1))
    summary["n_users"] = int(len(users))
    return summary, per_user


def evaluate_candidate_recall(
    candidates: dict[int, list[int]],
    users: list[int],
    truth: dict[int, set[int]],
    m: int = 100,
) -> dict[str, float]:
    """Measure Recall@M and HitRate@M of user candidate pools at a fixed cap M."""
    recalls = []
    hits = []
    lengths = []
    for user in users:
        rel = truth[int(user)]
        cands = candidates.get(int(user), [])[:m]
        lengths.append(len(cands))
        n_hit = sum(1 for item in cands if int(item) in rel)
        recalls.append(n_hit / len(rel) if rel else 0.0)
        hits.append(1.0 if n_hit > 0 else 0.0)
    return {
        f"Recall@{m}": float(np.mean(recalls)) if recalls else 0.0,
        f"HitRate@{m}": float(np.mean(hits)) if hits else 0.0,
        "mean_candidates": float(np.mean(lengths)) if lengths else 0.0,
        "median_candidates": float(np.median(lengths)) if lengths else 0.0,
        "n_users": int(len(users)),
    }


def evaluate_group_ndcg(
    df: pd.DataFrame,
    group_cols: list[str],
    score_col: str,
    label_col: str = "label",
    k: int = 10,
    require_both_classes: bool = False,
) -> tuple[float, pd.DataFrame]:
    """Compute mean NDCG@K inside groups (e.g., (user, anchor_item)).

    Groups with zero positives are skipped. When ``require_both_classes=True``,
    only non-trivial groups containing at least one positive AND one negative
    (where candidate order actually affects NDCG) are included.
    Deterministic tie-breaking uses ``candidate_idx`` if present.
    """
    tie_cols = [score_col]
    ascending = [False]
    if "candidate_idx" in df.columns:
        tie_cols.append("candidate_idx")
        ascending.append(True)

    sorted_df = df.sort_values(group_cols + tie_cols, ascending=[True] * len(group_cols) + ascending, kind="mergesort")
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))

    rows = []
    for key, grp in sorted_df.groupby(group_cols, sort=False):
        labels = grp[label_col].to_numpy(dtype=np.float64)
        n_pos = int(np.sum(labels > 0))
        if n_pos == 0:
            continue
        if require_both_classes and n_pos == len(labels):
            continue
        top = labels[:k]
        dcg = float(np.dot(top, discounts[: len(top)]))
        ideal_len = min(k, n_pos)
        idcg = float(np.sum(discounts[:ideal_len]))
        ndcg = dcg / idcg if idcg > 0 else 0.0
        row = {col: val for col, val in zip(group_cols, key if isinstance(key, tuple) else (key,))}
        row[f"NDCG@{k}"] = ndcg
        row["group_size"] = int(len(labels))
        row["n_pos"] = n_pos
        rows.append(row)

    per_group = pd.DataFrame(rows)
    mean_ndcg = float(per_group[f"NDCG@{k}"].mean()) if len(per_group) > 0 else 0.0
    return mean_ndcg, per_group


def paired_bootstrap(
    first: np.ndarray | pd.Series,
    second: np.ndarray | pd.Series,
    repetitions: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """95% paired bootstrap confidence interval for mean(first - second)."""
    delta = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(repetitions, len(delta)))
    means = delta[idx].mean(axis=1)
    return {
        "difference": float(delta.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
    }
