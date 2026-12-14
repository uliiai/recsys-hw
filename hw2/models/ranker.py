"""User-level candidate assembly from i2i lists and final GBDT & DCN rankers."""
from __future__ import annotations

from collections import defaultdict

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


RANKER_FEATURES = [
    "max_attr",
    "mean_attr",
    "sum_attr_norm",
    "max_rel",
    "mean_rel",
    "sum_rel_norm",
    "frac_anchors_hit",
    "best_rank_inv",
    "rrf_attr_norm",
    "max_ials_cos",
    "max_lightgcn_cos",
    "max_itemknn",
    "max_title_cos",
    "user_ials_dot",
    "user_lightgcn_dot",
    "user_lightgcn_cos",
    "user_encoder_profile_cos",
    "user_title_svd_cos",
    "cand_hist_impr_log",
    "cand_hist_pos_log",
    "cand_hist_ctr",
    "cand_title_len",
    "cand_content_len_log",
    "user_hist_pos_log",
    "user_hist_impr_log",
    "user_hist_ctr",
]


def build_i2i_lookup(
    pairs_df: pd.DataFrame,
    score_col: str,
    max_per_anchor: int | None = None,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Pre-sort each anchor's i2i list by ``score_col`` for fast serving."""
    sorted_df = pairs_df.sort_values(
        ["anchor_idx", score_col, "candidate_idx"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    a_arr = sorted_df["anchor_idx"].to_numpy(dtype=np.int32)
    c_arr = sorted_df["candidate_idx"].to_numpy(dtype=np.int32)
    s_arr = sorted_df[score_col].to_numpy(dtype=np.float32)

    lookup: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    uniq_a, starts, counts = np.unique(a_arr, return_index=True, return_counts=True)
    for a, st, cnt in zip(uniq_a, starts, counts):
        take = min(int(cnt), max_per_anchor) if max_per_anchor is not None else int(cnt)
        lookup[int(a)] = (c_arr[st : st + take], s_arr[st : st + take])
    return lookup


def aggregate_i2i_recommendations(
    lookup: dict[int, tuple[np.ndarray, np.ndarray]],
    users: list[int],
    user_anchors: dict[int, list[int]],
    user_seen: dict[int, set[int]],
    top_m: int = 100,
    rank_decay_k: float = 15.0,
    fallback_popular: list[int] | None = None,
) -> dict[int, list[int]]:
    """Aggregate pre-sorted i2i lists over each user's positive history into top-M candidates.

    Scoring sums score / (1 + rank / rank_decay_k) across all supporting anchors
    (preferring candidates strongly supported by multiple liked items at high positions).
    """
    result: dict[int, list[int]] = {}
    for u in users:
        seen = user_seen.get(int(u), set())
        anchors = user_anchors.get(int(u), [])
        scores: dict[int, float] = defaultdict(float)

        for a in anchors:
            entry = lookup.get(int(a))
            if entry is None:
                continue
            cands, vals = entry
            for r, (c, v) in enumerate(zip(cands, vals)):
                ci = int(c)
                if ci in seen:
                    continue
                scores[ci] += float(v) / (1.0 + r / rank_decay_k)

        ranked = [c for c, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_m]]
        if fallback_popular is not None and len(ranked) < top_m:
            ranked_set = set(ranked)
            for p_item in fallback_popular:
                if p_item not in seen and p_item not in ranked_set:
                    ranked.append(int(p_item))
                    ranked_set.add(int(p_item))
                    if len(ranked) >= top_m:
                        break
        result[int(u)] = ranked
    return result


def popularity_recommendations(
    users: list[int],
    user_seen: dict[int, set[int]],
    popular_items: list[int],
    k: int = 10,
) -> dict[int, list[int]]:
    """Top-K popularity baseline excluding each user's known train items."""
    recs: dict[int, list[int]] = {}
    for u in users:
        seen = user_seen.get(int(u), set())
        out = []
        for item in popular_items:
            if item not in seen:
                out.append(int(item))
                if len(out) >= k:
                    break
        recs[int(u)] = out
    return recs


def build_ranking_features(
    filtered_pairs: pd.DataFrame,
    users: list[int],
    user_anchors: dict[int, list[int]],
    user_seen: dict[int, set[int]],
    ials_user_emb: np.ndarray,
    ials_item_emb: np.ndarray,
    lgcn_user_emb: np.ndarray,
    lgcn_item_emb: np.ndarray,
    encoder_item_emb: np.ndarray,
    title_svd_emb: np.ndarray,
    item_stats: pd.DataFrame,
    user_stats: pd.DataFrame,
    top_m: int = 100,
    max_per_anchor: int = 30,
    labels_by_user: dict[int, set[int]] | None = None,
) -> pd.DataFrame:
    """Assemble top-M user-candidate pool from filtered i2i lists and compute ranker features."""
    sorted_df = filtered_pairs.sort_values(
        ["anchor_idx", "attractiveness_score", "candidate_idx"],
        ascending=[True, False, True],
        kind="mergesort",
    )

    a_arr = sorted_df["anchor_idx"].to_numpy(dtype=np.int32)
    c_arr = sorted_df["candidate_idx"].to_numpy(dtype=np.int32)
    attr_arr = sorted_df["attractiveness_score"].to_numpy(dtype=np.float32)
    rel_arr = sorted_df["relevance_score"].to_numpy(dtype=np.float32)
    ials_arr = sorted_df["ials_cos"].to_numpy(dtype=np.float32)
    lgcn_arr = sorted_df["lightgcn_cos"].to_numpy(dtype=np.float32)
    knn_arr = sorted_df["itemknn_shrunk"].to_numpy(dtype=np.float32)
    tit_arr = sorted_df["title_tfidf_cos"].to_numpy(dtype=np.float32)

    anchor_lookup: dict[int, tuple[np.ndarray, ...]] = {}
    uniq_a, starts, counts = np.unique(a_arr, return_index=True, return_counts=True)
    for a, st, cnt in zip(uniq_a, starts, counts):
        take = min(int(cnt), max_per_anchor)
        sl = slice(st, st + take)
        anchor_lookup[int(a)] = (
            c_arr[sl],
            attr_arr[sl],
            rel_arr[sl],
            ials_arr[sl],
            lgcn_arr[sl],
            knn_arr[sl],
            tit_arr[sl],
        )

    lgcn_u_norm = lgcn_user_emb / np.maximum(np.linalg.norm(lgcn_user_emb, axis=1, keepdims=True), 1e-12)
    lgcn_i_norm = lgcn_item_emb / np.maximum(np.linalg.norm(lgcn_item_emb, axis=1, keepdims=True), 1e-12)

    impr_i = item_stats["hist_impressions"].to_numpy(dtype=np.float32)
    pos_i = item_stats["hist_positives"].to_numpy(dtype=np.float32)
    ctr_i = item_stats["hist_ctr_smooth"].to_numpy(dtype=np.float32)
    tlen_i = item_stats["title_len"].to_numpy(dtype=np.float32)
    clen_i = item_stats["content_len"].to_numpy(dtype=np.float32)

    impr_u = user_stats["hist_impressions"].to_numpy(dtype=np.float32)
    pos_u = user_stats["hist_positives"].to_numpy(dtype=np.float32)
    ctr_u = user_stats["hist_ctr_smooth"].to_numpy(dtype=np.float32)

    u_chunks: list[np.ndarray] = []
    c_chunks: list[np.ndarray] = []
    agg_chunks: list[np.ndarray] = []
    emb_chunks: list[np.ndarray] = []
    lbl_chunks: list[np.ndarray] = []

    for u in users:
        ui = int(u)
        seen = user_seen.get(ui, set())
        anchors = user_anchors.get(ui, [])
        if not anchors:
            continue

        # Aggregate candidate stats across user's liked anchors
        cand_agg: dict[int, list[float]] = {}
        for a in anchors:
            entry = anchor_lookup.get(int(a))
            if entry is None:
                continue
            cs, ats, rls, ias, lgs, kns, tts = entry
            for r in range(len(cs)):
                ci = int(cs[r])
                if ci in seen:
                    continue
                at = float(ats[r])
                rl = float(rls[r])
                rinv = 1.0 / (r + 1.0)
                rrf_v = at / (1.0 + r / 15.0)
                rec = cand_agg.get(ci)
                if rec is None:
                    cand_agg[ci] = [
                        at, at, rl, rl, 1.0, rinv, rrf_v,
                        float(ias[r]), float(lgs[r]), float(kns[r]), float(tts[r]),
                    ]
                else:
                    if at > rec[0]:
                        rec[0] = at
                    rec[1] += at
                    if rl > rec[2]:
                        rec[2] = rl
                    rec[3] += rl
                    rec[4] += 1.0
                    if rinv > rec[5]:
                        rec[5] = rinv
                    rec[6] += rrf_v
                    if ias[r] > rec[7]:
                        rec[7] = float(ias[r])
                    if lgs[r] > rec[8]:
                        rec[8] = float(lgs[r])
                    if kns[r] > rec[9]:
                        rec[9] = float(kns[r])
                    if tts[r] > rec[10]:
                        rec[10] = float(tts[r])

        if not cand_agg:
            continue

        top_items = sorted(cand_agg.items(), key=lambda kv: (-kv[1][6], kv[0]))[:top_m]
        m = len(top_items)
        c_ids = np.array([kv[0] for kv in top_items], dtype=np.int32)
        raw_agg = np.array([kv[1] for kv in top_items], dtype=np.float32)
        n_anchors = float(len(anchors))
        n_hits = raw_agg[:, 4]

        agg_mat = np.column_stack(
            [
                raw_agg[:, 0],              # max_attr
                raw_agg[:, 1] / n_hits,     # mean_attr
                raw_agg[:, 1] / n_anchors,  # sum_attr_norm
                raw_agg[:, 2],              # max_rel
                raw_agg[:, 3] / n_hits,     # mean_rel
                raw_agg[:, 3] / n_anchors,  # sum_rel_norm
                n_hits / n_anchors,         # frac_anchors_hit
                raw_agg[:, 5],              # best_rank_inv
                raw_agg[:, 6] / n_anchors,  # rrf_attr_norm
                raw_agg[:, 7],              # max_ials_cos
                raw_agg[:, 8],              # max_lightgcn_cos
                raw_agg[:, 9],              # max_itemknn
                raw_agg[:, 10],             # max_title_cos
            ]
        )

        a_idx = np.asarray(anchors, dtype=np.int32)
        u_enc_prof = encoder_item_emb[a_idx].mean(axis=0)
        u_enc_prof = u_enc_prof / max(float(np.linalg.norm(u_enc_prof)), 1e-12)
        u_svd_prof = title_svd_emb[a_idx].mean(axis=0)
        u_svd_prof = u_svd_prof / max(float(np.linalg.norm(u_svd_prof)), 1e-12)

        emb_mat = np.column_stack(
            [
                ials_item_emb[c_ids] @ ials_user_emb[ui],
                lgcn_item_emb[c_ids] @ lgcn_user_emb[ui],
                lgcn_i_norm[c_ids] @ lgcn_u_norm[ui],
                encoder_item_emb[c_ids] @ u_enc_prof,
                title_svd_emb[c_ids] @ u_svd_prof,
            ]
        ).astype(np.float32)

        u_chunks.append(np.full(m, ui, dtype=np.int32))
        c_chunks.append(c_ids)
        agg_chunks.append(agg_mat)
        emb_chunks.append(emb_mat)
        if labels_by_user is not None:
            pos_set = labels_by_user.get(ui, set())
            lbl_chunks.append(np.array([1 if int(ci) in pos_set else 0 for ci in c_ids], dtype=np.int8))

    if not u_chunks:
        cols = ["user_idx", "candidate_idx"] + list(RANKER_FEATURES)
        if labels_by_user is not None:
            cols.append("label")
        return pd.DataFrame(columns=cols)

    u_all = np.concatenate(u_chunks)
    c_all = np.concatenate(c_chunks)
    agg_all = np.vstack(agg_chunks)
    emb_all = np.vstack(emb_chunks)

    data = {
        "user_idx": u_all,
        "candidate_idx": c_all,
        "max_attr": agg_all[:, 0],
        "mean_attr": agg_all[:, 1],
        "sum_attr_norm": agg_all[:, 2],
        "max_rel": agg_all[:, 3],
        "mean_rel": agg_all[:, 4],
        "sum_rel_norm": agg_all[:, 5],
        "frac_anchors_hit": agg_all[:, 6],
        "best_rank_inv": agg_all[:, 7],
        "rrf_attr_norm": agg_all[:, 8],
        "max_ials_cos": agg_all[:, 9],
        "max_lightgcn_cos": agg_all[:, 10],
        "max_itemknn": agg_all[:, 11],
        "max_title_cos": agg_all[:, 12],
        "user_ials_dot": emb_all[:, 0],
        "user_lightgcn_dot": emb_all[:, 1],
        "user_lightgcn_cos": emb_all[:, 2],
        "user_encoder_profile_cos": emb_all[:, 3],
        "user_title_svd_cos": emb_all[:, 4],
        "cand_hist_impr_log": np.log1p(impr_i[c_all]).astype(np.float32),
        "cand_hist_pos_log": np.log1p(pos_i[c_all]).astype(np.float32),
        "cand_hist_ctr": ctr_i[c_all].astype(np.float32),
        "cand_title_len": tlen_i[c_all].astype(np.float32),
        "cand_content_len_log": np.log1p(clen_i[c_all]).astype(np.float32),
        "user_hist_pos_log": np.log1p(pos_u[u_all]).astype(np.float32),
        "user_hist_impr_log": np.log1p(impr_u[u_all]).astype(np.float32),
        "user_hist_ctr": ctr_u[u_all].astype(np.float32),
    }
    if labels_by_user is not None:
        data["label"] = np.concatenate(lbl_chunks)
    return pd.DataFrame(data)


class GBDTRanker:
    """LightGBM LambdaRank final ranker for personal top-10 recommendations."""

    def __init__(self, feature_cols: list[str] | None = None, seed: int = 42, n_jobs: int = 4):
        self.feature_cols = feature_cols or list(RANKER_FEATURES)
        self.seed = seed
        self.n_jobs = n_jobs
        self.model_: lgb.LGBMRanker | None = None

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> "GBDTRanker":
        tr = train_df.sort_values(["user_idx", "candidate_idx"], kind="mergesort")
        va = val_df.sort_values(["user_idx", "candidate_idx"], kind="mergesort")

        # Keep only training/validation users that have at least one positive candidate in pool
        tr_pos_users = set(tr.loc[tr["label"] > 0, "user_idx"].unique())
        va_pos_users = set(va.loc[va["label"] > 0, "user_idx"].unique())
        tr = tr[tr["user_idx"].isin(tr_pos_users)].reset_index(drop=True)
        va = va[va["user_idx"].isin(va_pos_users)].reset_index(drop=True)

        tr_groups = tr.groupby("user_idx", sort=False).size().to_numpy()
        va_groups = va.groupby("user_idx", sort=False).size().to_numpy()

        model = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=500,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=60,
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
            tr[self.feature_cols],
            tr["label"].to_numpy(dtype=np.int32),
            group=tr_groups,
            eval_X=va[self.feature_cols],
            eval_y=va["label"].to_numpy(dtype=np.int32),
            eval_group=[va_groups],
            eval_at=[10],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        self.model_ = model
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None
        return self.model_.predict(df[self.feature_cols]).astype(np.float32)

    def feature_importance(self) -> pd.DataFrame:
        assert self.model_ is not None
        return pd.DataFrame(
            {
                "feature": self.feature_cols,
                "gain": self.model_.booster_.feature_importance(importance_type="gain"),
                "split": self.model_.booster_.feature_importance(importance_type="split"),
            }
        ).sort_values("gain", ascending=False, ignore_index=True)


class DCNNet(nn.Module):
    """Deep & Cross Network v2 (Wang et al., WWW 2021) for dense ranking features."""

    def __init__(self, in_dim: int, n_cross: int = 2, hidden_dims: tuple[int, ...] = (64, 32), dropout: float = 0.1):
        super().__init__()
        self.cross_layers = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(n_cross)])
        deep_modules: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            deep_modules.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        self.deep = nn.Sequential(*deep_modules)
        self.head = nn.Linear(in_dim + prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        xl = x
        for layer in self.cross_layers:
            xl = x0 * layer(xl) + xl
        hd = self.deep(x0)
        return self.head(torch.cat([xl, hd], dim=1)).squeeze(-1)


class DCNRanker:
    """PyTorch Deep & Cross Network (DCN) ranker for direct comparison with GBDT."""

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        n_cross: int = 2,
        hidden_dims: tuple[int, ...] = (64, 32),
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        epochs: int = 12,
        batch_size: int = 2048,
        seed: int = 42,
    ):
        self.feature_cols = feature_cols or list(RANKER_FEATURES)
        self.n_cross = n_cross
        self.hidden_dims = hidden_dims
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.net_: DCNNet | None = None
        self.loss_history: list[float] = []

    def _transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        x = df[self.feature_cols].to_numpy(dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return (x - self.mean_) / self.std_

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> "DCNRanker":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        x_raw = train_df[self.feature_cols].to_numpy(dtype=np.float32)
        x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)
        self.mean_ = x_raw.mean(axis=0)
        self.std_ = np.maximum(x_raw.std(axis=0), 1e-6)

        x_tr = (x_raw - self.mean_) / self.std_
        y_tr = train_df["label"].to_numpy(dtype=np.float32)
        x_va = self._transform(val_df)
        y_va = val_df["label"].to_numpy(dtype=np.float32)

        pos_weight = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1.0))
        pos_weight = min(pos_weight, 10.0)

        net = DCNNet(len(self.feature_cols), n_cross=self.n_cross, hidden_dims=self.hidden_dims)
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))

        best_val_loss = float("inf")
        best_state = None
        self.loss_history = []

        x_va_t = torch.from_numpy(x_va)
        y_va_t = torch.from_numpy(y_va)

        for _ in range(self.epochs):
            net.train()
            perm = rng.permutation(len(x_tr))
            ep_loss = 0.0
            nb = 0
            for start in range(0, len(x_tr), self.batch_size):
                idx = perm[start : start + self.batch_size]
                bx = torch.from_numpy(x_tr[idx])
                by = torch.from_numpy(y_tr[idx])
                optimizer.zero_grad()
                logits = net(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
                ep_loss += float(loss.detach())
                nb += 1
            self.loss_history.append(ep_loss / max(nb, 1))

            net.eval()
            with torch.no_grad():
                va_loss = float(criterion(net(x_va_t), y_va_t))
            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {k: v.clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        self.net_ = net
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self.net_ is not None
        x = self._transform(df)
        self.net_.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(x), 8192):
                bx = torch.from_numpy(x[start : start + 8192])
                preds.append(torch.sigmoid(self.net_(bx)).cpu().numpy())
        return np.concatenate(preds).astype(np.float32)


def scores_to_top_k(
    df: pd.DataFrame,
    scores: np.ndarray,
    users: list[int],
    user_seen: dict[int, set[int]],
    fallback_popular: list[int],
    k: int = 10,
) -> dict[int, list[int]]:
    """Convert candidate scores DataFrame into deterministic top-K dict per user."""
    tmp = pd.DataFrame(
        {
            "user_idx": df["user_idx"].to_numpy(dtype=np.int32),
            "candidate_idx": df["candidate_idx"].to_numpy(dtype=np.int32),
            "score": scores,
        }
    ).sort_values(["user_idx", "score", "candidate_idx"], ascending=[True, False, True], kind="mergesort")

    recs: dict[int, list[int]] = {}
    for u, grp in tmp.groupby("user_idx", sort=False):
        recs[int(u)] = grp["candidate_idx"].to_numpy(dtype=np.int32)[:k].tolist()

    for u in users:
        ui = int(u)
        cur = recs.get(ui, [])
        if len(cur) < k:
            seen = user_seen.get(ui, set())
            cur_set = set(cur)
            for p_item in fallback_popular:
                if p_item not in seen and p_item not in cur_set:
                    cur.append(int(p_item))
                    cur_set.add(int(p_item))
                    if len(cur) >= k:
                        break
        recs[ui] = cur[:k]
    return recs
