"""Data loading, full-dataset auditing, reproducible subsampling, and leak-free splits for Zen."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import pickle
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse

csv.field_size_limit(100_000_000)

SOURCE_URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0"
DOWNLOAD_URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
ARCHIVE_SHA256 = "fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3"
SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_zen_dataset(data_dir: Path | str = "data") -> Path:
    """Ensure zen_dataset files exist locally, downloading and extracting if needed."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    zen_dir = data_dir / "zen_dataset"
    ratings_path = zen_dir / "user_ratings.gz"
    meta_path = zen_dir / "item_meta.gz"

    if ratings_path.exists() and meta_path.exists():
        return zen_dir

    archive = data_dir / "zen_dataset.tar.gz"
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        with requests.get(DOWNLOAD_URL, stream=True, timeout=(30, 600)) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as out:
                for chunk in resp.iter_content(1024 * 1024):
                    if chunk:
                        out.write(chunk)
        tmp.replace(archive)

    actual = sha256_file(archive)
    if actual != ARCHIVE_SHA256:
        raise ValueError(f"Archive SHA256 mismatch: expected {ARCHIVE_SHA256}, got {actual}")

    with tarfile.open(archive, "r:gz") as tar:
        safe_members = [
            m for m in tar.getmembers()
            if m.name in ("zen_dataset/user_ratings.gz", "zen_dataset/item_meta.gz", "zen_dataset/item_counts.csv")
        ]
        tar.extractall(path=data_dir, members=safe_members)

    return zen_dir


def _parse_rating_dict(raw_str: str) -> dict[str, int]:
    if not raw_str:
        return {}
    return json.loads(raw_str.replace("'", '"'))


@dataclass
class ZenDatasetBundle:
    """Reproducible Zen subsample with full audit stats and leak-free splits."""

    full_audit: dict
    subsample_audit: dict
    eda_distributions: dict

    user_ids: list[str]
    item_ids: list[str]
    item_meta: pd.DataFrame  # indexed 0..n_items-1 with itemId, title, content, title_len, content_len

    # Per-user splits inside trainRatings (mapped to 0..n_items-1)
    history_ratings: dict[int, dict[int, int]]
    history_pos: dict[int, list[int]]
    attr_train_ratings: dict[int, dict[int, int]]
    attr_train_pos: dict[int, set[int]]
    val_ratings: dict[int, dict[int, int]]
    val_pos: dict[int, set[int]]

    # Full trainRatings (within catalog) for test-time anchor retrieval & seen masking
    train_seen: dict[int, set[int]]
    train_pos: dict[int, list[int]]
    history_seen: dict[int, set[int]]

    # Untouched testRatings (within catalog, excluding train_seen)
    test_ratings: dict[int, dict[int, int]]
    test_pos: dict[int, set[int]]

    # Sparse positive matrix on history split (shape: n_users x n_items)
    history_pos_matrix: sparse.csr_matrix

    # Historical item & user stats (computed strictly on history split)
    item_stats: pd.DataFrame
    user_stats: pd.DataFrame

    # Evaluable user lists
    val_users: list[int]
    test_users: list[int]


def _stratified_user_split(
    ratings: dict[int, int],
    rng: np.random.Generator,
    hist_frac: float = 0.60,
    attr_frac: float = 0.20,
) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Deterministically split a user's trainRatings into history / attr_train / val."""
    pos_items = sorted(i for i, v in ratings.items() if v == 1)
    neg_items = sorted(i for i, v in ratings.items() if v == 0)

    def split_list(items: list[int]) -> tuple[list[int], list[int], list[int]]:
        n = len(items)
        if n == 0:
            return [], [], []
        perm = rng.permutation(n)
        shuffled = [items[int(k)] for k in perm]
        if n == 1:
            return shuffled, [], []
        if n == 2:
            return shuffled[:1], shuffled[1:], []
        n_hist = max(1, int(round(n * hist_frac)))
        n_attr = max(1, int(round(n * attr_frac)))
        if n_hist + n_attr >= n:
            n_hist = max(1, n - 2)
            n_attr = 1
        return shuffled[:n_hist], shuffled[n_hist : n_hist + n_attr], shuffled[n_hist + n_attr :]

    hp, ap, vp = split_list(pos_items)
    hn, an, vn = split_list(neg_items)

    hist = {i: 1 for i in hp}
    hist.update({i: 0 for i in hn})
    attr = {i: 1 for i in ap}
    attr.update({i: 0 for i in an})
    val = {i: 1 for i in vp}
    val.update({i: 0 for i in vn})
    return hist, attr, val


def load_or_build_zen_subsample(
    data_dir: Path | str = "data",
    n_users: int = 8000,
    min_user_train_total: int = 100,
    min_user_train_pos: int = 20,
    min_item_train_pos: int = 10,
    hist_frac: float = 0.60,
    attr_frac: float = 0.20,
    seed: int = SEED,
    force_rebuild: bool = False,
) -> ZenDatasetBundle:
    """Load Zen dataset, audit full statistics, build reproducible subsample & leak-free splits."""
    data_dir = Path(data_dir)
    cache_name = f"zen_sub_u{n_users}_ut{min_user_train_total}_up{min_user_train_pos}_ip{min_item_train_pos}_s{seed}.pkl"
    cache_path = data_dir / cache_name
    if cache_path.exists() and not force_rebuild:
        with cache_path.open("rb") as f:
            return pickle.load(f)

    zen_dir = ensure_zen_dataset(data_dir)
    ratings_path = zen_dir / "user_ratings.gz"
    meta_path = zen_dir / "item_meta.gz"

    # Pass 1: Audit full dataset & collect eligible users strictly by trainRatings
    full_users = 0
    full_train_total = 0
    full_train_pos = 0
    full_train_neg = 0
    full_test_total = 0
    full_test_pos = 0
    full_test_neg = 0
    full_train_items: set[str] = set()
    full_test_items: set[str] = set()

    full_user_train_lens: list[int] = []
    full_user_train_pos: list[int] = []
    full_user_test_lens: list[int] = []
    full_user_test_pos: list[int] = []
    full_item_pos_counts: Counter[str] = Counter()

    eligible_records: list[tuple[str, dict[str, int], dict[str, int]]] = []

    with gzip.open(ratings_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_users += 1
            uid = str(row["userId"])
            tr = _parse_rating_dict(row["trainRatings"])
            te = _parse_rating_dict(row["testRatings"])

            n_tr = len(tr)
            n_tr_pos = sum(1 for v in tr.values() if v == 1)
            n_tr_neg = n_tr - n_tr_pos
            n_te = len(te)
            n_te_pos = sum(1 for v in te.values() if v == 1)
            n_te_neg = n_te - n_te_pos

            full_train_total += n_tr
            full_train_pos += n_tr_pos
            full_train_neg += n_tr_neg
            full_test_total += n_te
            full_test_pos += n_te_pos
            full_test_neg += n_te_neg

            full_user_train_lens.append(n_tr)
            full_user_train_pos.append(n_tr_pos)
            full_user_test_lens.append(n_te)
            full_user_test_pos.append(n_te_pos)

            for iid, val in tr.items():
                full_train_items.add(iid)
                if val == 1:
                    full_item_pos_counts[iid] += 1
            for iid in te.keys():
                full_test_items.add(iid)

            if n_tr >= min_user_train_total and n_tr_pos >= min_user_train_pos:
                eligible_records.append((uid, tr, te))

    # Deterministic user sampling strictly from train-eligible pool
    eligible_records.sort(key=lambda rec: rec[0])
    rng = np.random.default_rng(seed)
    n_take = min(n_users, len(eligible_records))
    chosen_idx = np.sort(rng.choice(len(eligible_records), size=n_take, replace=False))
    sampled = [eligible_records[int(k)] for k in chosen_idx]

    # Define available catalog strictly from sampled users' trainRatings
    sub_item_tr_pos: Counter[str] = Counter()
    sub_item_tr_total: Counter[str] = Counter()
    for _, tr, _ in sampled:
        for iid, val in tr.items():
            sub_item_tr_total[iid] += 1
            if val == 1:
                sub_item_tr_pos[iid] += 1

    catalog_set = {iid for iid, cnt in sub_item_tr_pos.items() if cnt >= min_item_train_pos}

    # Load item metadata strictly for catalog items (also count total metadata rows)
    meta_rows = []
    full_meta_count = 0
    with gzip.open(meta_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            full_meta_count += 1
            iid = str(row["itemId"])
            if iid in catalog_set:
                title = (row.get("title") or "").strip()
                content = (row.get("content") or "").strip()
                meta_rows.append(
                    {
                        "itemId": iid,
                        "title": title,
                        "content": content,
                        "title_len": len(title),
                        "content_len": len(content),
                    }
                )

    meta_df = pd.DataFrame(meta_rows).sort_values("itemId", kind="mergesort").reset_index(drop=True)
    item_ids = meta_df["itemId"].tolist()
    item_map = {iid: idx for idx, iid in enumerate(item_ids)}
    n_items = len(item_ids)

    user_ids = [rec[0] for rec in sampled]

    # Build leak-free splits inside trainRatings and clean testRatings
    history_ratings: dict[int, dict[int, int]] = {}
    history_pos: dict[int, list[int]] = {}
    attr_train_ratings: dict[int, dict[int, int]] = {}
    attr_train_pos: dict[int, set[int]] = {}
    val_ratings: dict[int, dict[int, int]] = {}
    val_pos: dict[int, set[int]] = {}
    train_seen: dict[int, set[int]] = {}
    train_pos: dict[int, list[int]] = {}
    history_seen: dict[int, set[int]] = {}
    test_ratings: dict[int, dict[int, int]] = {}
    test_pos: dict[int, set[int]] = {}

    raw_sampled_train_total = 0
    raw_sampled_train_pos = 0
    raw_sampled_test_total = 0
    raw_sampled_test_pos = 0

    kept_train_total = 0
    kept_train_pos = 0
    kept_test_total = 0
    kept_test_pos = 0
    test_pos_out_of_catalog = 0
    test_pos_seen_in_train = 0

    hist_rows_u: list[int] = []
    hist_cols_i: list[int] = []
    item_hist_impr = np.zeros(n_items, dtype=np.int32)
    item_hist_pos = np.zeros(n_items, dtype=np.int32)
    user_hist_impr = np.zeros(len(sampled), dtype=np.int32)
    user_hist_pos = np.zeros(len(sampled), dtype=np.int32)

    for u_idx, (_, tr_raw, te_raw) in enumerate(sampled):
        raw_sampled_train_total += len(tr_raw)
        raw_sampled_train_pos += sum(1 for v in tr_raw.values() if v == 1)
        raw_sampled_test_total += len(te_raw)
        raw_sampled_test_pos += sum(1 for v in te_raw.values() if v == 1)

        tr_mapped = {item_map[iid]: int(val) for iid, val in tr_raw.items() if iid in item_map}
        kept_train_total += len(tr_mapped)
        kept_train_pos += sum(1 for v in tr_mapped.values() if v == 1)

        train_seen[u_idx] = set(tr_mapped.keys())
        train_pos[u_idx] = sorted(i for i, v in tr_mapped.items() if v == 1)

        u_rng = np.random.default_rng(seed + u_idx * 10007)
        h_r, a_r, v_r = _stratified_user_split(tr_mapped, u_rng, hist_frac=hist_frac, attr_frac=attr_frac)
        history_ratings[u_idx] = h_r
        history_seen[u_idx] = set(h_r.keys())
        h_pos = sorted(i for i, v in h_r.items() if v == 1)
        history_pos[u_idx] = h_pos

        attr_train_ratings[u_idx] = a_r
        attr_train_pos[u_idx] = {i for i, v in a_r.items() if v == 1}
        val_ratings[u_idx] = v_r
        val_pos[u_idx] = {i for i, v in v_r.items() if v == 1}

        for i_idx, val in h_r.items():
            item_hist_impr[i_idx] += 1
            user_hist_impr[u_idx] += 1
            if val == 1:
                item_hist_pos[i_idx] += 1
                user_hist_pos[u_idx] += 1
                hist_rows_u.append(u_idx)
                hist_cols_i.append(i_idx)

        # Clean testRatings: keep catalog items not seen in trainRatings
        te_mapped: dict[int, int] = {}
        te_p: set[int] = set()
        for iid, val in te_raw.items():
            if iid not in item_map:
                if val == 1:
                    test_pos_out_of_catalog += 1
                continue
            ci = item_map[iid]
            if ci in train_seen[u_idx]:
                if val == 1:
                    test_pos_seen_in_train += 1
                continue
            te_mapped[ci] = int(val)
            kept_test_total += 1
            if val == 1:
                te_p.add(ci)
                kept_test_pos += 1
        test_ratings[u_idx] = te_mapped
        test_pos[u_idx] = te_p

    # Evaluable users: have >= 1 positive in history AND >= 1 positive target in val / test
    val_users = sorted(u for u in range(len(sampled)) if len(history_pos[u]) >= 1 and len(val_pos[u]) >= 1)
    test_users = sorted(u for u in range(len(sampled)) if len(train_pos[u]) >= 1 and len(test_pos[u]) >= 1)

    history_pos_matrix = sparse.csr_matrix(
        (np.ones(len(hist_rows_u), dtype=np.float32), (hist_rows_u, hist_cols_i)),
        shape=(len(sampled), n_items),
    )

    # Bayesian-smoothed CTR strictly on history split
    global_ctr = float(item_hist_pos.sum() / max(item_hist_impr.sum(), 1))
    prior_strength = 10.0
    item_ctr_smooth = (item_hist_pos + prior_strength * global_ctr) / (item_hist_impr + prior_strength)
    user_ctr_smooth = (user_hist_pos + prior_strength * global_ctr) / (user_hist_impr + prior_strength)

    item_stats = pd.DataFrame(
        {
            "item_idx": np.arange(n_items, dtype=np.int32),
            "itemId": item_ids,
            "hist_impressions": item_hist_impr,
            "hist_positives": item_hist_pos,
            "hist_ctr_smooth": item_ctr_smooth.astype(np.float32),
            "title_len": meta_df["title_len"].to_numpy(dtype=np.int32),
            "content_len": meta_df["content_len"].to_numpy(dtype=np.int32),
        }
    )
    user_stats = pd.DataFrame(
        {
            "user_idx": np.arange(len(sampled), dtype=np.int32),
            "userId": user_ids,
            "hist_impressions": user_hist_impr,
            "hist_positives": user_hist_pos,
            "hist_ctr_smooth": user_ctr_smooth.astype(np.float32),
        }
    )

    full_audit = {
        "users": full_users,
        "items_meta": full_meta_count,
        "items_train": len(full_train_items),
        "items_test": len(full_test_items),
        "train_interactions": full_train_total,
        "train_positives": full_train_pos,
        "train_negatives": full_train_neg,
        "train_pos_rate": full_train_pos / max(full_train_total, 1),
        "test_interactions": full_test_total,
        "test_positives": full_test_pos,
        "test_negatives": full_test_neg,
        "test_pos_rate": full_test_pos / max(full_test_total, 1),
        "eligible_users_train_rule": len(eligible_records),
    }

    subsample_audit = {
        "seed": seed,
        "min_user_train_total": min_user_train_total,
        "min_user_train_pos": min_user_train_pos,
        "min_item_train_pos": min_item_train_pos,
        "hist_frac": hist_frac,
        "attr_frac": attr_frac,
        "val_frac": round(1.0 - hist_frac - attr_frac, 4),
        "sampled_users": len(sampled),
        "catalog_items": n_items,
        "raw_sampled_train_interactions": raw_sampled_train_total,
        "raw_sampled_train_positives": raw_sampled_train_pos,
        "kept_train_interactions": kept_train_total,
        "kept_train_positives": kept_train_pos,
        "history_interactions": int(sum(len(d) for d in history_ratings.values())),
        "history_positives": int(sum(len(v) for v in history_pos.values())),
        "attr_train_interactions": int(sum(len(d) for d in attr_train_ratings.values())),
        "attr_train_positives": int(sum(len(v) for v in attr_train_pos.values())),
        "val_interactions": int(sum(len(d) for d in val_ratings.values())),
        "val_positives": int(sum(len(v) for v in val_pos.values())),
        "raw_sampled_test_interactions": raw_sampled_test_total,
        "raw_sampled_test_positives": raw_sampled_test_pos,
        "kept_test_interactions": kept_test_total,
        "kept_test_positives": kept_test_pos,
        "excluded_test_positives_out_of_catalog": test_pos_out_of_catalog,
        "excluded_test_positives_seen_in_train": test_pos_seen_in_train,
        "evaluable_val_users": len(val_users),
        "excluded_val_users": len(sampled) - len(val_users),
        "evaluable_test_users": len(test_users),
        "excluded_test_users": len(sampled) - len(test_users),
        "global_history_ctr": global_ctr,
    }

    eda_distributions = {
        "full_user_train_lens": np.asarray(full_user_train_lens, dtype=np.int32),
        "full_user_train_pos": np.asarray(full_user_train_pos, dtype=np.int32),
        "full_user_test_lens": np.asarray(full_user_test_lens, dtype=np.int32),
        "full_user_test_pos": np.asarray(full_user_test_pos, dtype=np.int32),
        "full_item_pos_counts": np.asarray(list(full_item_pos_counts.values()), dtype=np.int32),
        "sub_item_hist_pos": item_hist_pos,
        "sub_item_hist_impr": item_hist_impr,
    }

    bundle = ZenDatasetBundle(
        full_audit=full_audit,
        subsample_audit=subsample_audit,
        eda_distributions=eda_distributions,
        user_ids=user_ids,
        item_ids=item_ids,
        item_meta=meta_df,
        history_ratings=history_ratings,
        history_pos=history_pos,
        attr_train_ratings=attr_train_ratings,
        attr_train_pos=attr_train_pos,
        val_ratings=val_ratings,
        val_pos=val_pos,
        train_seen=train_seen,
        train_pos=train_pos,
        history_seen=history_seen,
        test_ratings=test_ratings,
        test_pos=test_pos,
        history_pos_matrix=history_pos_matrix,
        item_stats=item_stats,
        user_stats=user_stats,
        val_users=val_users,
        test_users=test_users,
    )
    with cache_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    return bundle
