"""Content models: lexical TF-IDF (title & full text) and Russian Transformer text encoder."""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


RU_STOPWORDS = {
    "что", "это", "как", "для", "или", "при", "его", "она", "они", "так", "все", "всё",
    "был", "была", "были", "быть", "еще", "ещё", "уже", "если", "чтобы", "только",
    "когда", "того", "этого", "этой", "этих", "этом", "этот", "есть", "нет", "вам",
    "вас", "нас", "нам", "мой", "мои", "свой", "свои", "себя", "себе", "под", "над",
    "без", "про", "через", "после", "перед", "между", "очень", "можно", "нужно",
    "более", "также", "даже", "здесь", "там", "где", "кто", "чем", "почему", "какой",
    "какая", "какие", "каких", "которые", "который", "которая", "которое", "которых",
    "своих", "своей", "своем", "будет", "будут", "может", "могут", "года", "году",
    "лет", "раз", "время", "один", "одна", "одно", "одни", "два", "три", "тоже",
    "просто", "если", "потом", "теперь", "всегда", "никогда", "пока", "почти",
}

TOKEN_RE = re.compile(r"[а-яёa-z0-9]{3,}", re.IGNORECASE)


def tokenize_ru(text: str, min_len: int = 4) -> set[str]:
    tokens = TOKEN_RE.findall((text or "").lower().replace("ё", "е"))
    return {t for t in tokens if len(t) >= min_len and t not in RU_STOPWORDS}


class ContentModels:
    """Builds lexical TF-IDF representations and Russian Transformer embeddings (rubert-tiny2)."""

    def __init__(
        self,
        encoder_name: str = "cointegrated/rubert-tiny2",
        max_title_features: int = 25000,
        max_full_features: int = 50000,
        svd_dim: int = 64,
        seed: int = 42,
    ):
        self.encoder_name = encoder_name
        self.max_title_features = max_title_features
        self.max_full_features = max_full_features
        self.svd_dim = svd_dim
        self.seed = seed

        self.title_word_tfidf_: sparse.csr_matrix | None = None
        self.title_char_tfidf_: sparse.csr_matrix | None = None
        self.title_svd_: np.ndarray | None = None
        self.title_tokens_: list[set[str]] = []

        self.full_word_tfidf_: sparse.csr_matrix | None = None
        self.full_tokens_: list[set[str]] = []
        self.encoder_embeddings_: np.ndarray | None = None

        self.title_lens_: np.ndarray | None = None
        self.content_lens_: np.ndarray | None = None

    def fit_lexical(self, titles: list[str], contents: list[str]) -> "ContentModels":
        clean_titles = [(t or "").strip() for t in titles]
        clean_contents = [(c or "").strip() for c in contents]
        full_texts = [f"{t}. {c[:2000]}" if c else t for t, c in zip(clean_titles, clean_contents)]

        self.title_lens_ = np.array([len(t) for t in clean_titles], dtype=np.float32)
        self.content_lens_ = np.array([len(c) for c in clean_contents], dtype=np.float32)

        # Lightweight title representations (student features + content candidate generator)
        tw_vec = TfidfVectorizer(
            max_features=self.max_title_features,
            min_df=2,
            max_df=0.5,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[а-яёa-z0-9]{3,}\b",
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.title_word_tfidf_ = normalize(tw_vec.fit_transform(clean_titles), norm="l2", axis=1).tocsr()

        tc_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.6,
            max_features=self.max_title_features,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.title_char_tfidf_ = normalize(tc_vec.fit_transform(clean_titles), norm="l2", axis=1).tocsr()

        svd_dim = min(self.svd_dim, max(2, self.title_word_tfidf_.shape[1] - 1))
        svd = TruncatedSVD(n_components=svd_dim, random_state=self.seed)
        self.title_svd_ = normalize(svd.fit_transform(self.title_word_tfidf_).astype(np.float32), norm="l2", axis=1)

        self.title_tokens_ = [tokenize_ru(t, min_len=3) for t in clean_titles]

        # Full-text lexical representations (used for automatic teacher relevance labeling)
        fw_vec = TfidfVectorizer(
            max_features=self.max_full_features,
            min_df=2,
            max_df=0.4,
            ngram_range=(1, 1),
            token_pattern=r"(?u)\b[а-яёa-z]{4,}\b",
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.full_word_tfidf_ = normalize(fw_vec.fit_transform(full_texts), norm="l2", axis=1).tocsr()
        self.full_tokens_ = [tokenize_ru(txt, min_len=4) for txt in full_texts]
        return self

    def fit_text_encoder(
        self,
        titles: list[str],
        contents: list[str],
        cache_path: Path | None = None,
        batch_size: int = 128,
        max_length: int = 128,
        hf_cache_dir: Path | None = None,
    ) -> "ContentModels":
        """Compute L2-normalized dense text embeddings with pretrained Russian Transformer."""
        n_items = len(titles)
        if cache_path is not None and cache_path.exists():
            arr = np.load(cache_path)
            if arr.shape[0] == n_items:
                self.encoder_embeddings_ = arr.astype(np.float32)
                return self

        if hf_cache_dir is not None:
            hf_cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(hf_cache_dir)

        from transformers import AutoModel, AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(self.encoder_name, local_files_only=True)
            model = AutoModel.from_pretrained(self.encoder_name, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(self.encoder_name)
            model = AutoModel.from_pretrained(self.encoder_name)
        model.eval()

        texts = [
            f"{(t or '').strip()}. {(c or '').strip()[:600]}" if (c or "").strip() else (t or "").strip()
            for t, c in zip(titles, contents)
        ]

        chunks = []
        with torch.no_grad():
            for start in range(0, n_items, batch_size):
                batch_texts = texts[start : start + batch_size]
                enc = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                out = model(**enc)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                chunks.append(pooled.cpu().numpy().astype(np.float32))

        emb = np.vstack(chunks)
        self.encoder_embeddings_ = emb
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, emb)
        return self

    def topk_i2i_title(self, k: int = 50, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
        """Top-k lexical content neighbors using title char+word TF-IDF."""
        assert self.title_word_tfidf_ is not None and self.title_char_tfidf_ is not None
        mat = sparse.hstack([self.title_word_tfidf_ * 0.6, self.title_char_tfidf_ * 0.4], format="csr")
        mat = normalize(mat, norm="l2", axis=1).tocsr()
        n_items = mat.shape[0]
        top_idx = np.zeros((n_items, k), dtype=np.int32)
        top_sim = np.zeros((n_items, k), dtype=np.float32)

        for start in range(0, n_items, batch_size):
            end = min(start + batch_size, n_items)
            sims = (mat[start:end] @ mat.T).toarray()
            for row_i, item_i in enumerate(range(start, end)):
                sims[row_i, item_i] = -np.inf
            part = np.argpartition(-sims, kth=min(k, n_items - 1), axis=1)[:, :k]
            row_vals = np.take_along_axis(sims, part, axis=1)
            order = np.argsort(-row_vals, axis=1, kind="stable")
            top_idx[start:end] = np.take_along_axis(part, order, axis=1)
            top_sim[start:end] = np.take_along_axis(row_vals, order, axis=1)
        return top_idx, top_sim

    def pair_student_features(self, anchors: np.ndarray, candidates: np.ndarray) -> dict[str, np.ndarray]:
        """Fast lightweight title and length features (no full-text teacher leakage)."""
        assert self.title_word_tfidf_ is not None and self.title_char_tfidf_ is not None
        assert self.title_svd_ is not None and self.title_lens_ is not None and self.content_lens_ is not None

        tw_cos = np.asarray(self.title_word_tfidf_[anchors].multiply(self.title_word_tfidf_[candidates]).sum(axis=1)).ravel()
        tc_cos = np.asarray(self.title_char_tfidf_[anchors].multiply(self.title_char_tfidf_[candidates]).sum(axis=1)).ravel()
        svd_cos = np.einsum("ij,ij->i", self.title_svd_[anchors], self.title_svd_[candidates])

        jacc = np.zeros(len(anchors), dtype=np.float32)
        overlap = np.zeros(len(anchors), dtype=np.float32)
        for idx, (a, c) in enumerate(zip(anchors, candidates)):
            ta = self.title_tokens_[int(a)]
            tc = self.title_tokens_[int(c)]
            if ta and tc:
                inter = len(ta & tc)
                overlap[idx] = float(inter)
                jacc[idx] = float(inter / len(ta | tc))

        tl_a = self.title_lens_[anchors]
        tl_c = self.title_lens_[candidates]
        cl_a = self.content_lens_[anchors]
        cl_c = self.content_lens_[candidates]

        return {
            "title_tfidf_cos": tw_cos.astype(np.float32),
            "title_char_tfidf_cos": tc_cos.astype(np.float32),
            "title_svd_cos": svd_cos.astype(np.float32),
            "title_jaccard": jacc,
            "title_token_overlap": overlap,
            "title_len_a": tl_a,
            "title_len_c": tl_c,
            "content_len_a_log": np.log1p(cl_a).astype(np.float32),
            "content_len_c_log": np.log1p(cl_c).astype(np.float32),
            "content_len_ratio": ((cl_c + 1.0) / (cl_a + 1.0)).astype(np.float32),
        }

    def pair_teacher_signals(self, anchors: np.ndarray, candidates: np.ndarray) -> dict[str, np.ndarray]:
        """Full-text lexical + Russian Transformer encoder similarity for automatic relevance labeling."""
        assert self.full_word_tfidf_ is not None and self.encoder_embeddings_ is not None

        full_cos = np.asarray(
            self.full_word_tfidf_[anchors].multiply(self.full_word_tfidf_[candidates]).sum(axis=1)
        ).ravel()
        enc_cos = np.einsum("ij,ij->i", self.encoder_embeddings_[anchors], self.encoder_embeddings_[candidates])

        full_jacc = np.zeros(len(anchors), dtype=np.float32)
        for idx, (a, c) in enumerate(zip(anchors, candidates)):
            fa = self.full_tokens_[int(a)]
            fc = self.full_tokens_[int(c)]
            if fa and fc:
                inter = len(fa & fc)
                full_jacc[idx] = float(inter / len(fa | fc))

        return {
            "teacher_full_tfidf_cos": full_cos.astype(np.float32),
            "teacher_full_jaccard": full_jacc,
            "teacher_encoder_cos": enc_cos.astype(np.float32),
        }
