"""Publication-quality matplotlib figures for HW2 Zen recommender experiments."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
        }
    )


def plot_eda(bundle, save_path: Path) -> None:
    """Plot rating distributions, user history lengths, and item popularity."""
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))

    # 1. Rating distribution in train vs test (full dataset)
    ax = axes[0, 0]
    cats = ["trainRatings\n(полный)", "testRatings\n(полный)", "trainRatings\n(подвыборка)", "testRatings\n(подвыборка)"]
    fa = bundle.full_audit
    sa = bundle.subsample_audit
    pos_rates = [
        100.0 * fa["train_positives"] / fa["train_interactions"],
        100.0 * fa["test_positives"] / fa["test_interactions"],
        100.0 * sa["kept_train_positives"] / sa["kept_train_interactions"],
        100.0 * sa["kept_test_positives"] / sa["kept_test_interactions"],
    ]
    neg_rates = [100.0 - p for p in pos_rates]
    x = np.arange(len(cats))
    ax.bar(x, pos_rates, label="Оценка 1 (позитив)", color="#2a9d8f")
    ax.bar(x, neg_rates, bottom=pos_rates, label="Оценка 0 (негатив)", color="#cbd5e1")
    for xi, p in zip(x, pos_rates):
        ax.text(xi, p + 2.0, f"{p:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Доля взаимодействий, %")
    ax.set_ylim(0, 112)
    ax.set_title("Распределение оценок 0 и 1")
    ax.legend(loc="upper right", fontsize=8.5)

    # 2. User train history length (total and positive)
    ax = axes[0, 1]
    tr_len = bundle.eda_distributions["full_user_train_lens"]
    tr_pos = bundle.eda_distributions["full_user_train_pos"]
    ax.hist(np.clip(tr_len, 1, 2000), bins=50, alpha=0.65, color="#457b9d", label="Всего оценок (train)")
    ax.hist(np.clip(tr_pos, 1, 2000), bins=50, alpha=0.75, color="#e76f51", label="Положительных (train=1)")
    ax.axvline(100, color="#1d3557", linestyle="--", linewidth=1.2, label="Порог отбора: >=100 всего")
    ax.axvline(20, color="#b5179e", linestyle=":", linewidth=1.4, label="Порог отбора: >=20 позитивов")
    ax.set_xlabel("Число взаимодействий на пользователя (обрезано на 2000)")
    ax.set_ylabel("Число пользователей")
    ax.set_title("Длины пользовательских историй (полный train)")
    ax.legend(fontsize=8)

    # 3. Item popularity (log-log rank-frequency curve)
    ax = axes[1, 0]
    full_pop = np.sort(bundle.eda_distributions["full_item_pos_counts"])[::-1]
    sub_pop = np.sort(bundle.eda_distributions["sub_item_hist_pos"])[::-1]
    sub_pop = sub_pop[sub_pop > 0]
    ax.loglog(np.arange(1, len(full_pop) + 1), full_pop, color="#264653", linewidth=1.8, label=f"Полный train ({len(full_pop):,} объектов)")
    ax.loglog(np.arange(1, len(sub_pop) + 1), sub_pop, color="#e76f51", linewidth=1.8, label=f"Подвыборка history ({len(sub_pop):,} объектов)")
    ax.set_xlabel("Ранг объекта по популярности (log)")
    ax.set_ylabel("Число положительных оценок (log)")
    ax.set_title("Распределение популярности объектов (тяжёлый хвост)")
    ax.legend(fontsize=8.5)

    # 4. Text lengths in catalog
    ax = axes[1, 1]
    clen = bundle.item_meta["content_len"].to_numpy()
    ax.hist(np.clip(clen, 0, 15000), bins=50, color="#6d597a", alpha=0.8)
    ax.axvline(np.median(clen), color="#e63946", linestyle="--", linewidth=1.3, label=f"Медиана = {int(np.median(clen)):,} симв.")
    ax.set_xlabel("Длина текста статьи content, символов (обрезано на 15 000)")
    ax.set_ylabel("Число статей в каталоге")
    ax.set_title("Длины текстов публикаций в каталоге")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_relevance_tradeoff(thresh_df: pd.DataFrame, chosen_threshold: float, m: int, save_path: Path) -> None:
    """Plot linked-pair share, mean list length, and user Recall@M across relevance thresholds."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    thr = thresh_df["threshold"].to_numpy()
    recall_col = f"val_Recall@{m}"

    ax = axes[0]
    ax.plot(thr, thresh_df["linked_share_after"], marker="o", color="#2a9d8f", linewidth=2, label="После фильтра")
    ax.axhline(thresh_df["linked_share_before"].iloc[0], color="#64748b", linestyle="--", label="До фильтра")
    ax.axvline(chosen_threshold, color="#e63946", linestyle=":", linewidth=1.5, label=f"Выбранный порог ({chosen_threshold:.2f})")
    ax.set_xlabel("Порог вероятности релевантности")
    ax.set_ylabel("Доля связанных пар (silver y=1)")
    ax.set_title("Чистота i2i-списков")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(thr, thresh_df["mean_list_len_after"], marker="s", color="#457b9d", linewidth=2, label="После фильтра")
    ax.axhline(thresh_df["mean_list_len_before"].iloc[0], color="#64748b", linestyle="--", label="До фильтра")
    ax.axvline(chosen_threshold, color="#e63946", linestyle=":", linewidth=1.5)
    ax.set_xlabel("Порог вероятности релевантности")
    ax.set_ylabel("Средняя длина списка на объект")
    ax.set_title("Длина i2i-списков")
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(thr, thresh_df[recall_col], marker="^", color="#e76f51", linewidth=2, label=f"После фильтра (Recall@{m})")
    if f"raw_Recall@{m}" in thresh_df.columns:
        ax.axhline(thresh_df[f"raw_Recall@{m}"].iloc[0], color="#64748b", linestyle="--", label=f"До фильтра (Recall@{m})")
    ax.axvline(chosen_threshold, color="#e63946", linestyle=":", linewidth=1.5)
    ax.set_xlabel("Порог вероятности релевантности")
    ax.set_ylabel(f"Пользовательский Recall@{m}")
    ax.set_title(f"Полнота кандидатов при M={m}")
    ax.legend(fontsize=8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_attractiveness_and_features(
    attr_comp_df: pd.DataFrame,
    rel_imp: pd.DataFrame,
    attr_imp: pd.DataFrame,
    save_path: Path,
) -> None:
    """Plot (user, anchor) NDCG@10 comparison and top feature importances for both models."""
    configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    ax = axes[0]
    splits = attr_comp_df["Срез"].tolist()
    x = np.arange(len(splits))
    w = 0.35
    ax.bar(x - w / 2, attr_comp_df["NDCG@10 (релевантность)"], width=w, color="#457b9d", label="По релевантности")
    ax.bar(x + w / 2, attr_comp_df["NDCG@10 (аттрактивность)"], width=w, color="#2a9d8f", label="По аттрактивности")
    for xi, (r, a) in enumerate(zip(attr_comp_df["NDCG@10 (релевантность)"], attr_comp_df["NDCG@10 (аттрактивность)"])):
        ax.text(xi - w / 2, r + 0.008, f"{r:.4f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(xi + w / 2, a + 0.008, f"{a:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("NDCG@10 внутри (user, anchor)")
    ax.set_ylim(0, max(attr_comp_df["NDCG@10 (аттрактивность)"].max() * 1.28, 1.0))
    ax.set_title("Сравнение порядка пар после фильтра")
    ax.legend(loc="upper right", fontsize=8.5)

    for ax, imp, title, color in [
        (axes[1], rel_imp.head(10).iloc[::-1], "Топ-10 признаков: релевантность", "#457b9d"),
        (axes[2], attr_imp.head(10).iloc[::-1], "Топ-10 признаков: аттрактивность", "#2a9d8f"),
    ]:
        ax.barh(imp["feature"], imp["gain"] / max(imp["gain"].sum(), 1e-12) * 100.0, color=color)
        ax.set_xlabel("Доля gain среди топ-10, %")
        ax.set_title(title)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_final_comparison(final_df: pd.DataFrame, save_path: Path) -> None:
    """Plot final test NDCG@10 and Recall@10 across all evaluated recommendation pipelines."""
    configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)
    df = final_df.iloc[::-1].reset_index(drop=True)
    colors = []
    for m in df["Модель"]:
        if "GBDT" in m:
            colors.append("#2a9d8f")
        elif "DCN" in m:
            colors.append("#e76f51")
        elif "Popularity" in m:
            colors.append("#94a3b8")
        else:
            colors.append("#457b9d")

    for idx, (ax, metric, title) in enumerate([
        (axes[0], "NDCG@10", "Итоговое качество на testRatings: NDCG@10"),
        (axes[1], "Recall@10", "Итоговое качество на testRatings: Recall@10"),
    ]):
        vals = df[metric].to_numpy()
        ax.barh(df["Модель"], vals, color=colors)
        for yi, v in enumerate(vals):
            ax.text(v + vals.max() * 0.018, yi, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")
        ax.set_xlim(0, vals.max() * 1.24)
        ax.set_xlabel(metric)
        ax.set_title(title)
        if idx == 1:
            ax.tick_params(axis="y", left=False)

    fig.tight_layout(w_pad=2.0)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
