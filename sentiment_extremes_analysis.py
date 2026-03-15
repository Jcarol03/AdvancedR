"""Análisis simple: distribución de sentimiento en extremos vs normales."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def analyze_sentiment_distribution(df_wti: pd.DataFrame, daily: pd.DataFrame, fig_path: str) -> dict:
    """Replica la celda de análisis con validaciones básicas."""
    df_analysis = df_wti[["is_extreme_clean"]].join(
        daily[["sentiment_score_lag1", "n_articles_lag1"]], how="inner"
    ).dropna()

    extremos_sent = df_analysis[df_analysis["is_extreme_clean"] == 1]["sentiment_score_lag1"]
    normales_sent = df_analysis[df_analysis["is_extreme_clean"] == 0]["sentiment_score_lag1"]

    if len(extremos_sent) == 0 or len(normales_sent) == 0:
        raise ValueError("No hay datos suficientes para comparar extremos vs normales.")

    stat_mw, p_mw = stats.mannwhitneyu(extremos_sent, normales_sent, alternative="two-sided")

    pooled_var = (extremos_sent.std(ddof=1) ** 2 + normales_sent.std(ddof=1) ** 2) / 2
    cohen_d = 0.0 if pooled_var <= 0 or np.isnan(pooled_var) else (extremos_sent.mean() - normales_sent.mean()) / np.sqrt(pooled_var)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    extremos_sent.plot.kde(ax=axes[0], color="#e74c3c", label="Extremo (y=1)", lw=2)
    normales_sent.plot.kde(ax=axes[0], color="#2c7bb6", label="Normal (y=0)", lw=2, ls="--")
    axes[0].set_title("(a) Distribución sentimiento_lag1", fontweight="bold")
    axes[0].set_xlabel("Score neto FinBERT")
    axes[0].legend(fontsize=9)
    axes[0].text(
        0.05,
        0.92,
        f"Mann-Whitney p={p_mw:.4f}\nCohen d={cohen_d:.3f}",
        transform=axes[0].transAxes,
        fontsize=8,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    df_box = df_analysis.assign(clase=df_analysis["is_extreme_clean"].map({0: "Normal", 1: "Extremo"}))
    df_box.boxplot(
        column="sentiment_score_lag1",
        by="clase",
        ax=axes[1],
        boxprops=dict(color="navy"),
        medianprops=dict(color="red", lw=2),
    )
    axes[1].set_title("(b) Boxplot por clase", fontweight="bold")
    axes[1].set_xlabel("")
    plt.suptitle("")

    plt.tight_layout()
    plt.savefig(f"{fig_path}/fig_sentiment_dist.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Días extremos con sentimiento: {len(extremos_sent)}")
    print(f"Días normales con sentimiento: {len(normales_sent)}")

    if len(extremos_sent) < 5:
        print(
            "Insuficientes días extremos con cobertura GDELT — "
            "posiblemente cobertura 2017+ no cubre suficientes eventos extremos de train"
        )

    print(f"Media sentimiento — Extremo: {extremos_sent.mean():.4f} | Normal: {normales_sent.mean():.4f}")
    print(
        f"Mann-Whitney U: stat={stat_mw:.1f}, p={p_mw:.4f} "
        f"({'*significativo' if p_mw < 0.05 else 'no significativo'} α=0.05)"
    )
    print(
        f"Cohen's d: {cohen_d:.3f} "
        f"({'grande' if abs(cohen_d) > 0.8 else 'mediano' if abs(cohen_d) > 0.5 else 'pequeño'})"
    )

    return {
        "n_extremos": len(extremos_sent),
        "n_normales": len(normales_sent),
        "mw_stat": float(stat_mw),
        "mw_pvalue": float(p_mw),
        "cohen_d": float(cohen_d),
    }
