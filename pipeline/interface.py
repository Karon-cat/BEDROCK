# pipeline/interface.py
# Loads csv files and shows them as graphs

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"

gap0 = pd.read_csv(ARTIFACTS_DIR / "player_9a8e24df-4c85-49d6-96a6-951da84fa5c4_cluster_0_gaps.csv", index_col=0)
gap1 = pd.read_csv(ARTIFACTS_DIR / "player_9a8e24df-4c85-49d6-96a6-951da84fa5c4_cluster_1_gaps.csv", index_col=0)
imp0 = pd.read_csv(ARTIFACTS_DIR / "player_9a8e24df-4c85-49d6-96a6-951da84fa5c4_cluster_0_importance.csv", index_col=0)
imp1 = pd.read_csv(ARTIFACTS_DIR / "player_9a8e24df-4c85-49d6-96a6-951da84fa5c4_cluster_1_importance.csv", index_col=0)

gap0 = gap0[gap0["opportunity"] > 0.1]
gap1 = gap1[gap1["opportunity"] > 0.1]
imp0 = imp0[imp0["mean"] < -1]
imp1 = imp1[imp1["mean"] < -1]

fig, axes = plt.subplots(2, 2, figsize=(24, 16))
fig.suptitle("Cluster Analysis", fontsize=16, fontweight="bold")

# --- Helper: Bar Chart ---
def plot_gap_bar(ax, df, title):
    colors = cm.RdYlGn(
        [0.2 if v < 0 else 0.8 for v in df["opportunity"]]
    )
    bars = ax.barh(df.index, df["opportunity"], color=colors)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Opportunity")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.tick_params(axis="y", labelsize=8)
    for bar, val in zip(bars, df["opportunity"]):
        ax.text(
            val + (0.01 if val >= 0 else -0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=7,
        )


# --- Helper: Heatmap ---
def plot_importance_heatmap(ax, df, title):
    metrics = ["mean", "std", "ci_low", "ci_high"]
    data = df[metrics].values
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df.index, fontsize=8)
    plt.colorbar(im, ax=ax)
    for i in range(len(df)):
        for j, metric in enumerate(metrics):
            ax.text(
                j,
                i,
                f"{df[metric].iloc[i]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )


# --- Plot ---
plot_gap_bar(axes[0, 0], gap0, "Cluster 0 - Gap Analysis")
plot_gap_bar(axes[0, 1], gap1, "Cluster 1 - Gap Analysis")
plot_importance_heatmap(axes[1, 0], imp0, "Cluster 0 - Importance")
plot_importance_heatmap(axes[1, 1], imp1, "Cluster 1 - Importance")

plt.tight_layout(pad=4.0)
plt.savefig(ARTIFACTS_DIR / "player_9a8e24df-4c85-49d6-96a6-951da84fa5c4_cluster_analysis.png", dpi=150, bbox_inches="tight")
plt.show()