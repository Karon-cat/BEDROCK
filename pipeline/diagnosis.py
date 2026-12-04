# pipeline/diagnosis.py
# Feature importance (bootstrap 95% CI) + gap analysis per cluster

import numpy as np
import pandas as pd
import torch
from pipeline.comparison import RewardNet, build_expert_and_nonexpert_phi, load_cluster_artifacts
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler as SklearnScaler

ROOT = Path(__file__).resolve().parent.parent  # BEDROCK/
DATA_DIR      = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

# ── 1. Feature importance ─────────────────────────────────────────────────────

def feature_importance_bootstrap(
    net: RewardNet,
    phi: np.ndarray,
    feature_names: list[str],
    n_bootstrap: int = 200,
    max_samples: int = 1000,
) -> pd.DataFrame:
    net.eval()
    n = min(len(phi), max_samples)
    records = []

    for _ in range(n_bootstrap):
        idx   = np.random.choice(len(phi), n, replace=True)
        phi_t = torch.tensor(phi[idx], dtype=torch.float32, requires_grad=True)
        net(phi_t).sum().backward()
        grads = phi_t.grad.detach().numpy()
        records.append(grads.mean(axis=0))

    boot_df = pd.DataFrame(records, columns=feature_names)
    return pd.DataFrame({
        "mean":    boot_df.mean(),
        "std":     boot_df.std(),
        "ci_low":  boot_df.quantile(0.025),
        "ci_high": boot_df.quantile(0.975),
    }).sort_values("mean", key=abs, ascending=False)


# ── 2. Gap analysis ───────────────────────────────────────────────────────────

def gap_analysis(
    net: RewardNet,
    phi_expert: np.ndarray,
    phi_nonexpert: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    net.eval()

    phi_ne_t = torch.tensor(
        phi_nonexpert, dtype=torch.float32, requires_grad=True
    )
    net(phi_ne_t).sum().backward()
    grads = phi_ne_t.grad.detach().numpy()

    expert_mean    = phi_expert.mean(axis=0)
    nonexpert_mean = phi_nonexpert.mean(axis=0)
    delta          = expert_mean - nonexpert_mean

    df = pd.DataFrame({
        "expert_mean":    expert_mean,
        "nonexpert_mean": nonexpert_mean,
        "delta":          delta,
        "gradient":       grads.mean(axis=0),
        "opportunity":    np.abs(delta * grads.mean(axis=0)),
    }, index=feature_names)

    return df.sort_values("opportunity", ascending=False)


# ── 3. Sanity check ───────────────────────────────────────────────────────────

def sanity_check(
    net: RewardNet,
    phi_expert_s: np.ndarray,
    phi_nonexpert_s: np.ndarray,
) -> None:
    net.eval()
    with torch.no_grad():
        r_expert    = net(torch.tensor(phi_expert_s,    dtype=torch.float32))
        r_nonexpert = net(torch.tensor(phi_nonexpert_s, dtype=torch.float32))

    e_mean = r_expert.mean().item()
    n_mean = r_nonexpert.mean().item()
    e_std  = r_expert.std().item()
    n_std  = r_nonexpert.std().item()

    print(f"  Expert    reward: {e_mean:.4f} ± {e_std:.4f}")
    print(f"  Nonexpert reward: {n_mean:.4f} ± {n_std:.4f}")

    if e_mean > n_mean:
        print("  Sanity check passed — expert reward > non-expert reward")
    else:
        print("   Sanity check failed — expert reward <= non-expert reward")


# ── 4. Failure mode clustering ────────────────────────────────────────────────

def cluster_failure_modes(
    net: RewardNet,
    phi_nonexpert_s: np.ndarray,
    phi_expert_s: np.ndarray,
    feature_names: list[str],
    n_modes: int = 4,
) -> tuple[np.ndarray, list[str]]:
    """
    Clusters non-expert runs by their per-sample opportunity vectors to
    discover failure archetypes. Returns (labels, mode_descriptions).
    """
    net.eval()

    # per-sample opportunity: |delta * gradient| for each run individually
    phi_ne_t = torch.tensor(
        phi_nonexpert_s, dtype=torch.float32, requires_grad=True
    )
    net(phi_ne_t).sum().backward()
    grads = phi_ne_t.grad.detach().numpy()  # (n_nonexpert, n_features)

    expert_mean = phi_expert_s.mean(axis=0)  # (n_features,)
    delta       = expert_mean - phi_nonexpert_s  # (n_nonexpert, n_features)
    opportunity = np.abs(delta * grads)          # (n_nonexpert, n_features)

    # normalizing so clustering isn't scale-dominated
    opp_scaled = SklearnScaler().fit_transform(opportunity)

    kmeans = KMeans(n_clusters=n_modes, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(opp_scaled)

    # describe each mode by its top-3 opportunity features
    mode_descriptions = []
    for k in range(n_modes):
        mask        = labels == k
        mean_opp    = opportunity[mask].mean(axis=0)
        top_idx     = np.argsort(mean_opp)[::-1][:3]
        top_features = ", ".join(feature_names[i] for i in top_idx)
        mode_descriptions.append(f"mode_{k}: [{top_features}]")

    return labels, mode_descriptions


# ── 5. Failure tree ───────────────────────────────────────────────────────────

def fit_failure_tree(
    net: RewardNet,
    phi_nonexpert_s: np.ndarray,
    phi_expert_s: np.ndarray,
    feature_names: list[str],
    labels: np.ndarray,
    mode_descriptions: list[str],
    max_depth: int = 4,
) -> DecisionTreeClassifier:
    """
    Fits a decision tree on per-sample reward gaps to classify failure modes.
    Prints the tree so you can read and name the branches.
    """
    net.eval()

    # use reward gap per feature as input to the tree:
    # gap_i = expert_mean_i - nonexpert_sample_i  (signed, not abs)
    expert_mean = phi_expert_s.mean(axis=0)
    X           = expert_mean - phi_nonexpert_s  # (n_nonexpert, n_features)

    tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=max(5, len(X) // 20),  # avoid tiny leaves
        random_state=42,
    )
    tree.fit(X, labels)

    print("\n  Failure mode decision tree:")
    print("  Legend:")
    for desc in mode_descriptions:
        print(f"    {desc}")
    print()
    print(export_text(tree, feature_names=list(feature_names), decimals=3))

    return tree

# ── 6. Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    np.random.seed(42)

    run_df       = pd.read_csv(DATA_DIR / "matches_clustered.csv")
    trajectories = pd.read_pickle(DATA_DIR / "trajectories.pkl")

    for cluster_id in sorted(run_df["cluster"].unique()):
        print(f"\n{'='*60}")
        print(f"Cluster {cluster_id} ({(run_df['cluster'] == cluster_id).sum()} runs)")
        print(f"{'='*60}")

        net, scaler, feature_names = load_cluster_artifacts(cluster_id)

        phi_expert, phi_nonexpert = build_expert_and_nonexpert_phi(
            cluster_id, trajectories, run_df
        )

        phi_expert_s    = scaler.transform(phi_expert)
        phi_nonexpert_s = scaler.transform(phi_nonexpert)

        # ── sanity check ──────────────────────────────────────────────────────
        print("\n  Sanity check:")
        sanity_check(net, phi_expert_s, phi_nonexpert_s)

        # ── feature importance ────────────────────────────────────────────────
        print("\n  Top features by importance (95% CI):")
        importance = feature_importance_bootstrap(
            net, phi_expert_s, feature_names
        )
        print(importance.head(10).to_string())

        # ── gap analysis ──────────────────────────────────────────────────────
        print("\n  Top opportunity gaps (where non-expert loses the most):")
        gaps = gap_analysis(
            net, phi_expert_s, phi_nonexpert_s, feature_names
        )
        print(gaps.head(10).to_string())

        # ── failure mode clustering + tree ────────────────────────────────────
        print("\n  Failure mode analysis:")
        labels, mode_descriptions = cluster_failure_modes(
            net, phi_nonexpert_s, phi_expert_s, feature_names
        )
        tree = fit_failure_tree(
            net, phi_nonexpert_s, phi_expert_s,
            feature_names, labels, mode_descriptions
        )

        # ── save ──────────────────────────────────────────────────────────────
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        gaps.to_csv(ARTIFACTS_DIR / f"cluster_{cluster_id}_gaps.csv")
        importance.to_csv(ARTIFACTS_DIR / f"cluster_{cluster_id}_importance.csv")

        # attach predicted mode to each non-expert run and save
        expert_mean  = phi_expert_s.mean(axis=0)
        X_gaps       = expert_mean - phi_nonexpert_s
        mode_labels  = tree.predict(X_gaps)
        failure_df   = pd.DataFrame(
            {"failure_mode": mode_labels,
             "description":  [mode_descriptions[m] for m in mode_labels]},
        )
        failure_df.to_csv(
            ARTIFACTS_DIR / f"cluster_{cluster_id}_failure_modes.csv",
            index=False,
        )

        print(f"\n   Saved reports → artifacts/cluster_{cluster_id}_*.csv")

    print("\n Done")