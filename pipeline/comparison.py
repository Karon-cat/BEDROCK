# pipeline/comparison.py
# RewardNet definition, training, expert/non-expert split, save, ONNX export

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # BEDROCK/
DATA_DIR     = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

# ── 1. RewardNet ──────────────────────────────────────────────────────────────

class RewardNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

# ── 2. Expert / non-expert split ─────────────────────────────────────────────

def to_phi(ids: pd.Series, trajectories, subsets) -> np.ndarray:
    subset = subsets
    trajectories_df = trajectories
    rows = subset[subset["match_id"].isin(ids)]
    if rows.empty:
        phi_dim = len(trajectories_df["state"].iloc[0]) + len(trajectories_df["action"].iloc[0])
        return np.empty((0, phi_dim))
    states  = np.vstack(rows["state"].values)
    actions = np.vstack(rows["action"].values)
    return np.hstack([states, actions])

def build_expert_and_nonexpert_phi(
    cluster_id: int,
    trajectories_df: pd.DataFrame,
    run_df: pd.DataFrame,
    expert_quantile: float = 0.25,    # fastest 25% = expert
    nonexpert_quantile: float = 0.75, # slowest 25% = non-expert
) -> tuple[np.ndarray, np.ndarray]:

    cluster_runs = run_df[run_df["cluster"] == cluster_id]

    threshold_fast = cluster_runs["total_time_ms"].quantile(expert_quantile)
    threshold_slow = cluster_runs["total_time_ms"].quantile(nonexpert_quantile)

    expert_ids    = cluster_runs.loc[
        cluster_runs["total_time_ms"] <= threshold_fast, "match_id"
    ]
    nonexpert_ids = cluster_runs.loc[
        cluster_runs["total_time_ms"] >= threshold_slow, "match_id"
    ]

    subset = trajectories_df[trajectories_df["cluster"] == cluster_id]

    phi_expert = to_phi(expert_ids, trajectories_df, subset)
    phi_nonexpert = to_phi(nonexpert_ids, trajectories_df, subset)

    print(f"  cluster {cluster_id} | "
          f"expert transitions: {len(phi_expert)} "
          f"({len(expert_ids)} runs) | "
          f"non-expert transitions: {len(phi_nonexpert)} "
          f"({len(nonexpert_ids)} runs)")

    return phi_expert, phi_nonexpert

# ── 3. Training ───────────────────────────────────────────────────────────────

def train_reward_net(
    phi_expert: np.ndarray,
    phi_nonexpert: np.ndarray,
    n_epochs: int = 6000,
    lr: float = 1e-3,
    l2: float = 1e-4,
    patience: int = 20,
) -> tuple[RewardNet, list[float], list[float]]:

    d = phi_expert.shape[1]

    # balance classes
    n     = min(len(phi_expert), len(phi_nonexpert))
    idx_e = np.random.choice(len(phi_expert),    n, replace=False)
    idx_n = np.random.choice(len(phi_nonexpert), n, replace=False)

    phi    = np.vstack([phi_expert[idx_e], phi_nonexpert[idx_n]])
    labels = np.array([1.0] * n + [0.0] * n, dtype=np.float32)

    perm           = np.random.permutation(len(phi))
    phi, labels    = phi[perm], labels[perm]

    split                      = int(0.8 * len(phi))
    phi_train, phi_val         = phi[:split],    phi[split:]
    lbl_train, lbl_val         = labels[:split], labels[split:]

    net       = RewardNet(input_dim=d, hidden_dim=64)
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=l2)
    criterion = nn.BCEWithLogitsLoss()

    phi_train_t = torch.tensor(phi_train, dtype=torch.float32)
    phi_val_t   = torch.tensor(phi_val,   dtype=torch.float32)
    lbl_train_t = torch.tensor(lbl_train, dtype=torch.float32)
    lbl_val_t   = torch.tensor(lbl_val,   dtype=torch.float32)

    train_losses: list[float] = []
    val_losses:   list[float] = []
    best_val = float("inf")
    best_state = None
    patience_count = 0

    for epoch in range(n_epochs):
        net.train() # set training
        optimizer.zero_grad() # reset gradient
        loss = criterion(net(phi_train_t), lbl_train_t) # calculate loss
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item()) # adds to train losses the losses

        net.eval() # set the network to evaluation mode
        with torch.no_grad(): # disabling gradient
            val_loss = criterion(net(phi_val_t), lbl_val_t).item() # evaluate the losses
        val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss #
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"  Early stop @ epoch {epoch} (best val={best_val:.4f})")
                break

        if epoch % 50 == 0:
            print(f"  epoch {epoch:>3d} | train={loss.item():.4f} | val={val_loss:.4f}")

    if best_state:
        net.load_state_dict(best_state)

    return net, train_losses, val_losses

# ── 4. Save & ONNX export ─────────────────────────────────────────────────────

def save_cluster_artifacts(
    cluster_id: int,
    net: RewardNet,
    scaler: StandardScaler,
    feature_names: list[str],
    out_dir: Path = ARTIFACTS_DIR,
):
    os.makedirs(out_dir, exist_ok=True)
    prefix = f"{out_dir}/cluster_{cluster_id}"

    # weights
    torch.save(net.state_dict(), f"{prefix}_reward_net.pt")

    # scaler
    joblib.dump(scaler, f"{prefix}_scaler.pkl")

    # feature names
    with open(f"{prefix}_features.json", "w") as f:
        json.dump(feature_names, f, indent=2)

    # ONNX
    net.eval()
    dummy = torch.zeros(1, len(feature_names))
    torch.onnx.export(
        net,
        dummy,
        f"{prefix}_reward_net.onnx",
        input_names=["features"],
        output_names=["reward"],
        dynamic_axes={"features": {0: "batch_size"}},
        opset_version=17,
    )

    print(f"  Saved artifacts → {prefix}_*")


def load_cluster_artifacts(
    cluster_id: int,
    out_dir: str = "artifacts",
) -> tuple[RewardNet, StandardScaler, list[str]]:
    prefix = f"{out_dir}/cluster_{cluster_id}"

    with open(f"{prefix}_features.json") as f:
        feature_names = json.load(f)

    net = RewardNet(input_dim=len(feature_names), hidden_dim=64)
    net.load_state_dict(torch.load(f"{prefix}_reward_net.pt", weights_only=True))
    net.eval()

    scaler = joblib.load(f"{prefix}_scaler.pkl")

    return net, scaler, feature_names


# ── 5. Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from trejectories import STATE_NAMES, ACTION_NAMES

    np.random.seed(42)
    torch.manual_seed(42)

    feature_names = STATE_NAMES + ACTION_NAMES

    run_df         = pd.read_csv(DATA_DIR / "matches_clustered.csv")
    trajectories   = pd.read_pickle(DATA_DIR / "trajectories.pkl")

    for cluster_id in sorted(run_df["cluster"].unique()):
        print(f"\n{'='*60}")
        print(f"Cluster {cluster_id} ({(run_df['cluster'] == cluster_id).sum()} runs)")
        print(f"{'='*60}")

        phi_expert, phi_nonexpert = build_expert_and_nonexpert_phi(
            cluster_id, trajectories, run_df
        )

        if len(phi_expert) < 10 or len(phi_nonexpert) < 10:
            print("  ⚠️  Not enough data, skipping")
            continue

        # scale
        scaler  = StandardScaler()
        phi_all = np.vstack([phi_expert, phi_nonexpert])
        scaler.fit(phi_all)
        phi_expert_s    = scaler.transform(phi_expert)
        phi_nonexpert_s = scaler.transform(phi_nonexpert)

        print(f"  phi_expert   NaN: {np.isnan(phi_expert).sum()} | inf: {np.isinf(phi_expert).sum()}")
        print(f"  phi_nonexpert NaN: {np.isnan(phi_nonexpert).sum()} | inf: {np.isinf(phi_nonexpert).sum()}")

        phi_all = np.vstack([phi_expert, phi_nonexpert])
        scaler = StandardScaler()
        scaler.fit(phi_all)

        # train
        net, train_losses, val_losses = train_reward_net(
            phi_expert_s, phi_nonexpert_s
        )

        # save
        save_cluster_artifacts(cluster_id, net, scaler, feature_names)

    print("\n✅ Done")