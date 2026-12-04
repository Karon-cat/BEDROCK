# main.py
# Orchestrates the full BEDROCK pipeline
# Usage:
#   python main.py --all
#   python main.py --cluster
#   python main.py --trajectories
#   python main.py --train
#   python main.py --diagnose
#   python main.py --diagnose-player

import argparse
import numpy as np
import torch
import os

from pipeline.cluster import encode, expand_actions, cluster, save
from pipeline.comparison import (
    build_expert_and_nonexpert_phi,
    train_reward_net,
    save_cluster_artifacts, ARTIFACTS_DIR, DATA_DIR,
)
from pipeline.diagnosis import feature_importance_bootstrap, gap_analysis

import pandas as pd

from pipeline.collect import get_match_ids, get_match_details
from pipeline.cluster import encode, expand_actions, SEED_FEATURES, NON_NUMERIC
from pipeline.trejectories import build_trajectories, STATE_NAMES, ACTION_NAMES
import joblib

np.random.seed(42) # it is the answer after all
torch.manual_seed(42)

# ── Steps ─────────────────────────────────────────────────────────────────────

def run_cluster():
    print("\n── Step 1: Clustering ───────────────────────────────────────────")
    df = pd.read_csv("data/matches.csv")
    df = encode(df)
    df = expand_actions(df)
    df, km, scaler = cluster(df)
    save(df, km, scaler)
    print(" Clustering done")

def run_trajectories():
    print("\n── Step 2: Trajectories ─────────────────────────────────────────")
    import os

    df = pd.read_csv("data/matches_clustered.csv")
    trajectories = build_trajectories(df)

    os.makedirs("data", exist_ok=True)
    trajectories.to_pickle("data/trajectories.pkl")

    print(f" Trajectories done — {len(trajectories)} transitions")
    print(f"   State dim:  {len(STATE_NAMES)}")
    print(f"   Action dim: {len(ACTION_NAMES)}")
    print(f"   Phi dim:    {len(STATE_NAMES) + len(ACTION_NAMES)}")
    for cid in sorted(trajectories["cluster"].unique()):
        sub = trajectories[trajectories["cluster"] == cid]
        print(f"   cluster {cid}: {len(sub)} transitions "
              f"({sub['match_id'].nunique()} runs)")


def run_train():
    print("\n── Step 3: Training ─────────────────────────────────────────────")
    from sklearn.preprocessing import StandardScaler

    feature_names = STATE_NAMES + ACTION_NAMES

    run_df = pd.read_csv("data/matches_clustered.csv")
    trajectories = pd.read_pickle("data/trajectories.pkl")

    for cluster_id in sorted(run_df["cluster"].unique()):
        print(f"\n{'='*60}")
        print(f"Cluster {cluster_id} ({(run_df['cluster'] == cluster_id).sum()} runs)")
        print(f"{'='*60}")

        phi_expert, phi_nonexpert = build_expert_and_nonexpert_phi(
            cluster_id, trajectories, run_df
        )

        if len(phi_expert) < 10 or len(phi_nonexpert) < 10:
            print("   Not enough data, skipping")
            continue

        scaler  = StandardScaler()
        phi_all = np.vstack([phi_expert, phi_nonexpert])
        scaler.fit(phi_all)
        phi_expert_s    = scaler.transform(phi_expert)
        phi_nonexpert_s = scaler.transform(phi_nonexpert)

        net, train_losses, val_losses = train_reward_net(
            phi_expert_s, phi_nonexpert_s
        )

        save_cluster_artifacts(cluster_id, net, scaler, feature_names)

    print("\n Training done")


def run_diagnose():
    print("\n── Step 4: Diagnosis ────────────────────────────────────────────")
    from pipeline.comparison import load_cluster_artifacts
    from pipeline.diagnosis import (
        sanity_check,
        cluster_failure_modes,
        fit_failure_tree,
    )
    import os

    run_df = pd.read_csv("data/matches_clustered.csv")
    trajectories = pd.read_pickle("data/trajectories.pkl")
    feature_names = STATE_NAMES + ACTION_NAMES

    os.makedirs("artifacts", exist_ok=True)

    for cluster_id in sorted(run_df["cluster"].unique()):
        artifact_path = f"artifacts/cluster_{cluster_id}_reward_net.pt"
        if not os.path.exists(artifact_path):
            print(f"  Cluster {cluster_id}: no trained model found, "
                  f"run --train first")
            continue

        print(f"\n{'='*60}")
        print(f"Cluster {cluster_id}")
        print(f"{'='*60}")

        net, scaler, feature_names = load_cluster_artifacts(cluster_id)

        phi_expert, phi_nonexpert = build_expert_and_nonexpert_phi(
            cluster_id, trajectories, run_df
        )

        phi_expert_s    = scaler.transform(phi_expert)
        phi_nonexpert_s = scaler.transform(phi_nonexpert)

        # ── sanity check ──────────────────────────────────────────────────────
        print("\n Sanity check:")
        sanity_check(net, phi_expert_s, phi_nonexpert_s)

        # ── feature importance ────────────────────────────────────────────────
        print("\n Top features by importance (95% CI):")
        importance = feature_importance_bootstrap(
            net, phi_expert_s, feature_names
        )
        print(importance.head(10).to_string())

        # ── gap analysis ──────────────────────────────────────────────────────
        print("\n  Top opportunity gaps (where non-experts lose the most):")
        gaps = gap_analysis(
            net, phi_expert_s, phi_nonexpert_s, feature_names
        )
        print(gaps.head(10).to_string())

        # ── failure mode clustering + tree ────────────────────────────────────
        print("\n  Failure mode analysis:")
        labels, mode_descriptions = cluster_failure_modes(
            net, phi_nonexpert_s, phi_expert_s, feature_names
        )
        fit_failure_tree(
            net, phi_nonexpert_s, phi_expert_s,
            feature_names, labels, mode_descriptions
        )

        # save
        importance.to_csv(f"artifacts/cluster_{cluster_id}_importance.csv")
        gaps.to_csv(f"artifacts/cluster_{cluster_id}_gaps.csv")
        print(f"\n  Reports saved → artifacts/cluster_{cluster_id}_*.csv")

    print("\n Diagnosis done")

def run_diagnose_player(uuid: str):
    print(f"\n── Player Diagnosis: {uuid} ──────────────────────────────────────")
    from pipeline.comparison import load_cluster_artifacts
    from pipeline.diagnosis import (
        sanity_check,
        feature_importance_bootstrap,
        gap_analysis,
        cluster_failure_modes,
        fit_failure_tree,
    )

    params = {
        'count': 100,
        'excludedecay': 'true',
        'type': 2,
        'sort': 'newest',
    }

    # fetch & process their matches
    print("\n  Fetching matches...")
    match_vod_map = get_match_ids([uuid], max_matches=50, param=params)
    if not match_vod_map:
        print("  No matches found for this player")
        return

    records = get_match_details(match_vod_map, group="non_expert", param=params)
    if not records:
        print("  No match details retrieved")
        return

    player_df = pd.DataFrame(records)
    player_df = encode(player_df)
    player_df = expand_actions(player_df)

    # assign clusters using saved kmeans
    km = joblib.load(ARTIFACTS_DIR / "kmeans.pkl")
    scaler = joblib.load(ARTIFACTS_DIR / "cluster_scaler.pkl")

    features = [
        c for c in SEED_FEATURES
        if c in player_df.columns and c not in NON_NUMERIC
    ]

    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(player_df[features])
    X = scaler.transform(X)
    player_df["cluster"] = km.predict(X)

    print(f"\n  Assigned {len(player_df)} matches across clusters: "
          f"{sorted(player_df['cluster'].unique())}")

    # ── build trajectories for player ─────────────────────────────────────────
    player_trajectories = build_trajectories(player_df)

    # ── load full run_df + trajectories for expert baseline ───────────────────
    run_df       = pd.read_csv(DATA_DIR / "matches_clustered.csv")
    trajectories = pd.read_pickle(DATA_DIR / "trajectories.pkl")

    feature_names = STATE_NAMES + ACTION_NAMES

    # ── diagnose per cluster ───────────────────────────────────────────────────
    for cluster_id in sorted(player_df["cluster"].unique()):
        artifact_path = ARTIFACTS_DIR / f"cluster_{cluster_id}_reward_net.pt"
        if not artifact_path.exists():
            print(f"\n  ⚠️  Cluster {cluster_id}: no trained model, run --train first")
            continue

        n_player_matches = (player_df["cluster"] == cluster_id).sum()
        print(f"\n{'='*60}")
        print(f"Cluster {cluster_id} ({n_player_matches} of your matches)")
        print(f"{'='*60}")

        net, reward_scaler, feature_names = load_cluster_artifacts(cluster_id)

        # expert phi from the full dataset
        phi_expert, _ = build_expert_and_nonexpert_phi(
            cluster_id, trajectories, run_df
        )
        if len(phi_expert) < 10:
            print("  ️  Not enough expert data in this cluster, skipping")
            continue

        # player phi from their trajectories
        subset = player_trajectories[player_trajectories["cluster"] == cluster_id]
        if subset.empty:
            print("  ️  No transitions for this player in cluster, skipping")
            continue

        states  = np.vstack(subset["state"].values)
        actions = np.vstack(subset["action"].values)
        phi_player = np.hstack([states, actions])

        if len(phi_player) < 5:
            print("  ️  Too few transitions, skipping")
            continue

        phi_expert_s = reward_scaler.transform(phi_expert)
        phi_player_s = reward_scaler.transform(phi_player)

        # ── sanity check ──────────────────────────────────────────────────────
        print("\n  Sanity check:")
        sanity_check(net, phi_expert_s, phi_player_s)

        # ── feature importance ────────────────────────────────────────────────
        print("\n  Top features by importance (95% CI):")
        importance = feature_importance_bootstrap(
            net, phi_expert_s, feature_names
        )
        print(importance.head(10).to_string())

        # ── gap analysis ──────────────────────────────────────────────────────
        print("\n  Top opportunity gaps:")
        gaps = gap_analysis(
            net, phi_expert_s, phi_player_s, feature_names
        )
        print(gaps.head(10).to_string())

        # ── failure modes ─────────────────────────────────────────────────────
        if len(phi_player_s) >= 10:
            print("\n  Failure mode analysis:")
            n_modes = min(4, len(phi_player_s) // 5)  # avoid too many clusters
            labels, mode_descriptions = cluster_failure_modes(
                net, phi_player_s, phi_expert_s, feature_names,
                n_modes=max(2, n_modes),
            )
            fit_failure_tree(
                net, phi_player_s, phi_expert_s,
                feature_names, labels, mode_descriptions,
            )
        else:
            print("\n  Too few transitions for failure mode analysis")

        # ── save ──────────────────────────────────────────────────────────────
        os.makedirs(ARTIFACTS_DIR, exist_ok=True)
        gaps.to_csv(ARTIFACTS_DIR / f"player_{uuid}_cluster_{cluster_id}_gaps.csv")
        importance.to_csv(
            ARTIFACTS_DIR / f"player_{uuid}_cluster_{cluster_id}_importance.csv"
        )
        print(f"\n Saved → artifacts/player_{uuid}_cluster_{cluster_id}_*.csv")

    print("\n Player diagnosis done")

# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="BEDROCK — Behavioral Evaluation pipeline"
    )
    parser.add_argument("--all",           action="store_true", help="Run full pipeline")
    parser.add_argument("--cluster",       action="store_true", help="Cluster runs by seed")
    parser.add_argument("--trajectories",  action="store_true", help="Build trajectories")
    parser.add_argument("--train",         action="store_true", help="Train RewardNets")
    parser.add_argument("--diagnose",      action="store_true", help="Run diagnosis")
    parser.add_argument("--diagnose-player", metavar="UUID", help="Diagnose a single player by UUID")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    if not any(vars(args).values()):
        print("No step specified. Use --all or a specific step:")
        print("  --cluster | --trajectories | --train | --diagnose | --diagnose-player | --all")
    else:
        if args.all or args.cluster:
            run_cluster()
        if args.all or args.trajectories:
            run_trajectories()
        if args.all or args.train:
            run_train()
        if args.all or args.diagnose:
            run_diagnose()
        if args.diagnose_player:
            run_diagnose_player(args.diagnose_player)