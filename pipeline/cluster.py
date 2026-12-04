# pipeline/cluster.py
# Loads matches.csv, encodes, clusters, saves matches_clustered.csv

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import joblib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # BEDROCK/
DATA_DIR     = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

np.random.seed(42)

# ── 1. Constants ──────────────────────────────────────────────────────────────

ACTION_COLS = [
    'kill or be killed by something', 'blind travel', 'Cover Me with Diamonds',
    'find fortress', 'Enter the Nether dimension', 'reset world', 'mine stone',
    'obtain blaze rod', 'dragon death', 'find bastion',
    'Consume anything that can be consumed', 'enter the end', 'deflect arrow',
    'have dragon breath', 'get wither skull', 'Have a block of obsidian',
    'sleep in bed', 'loot chest in bastion', 'distract piglin',
    'Die after setting a spawnpoint', 'Have an iron pickaxe',
    'enter the nether', 'have a lava bucket', 'mine diamond', 'have iron armor',
    'kill a mob', 'die', 'shoot a mob with a bow', 'have crying obsidian',
    'shoot a crossbow', 'Enter the End', 'Have an iron ingot',
    'Visit all of the 5 biomes', 'Have a crafting table', 'Enter a stronghold',
    'Kill a ghast by deflecting a ghast fireball', 'Have a stone pickaxe',
    'Trade with a villager',
]

SEED_FEATURES = [
    "overworld", "nether", "tower_1", "tower_2", "tower_3", "tower_4",
    "biome_structure", "biome_bastion", "biome_fortress",
    "type_structure", "chest_structure",
    "bastion_good_gap", "bastion_triple", "bastion_single",
    "bastion_small_single", "end_tower_caged", "end_spawn_buried",
]

NON_NUMERIC = ["winner", "winner_vod", "match_id"]

# ── 2. Encoding maps ──────────────────────────────────────────────────────────

GROUP_MAP = {"non_expert": 0, "expert": 1}
OVERWORLD_MAP = {
    "BURIED_TREASURE": 0, "SHIPWRECK": 1, "VILLAGE": 2,
    "RUINED_PORTAL": 3, "DESERT_TEMPLE": 4,
}
NETHER_MAP = {"BRIDGE": 0, "STABLES": 1, "TREASURE": 2, "HOUSING": 3}
BIOME_STRUCTURE_MAP = {
    "plains": 0, "deep_ocean": 1, "desert": 2, "forest": 3,
    "deep_lukewarm_ocean": 4, "deep_cold_ocean": 5, "savanna": 6,
    "beach": 7, "ocean": 8, "river": 9, "cold_ocean": 10,
    "lukewarm_ocean": 11, "snowy_tundra": 12, "birch_forest": 13,
}
BIOME_BASTION_MAP = {
    "nether_wastes": 0, "crimson_forest": 1, "soul_sand_valley": 2,
    "warped_forest": 3, "basalt_deltas": 4,
}
BIOME_FORTRESS_MAP = {
    "nether_wastes": 0, "soul_sand_valley": 1, "warped_forest": 2,
    "crimson_forest": 3, "basalt_deltas": 4,
}
TYPE_STRUCTURE_MAP = {
    "lava": 0, "completable": 1, "upsidedown": 2,
    "normal": 3, "full": 4, "sideways": 5,
}
CHEST_STRUCTURE_MAP = {
    "carrot": 0, "diamond": 1, "egap": 2,
    "obsidian": 3, "golden_carrot": 4, "looting_sword": 5,
}
END_TOWER_CAGED_MAP = {
    "front": 0, "front_center": 1, "back": 2, "back_center": 3,
}

# ── 3. Encode ─────────────────────────────────────────────────────────────────

def encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()

    df["group"]           = df["group"].map(GROUP_MAP)
    df["overworld"]       = df["overworld"].map(OVERWORLD_MAP)
    df["nether"]          = df["nether"].map(NETHER_MAP)
    df["biome_structure"] = df["biome_structure"].map(BIOME_STRUCTURE_MAP)
    df["biome_bastion"]   = df["biome_bastion"].map(BIOME_BASTION_MAP)
    df["biome_fortress"]  = df["biome_fortress"].map(BIOME_FORTRESS_MAP)
    df["type_structure"]  = df["type_structure"].map(TYPE_STRUCTURE_MAP)
    df["chest_structure"] = df["chest_structure"].map(CHEST_STRUCTURE_MAP)
    df["end_tower_caged"] = df["end_tower_caged"].map(END_TOWER_CAGED_MAP)
    df["end_spawn_buried"] = df["end_spawn_buried"].astype(int)

    return df

# ── 4. Parse action timestamps ────────────────────────────────────────────────

def parse_timestamps(val):
    if pd.isna(val):
        return []
    return [float(x.strip()) for x in str(val).split(",") if x.strip()]

def expand_actions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ACTION_COLS:
        if col not in df.columns:
            continue
        parsed = df[col].apply(parse_timestamps)
        df[f"{col}__times"] = parsed
        df[f"{col}__first"] = parsed.apply(lambda x: x[0] if x else np.nan)
        df[f"{col}__count"] = parsed.apply(len)
    return df

# ── 5. Cluster ────────────────────────────────────────────────────────────────

def cluster(df: pd.DataFrame) -> tuple[pd.DataFrame, KMeans, StandardScaler]:
    features = [
        c for c in SEED_FEATURES
        if c in df.columns and c not in NON_NUMERIC
    ]

    # sanity check
    non_numeric = (
        df[features]
        .select_dtypes(exclude=[np.number])
        .columns.tolist()
    )
    if non_numeric:
        raise ValueError(f"Still non-numeric columns: {non_numeric}")

    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(df[features])

    scaler = StandardScaler()
    X = scaler.fit_transform(imputed)

    results = []
    for k in range(2, 42):
        km     = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        sil    = silhouette_score(X, labels)
        db     = davies_bouldin_score(X, labels)
        results.append({
            "k": k, "silhouette": sil,
            "davies_bouldin": db, "inertia": km.inertia_,
        })
        print(
            f"k={k:2d} | Silhouette: {sil:.3f} | "
            f"DB: {db:.3f} | Inertia: {km.inertia_:,.0f}"
        )

    best_k = max(results, key=lambda x: x["silhouette"])["k"]
    print(f"\n Best k: {best_k}")

    km_final      = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df            = df.copy()
    df["cluster"] = km_final.fit_predict(X)

    print("\nCluster distribution:")
    print(df["cluster"].value_counts().sort_index())

    return df, km_final, scaler

# ── 6. Save ───────────────────────────────────────────────────────────────────

def save(
    df: pd.DataFrame,
    km: KMeans,
    scaler: StandardScaler,
    out_dir: Path = ARTIFACTS_DIR,
):
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv((DATA_DIR / "matches_clustered.csv"), index=False)
    joblib.dump(km,     f"{out_dir}/kmeans.pkl")
    joblib.dump(scaler, f"{out_dir}/cluster_scaler.pkl")
    print(" Saved matches_clustered.csv, kmeans.pkl, cluster_scaler.pkl")

# ── 7. Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "matches.csv")
    df = encode(df)
    df = expand_actions(df)
    df, km, scaler = cluster(df)
    save(df, km, scaler)