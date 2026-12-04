# pipeline/trajectories.py
# Builds segment-level trajectories (state -> action -> next_state)
# from matches_clustered.csv

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # BEDROCK/
DATA_DIR     = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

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

SEED_FEATURE_NAMES = [
    "overworld", "nether", "tower_1", "tower_2", "tower_3", "tower_4",
    "biome_structure", "biome_bastion", "biome_fortress",
    "type_structure", "chest_structure",
    "bastion_good_gap", "bastion_triple", "bastion_single",
    "bastion_small_single", "end_tower_caged", "end_spawn_buried",
]

# state  = seed features + which actions have fired so far (booleans)
# action = one-hot of which action fired + time delta from previous event
STATE_NAMES  = SEED_FEATURE_NAMES + [f"{a}__fired" for a in ACTION_COLS]
ACTION_NAMES = ACTION_COLS + ["time_delta_ms"]

# ── 2. Parse ──────────────────────────────────────────────────────────────────

def parse_timestamps(val) -> list[float] | list[float | int]:
    if pd.isna(val):
        return []
    # strip brackets if saved as a python list string e.g. "[704524.0, 123.0]"
    cleaned = str(val).strip().lstrip("[").rstrip("]")
    if not cleaned:
        return []
    return [float(x.strip()) for x in cleaned.split(",") if x.strip()]

def expand_actions(df: pd.DataFrame) -> pd.DataFrame:
    """Add __times, __first, __count columns if not already present."""
    df = df.copy()
    for col in ACTION_COLS:
        if col not in df.columns:
            continue
        if f"{col}__times" not in df.columns:
            parsed = df[col].apply(parse_timestamps)
            df[f"{col}__times"] = parsed
            df[f"{col}__first"] = parsed.apply(lambda x: x[0] if x else np.nan)
            df[f"{col}__count"] = parsed.apply(len)
        else:
            # __times was saved as a string in csv, reparsing it
            df[f"{col}__times"] = df[f"{col}__times"].apply(
                lambda v: parse_timestamps(v)
                if not isinstance(v, list)
                else v
            )
    return df

# ── 3. Trajectory builder ─────────────────────────────────────────────────────

def build_trajectories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Markov decision process

    Explodes each run into (state, action, next_state, time_delta) tuples.

    state  = seed features + which actions have fired so far (float32 array)
    action = one-hot of which action fired + time_delta_ms  (float32 array)
    next_state = state after this action fires
    """
    df = expand_actions(df)

    # filling NaNs in seed features with median before building state vectors
    for col in SEED_FEATURE_NAMES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    records = []

    for _, run in df.iterrows():
        # collecting (action_name, timestamp) sorted by time
        events = []
        for col in ACTION_COLS:
            times_col = f"{col}__times"
            if times_col not in run.index:
                continue
            times = run[times_col]
            if not isinstance(times, list):
                times = parse_timestamps(times)
            for t in times:
                events.append((col, t))

        events.sort(key=lambda x: x[1])

        if not events:
            continue

        seed_state = np.array(
            [float(run.get(f) or 0.0) for f in SEED_FEATURE_NAMES],
            dtype=np.float32,
        )

        fired = np.zeros(len(ACTION_COLS), dtype=np.float32)
        prev_time = 0.0

        for action_name, timestamp in events:
            action_idx = ACTION_COLS.index(action_name)

            # state = seed + what has fired BEFORE this action
            state = np.concatenate([seed_state, fired.copy()])

            # action = one-hot + time delta
            action_vec = np.zeros(len(ACTION_COLS) + 1, dtype=np.float32)
            action_vec[action_idx]  = 1.0
            action_vec[-1] = timestamp - prev_time

            # update fired for next state
            fired[action_idx] = 1.0
            next_state = np.concatenate([seed_state, fired.copy()])

            records.append({
                "match_id": run["match_id"],
                "cluster": int(run["cluster"]),
                "group": int(run["group"]),
                "action_name": action_name,
                "timestamp": timestamp,
                "time_delta": timestamp - prev_time,
                "state": state,
                "action": action_vec,
                "next_state": next_state,
            })

            prev_time = timestamp

    return pd.DataFrame(records)

# ── 4. Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = pd.read_csv(DATA_DIR / "matches_clustered.csv")
    trajectories = build_trajectories(df)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    trajectories.to_pickle(DATA_DIR / "trajectories.pkl")

    print(f"Total transitions: {len(trajectories)}")
    print(f"    State dim:  {len(STATE_NAMES)}")
    print(f"    Action dim: {len(ACTION_NAMES)}")
    print(f"    phi dim:    {len(STATE_NAMES) + len(ACTION_NAMES)}")
    print("\nPer cluster:")
    for cid in sorted(trajectories["cluster"].unique()):
        sub = trajectories[trajectories["cluster"] == cid]
        print(f"  cluster {cid}: {len(sub)} transitions "
              f"({sub['match_id'].nunique()} runs)")