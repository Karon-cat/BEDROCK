# B.E.D.R.O.C.K. Development Roadmap

## [x] Phase 1: Data Collection
Using Speedrun.com API / manual CSV collection

- [x] Collect match data (seed info, event timestamps, group labels)
- [x] Parse and clean into `matches.csv`

---

## [x] Phase 2: Clustering by Seed Type

- [x] Encode categorical seed features (overworld, nether, biome, structure types)
- [x] Parse action timestamps from comma-separated strings into `__first` and `__count`
- [x] Cluster runs by seed features only (KMeans, best k by silhouette score)
- [x] Validate cluster quality (both clusters ~50/50 expert/non-expert, split by nether type)
- [x] Save `matches_clustered.csv`, `kmeans.pkl`, `cluster_scaler.pkl`

---

## [x] Phase 3A: Trajectory Builder

- [x] Explode each run into `(state → action → next_state)` transitions
- [x] State = seed features + which actions have fired so far (boolean)
- [x] Action = one-hot of which action just fired (no time delta — circular)
- [x] Save to `trajectories.pkl`

---

## [x] Phase 3B: Comparison Engine

- [x] Split runs per cluster into expert (fastest 25%) and non-expert (slowest 25%)
- [x] Build phi vectors `(state + action)` for each group
- [x] Train `RewardNet` per cluster (binary contrastive: expert=1, non-expert=0)
  - [x] Early stopping (patience=20)
  - [x] Best model checkpointing
- [x] Save RewardNet weights, scaler, feature names per cluster
- [x] Export to ONNX for runtime

---

## [x] Phase 4: Diagnosis

- [x] Sanity check — expert reward mean > non-expert reward mean
- [x] Feature importance via bootstrap gradient (200 iterations, 95% CI)
  - [x] Features where CI doesn't cross zero = statistically confident signal
- [x] Gap analysis — `opportunity = |delta × gradient|`
  - [x] Identifies which actions/states have the highest leverage for improvement
- [x] Save `cluster_X_importance.csv` and `cluster_X_gaps.csv`

---

## [x] Phase 5: Interface

- [x] Plot `importance.csv` per cluster
  - [x] Bar chart with 95% CI error bars
  - [x] Highlight features where CI doesn't cross zero
- [x] Plot `gaps.csv` per cluster
  - [x] Bar chart sorted by opportunity score
  - [x] Show expert mean vs non-expert mean side by side
- [x] Save plots to `artifacts/`
- *Deferred — after Vision pipeline shows overlay*
---

## [ ] Phase 6: Vision Engine
*Deferred — requires custom computer vision pipeline*

---

## [ ] Phase 7: Live Overlay
*Deferred — depends on Vision Engine output*

---

## [ ] Phase 8: Optimization & Expansion

- [ ] Expand non-expert pool as personal runs accumulate
- [ ] Retrain RewardNets as data grows
- [ ] Evaluate alternative clustering (more seed features, larger k)