# Policy data preparation

Policy distillation combines complete successful trajectories (anchors) with
shared-state candidate groups (tree nodes). Keep training/validation scene
assignments consistent across data sources and rounds.

## Inputs

The index builder consumes:

- Completed collection runs from `scripts/run_mcts_pool.py`, including
  `plan.json`, `state.json`, `jobs.json`, dense successful segments, and tree data.
  Use the same collection configuration and explicit scene seeds for each run.
- A LeRobot anchor dataset and its JSON manifest. The manifest lives under the
  dataset's `meta/` directory and contains an `episodes` list. Each entry records
  `task`, `logical_seed`, `actual_seed`, and `episode_index` (or
  `merged_episode_index`) so anchors can be matched to search scenes.
  `pi05_lerobot/scripts/stitch_episodes.py` stitches worker segment outputs into
  complete trajectories; retain the scene provenance when merging datasets.
- A baseline-plan JSON containing `initial_checkpoint`, pointing to the same
  native Pi0.5 checkpoint used to collect the data.

For indexed collection, the pool starts its own policy servers:

```bash
python scripts/run_mcts_pool.py \
  --gpus "$GPUS" --seed-start "$TRAIN_SEED_START" --seed-end "$TRAIN_SEED_END" \
  --policy-checkpoint "$PI05_MODEL_DIR" --tokenizer-path "$PI05_TOKENIZER_PATH" \
  --policy-python "$LEROBOT_PY" --search-python "$ROBOTWIN_PY" \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --run-dir "$COLLECTION_RUN" --output-root "$SEARCH_OUTPUT"
```

Choose your own GPU allocation and scene range. Keep collection runs and their
outputs under `SOURCE_ROOT`. `TRAIN_SEED_END` is inclusive.

## Build the index

```bash
python scripts/build_tree_policy_index.py \
  --source-root "$SOURCE_ROOT" --run-dir "$COLLECTION_RUN" \
  --baseline-plan "$BASELINE_PLAN" --anchor-manifest "$ANCHOR_MANIFEST" \
  --initial-checkpoint "$PI05_MODEL_DIR" --output "$INDEX_ROOT"
```

Repeat `--run-dir` to include additional compatible collection runs. The index
records scene splits, source fingerprints, and per-task normalization statistics.

## Create a plan and train

Run plan creation with the Pi0.5 Python environment so the plan records the
correct interpreter:

```bash
"$LEROBOT_PY" scripts/make_robotwin_training_plan.py \
  --index-root "$INDEX_ROOT" --tokenizer-path "$PI05_TOKENIZER_PATH" \
  --gpus "$GPUS" --output-plan "$POLICY_PLAN" --output "$POLICY_OUTPUT"

python scripts/run_tree_policy_pipeline.py --plan "$POLICY_PLAN"
```

The default plan uses 10,000 updates and a global batch of 32, split evenly
between anchors and tree nodes. Override `--steps` and `--global-batch` when
creating the plan. Pass `--resume-from` to the launcher to resume a checkpoint.
