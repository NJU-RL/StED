<h1 align="center">Structured Experience Distillation for VLA Self-Improvement</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.12927"><img src="https://img.shields.io/badge/arXiv-2612.12927-b31b1b.svg" alt="arXiv:2612.12927"></a>
  <a href="https://arxiv.org/pdf/2612.12927"><img src="https://img.shields.io/badge/Paper-PDF-blue.svg" alt="Paper PDF"></a>
  <a href="https://github.com/NJU-RL/StED/stargazers"><img src="https://img.shields.io/github/stars/NJU-RL/StED" alt="GitHub stars"></a>
</p>

<p align="center">
  Yuchen Yang<sup>1</sup>, Yue Wu<sup>1</sup>, Shilin Zhang<sup>1</sup>, Wenhao Wu<sup>1</sup>, Xinyi Xie<sup>1</sup>,<br>
  Rui Wang<sup>2</sup>, Pichao Wang<sup>3</sup>, Junyan Wang<sup>4</sup>, Zhenhong Sun<sup>5</sup>, Zhi Wang<sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>Nanjing University &nbsp; <sup>2</sup>Ningbo University &nbsp; <sup>3</sup>NVIDIA<br>
  <sup>4</sup>University of Adelaide &nbsp; <sup>5</sup>Australian National University
</p>

## ⭐ Overview

![StED framework](figures/overview.png)

**StED** improves vision-language-action policies by distilling structured experience from tree search. This repository provides the **RoboTwin implementation with native Pi0.5 policies** from our [paper](https://arxiv.org/abs/2612.12927).

- **Across trajectories:** learn from diverse successful solutions discovered by search.
- **Within a state:** use action values to weight successful sibling candidates during policy distillation.

---

## 📊 Main Results

![Success rates across self-improvement rounds on RoboTwin, EB-Habitat, and EB-Navigation](figures/main_results.png)

Success rates across self-improvement rounds, with direct policy execution and optional Q-based action selection.

---

## 🎬 Real-World Demo

<p align="center">
  <a href="media/StED_video.mp4"><img src="media/StED_demo.gif" alt="StED and base Pi0.5 on a real robot" width="420"></a>
</p>

<p align="center">
  Full 33-second comparison of StED and base Pi0.5 on a real robot.<br>
  <a href="media/StED_video.mp4">▶ Original video (MP4, with audio)</a>
</p>

---

## 🚀 Usage

### Installation

```bash
git clone https://github.com/NJU-RL/StED.git
cd StED
python -m pip install -e '.[data,value]'
```

Install [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) and its assets, and set up native Pi0.5 with [LeRobot](https://github.com/huggingface/lerobot) in a separate Python 3.12 environment. Set `ROBOTWIN_ROOT`, `PI05_MODEL_DIR`, `PI05_TOKENIZER_PATH`, `ROBOTWIN_PY`, and `LEROBOT_PY` in your shell or `pi05_lerobot/env.sh`.

### 1. Search data

Set `ROBOTWIN_TRAIN_SEED` to your starting training scene seed. Start the policy service in a separate terminal, then collect search data across the 11-task suite:

```bash
bash scripts/run.sh serve-policy
```

```bash
bash scripts/run.sh search --config configs/pi05_mcts_11task_formal.yaml
```

### 2. Q-evaluator training

Set the training and validation shard paths in the configuration:

```bash
bash scripts/run.sh train-q --config configs/q_mcts_finetune.yaml
```

### 3. Policy distillation

Prepare the tree index and training plan as described in [data preparation](docs/data_preparation.md), then launch training in the Pi0.5 environment:

```bash
python scripts/run_tree_policy_pipeline.py --plan "$POLICY_PLAN"
```

### 4. Direct evaluation

Set `EVAL_SEED` to a scene seed disjoint from training and `PI05_CHECKPOINT` to the trained model directory:

```bash
SEED_OFFSET="$EVAL_SEED" MODEL_DIR="$PI05_CHECKPOINT" bash scripts/evaluate_policy.sh
```

Evaluation uses 30 scenes per task, one policy proposal per decision, and no Q reranking. For repeats, keep `SEED_OFFSET` fixed and change `INFERENCE_SEED` (default: `0`). Set `TASKS_CSV` to evaluate a subset of tasks.

---

## ✨ Acknowledgements

StED builds on [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), [LeRobot](https://github.com/huggingface/lerobot), [Pi0.5](https://github.com/Physical-Intelligence/openpi), and [Qwen](https://github.com/QwenLM). We use WebSocket utilities adapted from [StarVLA](https://github.com/starVLA/starVLA); bundled third-party notices are listed [here](THIRD_PARTY_NOTICES.md).

---

## 📝 Citation

If you find StED useful, please cite our paper:

```bibtex
@misc{yang2026sted,
  title         = {Structured Experience Distillation for VLA Self-Improvement},
  author        = {Yuchen Yang and Yue Wu and Shilin Zhang and Wenhao Wu and Xinyi Xie and Rui Wang and Pichao Wang and Junyan Wang and Zhenhong Sun and Zhi Wang},
  year          = {2026},
  eprint        = {2612.12927},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.12927}
}
```
