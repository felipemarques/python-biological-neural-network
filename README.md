# Biological-Inspired Neural Agents

This repository collects a few reinforcement-learning experiments for locomotion and control:

- `ga_bipede.py`: a from-scratch genetic algorithm that evolves a multi-layer perceptron to solve `BipedalWalker-v3`.
- `ppo_bipede.py`: a reward-shaped PPO trainer built on top of Stable-Baselines3.
- `dqn_cartpole.py`: a pedagogical Deep Q-Network for the classic `CartPole-v1`.

Pretrained artifacts such as `bipede_elite.pth`, `cartpole_dqn_modelo.pth`, and `cartpole_dqn_resultados.json` are included for quick inspection.

## Repository Layout

- `ga_bipede.py` — CUDA-only GA trainer with optional matplotlib visualization and ghost replays.
- `ppo_bipede.py` — PPO + custom shaping wrapper; resumes automatically from `models/ppo_bipede.zip`.
- `dqn_cartpole.py` — high-exploration DQN baseline for CartPole that logs rewards to JSON.
- `models/` — default output directory for PPO checkpoints and logs.
- `requirements.txt` — Python dependencies (PyTorch + Gymnasium + Stable-Baselines3).
- `bipede_elite.pth`, `cartpole_dqn_modelo.pth`, `cartpole_dqn_resultados.json` — example weights/metrics produced by the scripts.

## Setup

1. **Create and activate a virtualenv (recommended)**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. **Install dependencies**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **GPU note**
   - `ga_bipede.py` asserts that CUDA is available and will abort otherwise.
   - `ppo_bipede.py` uses `torch.cuda.is_available()` when `--device auto`; force CPU with `--device cpu` if needed.

Gym’s Box2D environments require the system Box2D library; if import errors mention Box2D or `swig`, reinstall `gymnasium[box2d]`.

## Usage

### Genetic Algorithm — `ga_bipede.py`

Train or continue evolving a population of Bipedal Walker agents:

```bash
python ga_bipede.py
```

Key behaviour:

- Uses a shared Gym environment with `render_mode="human"` by default; set `render_mode = None` near the top of the script to disable the viewer.
- Saves the top `ELITE_SIZE` policies every generation to `bipede_elite.pth`. Restarting the script will seed the next population from this elite file.
- Hyperparameters such as `POPULATION_SIZE`, mutation rate/strength, stagnation penalties, and reward shaping constants are defined near the top of the file—edit them directly.
- Optional matplotlib “ghost” playback (`show_with_ghosts`) is available when `matplotlib` is installed; set `render_mode` to `None` for headless training and enable the visualization block around generation checkpoints if you want animated comparisons.

Artifacts:

- Checkpoint: `bipede_elite.pth` (list of `state_dict`s for the top performers).
- Console output reports per-generation best and average fitness. Consider redirecting logs to a file for long runs: `python ga_bipede.py | tee logs/ga.log`.

### PPO With Reward Shaping — `ppo_bipede.py`

This script wraps `BipedalWalker-v3` to add forward-motion, posture, step-pattern, sliding, and knee-usage shaping before feeding rewards to SB3’s PPO.

```bash
python ppo_bipede.py \
  --timesteps 500000 \
  --outdir models \
  --logdir runs/ppo_bipede \
  --learning_rate 3e-4 \
  --clip_range 0.1 \
  --device cuda
```

Highlights:

- `--outdir` (default `models`) stores `ppo_bipede.zip`. If the file exists it is loaded, the environment binding is refreshed, and training resumes from the last weights.
- `--device` accepts `auto`, `cpu`, or `cuda`. Use `auto` to pick CUDA when available, CPU otherwise.
- Pass shaping overrides such as `--w_fwd`, `--w_upright`, `--stagnation_penalty`, etc., to quickly test different reward mixes without editing code.
- Enable Stable-Baselines3 TensorBoard logging by supplying `--logdir` and run `tensorboard --logdir runs/ppo_bipede` to monitor training curves.
- To watch the trained agent live, rerun with `--visual True` (Gym will open a viewer) or load the saved zip in a separate evaluation script.

Artifacts:

- Checkpoint: `models/ppo_bipede.zip`
- Optional TensorBoard logs under `--logdir`

### Deep Q-Network — `dqn_cartpole.py`

Launch the high-exploration CartPole agent:

```bash
python dqn_cartpole.py
```

Details:

- The environment is created with `render_mode="human"` so a window pops up. For headless training change the line near the top to `render_mode=None`.
- Hyperparameters (`BATCH_SIZE`, `EPS_*`, `LR`, etc.) are defined globally for easy tweaking.
- The training loop stops early once the moving average reward (last 100 episodes) exceeds 475.

Artifacts:

- Model weights in `cartpole_dqn_modelo.pth`.
- Episode reward trace in `cartpole_dqn_resultados.json`.

## Tips & Troubleshooting

- **Video/Display issues**: On servers without a display, set all `render_mode` arguments to `None` or use virtual frame buffers (e.g., `xvfb-run`).
- **CUDA errors**: Ensure you installed the GPU-enabled PyTorch wheel (`pip install torch --index-url https://download.pytorch.org/whl/cu121` for CUDA 12.1) and that `nvidia-smi` sees your GPU before running `ga_bipede.py`.
- **Box2D import failures**: Reinstall Gym with extras (`pip install --upgrade --force-reinstall "gymnasium[box2d]"`) and make sure `swig` is available in your system package manager.
- **Resuming PPO**: Delete `models/ppo_bipede.zip` if you want to start from scratch; otherwise the script continues training from the previous checkpoint with any new hyperparameters you pass.
- **Capturing logs**: Use `tee` or custom logging to track GA fitness history and PPO stats during long experiments.

With the dependencies installed and a CUDA-capable GPU, you can iterate quickly between evolutionary strategies, on-policy PPO, and value-based DQN baselines for locomotion/control research.
