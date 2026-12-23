# HAICK26 Drone Rescue Run participant starter

Train a learned policy that chooses a pending rescue task (or HOLD) and directly
controls drone speed, turn, and climb. Hand-coded heuristics and hybrid policies
are prohibited. The starter includes the environment, interface adapter, and
submission entry-point template; it does not prescribe a learning algorithm,
framework, or model format.

## Setup

Use Python 3.11, matching the evaluation image:

```bash
python3.11 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
```

The evaluation image includes CPU-only PyTorch 2.14.1, NumPy 2.2.6,
Gymnasium 1.4.0, PyYAML 6.0.2, and Stable-Baselines3 2.9.2. Use only packages
available in that image at evaluation time. The container has no network and
cannot install packages; evaluation runs on CPU, one core, and 1 GB RAM.

## Gymnasium training API V2

```python
from rescue_run.env.gym_training_v2 import DroneRescueTrainingV2Env

env = DroneRescueTrainingV2Env(split="train")
observation, info = env.reset(seed=123)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

The observation is 112 `float32` values. The action is 10 `float32` values:
slots `0..5` select among six stable task IDs, slot `6` chooses HOLD, and
slots `7..9` issue normalized speed, turn, and climb commands. The environment
masks unavailable tasks. Gymnasium uses the five-return `step()` API.

Physics and mission settings come from `configs/public_eval.yaml`; training
reward settings come from `configs/training_reward_v2.yaml`. Ordinary
collisions apply damage and continue the episode. Damage affects handling;
destruction occurs at body damage `>= 1.0` or mean regional damage `>= 0.85`.
Tasks are pending from mission start; activation time delays tension growth.
The recovery supervisor is off by default.

Run the API smoke check:

```bash
python scripts/smoke_test_gym_training_v2.py
```

Train with `split="train"`; use `split="val"` for public checkpoint selection.
Train/validation maps are defined in `configs/splits.yaml`; additional public
sample maps are in `configs/sample_seeds.json`. The organizer's live evaluation
seeds are host-only and are not included in this starter.

## Training and local evaluation

Choose any learning approach compatible with the V2 observation and action
spaces. Implement `Agent.load_policy()` in `agent.py` to load your trained
model and return a callable mapping one V2 observation vector to one action
vector. `TrainingV2ActionAdapter` converts between those vectors and the
structured submission protocol; it does not choose targets or steer.

Evaluate your agent on public maps:

```bash
python evaluate_local.py --seed-set sample
python evaluate_local.py --seed-set val
```

Checkpoint selection on `val` is public validation. Final standings use the
organizer's separate private seeds and Docker run. `evaluate_local.py` reports
per-map feasibility and `J`, plus mean and standard deviation of `J`, completion
count, and feasibility rate.

## Submission ZIP

Put `agent.py` at the ZIP root. You may put trained weights and their supporting
files in a folder such as `best_weights/`, alongside any helper modules. Do not
wrap the whole submission in another directory. In `agent.py`, resolve model
paths relative to `Path(__file__).resolve().parent` so the loader finds files
inside the extracted submission directory.

```text
submission.zip
├── agent.py
├── best_weights/
│   ├── model.bin
│   └── config.json
└── helpers.py              # optional
```

Each `act(observation)` call must return a direct-control dictionary with a
currently pending `task_id` or `None` for HOLD, plus `[speed, turn, climb]`
values in `[-1, 1]`. The learned policy must own target selection and steering.
`Agent(config)` must load/run its model on CPU.

Only packages already in `rescue-run-participant:py311-control-v2` are
available during evaluation. Network access and package installation are
unavailable. Do not rely on GPU or files outside the ZIP.

## Public and final evaluation

After ingestion, the organizer evaluates each accepted submission on a
host-only public live seed set. The public board shows the team's retained
personal best. Lower mean `J` ranks better; equal
means are resolved by higher feasibility, more completed executions, then
team ID for stable unique ranks. Equal personal-best means prefer more
completed executions, then higher feasibility. Failed executions are tracked
separately from completed episodes with a valid poor score; a submission with
no completed executions cannot replace the retained best.

At closure, the organizer freezes each team's selected public-best ZIP and
runs it on 24 private seeds. Those private scores determine the final board.
The ingestion validator checks ZIP structure and `agent.py`; it cannot prove a
policy is learned, so the learned-only rule also requires organizer compliance
review. Do not include private seeds or organizer daemon files in this repo.
