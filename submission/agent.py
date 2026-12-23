"""HAICK26 Rescue Run submission: PPO-trained policy, PyTorch CPU inference.

The network alone chooses the task (or HOLD) and the speed/turn/climb command.
There is no scripted selector or controller: TrainingV2ActionAdapter only converts
between the evaluator's dictionaries and the policy's vectors.

The model is defined here and imported by train/train_rl.py (single source of truth).
Nothing in this module writes to stdout.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from rescue_run.env.training_v2_adapter import TrainingV2ActionAdapter

OBS_DIM = 112                      # one Gymnasium V2 observation
N_RAYS, N_TASKS, TASK_DIM = 32, 6, 11
TASK0 = N_RAYS + 10 + 1            # first task block (after LiDAR, own state, time left)
CMD0 = TASK0 + N_TASKS * TASK_DIM  # previous command
HOLD = N_TASKS                     # choice index 6
OFFSETS = (1, 2, 4, 8, 14)         # past decisions whose LiDAR is stacked onto the current one
FEAT_DIM = OBS_DIM + N_RAYS * len(OFFSETS)
F_PENDING, F_SELECTED = 6, 7       # columns inside a task block


class Net(nn.Module):
    """Shared encoders, task selector (6 + HOLD), controller conditioned on the chosen task, two critics."""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        h, e, lid = hidden, max(32, hidden // 2), max(48, hidden * 3 // 4)
        self.register_buffer("obs_mean", torch.zeros(FEAT_DIM))
        self.register_buffer("obs_std", torch.ones(FEAT_DIM))
        self.lidar = nn.Linear(N_RAYS + N_RAYS * len(OFFSETS) + N_RAYS, lid)
        ctx = 14  # own(10) + time left(1) + previous command(3)
        self.task1 = nn.Linear(TASK_DIM + 1 + ctx, e)
        self.task2 = nn.Linear(e, e)
        self.sel1 = nn.Linear(3 * e, e)
        self.sel2 = nn.Linear(e, 1)
        self.hold1 = nn.Linear(2 * e + ctx, e)
        self.hold2 = nn.Linear(e, 1)
        # Learnable persistence of the previously selected task (initial value only, trained like any weight).
        self.stick = nn.Parameter(torch.tensor(4.0))
        chosen = TASK_DIM + 2  # task block + distance feature + "is HOLD"
        self.ctrl1 = nn.Linear(lid + N_RAYS + chosen + ctx, h)
        self.ctrl2 = nn.Linear(h, h)
        self.ctrl3 = nn.Linear(h, 3)
        self.ctrl_skip = nn.Linear(chosen + ctx + N_RAYS, 3, bias=False)
        self.log_std = nn.Parameter(torch.full((3,), -0.5))
        self.vt = nn.Sequential(nn.Linear(lid + ctx + 2 * e, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        self.vc = nn.Sequential(nn.Linear(lid + chosen + ctx + 2 * e, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                                nn.Linear(h, 1))
        for layer in (self.sel2, self.hold2, self.ctrl3, self.ctrl_skip):
            nn.init.orthogonal_(layer.weight, 0.05)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.hold2.bias.fill_(-3.0)
            self.ctrl3.bias[0] = 0.3

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        xn = ((x - self.obs_mean) / self.obs_std).clamp(-5.0, 5.0)
        prox = (1.0 - x[:, :N_RAYS]).square()
        lid = torch.nn.functional.silu(self.lidar(torch.cat([xn[:, :N_RAYS], xn[:, OBS_DIM:], prox], 1)))
        ctx = torch.cat([xn[:, N_RAYS:TASK0], xn[:, CMD0:OBS_DIM]], 1)
        raw = x[:, TASK0:CMD0].reshape(-1, N_TASKS, TASK_DIM)
        norm = xn[:, TASK0:CMD0].reshape(-1, N_TASKS, TASK_DIM)
        tasks = torch.cat([norm, (raw[:, :, 2:3] * 2.5).clamp(max=1.0)], 2)  # extra: distance / 100 m
        emb = torch.nn.functional.silu(self.task1(torch.cat([tasks, ctx[:, None].expand(-1, N_TASKS, -1)], 2)))
        emb = torch.nn.functional.silu(self.task2(emb))
        pending = raw[:, :, F_PENDING] > 0.5
        masked = emb * pending[:, :, None]
        pool = torch.cat([masked.sum(1) / 3.0, masked.amax(1)], 1)
        return {"lid": lid, "prox": prox, "ctx": ctx, "tasks": tasks, "emb": emb, "pool": pool,
                "pending": pending, "selected": raw[:, :, F_SELECTED]}

    def logits(self, z: dict[str, torch.Tensor]) -> torch.Tensor:
        """Seven task logits; tasks that are not pending are masked, HOLD never is."""
        pooled = z["pool"][:, None].expand(-1, N_TASKS, -1)
        score = self.sel2(torch.nn.functional.silu(self.sel1(torch.cat([z["emb"], pooled], 2))))[:, :, 0]
        score = score + self.stick * z["selected"]
        hold = self.hold2(torch.nn.functional.silu(self.hold1(torch.cat([z["pool"], z["ctx"]], 1))))
        score = score.masked_fill(~z["pending"], -1e9)
        return torch.cat([score, hold], 1)

    def chosen(self, z: dict[str, torch.Tensor], choice: torch.Tensor) -> torch.Tensor:
        """Features of the chosen task (zeros plus a flag for HOLD)."""
        is_hold = (choice == HOLD)[:, None]
        idx = choice.clamp(max=N_TASKS - 1)[:, None, None].expand(-1, 1, z["tasks"].shape[2])
        block = z["tasks"].gather(1, idx)[:, 0]
        return torch.cat([torch.where(is_hold, 0.0, block), is_hold.float()], 1)

    def command_mean(self, z: dict[str, torch.Tensor], task: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.ctrl1(torch.cat([z["lid"], z["prox"], task, z["ctx"]], 1)))
        h = torch.nn.functional.silu(self.ctrl2(h))
        out = self.ctrl3(h) + self.ctrl_skip(torch.cat([task, z["ctx"], z["prox"]], 1))
        return 3.0 * torch.tanh(out / 3.0)  # pre-squash mean; command = tanh(mean)

    def value_task(self, z: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.vt(torch.cat([z["lid"], z["ctx"], z["pool"]], 1))[:, 0]

    def value_ctrl(self, z: dict[str, torch.Tensor], task: torch.Tensor) -> torch.Tensor:
        return self.vc(torch.cat([z["lid"], task, z["ctx"], z["pool"]], 1))[:, 0]


class VectorPolicy:
    """Deterministic policy: one 112-value observation -> 10-value V2 action vector.

    Training decides once every `repeat` environment steps, so inference does the same
    and holds the network's output in between.
    """

    def __init__(self, path: Path) -> None:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(data["offsets"]) != OFFSETS:
            raise ValueError("weights were trained with a different LiDAR stack")
        self.repeat = int(data["repeat"])
        self.net = Net(int(data["hidden"]))
        self.net.load_state_dict(data["model"])
        self.net.eval()
        self.history: deque = deque(maxlen=OFFSETS[-1])
        self.reset()

    def reset(self) -> None:
        self.history.clear()
        self.calls = 0
        self.action = np.full(N_TASKS + 1 + 3, -1.0, dtype=np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.calls % self.repeat == 0:
            obs = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
            feat = np.ones(FEAT_DIM, dtype=np.float32)  # missing history reads as "clear"
            feat[:OBS_DIM] = obs
            for k, off in enumerate(OFFSETS):
                if off <= len(self.history):
                    start = OBS_DIM + k * N_RAYS
                    feat[start:start + N_RAYS] = self.history[-off]
            self.history.append(obs[:N_RAYS].copy())
            with torch.inference_mode():
                z = self.net.encode(torch.from_numpy(feat)[None])
                choice = self.net.logits(z).argmax(1)
                command = torch.tanh(self.net.command_mean(z, self.net.chosen(z, choice)))[0].numpy()
            action = np.full(N_TASKS + 1 + 3, -1.0, dtype=np.float32)
            action[HOLD] = -0.5  # wins only if the chosen task stops being pending before the next decision
            action[int(choice[0])] = 1.0
            action[N_TASKS + 1:] = command
            self.action = action
        self.calls += 1
        return self.action


class Agent:
    WEIGHTS_DIR = Path(__file__).resolve().parent / "best_weights"

    def __init__(self, config: dict[str, Any]) -> None:
        torch.set_num_threads(1)
        self.policy = self.load_policy(config)
        self.adapter = TrainingV2ActionAdapter(self.policy, config)

    def load_policy(self, config: dict[str, Any]):
        return VectorPolicy(Path(self.WEIGHTS_DIR) / "policy.pt")

    def reset(self) -> None:
        self.adapter.reset()
        self.policy.reset()

    def act(self, observation: dict[str, Any]) -> dict[str, Any]:
        return self.adapter.act(observation)
