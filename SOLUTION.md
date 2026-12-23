# Solution: technical details

Technical write-up of the solution. For the ranking and a short overview, see [README.md](README.md).

**In short:** a 182,844-parameter network trained with PPO in a C port of the official simulator. One head
chooses the next delivery point, the other flies the drone there. On 25 maps never used in training it
serves all six points every time, with no collisions (mean J = 0.1847).

## 1. The problem

The drone starts on a 2.5D map with box obstacles and six delivery points. Two of the points are
**mandatory**. Each point has a priority and an urgency ("tension") that grows over time. An episode lasts
at most 120 s. The agent is called every 0.1 s and returns a target `task_id` and a command
`[speed, turn, climb]`.

The episode ends early if all six points are served, the drone is destroyed, it leaves the map, or the
battery runs out. Collisions damage the drone.

Each episode is scored by `rescue_run/eval/scoring.py`:

```
feasible  (both mandatory points served, no failure):
    J = 0.40·(1 − coverage) + 0.25·T/120 + 0.15·battery_used + 0.10·distance_3d/1440 + 0.10·urgency/72000
infeasible:
    J = 1.25 + 0.75·(1 − mandatory progress)
```

The rules required that all decisions come from a trained model. The submission runs offline on
1 CPU core with 1 GB of RAM, in a zip of at most 20 MB.

## 2. Approach and reasoning

* **RL needs a lot of experience, and the official simulator is slow** (about 100 steps/s in Python).
  So I wrote a C copy of the simulator that runs 270k–450k steps/s per core. It is checked against the
  official environment **step by step, with zero difference**, every time training starts. Without that
  speed, training to a good policy would not fit on a free Kaggle CPU notebook.
* **Two decisions, two heads.** Choosing a target and flying to it are different problems. The policy
  first picks a task (one of the 6 pending points, or HOLD). The controller then outputs the command,
  *conditioned on the chosen task*.
* **Shaping only where it is safe.** A small "metres closer to the chosen task" bonus speeds up
  learning to fly. It is fed only to the controller's advantage. The task selector learns from the
  mission reward alone, so the shaping cannot bias which target gets chosen.
* **Reward close to the score.** The per-step reward subtracts the exact J cost terms: time, battery,
  distance and urgency, with the official weights. It adds rewards for serving points (more for
  mandatory and high-priority ones), with a bonus once all mandatory points are served. It gives penalties for
  hitting obstacles or running out of time, and large ones for crashing, leaving the map or running out of
  battery. A failed episode always stays much worse than a slow feasible one.
* **Curriculum.** Training starts on easy maps (60 s cap), then easy + medium (90 s), then all
  difficulties (120 s). A stage advances when the policy succeeds often enough, or after a fixed share
  of the time budget.
* **Train only on the train split.** Only the 75 public train maps are used for learning, plus augmented
  variants: mirrored maps, random start heading, and re-drawn priorities and mandatory flags. The 30
  validation maps are used only to pick the checkpoint. The 25 sample maps were never used during
  training and give the final estimate.

## 3. The network

Defined in `submission/agent.py`, class `Net`: 182,844 parameters.

![How the network makes one decision](assets/architecture.svg)

*A real decision by the submitted model, on hard sample map 6001 at t = 24 s. Head 1 is the task selector and
Head 2 is the controller. Scores are shown as softmax percentages; points are numbered 1–6 here and 0–5 in the
code.*

**Input.** The 112-value V2 observation (32 LiDAR rays, own state, time left, 6 task blocks of 11 values,
previous command). Added to it: the LiDAR from 1, 2, 4, 8 and 14 decisions ago, giving 272 values. The
LiDAR history gives the network a sense of motion. Inputs are normalized with running statistics stored
in the weights.

**Encoders.**
* LiDAR: one layer over current rays, ray history and a proximity term.
* Tasks: every task block, plus a distance feature and the drone context, goes through a shared
  two-layer encoder. The encoder is the same for all six slots, so the model is symmetric in slot order.

**Task selector.** Each pending task gets a score from its own embedding plus pooled information about
all pending tasks. A separate HOLD score is computed from the pooled information and the drone context. The
selector does not see the LiDAR; only the controller and the critics do. Tasks that are not pending are masked out. A
learnable "stick" bonus on the currently selected task reduces target switching: it starts at 4.0 and
ended at 3.85 after training.

**Controller.** An MLP over LiDAR, the chosen task's features and the drone context, with a linear skip
connection. It outputs the mean of a Gaussian over `[speed, turn, climb]`, squashed with tanh.

**Two critics.** One estimates the value of the selector's (unshaped) return, the other the value of the
controller's (shaped) return.

### How it runs in the evaluator

* The network decides once every 3 calls (0.3 s), the same rate as in training, and repeats its output
  in between.
* Decisions are deterministic: the argmax task and the mean command.
* The output is the 10-value V2 action vector (6 task preferences, HOLD, speed, turn, climb). It is
  converted to the evaluator's dictionary by the organizers' `TrainingV2ActionAdapter`, as required.
* The network can choose HOLD itself. When it chooses a point, HOLD still gets a small fallback preference
  (−0.5), which only takes effect if that point gets served between two decisions.
* Weights load from `best_weights/policy.pt` relative to `agent.py`. Torch runs on 1 thread and nothing
  is printed to stdout. A decision takes about 1 ms (p99 ~3.4 ms).

## 4. Training

Everything is in `train/train_rl.py`. It compiles the C simulator, checks it against the official one, then
repeats: collect flights, update the network, and test it on the validation maps every 10 updates.

| Component | Details |
|---|---|
| Simulator | C port of `rescue_run` physics, LiDAR, collisions, battery, damage and mission logic. Compiled with `-O3 -ffp-contract=off` so floating-point results match Python exactly. Optional OpenMP |
| Parity check | Runs the C port and the official env side by side with the same actions; training stops on any difference |
| Algorithm | PPO, clip 0.2, GAE λ = 0.95, γ = 0.995 per 0.3 s decision, 4 epochs, minibatch 2048, Adam, gradient clip 0.5 |
| Schedules | Learning rate (1e-3) and entropy bonus (0.01) decay linearly to 10% over the run |
| Batch size | Chosen automatically from a quick benchmark so that one update takes about 10 s |
| Reward scaling | Rewards divided by the running std of the discounted return, separately for each critic |
| Truncation | Hitting a curriculum time cap is treated as a truncation (bootstraps from the critic), not a failure |
| Checkpoints | `latest.pt` (resumable with `--resume`), `best.pt`, `best_weights/policy.pt`, `results.json`, `log.txt` |
| Validation | Every 10 updates; a new best on J is saved. Fast: all 30 val maps in the C simulator (~1 s). Official: the real `agent.py` in the official evaluator, in a low-priority background process. The run warns if the two disagree |

### The run behind the submitted model

The run was configured for 120 minutes on 4 CPU threads. With the competition deadline close, I stopped it after
about 23 minutes (update 116, 5.76 million decisions) and submitted the best checkpoint so far, from
**update 70**. When I stopped it, training was in the last curriculum stage, with easy, medium and hard maps
together.

**What the C port made possible.** 5.76 million decisions are about 17 million simulator steps. At the official
simulator's ~100 steps/s, that alone would take about 48 hours on one core. Here, the whole run took 23 minutes
on 4 threads, learning included. At the end of the run, collecting the flights took only 1.7 s of each 10.3 s
update: the simulator is no longer the bottleneck, the network update is.

![Learning curve of the submitted run](assets/learning_curve.svg)

| Update | Time | Training J | Feasible in training (easy / medium / hard) | Battery deaths | Validation J |
|---|---|---|---|---|---|
| 22 | 5.0 min | 0.569 | 92% / 73% / 37% | 49 | – |
| 30 | 6.7 min | 0.458 | 96% / 89% / 57% | 34 | 0.1770 |
| 40 | 8.9 min | 0.272 | 99% / 96% / 86% | 9 | 0.1777 |
| 50 | 11.0 min | – | – | – | 0.1754 |
| 55 | 12.1 min | 0.228 | 100% / 99% / 89% | 3 | – |
| **70** | – | – | – | – | **0.1737** |
| 116 (stopped) | 22.9 min | 0.206 | 100% / 99% / 95% | 2 | 0.1775 |

**The full training log is missing.** I mistakenly did not save it before the Kaggle session closed, so the table
and the curve only show the values I had copied during the run; "–" means the value was lost.

From update 30 on, all 30 validation missions are feasible at every recorded check. Training J is higher than validation J because training uses random
exploration and shuffled priorities, while validation always takes the best action. Running out of battery was
a main cause of failure early on, and it almost disappears by the end.

At the last check (update 116), validation J by difficulty was 0.180 on easy maps, 0.165 on medium and 0.188 on
hard, with all 30 missions feasible.

Because the run stopped early, the learning-rate and entropy schedules were still near their starting values.
The validation score had been nearly flat since update 30, but a full run might still improve it; I have not
tested that.

## 5. Results of the submitted model

| Evaluation | J | Feasible episodes |
|---|---|---|
| Validation, 30 maps (official evaluator) | 0.1737 | 30 / 30 |
| Sample, 25 maps, never used in training | 0.1847 | 25 / 25 |

**By difficulty, on the 25 sample maps:**

| Difficulty | Maps | Mean J | All six points served | Collisions | Mean flight time | Battery used |
|---|---|---|---|---|---|---|
| Easy | 9 | 0.1727 | 9 / 9 | 0 | 50.0 s | 66% |
| Medium | 9 | 0.1877 | 9 / 9 | 0 | 57.4 s | 71% |
| Hard | 7 | 0.1962 | 7 / 7 | 0 | 62.1 s | 73% |
| **All** | **25** | **0.1847** | **25 / 25** | **0** | **56.1 s** | **70%** |

The worst single map scores 0.217, so the average is not hiding any failures.

**Where the remaining cost comes from:**

![Score breakdown by cost term](assets/score_breakdown.svg)

Coverage costs nothing because all six points are always served. Battery is the largest remaining term
(0.1048 of 0.1847, or 57%), followed by distance (0.0393), time (0.0361) and urgency (0.0045).

**What the policy learned to do**, measured on the same 25 maps:

* **Climb first.** It reaches the 25 m altitude limit after about 10 s and spends about 80% of the flight
  there. It flies over the lower buildings and steers around those taller than the limit.

![Drone height during the 25 sample flights](assets/altitude.svg)

* **Mandatory points first.** On 23 of the 25 maps it serves both mandatory points before any optional one.
  No rule tells it to; it follows from the reward.

**Which parts matter.** I switched off parts of the trained model, without retraining, and flew the 25 sample
maps again:

| Version | Mean J | Feasible | Maps with damage |
|---|---|---|---|
| **Full model** | **0.185** | **25 / 25** | **0** |
| Without LiDAR history (current scan only) | 0.196 | 25 / 25 | 1 |
| Without the "stick" bonus | 0.290 | 23 / 25 | 0 |
| Without LiDAR (always reads "clear") | 1.111 | 12 / 25 | 17 |

The LiDAR is essential: without it, only 1 of the 7 hard maps is completed. Without the stick bonus the drone
changes target about 196 times per flight instead of 13. LiDAR history helps mainly on hard maps. A model
retrained without a part could learn to compensate, so this shows what *this* model relies on.

## 6. How to reproduce

**On Kaggle (how I trained):** import `train/rescue_run_train.ipynb` into a new notebook, turn
**Internet on** (it installs `gymnasium` and `PyYAML`), and use *Save Version → Save & Run All*. When it
finishes, `submission.zip` and the sample score are in the notebook's output.

The notebook is self-contained: it carries the organizers' simulator, configs and evaluator (unchanged), plus
`train_rl.py` and `agent.py`, so no dataset is needed. It tries 2 and 4 threads and trains with the faster
setting, builds `submission.zip` and checks the 20 MB / 200-file limits, then scores the result on the 25 sample
maps with the official evaluator.

**Evaluate the submitted agent locally** (Python 3.11 environment set up as in
[README_ORGANIZERS.md](README_ORGANIZERS.md)):

```bash
python evaluate_local.py --agent-file submission/agent.py --seed-set val
python evaluate_local.py --agent-file submission/agent.py --seed-set sample
```

`train_rl.py` can also run outside Kaggle (needs `numpy`, `torch`, `gymnasium`, `PyYAML` and **gcc**):
`python train/train_rl.py --minutes 120 --workers 4 --out runs/a`. The best weights end up in
`runs/a/best_weights/policy.pt`. The submission zip is `submission/agent.py` plus that file, stored as
`best_weights/policy.pt`.

> **Note.** The submitted model used the trainer's default settings and was stopped early (see
> [Training](#4-training)). RL training is not bit-for-bit reproducible across machines, so expect a similar
> score, not the identical one. After that run I added an optional `--polish` phase, which raises the weight on
> the J cost terms late in training. It is off by default and was not part of the submitted model. The submitted run used
> `MINUTES = 120`, no polish phase and no `--gamma` argument; check these settings in the notebook before
> training.

## 7. Challenges, limitations and possible improvements

* **The official simulator was too slow for RL.** I solved this with the C port. Its main cost is that
  any change to the official simulator must be ported too; the parity check catches it if not.
* **Battery is the biggest remaining cost.** The policy flies at about 10 m/s and cruises at the 25 m
  ceiling. The altitude input saturates above 10 m, so the network cannot tell heights
  between 10 m and the ceiling apart. The climb alone costs about 0.03 J per episode.
* **Selection noise.** The checkpoint is chosen on 30 validation maps, so validation J is slightly
  optimistic. The sample split (never used) is the fairer estimate, and it matched the leaderboard well
  (0.1847 vs 0.1791).
* **Possible improvements:** let the training run finish, or train several seeds and keep the best on validation; use the
  `--polish` phase to trade the remaining progress shaping for the true cost weights; add a better
  altitude feature (e.g. from the climb history); larger networks were not explored.