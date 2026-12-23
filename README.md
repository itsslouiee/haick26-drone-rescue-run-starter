# HAICK26: Rescue Run Autonomous First-Aid Delivery Challenge

In this challenge, a drone has to deliver first aid to six points on a map full of buildings, with limited time
and battery. This repository contains my solution: a neural network trained with reinforcement learning (PPO)
that chooses where to go and how to fly there.
![The trained drone serving all six points on a map it never saw](assets/flight.gif)

*The submitted model on a hard map it never trained on, played 5x faster. Orange points are mandatory. The panel
shows the network's decisions live.*

## Results

| On 25 maps never used in training | |
|---|---|
| Missions completed | **25 / 25** |
| Delivery points served | **150 / 150** |
| Collisions | **0** |
| Mean score J (lower is better) | **0.1847** |

J combines missed points, response time, battery, distance and urgency. A failed mission scores at least 1.25.

## How it works

![Workflow of the solution](assets/workflow.svg)

1. **A fast simulator.** The official one runs about 100 steps/s, too slow for reinforcement learning. I ported
   it to C: 270k–450k steps/s per core, checked step by step against the original with zero difference.
2. **Learning by trial and error.** The network trains with PPO on a free Kaggle CPU notebook, from easy maps
   to hard ones.
3. **One network, two decisions.** One part chooses which point to visit next. The other sets speed, turn and
   climb to get there.

No flight or target-selection rules were written by hand.

**What it learned on its own:** it climbs to the 25 m limit, flies over low buildings and steers around the tall
ones. It served both mandatory points first on 23 of the 25 maps.

The design choices, network, training details and limitations are in **[SOLUTION.md](SOLUTION.md)**.

## Final ranking

![Final private leaderboard of the Rescue Run challenge](assets/final-leaderboard.png)

| Leaderboard | Rank | Raw score (J, lower is better) | Normalized (0–100) |
|---|---|---|---|
| Public (during the competition) | 8th | 0.1848 | 90.76 |
| **Final (private seeds)** | **6th / 11** | **0.1791** | **91.04** |

## Try it

With Python 3.11, from the root of the repository:

```bash
python3.11 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -e .
python evaluate_local.py --agent-file submission/agent.py --seed-set sample
```

Expected output: `Mean J: 0.1847` and `Feasibility rate: 100.0%`. To train your own model, see
[How to reproduce](SOLUTION.md#5-how-to-reproduce).

## Repository layout

| Path | What it is |
|---|---|
| `submission/` | Exactly what I submitted: `agent.py` and `best_weights/policy.pt` |
| `train/train_rl.py` | The training code (PPO, C simulator port, curriculum, validation) |
| `train/rescue_run_train.ipynb` | The self-contained Kaggle notebook used to train and package the model |
| `SOLUTION.md` | Technical explanation of the solution |
| `README_ORGANIZERS.md` | The organizers' original starter-kit README (setup, API, rules) |
| `rescue_run/`, `configs/`, `evaluate_local.py` | Organizers' simulator, configs and evaluator (unchanged) |

## Credits

This repository is a fork of the official
[HAICK26 Rescue Run starter kit](https://github.com/SchoolofAI-Algiers/haick26-drone-rescue-run-starter) by
**School of AI Algiers**, who created the challenge, the simulator and the evaluator. Their original README is
kept in [README_ORGANIZERS.md](README_ORGANIZERS.md).
 
My work is in `submission/`, `train/`, `assets/`, `README.md` and `SOLUTION.md`.
