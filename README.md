# DQN Speed Control of a Nonlinear Robotic Vehicle

A **Deep Q-Network** reinforcement-learning controller that learns to hold a nonlinear
DC-motor vehicle at a target speed by adjusting motor voltage — with **no model and no
hand-designed control law**, learned purely from interaction. Built for ENSE 461 (Design Assignment 3).

## Problem

Same vehicle as Design Assignment 2 (nonlinear drag + back-EMF coupling). Instead of *identifying*
the dynamics, here the agent *controls* them: drive the speed to **1.0 m/s** and hold it, smoothly
and safely (current < 5 A, speed < 2 m/s), by choosing to decrease / hold / increase the voltage.

## Approach

- **State:** `[speed, current, tracking error, normalized voltage]` (Markov)
- **Actions:** 3 discrete voltage steps (−/hold/+ 0.05 V)
- **Reward:** penalizes tracking error, control effort and current; big penalty for unsafe states
- **Agent:** `DQN` MLP `4 → 64 → 64 → 3`, trained with:
  - **Double-DQN** targets (policy net selects, target net scores — curbs over-estimation)
  - a **target network** with soft (Polyak) updates for stability
  - **experience replay** (50k buffer, batch 128)
  - **Huber loss** + gradient clipping, AdamW, ε-greedy exploration (1.0 → 0.02)

## Results (400 episodes, evaluated greedily)

| Metric | Value |
|---|---|
| Reward (20-ep avg) | −1979 → **−187** (~91 % less penalty) |
| Rise time (10–90 %) | 0.97 s |
| Overshoot | **0 %** |
| Settling (±5 %) | 1.49 s |
| Steady-state error | −2.25 % (0.9775 m/s) |
| Cruise current | 0.29 A (peak 0.64 A, limit 5 A) |
| Safety violations | **none** |

<p align="center">
  <img src="figures/fig1_reward_vs_episode.png" width="45%"/>
  <img src="figures/fig3_speed_vs_time.png" width="45%"/>
</p>
<p align="center"><em>Left: reward climbs as the agent learns. Right: fast, overshoot-free speed regulation.</em></p>

The small residual steady-state error comes from the discrete action set — a continuous-action
method (DDPG/SAC) would drive it toward zero.

## Run it

```bash
pip install -r requirements.txt
python dqn.py            # trains 400 episodes, saves the model, evaluates, writes figures
```

To reuse the trained model:

```python
import torch
from dqn import DQN
model = DQN(4, 3)
model.load_state_dict(torch.load("design2_improved_dqn.pth"))
```

## Repo layout

```
dqn.py                      # DQN network, replay, Double-DQN update, training & evaluation
environment.py              # provided nonlinear vehicle environment
design2_improved_dqn.pth    # trained model weights
figures/                    # reward, loss, speed, current, voltage/action plots
results/                    # training_history.csv, evaluation_history.csv
report/                     # full technical report
```

## Tech
Python · PyTorch · NumPy · Matplotlib

---
**Author:** Ogunrinde Gbolabo Praise · ENSE 461 — Design Assignment 3
