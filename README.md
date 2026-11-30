# Warehouse AMR Navigation: PPO vs. Heuristics

A custom [Gymnasium](https://gymnasium.farama.org/) environment simulating a warehouse robot that makes continuous deliveries while dodging a randomly moving obstacle and managing a draining battery. I trained a PPO agent on a laptop CPU and benchmarked it against random, greedy, and tuned rule-based baselines.

**Headline result:** PPO learns real behaviour (it beats random and greedy), but a tuned heuristic beats PPO on this small, fully observable task. This README documents why, and what I debugged along the way.

<!-- TODO: add a GIF of the trained agent here (render a few steps of inspect_run.py or env.render()) -->

## Results

1,000 evaluation episodes per policy, identical seeded layouts for every policy, 95% confidence intervals on tasks/episode.

| Policy | Tasks / episode | Collision (per episode) | Battery death | Collisions / 100 steps |
|---|---|---|---|---|
| Random | 0.31 ±0.04 | 55.3% | 44.7% | 1.39 |
| Greedy (ignores obstacle) | 7.75 ±0.50 | 96.3% | 1.8% | 2.07 |
| **Trained PPO** | **11.39 ±0.60** | 78.6% | 10.7% | 1.00 |
| Smart heuristic | 25.71 ±0.52 | 10.5% | 10.7% | 0.06 |

Collisions per 100 steps is the fair safety metric: per-episode rates depend on how long an episode lasts, and episodes end early on failure.

- PPO clearly beats random and greedy on throughput (non-overlapping CIs).
- PPO barely learned to dodge: 1.00 collisions/100 steps vs 1.39 for random and 0.06 for the heuristic.
- The tuned heuristic wins on every metric except battery death, where it ties PPO.

### Policies compared

- **Random:** uniform random actions.
- **Greedy:** moves toward the target (toward the charger when battery < 20%), ignores the obstacle.
- **Smart heuristic:** one-step lookahead. Heads for the charger when remaining battery steps are barely enough to reach it, otherwise moves toward the target, and avoids ending a move adjacent to the obstacle.
- **PPO:** Stable-Baselines3, `MlpPolicy`, default hyperparameters.

## Environment

| Property | Value |
|---|---|
| Grid | 8x8, discrete moves (up / down / left / right) |
| Episode length | 200 steps (truncation) |
| Obstacle | 1, takes a uniformly random step every turn |
| Battery | starts at 100, drains 2 per step (50 steps of life), full refill on the charger cell |
| Task | reach the target to deliver, a new target spawns immediately (continuous stream) |
| Terminal states | collision, battery death |

**Observation (9 floats):** robot x, y (normalised); target, obstacle and charger as relative vectors from the robot; battery / 100.

### Reward

<!-- TODO: verify every value below against warehouse_env.py -->

| Event | Reward | Purpose |
|---|---|---|
| Every step | -0.02 | efficiency pressure |
| Delivery | +10 | the task objective |
| Collision (terminal) | -5 | safety |
| Battery death (terminal) | -20 | hard failure |
| Reaching the charger | +3 x (100 - battery) / 100 | pays for charging when low, about 0 for pointless top-offs |
| Moving closer to the charger while battery < 40% | +0.7 per cell closed | dense signal toward recharging (see "Sprint-and-die") |
| Ending a move adjacent to the obstacle | -0.5 | discourages risky positioning |

A collision counts if the robot moves onto the obstacle's cell or the obstacle moves onto the robot.

## Training setup

- PPO via Stable-Baselines3, 8 parallel environments (`SubprocVecEnv`) with `Monitor`, logged to TensorBoard.
- The training environment randomises the starting battery (15-100%); evaluation always starts at 100%.
- Hardware: Intel i5-11320H laptop CPU, no GPU. About 15 minutes per 500k timesteps.
- Later runs were fine-tuned from earlier checkpoints (`reset_num_timesteps=False`).
- Total training budget for the final model: TODO

## What I learned

**1. Sprint-and-die.** Early agents plateaued at reward ~75 with mean episode length stuck at ~50, which is exactly the battery's lifetime (100 / 2). Stepping through individual episodes showed the agent delivered as fast as it could and then died without ever heading for the charger. The only signal for recharging was a -20 penalty arriving ~50 steps after the mistake, too delayed for PPO to connect. Randomising the starting battery alone did not fix it (the agent never stumbled onto the charger by chance). A dense "move toward the charger when low" reward did, lifting mean episode length from ~50 to ~100.

**2. Relative observations.** Replacing absolute positions with relative vectors reached reward ~70 in roughly 100k steps instead of ~300k (about 3x faster). Final evaluation performance was similar, so this was a sample-efficiency win, not a performance win.

**3. Evaluation pitfalls.** Outcome flags overlapped (reaching the target and colliding on the same step), per-episode collision rates were confounded by episode length, and at one point I evaluated a stale checkpoint. Fixes: mutually exclusive outcomes, per-step collision rates, seeded shared layouts, confidence intervals, and always logging which model file is loaded.

**4. Why the heuristic wins.** The task is small, fully observable, and the dynamics are known. The heuristic hard-codes those dynamics (battery per step, one-cell obstacle margin), while PPO has to infer them from reward alone. A back-of-envelope ceiling is ~30+ tasks/episode (about 5 steps per delivery minus charging detours), so the heuristic is near the top and PPO's realistic best case here is a tie. Model-free RL tends to pay off when dynamics are unknown, the state space is large, or no one can write the rule.

## Limitations and future work

- Each configuration was trained once; no multi-seed runs or hyperparameter sweep (Optuna would be the next step).
- The obstacle is a pure random walk, so there is no motion pattern to anticipate. Patrolling obstacles plus velocity in the observation would test prediction.
- Discrete grid. Continuous control (SAC/TD3), partial observability, or multiple robots (PettingZoo / RLlib) are the settings where a hand-written heuristic gets hard and RL starts to earn its place.
- Warm-starting PPO from the heuristic (imitation learning, then RL fine-tuning) is an obvious experiment.

## Reproduce

```bash
uv sync
cd src
uv run python train.py                      # trains PPO, logs to tb_logs/
uv run tensorboard --logdir tb_logs         # watch rollout/ep_rew_mean and ep_len_mean
uv run python evaluate.py                   # 4-way benchmark, prints the results table
```

## Repo layout

```
src/
  warehouse_env.py   # custom Gymnasium environment
  train.py           # PPO training (8 vectorised envs)
  evaluate.py        # random / greedy / smart heuristic / PPO benchmark
  inspect_run.py     # step through one episode of a trained model
pyproject.toml
```