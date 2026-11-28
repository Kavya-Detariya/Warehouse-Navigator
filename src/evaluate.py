import numpy as np
from stable_baselines3 import PPO
from warehouse_env import WarehouseEnv

def random_policy(obs):
    return np.random.randint(0, 4)

def greedy_policy(obs, battery_thresh=0.2):
    rx, ry, dtx, dty, dox, doy, battery, dcx, dcy = obs
    if battery < battery_thresh:
        dtx, dty = dcx, dcy
    if abs(dtx) > abs(dty):
        return 3 if dtx > 0 else 2
    return 0 if dty > 0 else 1

def evaluate(name, policy_fn=None, model=None, n_episodes=200):
    env = WarehouseEnv()
    tasks, collided_n, dead_n = [], 0, 0

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            if model:
                action = model.predict(obs, deterministic=True)[0]
            else:
                action = policy_fn(obs)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        tasks.append(info["tasks_done"])
        collided_n += int(info["collided"])
        dead_n += int(info["battery_dead"])

    print(f"{name}: tasks/episode {np.mean(tasks):.2f} ± {np.std(tasks):.2f} | collision {collided_n/n_episodes:.1%} | battery death {dead_n/n_episodes:.1%}")

if __name__ == '__main__':
    evaluate("Random", policy_fn=random_policy)
    evaluate("Baseline (greedy)", policy_fn=greedy_policy)
    evaluate("Trained PPO", model=PPO.load("ppo_warehouse_v1"))