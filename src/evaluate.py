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

def evaluate(name, policy_fn=None, model=None, n_episodes=1000):
    env = WarehouseEnv()
    tasks, collided_n, dead_n = [], 0, 0
    total_steps = 0
    for i in range(n_episodes):
        obs, _ = env.reset(seed=i)
        done = False
        while not done:
            if model:
                action = model.predict(obs, deterministic=True)[0]
            else:
                action = policy_fn(obs)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        total_steps += env.steps_taken
        tasks.append(info["tasks_done"])
        collided_n += int(info["collided"])
        dead_n += int(info["battery_dead"])

    # print(f"{name}: tasks/episode {np.mean(tasks):.2f} ± {np.std(tasks):.2f} | collision {collided_n/n_episodes:.1%} | battery death {dead_n/n_episodes:.1%}")
    # print("/n",f" | collisions/100 steps {100*collided_n/total_steps:.2f}")
    ci = 1.96 * np.std(tasks) / np.sqrt(n_episodes)
    print(f"{name}: tasks/episode {np.mean(tasks):.2f} ±{ci:.2f} (95% CI) | collision {collided_n/n_episodes:.1%} | battery death {dead_n/n_episodes:.1%} | collisions/100 steps {100*collided_n/total_steps:.2f}")
def smart_policy(obs, grid=8, margin=6):
    _, _, dtx, dty, dox, doy, batt, dcx, dcy = obs
    d_chg = (abs(dcx) + abs(dcy)) * grid
    gx, gy = (dcx, dcy) if batt * 50 <= d_chg + margin else (dtx, dty)
    moves = {0: (0, 1), 1: (0, -1), 2: (-1, 0), 3: (1, 0)}
    def score(a):
        mx, my = moves[a][0] / grid, moves[a][1] / grid
        dist = abs(gx - mx) + abs(gy - my)
        gap = (abs(dox - mx) + abs(doy - my)) * grid
        return dist + (10 if gap <= 1 else 0)
    return min(moves, key=score)
if __name__ == '__main__':
    evaluate("Random", policy_fn=random_policy)
    evaluate("Baseline (greedy)", policy_fn=greedy_policy)
    evaluate("Trained PPO", model=PPO.load("ppo_warehouse_v4"))
    evaluate("Smart heuristic", policy_fn=smart_policy)
    