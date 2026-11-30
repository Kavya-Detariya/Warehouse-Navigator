"""
Stage 1: Bare-bones warehouse robot environment.

Just a robot on a grid trying to reach a target. No obstacles, no battery.
The whole point of this stage is to prove the MECHANICS work before we
add any complexity on top. Run this file directly to sanity-check it
with random actions before you ever touch an RL algorithm.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class WarehouseEnv(gym.Env):
    def __init__(self, grid_size: int = 8, max_steps: int = 200,random_start_battery: bool = False):
        super().__init__()

        self.grid_size = grid_size
        self.max_steps = max_steps
        self.battery = 100.0
        self.battery_drain = 2.0
        self.charger_pos = None
        self.tasks_done = 0
        self.random_start_battery = random_start_battery

        # Action space: 0=up, 1=down, 2=left, 3=right
        self.action_space = spaces.Discrete(4)

        # Observation: [robot_x, robot_y, target_x, target_y]
        # normalized to [0, 1] so the numbers stay small and well-scaled
        # for whatever network we bolt on later (this matters a LOT for
        # training stability — raw grid coordinates like "7" vs "0.875"
        # sound trivial but bad scaling genuinely slows/breaks learning)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(9,), dtype=np.float32)
        
        self.obstacle_pos = None
        self.robot_pos = None
        self.target_pos = None
        self.steps_taken = 0

    def _get_obs(self):
        return np.array([
         self.robot_pos[0] / self.grid_size,
         self.robot_pos[1] / self.grid_size,
         (self.target_pos[0] - self.robot_pos[0]) / self.grid_size,
         (self.target_pos[1] - self.robot_pos[1]) / self.grid_size,
         (self.obstacle_pos[0] - self.robot_pos[0]) / self.grid_size,
         (self.obstacle_pos[1] - self.robot_pos[1]) / self.grid_size,
         self.battery / 100.0,
         (self.charger_pos[0] - self.robot_pos[0]) / self.grid_size,
         (self.charger_pos[1] - self.robot_pos[1]) / self.grid_size,
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Random robot start, random target, guaranteed not the same cell
        self.battery = self.np_random.uniform(15.0, 100.0) if self.random_start_battery else 100.0
        self.robot_pos = self.np_random.integers(0, self.grid_size, size=2)
        self.target_pos = self.np_random.integers(0, self.grid_size, size=2)
        self.tasks_done = 0
        while np.array_equal(self.robot_pos, self.target_pos):
            self.target_pos = self.np_random.integers(0, self.grid_size, size=2)
        self.obstacle_pos = self.np_random.integers(0, self.grid_size, size=2)
        while np.array_equal(self.obstacle_pos, self.robot_pos) or np.array_equal(self.obstacle_pos, self.target_pos):
            self.obstacle_pos = self.np_random.integers(0, self.grid_size, size=2)
        self.steps_taken = 0
        self.charger_pos = self.np_random.integers(0, self.grid_size, size=2)
        while any(np.array_equal(self.charger_pos, p) for p in [self.robot_pos, self.target_pos, self.obstacle_pos]):
            self.charger_pos = self.np_random.integers(0, self.grid_size, size=2)
        self.battery = 100.0

        obs = self._get_obs()
        info = {}
        return obs, info

    def _new_target(self):
        self.target_pos = self.np_random.integers(0, self.grid_size, size=2)
        while any(np.array_equal(self.target_pos, p) for p in [self.robot_pos, self.charger_pos, self.obstacle_pos]):
            self.target_pos = self.np_random.integers(0, self.grid_size, size=2)

    def step(self, action):
        # Apply movement, clipped to stay inside the grid
        d_before = abs(self.robot_pos - self.charger_pos).sum()
        if action == 0: self.robot_pos[1] = min(self.robot_pos[1] + 1, self.grid_size - 1)
        elif action == 1: self.robot_pos[1] = max(self.robot_pos[1] - 1, 0)
        elif action == 2: self.robot_pos[0] = max(self.robot_pos[0] - 1, 0)
        elif action == 3: self.robot_pos[0] = min(self.robot_pos[0] + 1, self.grid_size - 1)

        hit = np.array_equal(self.robot_pos, self.obstacle_pos)
        near = abs(self.robot_pos - self.obstacle_pos).sum() == 1

        move = self.np_random.integers(0, 4)
        if move == 0: self.obstacle_pos[1] = min(self.obstacle_pos[1] + 1, self.grid_size - 1)
        elif move == 1: self.obstacle_pos[1] = max(self.obstacle_pos[1] - 1, 0)
        elif move == 2: self.obstacle_pos[0] = max(self.obstacle_pos[0] - 1, 0)
        elif move == 3: self.obstacle_pos[0] = min(self.obstacle_pos[0] + 1, self.grid_size - 1)

        self.steps_taken += 1
        self.battery -= self.battery_drain
        was_low = self.battery < 40.0 
        charge_bonus = 0.0
        if np.array_equal(self.robot_pos, self.charger_pos):
            charge_bonus = 3.0 * (100.0 - self.battery) / 100.0
            self.battery = 100.0

        collided = hit or np.array_equal(self.robot_pos, self.obstacle_pos)
        battery_dead = self.battery <= 0
        reached = np.array_equal(self.robot_pos, self.target_pos) and not collided

        reward, terminated = -0.01 * self.battery_drain + charge_bonus, False
        if was_low:                                                # NEW, right after this line
            d_after = abs(self.robot_pos - self.charger_pos).sum()
            reward += 0.7 * (d_before - d_after)
        if near:
            reward -= 0.5
        if collided:
            reward, terminated = -15.0, True
        elif battery_dead:
            reward, terminated = -20.0, True
        elif reached:
            reward = 10.0
            self.tasks_done += 1
            self._new_target()

        truncated = self.steps_taken >= self.max_steps
        info = {"collided": collided, "battery_dead": battery_dead and not collided, "tasks_done": self.tasks_done}
        return self._get_obs(), reward, terminated, truncated, info

if __name__ == "__main__":
    # Sanity check: run a few episodes with RANDOM actions.
    # We are NOT training anything yet. We're just proving the
    # environment doesn't crash, resets correctly, and occasionally
    # lets a random agent stumble into the target (proving reachability).
    env = WarehouseEnv(grid_size=8, max_steps=100)

    n_episodes = 5
    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0.0
        done = False
        steps = 0

        while not done:
            action = env.action_space.sample()  # random action
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        outcome = "collided" if info["collided"] else "Dead" if info["battery_dead"] else f"completed {info['tasks_done']} tasks"
        print(f"Episode {ep + 1}: {steps} steps, total reward = {total_reward:.2f} ({outcome})")

    print("\nIf you saw 5 episodes print without crashing, the mechanics are solid.")
    print("Try calling env.render() inside the loop if you want to watch it move.")