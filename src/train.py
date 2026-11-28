from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from warehouse_env import WarehouseEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
def make_env():
    return Monitor(WarehouseEnv(random_start_battery=True))

if __name__ == "__main__":
    env = SubprocVecEnv([make_env for _ in range(8)])
    # env = DummyVecEnv([make_env for _ in range(1)])

    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tb_logs/")
    model.learn(total_timesteps=500_000,tb_log_name="rand_battery_v1")
    model.save("ppo_warehouse_v2")