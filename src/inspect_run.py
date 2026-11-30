from stable_baselines3 import PPO
from warehouse_env import WarehouseEnv

model = PPO.load("ppo_warehouse_v3")  
env = WarehouseEnv()
obs, _ = env.reset(seed=5)
done = False
while not done:
    a = int(model.predict(obs, deterministic=True)[0])
    obs, r, term, trunc, info = env.step(a)
    d_chg = abs(env.robot_pos - env.charger_pos).sum()
    d_obs = abs(env.robot_pos - env.obstacle_pos).sum()
    print(f"t={env.steps_taken:3d} a={a} batt={env.battery:5.1f} d_chg={d_chg} d_obs={d_obs} r={r:6.2f} tasks={info['tasks_done']}")
    done = term or trunc
print(info)