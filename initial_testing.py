import gymnasium as gym

env_ids = [
    "CartPole-v1",
    "MountainCar-v0",
    "Acrobot-v1",
    "Pendulum-v1",
    "LunarLander-v3",
]

for env_id in env_ids:
    env = gym.make(env_id)
    obs, info = env.reset(seed=42)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.close()
    print(f"{env_id}: OK")
