import gymnasium as gym
from stable_baselines3 import PPO


# -----------------------
# Create environment
# -----------------------
env = gym.make("CartPole-v1")


# -----------------------
# Create PPO model
# -----------------------
model = PPO(
    policy="MlpPolicy",
    env=env,
    verbose=1,
)


# -----------------------
# Train
# -----------------------
model.learn(total_timesteps=50_000)


# -----------------------
# Save model
# -----------------------
model.save("models/ppo_cartpole")
env.close()

print("Training complete!")

