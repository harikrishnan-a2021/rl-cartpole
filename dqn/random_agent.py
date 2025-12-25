import gymnasium as gym
import numpy as np

EPISODES = 100

env = gym.make("CartPole-v1")

episode_lengths = []

for episode in range(EPISODES):
    state, _ = env.reset()
    steps = 0

    while True:
        action = env.action_space.sample()
        state, reward, terminated, truncated, _ = env.step(action)
        steps += 1

        if terminated or truncated:
            episode_lengths.append(steps)
            break

env.close()

print("Average episode length:", np.mean(episode_lengths))
print("Max episode length:", np.max(episode_lengths))

