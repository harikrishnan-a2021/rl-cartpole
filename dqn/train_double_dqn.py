import gymnasium as gym
import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


# =====================
# Hyperparameters
# =====================
ENV_NAME = "CartPole-v1"
EPISODES = 500

GAMMA = 0.99
LEARNING_RATE = 1e-3

BATCH_SIZE = 64
MEMORY_SIZE = 10000

EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.99      # 🔥 faster decay

TARGET_UPDATE = 10       # episodes


# =====================
# DQN Network
# =====================
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )

    def forward(self, x):
        return self.net(x)


# =====================
# Replay Buffer
# =====================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.from_numpy(np.array(states)).float(),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.from_numpy(np.array(next_states)).float(),
            torch.BoolTensor(dones),
        )

    def __len__(self):
        return len(self.buffer)


# =====================
# Training
# =====================
def train():
    env = gym.make(ENV_NAME)

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    device = torch.device("cpu")

    policy_net = DQN(state_size, action_size).to(device)
    target_net = DQN(state_size, action_size).to(device)

    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    memory = ReplayBuffer(MEMORY_SIZE)
    epsilon = EPSILON_START

    for episode in range(EPISODES):
        state, _ = env.reset()
        episode_reward = 0

        while True:
            # ----- Action selection -----
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state)
                    action = torch.argmax(policy_net(state_tensor)).item()

            next_state, reward, terminated, truncated, _ = env.step(action)

            # 🔥 Failure penalty
            if terminated:
                reward = -1.0

            done = terminated or truncated

            memory.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            # ----- Learning -----
            if len(memory) >= BATCH_SIZE:
                states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)

                q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()

                with torch.no_grad():
                    # Action selection from policy network
                    next_actions = policy_net(next_states).argmax(1)

                    # Action evaluation from target network
                    next_q_values = target_net(next_states).gather(
                        1, next_actions.unsqueeze(1)
                    ).squeeze()


                target_q = rewards + GAMMA * next_q_values * (~dones)

                loss = loss_fn(q_values, target_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        # ----- Epsilon decay -----
        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        # ----- Target network update -----
        if episode % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())

        print(
            f"Episode {episode:03d} | "
            f"Reward: {episode_reward:4.0f} | "
            f"Epsilon: {epsilon:.3f}"
        )

    env.close()
    print("Training finished!")

    torch.save(policy_net.state_dict(), "models/double_dqn_cartpole.pth")
    print("Model saved!")



if __name__ == "__main__":
    train()
