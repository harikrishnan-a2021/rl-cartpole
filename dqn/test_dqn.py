import gymnasium as gym
import torch
import torch.nn as nn


# -------- DQN Network (same as training) --------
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


# -------- Load environment --------
env = gym.make("CartPole-v1", render_mode="human")

state_size = env.observation_space.shape[0]
action_size = env.action_space.n

model = DQN(state_size, action_size)
model.load_state_dict(torch.load("models/double_dqn_cartpole.pth"))
model.eval()

state, _ = env.reset()

print("Watching trained agent... (Ctrl+C to stop)")

while True:
    with torch.no_grad():
        state_tensor = torch.FloatTensor(state)
        action = torch.argmax(model(state_tensor)).item()  # ε = 0

    state, reward, terminated, truncated, _ = env.step(action)

    if terminated or truncated:
        state, _ = env.reset()

