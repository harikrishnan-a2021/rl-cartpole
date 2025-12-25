import gymnasium as gym

def main():
    env = gym.make("CartPole-v1", render_mode="human")

    obs, info = env.reset()
    print("Initial observation:", obs)

    for step in range(500):
        action = env.action_space.sample()  # random action
        obs, reward, terminated, truncated, info = env.step(action)

        if terminated or truncated:
            print(f"Episode ended at step {step}")
            obs, info = env.reset()

    env.close()

if __name__ == "__main__":
    main()

