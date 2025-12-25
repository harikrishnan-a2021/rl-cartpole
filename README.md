# CartPole Reinforcement Learning

This repository demonstrates solving the CartPole-v1 environment using
multiple reinforcement learning algorithms.

## Algorithms Implemented
- Deep Q-Network (DQN)
- Target DQN
- Double DQN
- Proximal Policy Optimization (PPO)

## Key Learnings
- Vanilla DQN suffers from instability and Q-value overestimation
- Target networks stabilize training
- Double DQN reduces overestimation bias
- PPO converges faster and is more stable for control problems

## How to Run

### Create virtual environment
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python dqn/train_double_dqn.py
python dqn/test_dqn.py
python ppo/train_ppo.py
python ppo/test_ppo.py
