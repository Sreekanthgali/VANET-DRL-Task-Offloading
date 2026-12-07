import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from agent.replay_buffer import ReplayBuffer

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)

class DQNAgent:
    """
    Deep Q-Network Agent for Task Offloading in VANET.
    """
    def __init__(
        self,
        state_dim=config.STATE_DIM,
        action_dim=config.ACTION_DIM,
        lr=config.LR,
        gamma=config.GAMMA,
        epsilon_start=config.EPSILON_START,
        epsilon_end=config.EPSILON_END,
        epsilon_decay=config.EPSILON_DECAY,
        buffer_capacity=config.REPLAY_BUFFER_CAPACITY,
        batch_size=config.BATCH_SIZE,
        device=None
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Networks
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer & Loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

        # Experience Replay
        self.memory = ReplayBuffer(buffer_capacity)

    def select_action(self, state, action_mask=None, eval_mode=False):
        """Selects action using epsilon-greedy (training) or greedy (eval) with action masking."""
        if action_mask is not None:
            valid_actions = [i for i, m in enumerate(action_mask) if m]
            if not valid_actions:
                valid_actions = [0]  # Fallback to local
        else:
            valid_actions = list(range(self.action_dim))

        if not eval_mode and random.random() < self.epsilon:
            return random.choice(valid_actions)

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).squeeze(0).clone()
            if action_mask is not None:
                for i in range(self.action_dim):
                    if not action_mask[i]:
                        q_values[i] = -1e9
            return q_values.argmax().item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, reward, next_state, done)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def update(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        state_t = torch.FloatTensor(states).to(self.device)
        action_t = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        reward_t = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_state_t = torch.FloatTensor(next_states).to(self.device)
        done_t = torch.FloatTensor(dones).unsqueeze(1).to(self.device)

        # Q(s, a)
        current_q = self.policy_net(state_t).gather(1, action_t)

        # Target Q = r + gamma * max_a Q_target(s', a) * (1 - done)
        with torch.no_grad():
            max_next_q = self.target_net(next_state_t).max(1)[0].unsqueeze(1)
            target_q = reward_t + (1 - done_t) * self.gamma * max_next_q

        loss = self.criterion(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        return loss.item()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "epsilon": self.epsilon
        }, path)
        print(f"Model checkpoint saved -> {path}")

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_end)
        print(f"Model loaded successfully from -> {path}")
