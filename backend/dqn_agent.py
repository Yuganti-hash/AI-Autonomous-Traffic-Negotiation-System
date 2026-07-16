"""
DQN Agent for Autonomous Traffic Negotiation  (v2)
Deep Q-Network with:
  - Double DQN (reduces overestimation)
  - Prioritised replay (focuses on high-error transitions)
  - Dueling architecture (separate value + advantage streams)
  - Gradient clipping
  - Soft target-network updates
"""

import torch
import torch.nn as nn
import numpy as np
import random
from collections import deque


# ─────────────────────────────────────────────────────────────────────────────
class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network.
    Separates the state-value V(s) and advantage A(s, a) streams,
    then recombines: Q(s,a) = V(s) + A(s,a) - mean(A)
    """

    def __init__(self, state_size: int, action_size: int):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_size, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature(x)
        val  = self.value_stream(feat)         # (B, 1)
        adv  = self.advantage_stream(feat)     # (B, A)
        # Combine
        q = val + adv - adv.mean(dim=1, keepdim=True)
        return q


# ─────────────────────────────────────────────────────────────────────────────
class PrioritisedReplayBuffer:
    """
    Simple proportional prioritised experience replay.
    Priorities are proportional to |TD-error| + eps.
    """

    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha    = alpha
        self.buffer   = []
        self.pos      = 0
        self.priorities = np.zeros(capacity, dtype=np.float32)

    def add(self, experience, priority: float = 1.0):
        max_p = self.priorities[:len(self.buffer)].max() if self.buffer else priority
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.pos] = experience
        self.priorities[self.pos] = max(max_p, priority)
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4):
        n = len(self.buffer)
        probs = self.priorities[:n] ** self.alpha
        probs /= probs.sum()
        indices = np.random.choice(n, batch_size, p=probs, replace=False)
        experiences = [self.buffer[i] for i in indices]
        # Importance-sampling weights
        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()
        return experiences, indices, torch.FloatTensor(weights)

    def update_priorities(self, indices, td_errors):
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = float(abs(err)) + 1e-5

    def __len__(self):
        return len(self.buffer)


# ─────────────────────────────────────────────────────────────────────────────
class DQNAgent:
    """
    Double + Dueling DQN with Prioritised Replay.

    Improvements over v1:
      • Dueling network architecture
      • Double DQN (online net selects action, target net evaluates)
      • Prioritised experience replay (focus on surprising transitions)
      • Soft target updates (polyak averaging, τ=0.005)
      • Faster initial exploration decay so training starts quickly
      • State size = 8 to match improved simulation features
    """

    STATE_SIZE  = 8
    ACTION_SIZE = 2

    def __init__(self, state_size: int = 8, action_size: int = 2):
        self.state_size  = state_size
        self.action_size = action_size

        # ── Hyperparameters ──
        self.gamma         = 0.97        # discount
        self.epsilon       = 1.0         # exploration (start)
        self.epsilon_min   = 0.05        # exploration (floor)
        self.epsilon_decay = 0.9975      # per training step (faster than v1)
        self.lr            = 5e-4
        self.batch_size    = 64
        self.memory_size   = 10_000
        self.tau           = 0.005       # soft update coefficient
        self.beta          = 0.4         # IS weight exponent (anneals to 1)

        # ── Replay buffer ──
        self.memory = PrioritisedReplayBuffer(self.memory_size)

        # ── Networks ──
        self.model        = DuelingDQN(state_size, action_size)
        self.target_model = DuelingDQN(state_size, action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.loss_fn   = nn.SmoothL1Loss(reduction='none')   # Huber loss

        self._train_step_count = 0
        self.last_loss         = 0.0

    # ── Action selection ────────────────────────────────────────────────────

    def act(self, state: list) -> int:
        """ε-greedy with greedy tie-breaking by Q-value."""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q = self.model(state_t)
        return int(q.argmax().item())

    # ── Memory ──────────────────────────────────────────────────────────────

    def remember(self, state, action, reward, next_state, done):
        self.memory.add((state, action, reward, next_state, done))

    # ── Training step ────────────────────────────────────────────────────────

    def replay(self) -> float:
        if len(self.memory) < self.batch_size:
            return 0.0

        # Anneal beta toward 1
        self.beta = min(1.0, self.beta + 4e-6)

        batch, indices, is_weights = self.memory.sample(self.batch_size, self.beta)
        states      = torch.FloatTensor([e[0] for e in batch])
        actions     = torch.LongTensor([e[1] for e in batch])
        rewards     = torch.FloatTensor([e[2] for e in batch])
        next_states = torch.FloatTensor([e[3] for e in batch])
        dones       = torch.FloatTensor([e[4] for e in batch])

        # ── Double DQN target ──
        # Online net picks best next action
        with torch.no_grad():
            best_next_actions = self.model(next_states).argmax(1)
            # Target net evaluates that action
            next_q = self.target_model(next_states).gather(
                1, best_next_actions.unsqueeze(1)).squeeze(1)
        target_q = rewards + self.gamma * next_q * (1 - dones)

        # ── Current Q ──
        current_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # ── Huber loss weighted by importance sampling ──
        td_errors = (current_q - target_q).detach().abs().numpy()
        elementwise_loss = self.loss_fn(current_q, target_q)
        loss = (is_weights * elementwise_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        # Update priorities in replay buffer
        self.memory.update_priorities(indices, td_errors)

        # ── Soft target update (Polyak) ──
        for p_online, p_target in zip(
                self.model.parameters(), self.target_model.parameters()):
            p_target.data.copy_(
                self.tau * p_online.data + (1 - self.tau) * p_target.data)

        # ── Epsilon decay ──
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        self._train_step_count += 1
        self.last_loss = float(loss.item())
        return self.last_loss

    # ── Info ────────────────────────────────────────────────────────────────

    def get_info(self) -> dict:
        return {
            "epsilon":    round(self.epsilon, 4),
            "memory_size": len(self.memory),
            "train_steps": self._train_step_count,
            "last_loss":   round(self.last_loss, 5),
        }
