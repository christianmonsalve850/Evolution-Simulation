# qlearner.py
import random
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

SEED = 42

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ====== Small MLP Q-network ======
class DQN(nn.Module):
    def __init__(self, input_dim, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        return self.net(x)

# ====== Simple replay buffer ======
class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buf = collections.deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return s, a, r, s2, d

    def __len__(self):
        return len(self.buf)

# ====== QLearner: select, store, learn ======
class QLearner:
    def __init__(
        self,
        input_dim,
        n_actions,
        lr=1e-3, # Learning Rate
        gamma=0.99, # Weighting of future rewards
        batch_size=64,
        target_update_steps=1000,
        buffer_capacity=100000,
        device=None
    ):
        self.input_dim = input_dim
        self.n_actions = n_actions
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_actions = n_actions
        self.lr = lr
        self.online = DQN(input_dim, n_actions).to(self.device)
        self.target = DQN(input_dim, n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = optim.Adam(self.online.parameters(), lr=lr)
        self.gamma = gamma
        self.batch_size = batch_size
        self.buffer = ReplayBuffer(capacity=buffer_capacity)

        self.eps = 1.0 # explore / exploit dilemma 
        self.eps_min = 0.05
        self.eps_decay = 1e-5  # decrease per step
        self.learn_steps = 0
        self.target_update_steps = target_update_steps

    def select_action(self, state, deterministic=False):
        """
        state: numpy array (1D)
        returns: int action index
        """
        if (not deterministic) and (random.random() < self.eps):
            return random.randrange(self.n_actions)
        s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q = self.online(s)
        return int(q.argmax().item())

    def store_transition(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, done)

    def update_epsilon(self):
        self.eps = max(self.eps_min, self.eps - self.eps_decay)

    def learn(self):
        if len(self.buffer) < self.batch_size:
            self.update_epsilon()
            return None

        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s = torch.FloatTensor(s).to(self.device)
        a = torch.LongTensor(a).to(self.device)
        r = torch.FloatTensor(r).to(self.device)
        s2 = torch.FloatTensor(s2).to(self.device)
        d = torch.FloatTensor(d.astype(np.float32)).to(self.device)

        q_vals = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target(s2).max(1)[0]
            target_q = r + self.gamma * (1 - d) * next_q

        loss = F.mse_loss(q_vals, target_q)

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        # update counters, epsilon, target network
        self.learn_steps += 1
        self.update_epsilon()
        if self.learn_steps % self.target_update_steps == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss.item()
    
    def clone(self):
        """
        Return a shallow-clone of this QLearner with copied network weights.
        Useful for creating offspring agents that inherit policy parameters.
        @return QLearner cloned learner with identical weights
        """
        clone = QLearner(self.input_dim, self.n_actions)
        clone.online.load_state_dict(self.online.state_dict())
        clone.target.load_state_dict(self.target.state_dict())
        return clone
    
    def mutate_weights(self, rate=0.1, strength=0.1):
        """
        Apply random perturbations to the online network weights.
        Each parameter has probability `rate` to be perturbed by Gaussian noise
        scaled by `strength`.
        @param rate (float) probability a parameter tensor receives noise
        @param strength (float) standard deviation of the noise
        """
        with torch.no_grad():
            for param in self.online.parameters():
                if random.random() < rate:
                    param.add_(torch.randn_like(param) * strength)