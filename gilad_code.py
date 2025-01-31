
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

# Define the Bootstrapped Q-Network
class BootstrappedQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, num_heads=10):
        super(BootstrappedQNetwork, self).__init__()
        self.shared_layer = nn.Linear(state_dim, 128)
        self.heads = nn.ModuleList([nn.Linear(128, action_dim) for _ in range(num_heads)])
    
    def forward(self, x, head_idx=None):
        x = torch.relu(self.shared_layer(x))
        if head_idx is not None:
            return self.heads[head_idx](x)
        else:
            return torch.stack([head(x) for head in self.heads], dim=1)

# Replay Buffer
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def size(self):
        return len(self.buffer)

# Bootstrapped DQN Agent
class BootstrappedDQNAgent:
    def __init__(self, state_dim, action_dim, num_heads=10, gamma=0.99,
                 lr=1e-3, buffer_capacity=10000, batch_size=64):
        self.num_heads = num_heads
        self.gamma = gamma
        self.batch_size = batch_size
        
        self.q_network = BootstrappedQNetwork(state_dim, action_dim, num_heads)
        self.target_network = BootstrappedQNetwork(state_dim, action_dim, num_heads)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(buffer_capacity)
    
    def select_action(self, state, head_idx):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        q_values = self.q_network(state_tensor, head_idx).detach().numpy()
        return np.argmax(q_values)

    def update(self):
        if self.replay_buffer.size() < self.batch_size:
            return
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        states_tensor = torch.FloatTensor(states)
        actions_tensor = torch.LongTensor(actions).unsqueeze(1)
        rewards_tensor = torch.FloatTensor(rewards).unsqueeze(1)
        next_states_tensor = torch.FloatTensor(next_states)
        dones_tensor = torch.FloatTensor(dones).unsqueeze(1)

        for head_idx in range(self.num_heads):
            q_values = self.q_network(states_tensor, head_idx).gather(1, actions_tensor)
            with torch.no_grad():
                next_q_values = self.target_network(next_states_tensor, head_idx).max(1)[0].unsqueeze(1)
                target_q_values = rewards_tensor + (1 - dones_tensor) * self.gamma * next_q_values
            
            loss = nn.MSELoss()(q_values, target_q_values)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
    
    def update_target_network(self):
        self.target_network.load_state_dict(self.q_network.state_dict())

# Training Loop
env = gym.make("CartPole-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

agent = BootstrappedDQNAgent(state_dim=state_dim,
                             action_dim=action_dim,
                             num_heads=10)

num_episodes = 500
update_target_every = 10

for episode in range(num_episodes):
    state = env.reset()
    done = False
    head_idx = np.random.randint(agent.num_heads)  # Sample a random head for Thompson sampling
    
    while not done:
        action = agent.select_action(state, head_idx)
        next_state, reward, done, _ = env.step(action)
        
        agent.replay_buffer.add(state, action, reward, next_state, done)
        
        state = next_state
        agent.update()
    
    if episode % update_target_every == 0:
        agent.update_target_network()

env.close()