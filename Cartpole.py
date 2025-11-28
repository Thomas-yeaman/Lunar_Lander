# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:24:10 2025

@author: Thomas Yeaman
"""

import gymnasium as gym
from collections import defaultdict, namedtuple, deque
from itertools import count
import random
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

plt.ion()

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)


#%%
#creates the enviroment, lunar lander in this case
env = gym.make("CartPole-v1") 

#observation is the observation space, which is all the possible infomation like the position or speed
#[position, velocity, andgle, angle velocity]
observation, info= env.reset()

for _ in range(1000):
    #action space is all the differnt ranges of actions which can be preformed
    action = env.action_space.sample()
    
    
    #setp applies the action to the space    
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        observation, info= env.reset()
env.close()

episode_over=False
total_reward=0

while episode_over == False:
    action = env.action_space.sample() #random action
    observation, reward, terminated, truncated, info = env.step(action)
    
    total_reward+=reward
    episode_over = terminated or truncated

env.close()
print(f"episdoe over, total reward: {total_reward}")



#%%

Transition=namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

class ReplayMemory(object):
    def __init__ (self, capacity):
        self.memory = deque([], maxlen=capacity)
        
    def push (self, *args):
        self.memory.append(Transition(*args))
     
    def sample (self, batch_size):
        return random.sample(self.memory,batch_size)
    
    def __len__(self):
        return len(self.memory)
    
    
#%%
    
class DQN (nn.Module):
    
    def __init__ (self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(n_observations, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)
        
    def forward (self, x):
        x = F.relu(self.layer1(x))
        x= F.relu(self.layer2(x))
        return self.layer3(x)
#%%

# BATCH_SIZE is the number of transitions sampled from the replay buffer
# GAMMA is the discount factor as mentioned in the previous section
# EPS_START is the starting value of epsilon
# EPS_END is the final value of epsilon
# EPS_DECAY controls the rate of exponential decay of epsilon, higher means a slower decay
# TAU is the update rate of the target network
# LR is the learning rate of the ``AdamW`` optimizer

BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.01
EPS_DECAY = 2500
TAU = 0.005
LR = 3e-4

env = gym.make("CartPole-v1") 

n_actions=env.action_space.n

state, info = env.reset()

n_observations= len(state)




policy_net= DQN(n_observations, n_actions).to(device)
target_net = DQN(n_observations, n_actions).to(device)
target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory = ReplayMemory(10000)

steps_done=0


def select_action(state):
    global steps_done
    sample = random.random()
    
    #exponentially decrease the change of perfroming a random exploration
    eps_threshold= EPS_END + (EPS_START - EPS_END)*math.exp(-1.*steps_done / EPS_DECAY)
    steps_done += 1
    
    if sample > eps_threshold: #follow the policy
        with torch.no_grad():
            return policy_net(state).max(1).indices.view(1,1)
        
    else: #chooses random action
        return torch.tensor([[env.action_space.sample()]], device=device, dtype=torch.long)
    
episode_durations = []


def plot_durations(show_result=False):
    plt.figure(1)
    durations_t = torch.tensor(episode_durations, dtype=torch.float)
    if show_result:
        plt.title('Result')
    else:
        plt.clf()
        plt.title('Training...')
    plt.xlabel('Episode')
    plt.ylabel('Duration')
    plt.plot(durations_t.numpy())
    # Take 100 episode averages and plot them too
    if len(durations_t) >= 100:
        means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())



#%%

def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    #pulls a bunch of random actions from memory
    transitions=memory.sample(BATCH_SIZE)
    
    #transposee a transition of batches to a batch of transitions
    batch=Transition(*zip(*transitions))
    
    
    #mask indicate which elements to use or not, in this case it says to not use states that are terminal
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                            batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])
    
    #cancatenate all batch attributes
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)
    
    #calculate values of each action in a state
    state_action_values = policy_net(state_batch).gather(1, action_batch)
    
    
    
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1).values
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch
    
    
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))
    
    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()    
#%% 
'''Training the model'''

if torch.cuda.is_available() or torch.backends.mps.is_available():
    num_episodes = 600
else:
    num_episodes = 50

num_episodes=600

print(num_episodes)

for i_episode in range(num_episodes):
    
    state, info= env.reset()
    state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
    for t in count():
        action=select_action(state)
        observation, reward, terminated, truncated, _ = env.step(action.item())
        reward = torch.tensor([reward], device=device)
        done = terminated or truncated
        
        if terminated:
            next_state = None
        else:
            next_state = torch.tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
            
        memory.push(state, action, next_state, reward)
        
        state=next_state
        
        optimize_model()
            
            
        target_net_state_dict = target_net.state_dict()
        policy_net_state_dict = policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
        target_net.load_state_dict(target_net_state_dict)
    
        if done:

            episode_durations.append(t + 1)
            plot_durations()
            break