# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 12:57:26 2025

@author: Thomas Yeaman
"""

#%%
import gymnasium as gym
from collections import defaultdict
import numpy as np

from tqdm import tqdm
#creates the enviroment, lunar lander in this case
env = gym.make("Blackjack-v1", render_mode="human") 

#observation is the observation space, which is all the possible infomation like the position or speed
#[position, velocity, andgle, angle velocity]
observation, info= env.reset()

# for _ in range(1000):
#     #action space is all the differnt ranges of actions which can be preformed
#     action = env.action_space.sample()
    
    
#     #setp applies the action to the space    
#     observation, reward, terminated, truncated, info = env.step(action)

#     print(observation)
#     print(info)
#     if terminated or truncated:
#         observation, info= env.reset()
# env.close()

episode_over=False
total_reward=0

while episode_over == False:
    action = env.action_space.sample() #random action
    observation, reward, terminated, truncated, info = env.step(action)
    
    total_reward+=reward
    episode_over = terminated or truncated

    print(observation)

env.close()
print(f"episdoe over, total reward: {total_reward}")


#%%

class BlackjackAgent:
    def __init__ (
            self,
            env: gym.Env,
            learning_rate: float,
            initial_epsilon: float,
            epsilon_decay: float,
            final_epsilon: float,
            discount_factor: float = 0.95,
        ):
    
        self.env = env
        self.q_values=defaultdict(lambda: np.zeros(env.action_space.n))
        
        self.lr = learning_rate
        self.discount_factor = discount_factor
        
        self.epsilon = initial_epsilon
        self.epsilon_decay = epsilon_decay
        self.final_epsilon = final_epsilon
        
        self.training_error = []

    def get_action (self, obs):
        a=np.random.random()
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        
        else:
            return int(np.argmax(self.q_values[obs]))
    
    def update (self, obs, action, reward, terminated, next_obs):
        
        
        future_q_value = (not terminated) * np.max(self.q_values[next_obs])

        #Bellman equation (what should the q value be)        
        target = reward + self.discount_factor * future_q_value
        
        temporal_difference = target - self.q_values[obs][action]
        
        self.q_values[obs][action] = (
            self.q_values[obs][action] + self.lr * temporal_difference
        )

    def decay_epsilon(self):
        #Reduce exploration rate after each episode
        self.epsilon = max(self.final_epsilon, self.epsilon - self.epsilon_decay)
        
#%%

learning_rate =0.1
n_episodes=100000
start_epsilon=1
epsilon_decay = start_epsilon/(n_episodes/2)
final_epsilon=0.01

env = gym.make("Blackjack-v1", sab=False)
env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=n_episodes)

agent=BlackjackAgent(
    env=env, 
    learning_rate=learning_rate,
    initial_epsilon=start_epsilon,
    epsilon_decay=epsilon_decay,
    final_epsilon=final_epsilon,
    )
                        

rewards=[]

for episode in tqdm(range(n_episodes)):
    obs, info = env.reset()
    done = False
    
    while done == False:
        
        action= agent.get_action(obs)
        
        next_obs, reward, terminated, truncated, info = env.step(action)
        
        agent.update(obs, action, reward, terminated, next_obs)
        
        done=terminated or truncated
        obs=next_obs
    agent.decay_epsilon()


#%%
import matplotlib.pyplot as plt
window=5000
rolling=np.convolve(env.return_queue, np.ones(window))/window
plt.plot(range(len(rolling)), (rolling+1)/2)
#%%
import time

env = gym.make("Blackjack-v1", render_mode="human") 

obs, info= env.reset()

done = False

for i in range(10):
    obs, info= env.reset()

    done = False
    while done == False:
        time.sleep(2)        
        action= agent.get_action(obs)
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        done=terminated or truncated
        
    print(reward)

env.close()

#%%


a=[1,2,3,4,5,6]

print(a.avg)
