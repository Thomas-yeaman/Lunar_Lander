# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 12:57:26 2025

@author: Thomas Yeaman
"""

#%%
import gymnasium as gym

#creates the enviroment, lunar lander in this case
env = gym.make("LunarLander-v3", render_mode="human") 

#observation is the observation space, which is all the possible infomation like the position or speed
#info is a dictionary of something
observation, info= env.reset(seed=42)
print(observation)
print(info)
for _ in range(1000):
    action = env.action_space.sample()
    
    observation, reward, terminated, truncated, info = env.step(action)


    if terminated or truncated:
        observation, info= env.reset()
env.close()