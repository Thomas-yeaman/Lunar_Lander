# -*- coding: utf-8 -*-
"""
Created on Tue Nov 25 12:57:26 2025

@author: Thomas Yeaman
"""

#%%
import gymnasium as gym

#creates the enviroment, lunar lander in this case
env = gym.make("CartPole-v1", render_mode="human") 

#observation is the observation space, which is all the possible infomation like the position or speed
#[position, velocity, andgle, angle velocity]
observation, info= env.reset(seed=42)

for _ in range(1000):
    #action space is all the differnt ranges of actions which can be preformed
    action = env.action_space.sample()
    
    
    #setp applies the action to the space    
    observation, reward, terminated, truncated, info = env.step(action)

    print(observation)
    print(info)
    if terminated or truncated:
        observation, info= env.reset()
env.close()