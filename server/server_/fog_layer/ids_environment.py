import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

class IDSEnvironment(gym.Env):
    def __init__(self, df: pd.DataFrame, feature_cols: list):
        super(IDSEnvironment, self).__init__()
        
        self.df = df.reset_index(drop=True)
        self.feature_cols = feature_cols
        
        self.benign_indices = self.df[self.df["label_bin"] == 0].index.tolist()
        self.attack_indices = self.df[self.df["label_bin"] == 1].index.tolist()
        
        # Action space must be 2 (0=Benign, 1=Attack). Escalation is handled by Entropy!
        self.action_space = spaces.Discrete(2)
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(len(feature_cols) + 1,), 
            dtype=np.float32
        )
        
        self.current_idx = 0
        self.threat_level = 0.0
        self.max_threat = 10.0
        self.steps = 0
        self.max_steps = 1000

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.threat_level = 0.0
        self.steps = 0
        self.current_idx = np.random.choice(self.df.index)
        return self.get_obs(), {}

    def get_obs(self):
        row = self.df.iloc[self.current_idx]
        features = row[self.feature_cols].values.astype(np.float32)
        obs = np.append(features, [self.threat_level])
        return obs

    def step(self, action):
        row = self.df.iloc[self.current_idx]
        actual_label = int(row["label_bin"])
        
        reward = 0
        if action == actual_label:
            if actual_label == 1:
                reward = 1.0  
                self.threat_level = max(0.0, self.threat_level - 1.0)
            else:
                reward = 0.5  
        else:
            if actual_label == 1 and action == 0:
                reward = -3.0  
                self.threat_level = min(self.max_threat, self.threat_level + 2.0)
            elif actual_label == 0 and action == 1:
                reward = -0.5  

        self.steps += 1
        terminated = self.steps >= self.max_steps or self.threat_level >= self.max_threat
        truncated = False
        
        base_attack_prob = 0.5
        dynamic_attack_prob = min(0.9, base_attack_prob + (self.threat_level * 0.04))
        
        if np.random.rand() < dynamic_attack_prob and self.attack_indices:
            self.current_idx = np.random.choice(self.attack_indices)
        elif self.benign_indices:
            self.current_idx = np.random.choice(self.benign_indices)
            
        info = {
            "threat_level": self.threat_level,
            "network_crashed": terminated
        }
        
        return self.get_obs(), reward, terminated, truncated, info
