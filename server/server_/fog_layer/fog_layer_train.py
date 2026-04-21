import numpy as np
import os
import sys
from stable_baselines3 import DQN
from ids_environment import IDSEnvironment

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from shared.data_loader import load_sdp_dataset, get_balanced_sample, FEATURE_COLS

MODEL_DIR = os.path.join(BASE_DIR, "../models")
MODEL_PATH = os.path.join(MODEL_DIR, "fog_layer_dqn")
SCALER_PATH = os.path.join(MODEL_DIR, "fog_scaler.npz")

def train_fog_layer():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    df = load_sdp_dataset("train", remove_zero_days=True)
    if df.empty: return
    
    df_train = get_balanced_sample(df, n_per_class=5000)
    
    print("[Fog Layer] Calculating normalization statistics...")
    mean = df_train[FEATURE_COLS].mean()
    std = df_train[FEATURE_COLS].std().replace(0, 1)
    
    np.savez(SCALER_PATH, mean=mean.values, std=std.values)
    df_train[FEATURE_COLS] = (df_train[FEATURE_COLS] - mean) / std

    print("[Fog Layer] Initializing DRL Agent...")
    env = IDSEnvironment(df_train, FEATURE_COLS)
    
    model = DQN("MlpPolicy", env, learning_rate=0.001, buffer_size=100000, learning_starts=1000, batch_size=64, gamma=0.99, exploration_fraction=0.5, exploration_final_eps=0.05, verbose=1, device="cpu")
    
    print("[Fog Layer] Training started. This may take a few minutes...")
    model.learn(total_timesteps=50000)
    
    model.save(MODEL_PATH)
    print(f"[Fog Layer] Training complete. Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train_fog_layer()
