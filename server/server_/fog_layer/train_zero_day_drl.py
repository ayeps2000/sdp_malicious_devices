from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from stable_baselines3 import DQN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from build_zero_day_replay_dataset import export_zero_day_replay_dataset
from shared.zero_day_defense import ZERO_DAY_ACTIONS
from shared.zero_day_replay import ZERO_DAY_REPLAY_BUFFER_FILE, ZERO_DAY_REPLAY_FEATURE_COLS
from zero_day_ids_environment import DYNAMIC_STATE_COLS, ZeroDayIDSEnvironment


DEFAULT_DATASET_DIR = os.path.join(ROOT_DIR, "data", "zero_day_replay")
MODEL_DIR = os.path.join(ROOT_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "zero_day_fog_dqn")
SCALER_PATH = os.path.join(MODEL_DIR, "zero_day_fog_scaler.npz")
METADATA_PATH = os.path.join(MODEL_DIR, "zero_day_fog_metadata.json")


def load_split_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def maybe_prepare_dataset(
    dataset_dir: str,
    source_buffer: str,
    *,
    min_rows: int,
    force_rebuild: bool,
    seed: int,
) -> None:
    required_paths = [
        os.path.join(dataset_dir, "train.csv"),
        os.path.join(dataset_dir, "validation.csv"),
        os.path.join(dataset_dir, "test.csv"),
    ]
    if not force_rebuild and all(os.path.exists(path) for path in required_paths):
        return

    export_zero_day_replay_dataset(
        source_buffer,
        dataset_dir,
        min_rows=min_rows,
        seed=seed,
    )


def ensure_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in ZERO_DAY_REPLAY_FEATURE_COLS:
        if col not in result.columns:
            result[col] = 0.0
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0.0)

    for col in ["actual_label_bin", "applied_action_idx", "expert_action_idx"]:
        if col not in result.columns:
            result[col] = 0.0
        result[col] = pd.to_numeric(result[col], errors="coerce").fillna(0.0)

    if "applied_action" not in result.columns:
        result["applied_action"] = result["applied_action_idx"].apply(
            lambda idx: ZERO_DAY_ACTIONS[int(idx)] if 0 <= int(idx) < len(ZERO_DAY_ACTIONS) else "allow_and_monitor"
        )

    return result


def compute_feature_scaler(train_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    mean = train_df[ZERO_DAY_REPLAY_FEATURE_COLS].mean().to_numpy(dtype=np.float32)
    std = train_df[ZERO_DAY_REPLAY_FEATURE_COLS].std().replace(0, 1).fillna(1).to_numpy(dtype=np.float32)
    std = np.where(std == 0, 1.0, std)
    return mean, std


def apply_feature_scaler(df: pd.DataFrame, mean: np.ndarray, std: np.ndarray) -> pd.DataFrame:
    result = ensure_feature_columns(df)
    result[ZERO_DAY_REPLAY_FEATURE_COLS] = (
        result[ZERO_DAY_REPLAY_FEATURE_COLS].to_numpy(dtype=np.float32) - mean
    ) / std
    return result


def evaluate_env_policy(
    model: DQN,
    df: pd.DataFrame,
    *,
    episodes: int,
    max_steps: int,
    seed: int,
) -> dict[str, float]:
    if df.empty:
        return {}

    env = ZeroDayIDSEnvironment(df, ZERO_DAY_REPLAY_FEATURE_COLS, max_steps=max_steps, seed=seed)
    episode_rewards = []
    collapse_count = 0
    total_steps = 0
    total_alignment = 0.0

    for episode_idx in range(max(1, episodes)):
        obs, _ = env.reset(seed=seed + episode_idx)
        terminated = False
        truncated = False
        total_reward = 0.0
        episode_steps = 0
        last_info = {}

        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            total_reward += float(reward)
            episode_steps += 1
            total_alignment += float(info.get("expert_alignment", 0.0))
            last_info = info

        total_steps += episode_steps
        collapse_count += int(bool(last_info.get("network_collapse", False)))
        episode_rewards.append(total_reward / max(episode_steps, 1))

    return {
        "avg_step_reward": round(float(np.mean(episode_rewards)), 4),
        "avg_episode_steps": round(float(total_steps / max(len(episode_rewards), 1)), 2),
        "avg_expert_alignment": round(float(total_alignment / max(total_steps, 1)), 4),
        "collapse_rate": round(float(collapse_count / max(len(episode_rewards), 1)), 4),
    }


def evaluate_static_split(model: DQN, df: pd.DataFrame) -> dict[str, object]:
    if df.empty:
        return {}

    predicted_actions = []
    for _, row in df.iterrows():
        obs = ZeroDayIDSEnvironment.build_static_observation(row, ZERO_DAY_REPLAY_FEATURE_COLS)
        action, _ = model.predict(obs, deterministic=True)
        predicted_actions.append(int(action))

    predicted = pd.Series(predicted_actions, index=df.index, dtype=np.int32)
    applied = pd.to_numeric(df.get("applied_action_idx", -1), errors="coerce").fillna(-1).astype(np.int32)
    actual = pd.to_numeric(df.get("actual_label_bin", 1), errors="coerce").fillna(1).astype(np.int32)

    allow_idx = ZERO_DAY_ACTIONS.index("allow_and_monitor")
    intervention_mask = predicted != allow_idx

    attack_mask = actual == 1
    benign_mask = actual == 0

    metrics = {
        "applied_action_match_rate": round(float((predicted == applied).mean()), 4),
        "attack_intervention_rate": round(float(intervention_mask[attack_mask].mean()), 4) if attack_mask.any() else 0.0,
        "benign_allow_rate": round(float((predicted[benign_mask] == allow_idx).mean()), 4) if benign_mask.any() else 0.0,
        "predicted_action_distribution": {
            action_name: int(count)
            for action_name, count in Counter(
                ZERO_DAY_ACTIONS[idx] if 0 <= idx < len(ZERO_DAY_ACTIONS) else "unknown"
                for idx in predicted.tolist()
            ).items()
        },
    }

    expert_idx = pd.to_numeric(df.get("expert_action_idx", -1), errors="coerce").fillna(-1).astype(np.int32)
    expert_mask = expert_idx >= 0
    if expert_mask.any():
        metrics["expert_action_match_rate"] = round(float((predicted[expert_mask] == expert_idx[expert_mask]).mean()), 4)

    return metrics


def save_training_artifacts(
    mean: np.ndarray,
    std: np.ndarray,
    dataset_dir: str,
    training_config: dict[str, object],
    metrics: dict[str, object],
) -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    np.savez(
        SCALER_PATH,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        feature_cols=np.asarray(ZERO_DAY_REPLAY_FEATURE_COLS, dtype=object),
        dynamic_state_cols=np.asarray(DYNAMIC_STATE_COLS, dtype=object),
        action_names=np.asarray(ZERO_DAY_ACTIONS, dtype=object),
    )

    metadata = {
        "dataset_dir": dataset_dir,
        "model_path": MODEL_PATH,
        "scaler_path": SCALER_PATH,
        "feature_count": len(ZERO_DAY_REPLAY_FEATURE_COLS),
        "dynamic_state_count": len(DYNAMIC_STATE_COLS),
        "action_names": ZERO_DAY_ACTIONS,
        "training_config": training_config,
        "metrics": metrics,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def train_zero_day_drl(args: argparse.Namespace) -> dict[str, object]:
    maybe_prepare_dataset(
        args.dataset_dir,
        args.source_buffer,
        min_rows=args.min_rows,
        force_rebuild=args.rebuild_dataset,
        seed=args.seed,
    )

    train_df = ensure_feature_columns(load_split_csv(os.path.join(args.dataset_dir, "train.csv")))
    validation_df = ensure_feature_columns(load_split_csv(os.path.join(args.dataset_dir, "validation.csv")))
    test_df = ensure_feature_columns(load_split_csv(os.path.join(args.dataset_dir, "test.csv")))

    if train_df.empty:
        raise ValueError("Zero-day training dataset is empty. Collect replay samples first.")

    mean, std = compute_feature_scaler(train_df)
    train_scaled = apply_feature_scaler(train_df, mean, std)
    validation_scaled = apply_feature_scaler(validation_df, mean, std) if not validation_df.empty else pd.DataFrame()
    test_scaled = apply_feature_scaler(test_df, mean, std) if not test_df.empty else pd.DataFrame()

    env = ZeroDayIDSEnvironment(
        train_scaled,
        ZERO_DAY_REPLAY_FEATURE_COLS,
        max_steps=args.max_steps,
        seed=args.seed,
    )

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        gamma=args.gamma,
        train_freq=args.train_freq,
        target_update_interval=args.target_update_interval,
        exploration_fraction=args.exploration_fraction,
        exploration_final_eps=args.exploration_final_eps,
        verbose=1,
        device="cpu",
        seed=args.seed,
    )

    model.learn(total_timesteps=args.total_timesteps)
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)

    metrics = {
        "train_env": evaluate_env_policy(
            model,
            train_scaled,
            episodes=args.eval_episodes,
            max_steps=args.max_steps,
            seed=args.seed,
        ),
        "validation_env": evaluate_env_policy(
            model,
            validation_scaled,
            episodes=args.eval_episodes,
            max_steps=args.max_steps,
            seed=args.seed + 100,
        ),
        "validation_static": evaluate_static_split(model, validation_scaled),
        "test_static": evaluate_static_split(model, test_scaled),
    }

    training_config = {
        "total_timesteps": args.total_timesteps,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "buffer_size": args.buffer_size,
        "learning_starts": args.learning_starts,
        "batch_size": args.batch_size,
        "gamma": args.gamma,
        "train_freq": args.train_freq,
        "target_update_interval": args.target_update_interval,
        "exploration_fraction": args.exploration_fraction,
        "exploration_final_eps": args.exploration_final_eps,
        "seed": args.seed,
        "dataset_rows": {
            "train": int(len(train_scaled)),
            "validation": int(len(validation_scaled)),
            "test": int(len(test_scaled)),
        },
    }
    save_training_artifacts(mean, std, args.dataset_dir, training_config, metrics)

    return {
        "model_path": MODEL_PATH,
        "scaler_path": SCALER_PATH,
        "metadata_path": METADATA_PATH,
        "metrics": metrics,
        "training_config": training_config,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the replay-driven zero-day DRL policy for the fog layer.")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR, help="Directory holding train/validation/test replay splits.")
    parser.add_argument("--source-buffer", default=ZERO_DAY_REPLAY_BUFFER_FILE, help="Replay buffer CSV used to build dataset splits when missing.")
    parser.add_argument("--rebuild-dataset", action="store_true", help="Rebuild the dataset splits from the replay buffer before training.")
    parser.add_argument("--min-rows", type=int, default=50, help="Minimum replay rows required when preparing dataset splits.")
    parser.add_argument("--total-timesteps", type=int, default=40000, help="Total DQN training timesteps.")
    parser.add_argument("--max-steps", type=int, default=192, help="Maximum steps per training episode.")
    parser.add_argument("--eval-episodes", type=int, default=10, help="Episode count for environment evaluation.")
    parser.add_argument("--learning-rate", type=float, default=5e-4, help="DQN learning rate.")
    parser.add_argument("--buffer-size", type=int, default=50000, help="Replay buffer size for DQN.")
    parser.add_argument("--learning-starts", type=int, default=500, help="Warm-up steps before DQN updates.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size for DQN updates.")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor.")
    parser.add_argument("--train-freq", type=int, default=4, help="Training frequency passed to DQN.")
    parser.add_argument("--target-update-interval", type=int, default=500, help="Target-network update interval.")
    parser.add_argument("--exploration-fraction", type=float, default=0.35, help="Fraction of training spent annealing exploration.")
    parser.add_argument("--exploration-final-eps", type=float, default=0.05, help="Final epsilon for exploration schedule.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_zero_day_drl(args)
    print("[Zero-Day DRL] Training complete.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
