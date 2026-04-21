from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from shared.zero_day_replay import (
    ZERO_DAY_REPLAY_BUFFER_FILE,
    ZERO_DAY_REPLAY_FEATURE_COLS,
    load_zero_day_replay_buffer,
)


DEFAULT_OUTPUT_DIR = os.path.join(ROOT_DIR, "data", "zero_day_replay")


def stratified_split(
    df: pd.DataFrame,
    *,
    label_col: str = "actual_label_bin",
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_parts = []
    validation_parts = []
    test_parts = []

    for _, group in df.groupby(label_col):
        group = group.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(group)
        n_train = int(round(n * train_ratio))
        n_validation = int(round(n * validation_ratio))

        if n >= 3:
            n_train = max(1, min(n_train, n - 2))
            n_validation = max(1, min(n_validation, n - n_train - 1))
        elif n == 2:
            n_train = 1
            n_validation = 0
        else:
            n_train = 1
            n_validation = 0

        train_parts.append(group.iloc[:n_train])
        validation_parts.append(group.iloc[n_train:n_train + n_validation])
        test_parts.append(group.iloc[n_train + n_validation:])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    validation_df = pd.concat(validation_parts, ignore_index=True) if validation_parts else pd.DataFrame()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()

    if not train_df.empty:
        train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if not validation_df.empty:
        validation_df = validation_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if not test_df.empty:
        test_df = test_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return train_df, validation_df, test_df


def ensure_dataset_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    for col in ZERO_DAY_REPLAY_FEATURE_COLS:
        if col not in result.columns:
            result[col] = 0.0

    if "label_bin" not in result.columns:
        result["label_bin"] = result.get("actual_label_bin", 1)

    ordered_cols = [
        *ZERO_DAY_REPLAY_FEATURE_COLS,
        "label_bin",
        "reward_target",
        "applied_action_idx",
        "actual_label_bin",
        "final_decision_bin",
        "timestamp",
        "attack_type",
        "decision_source",
        "applied_action",
        "arbitration_mode",
        "expert_policy_available",
    ]
    ordered_cols = [col for col in ordered_cols if col in result.columns]
    remainder = [col for col in result.columns if col not in ordered_cols]
    return result[ordered_cols + remainder]


def export_zero_day_replay_dataset(
    source_path: str,
    output_dir: str,
    *,
    expert_only: bool = False,
    min_rows: int = 1,
    seed: int = 42,
) -> dict[str, object]:
    df = load_zero_day_replay_buffer(source_path)
    if df.empty:
        raise ValueError(f"No replay samples found at {source_path}")

    if expert_only:
        df = df[df["expert_policy_available"] == 1].reset_index(drop=True)

    if len(df) < min_rows:
        raise ValueError(f"Replay buffer has {len(df)} rows, below min_rows={min_rows}")

    df = ensure_dataset_columns(df)
    train_df, validation_df, test_df = stratified_split(df, seed=seed)

    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.csv")
    validation_path = os.path.join(output_dir, "validation.csv")
    test_path = os.path.join(output_dir, "test.csv")
    metadata_path = os.path.join(output_dir, "metadata.json")

    train_df.to_csv(train_path, index=False)
    validation_df.to_csv(validation_path, index=False)
    test_df.to_csv(test_path, index=False)

    metadata = {
        "source_path": source_path,
        "expert_only": expert_only,
        "seed": seed,
        "feature_count": len(ZERO_DAY_REPLAY_FEATURE_COLS),
        "feature_columns": ZERO_DAY_REPLAY_FEATURE_COLS,
        "row_count": len(df),
        "splits": {
            "train": len(train_df),
            "validation": len(validation_df),
            "test": len(test_df),
        },
        "label_distribution": {
            str(label): int(count)
            for label, count in df["actual_label_bin"].value_counts().to_dict().items()
        },
        "action_distribution": {
            str(action): int(count)
            for action, count in df["applied_action"].value_counts().to_dict().items()
        },
    }
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return metadata


def main():
    parser = argparse.ArgumentParser(description="Build train/validation/test datasets from zero-day replay logs.")
    parser.add_argument("--source", default=ZERO_DAY_REPLAY_BUFFER_FILE, help="Path to the replay buffer CSV.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for generated dataset splits.")
    parser.add_argument("--expert-only", action="store_true", help="Keep only samples that include expert policy guidance.")
    parser.add_argument("--min-rows", type=int, default=10, help="Minimum rows required to build dataset splits.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling and splitting.")
    args = parser.parse_args()

    metadata = export_zero_day_replay_dataset(
        args.source,
        args.output_dir,
        expert_only=args.expert_only,
        min_rows=args.min_rows,
        seed=args.seed,
    )

    print("[Zero-Day Replay] Dataset exported successfully.")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
