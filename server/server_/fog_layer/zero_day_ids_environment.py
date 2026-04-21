from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from shared.zero_day_defense import ZERO_DAY_ACTIONS, clamp
from shared.zero_day_policy_common import (
    ACTION_CONTAINMENT_STRENGTH,
    ACTION_DISRUPTION_COST,
    DYNAMIC_STATE_COLS,
    NOVEL_RESPONSE_ACTIONS,
)
from shared.zero_day_replay import estimate_reward_target

REQUIRED_CONTEXT_COLS = [
    "actual_label_bin",
    "reward_target",
    "applied_action_idx",
    "expert_constraint_strength",
    "semantic_risk_score",
    "semantic_novelty_score",
    "semantic_severity_score",
    "cloud_used_bin",
]


class ZeroDayIDSEnvironment(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        *,
        max_steps: int = 256,
        seed: int = 42,
    ):
        super().__init__()
        self.render_mode = None

        self.df = df.copy().reset_index(drop=True)
        self.feature_cols = list(feature_cols)
        self.max_steps = max(8, int(max_steps))
        self.seed_value = int(seed)
        self.rng = np.random.default_rng(self.seed_value)

        self._prepare_dataframe()

        obs_dim = len(self.feature_cols) + len(DYNAMIC_STATE_COLS)
        self.action_space = spaces.Discrete(len(ZERO_DAY_ACTIONS))
        self.observation_space = spaces.Box(
            low=np.full(obs_dim, -20.0, dtype=np.float32),
            high=np.full(obs_dim, 20.0, dtype=np.float32),
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self.attack_indices = self.df[self.df["actual_label_bin"] == 1].index.to_numpy(dtype=np.int32)
        self.benign_indices = self.df[self.df["actual_label_bin"] == 0].index.to_numpy(dtype=np.int32)
        self.novel_attack_indices = self.df[
            (self.df["actual_label_bin"] == 1) & (self.df["semantic_novelty_score"] >= 0.6)
        ].index.to_numpy(dtype=np.int32)
        self.high_risk_indices = self.df[
            (self.df["actual_label_bin"] == 1) & (self.df["semantic_risk_score"] >= 0.75)
        ].index.to_numpy(dtype=np.int32)

        self.current_idx = 0
        self.steps = 0
        self.threat_level = 0.0
        self.service_pressure = 0.0
        self.cloud_pressure = 0.0
        self.last_action_idx = 0
        self.recent_novelty = 0.0

    def _prepare_dataframe(self) -> None:
        for col in self.feature_cols + REQUIRED_CONTEXT_COLS:
            if col not in self.df.columns:
                self.df[col] = 0.0
            self.df[col] = pd.to_numeric(self.df[col], errors="coerce").fillna(0.0)

        for action in ZERO_DAY_ACTIONS:
            prior_col = f"expert_prior__{action}"
            if prior_col not in self.df.columns:
                self.df[prior_col] = 0.0
            self.df[prior_col] = pd.to_numeric(self.df[prior_col], errors="coerce").fillna(0.0)

    @staticmethod
    def action_name(action_idx: int) -> str:
        safe_idx = int(np.clip(action_idx, 0, len(ZERO_DAY_ACTIONS) - 1))
        return ZERO_DAY_ACTIONS[safe_idx]

    @staticmethod
    def build_static_observation(row: pd.Series, feature_cols: list[str]) -> np.ndarray:
        features = row[feature_cols].to_numpy(dtype=np.float32)
        dynamic_tail = np.zeros(len(DYNAMIC_STATE_COLS), dtype=np.float32)
        return np.concatenate([features, dynamic_tail]).astype(np.float32)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))

        self.steps = 0
        self.threat_level = 0.15
        self.service_pressure = 0.05
        self.cloud_pressure = 0.05
        self.last_action_idx = 0
        self.recent_novelty = 0.0
        self.current_idx = self._sample_next_index()
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        row = self.df.iloc[self.current_idx]
        feature_values = row[self.feature_cols].to_numpy(dtype=np.float32)
        dynamic_values = np.asarray(
            [
                self.threat_level,
                self.service_pressure,
                self.cloud_pressure,
                self.last_action_idx / max(len(ZERO_DAY_ACTIONS) - 1, 1),
                self.recent_novelty,
                self.steps / max(self.max_steps, 1),
            ],
            dtype=np.float32,
        )
        return np.concatenate([feature_values, dynamic_values]).astype(np.float32)

    def _sample_next_index(self) -> int:
        attack_prob = clamp(
            0.35
            + 0.30 * self.threat_level
            + 0.15 * self.cloud_pressure
            + 0.20 * self.recent_novelty,
            low=0.15,
            high=0.92,
        )
        choose_attack = self.rng.random() < attack_prob and len(self.attack_indices) > 0

        if choose_attack:
            if len(self.high_risk_indices) > 0 and self.rng.random() < 0.45 + 0.25 * self.threat_level:
                return int(self.rng.choice(self.high_risk_indices))
            if len(self.novel_attack_indices) > 0 and self.rng.random() < 0.40 + 0.30 * self.recent_novelty:
                return int(self.rng.choice(self.novel_attack_indices))
            return int(self.rng.choice(self.attack_indices))

        if len(self.benign_indices) > 0:
            return int(self.rng.choice(self.benign_indices))
        if len(self.attack_indices) > 0:
            return int(self.rng.choice(self.attack_indices))
        return int(self.rng.integers(0, len(self.df)))

    def _severity_text(self, row: pd.Series) -> str:
        score = float(row.get("semantic_severity_score", 0.4))
        if score >= 0.8:
            return "high"
        if score >= 0.5:
            return "medium"
        return "low"

    def _expert_alignment(self, row: pd.Series, action_name: str) -> float:
        prior_col = f"expert_prior__{action_name}"
        return clamp(float(row.get(prior_col, 0.0)))

    def _base_reward(self, row: pd.Series, action_name: str, expert_alignment: float) -> float:
        actual_label = int(row.get("actual_label_bin", 1))
        severity = self._severity_text(row)
        final_decision = 0 if action_name == "allow_and_monitor" else 1
        cloud_used = bool(action_name == "handover_to_cloud_analysis")
        return estimate_reward_target(
            actual_label=actual_label,
            applied_action=action_name,
            severity=severity,
            final_decision=final_decision,
            expert_alignment_score=expert_alignment,
            cloud_used=cloud_used,
        )

    def step(self, action: int):
        action_idx = int(action)
        action_name = self.action_name(action_idx)
        row = self.df.iloc[self.current_idx]

        actual_label = int(row.get("actual_label_bin", 1))
        risk_score = clamp(float(row.get("semantic_risk_score", 0.5)))
        novelty_score = clamp(float(row.get("semantic_novelty_score", 0.5)))
        constraint_strength = clamp(float(row.get("expert_constraint_strength", 0.0)))
        expert_alignment = self._expert_alignment(row, action_name)
        containment_strength = ACTION_CONTAINMENT_STRENGTH[action_name]
        disruption_cost = ACTION_DISRUPTION_COST[action_name]

        base_reward = self._base_reward(row, action_name, expert_alignment)
        constraint_penalty = constraint_strength * (1.0 - expert_alignment)

        novelty_bonus = 0.0
        if novelty_score >= 0.6 and action_name in NOVEL_RESPONSE_ACTIONS:
            novelty_bonus = 0.15 + 0.20 * novelty_score

        underreaction_penalty = 0.0
        if actual_label == 1:
            underreaction_penalty = max(0.0, risk_score - containment_strength) * (0.55 + 0.35 * novelty_score)

        false_positive_penalty = 0.0
        if actual_label == 0:
            false_positive_penalty = disruption_cost * (0.55 + 0.45 * self.service_pressure)

        reward = base_reward + novelty_bonus - constraint_penalty - underreaction_penalty - false_positive_penalty

        if actual_label == 1:
            residual_exposure = max(0.0, risk_score + 0.25 * novelty_score - containment_strength)
            self.threat_level = clamp(self.threat_level + 0.35 * residual_exposure - 0.10 * containment_strength)
            self.service_pressure = clamp(self.service_pressure - 0.08 * containment_strength)
        else:
            self.threat_level = clamp(self.threat_level - 0.06 * (1.0 - disruption_cost))
            self.service_pressure = clamp(self.service_pressure + 0.35 * disruption_cost)

        cloud_delta = -0.08
        if action_name == "handover_to_cloud_analysis":
            cloud_delta = 0.25
        elif actual_label == 1 and containment_strength < 0.5:
            cloud_delta = 0.05 + 0.15 * novelty_score
        self.cloud_pressure = clamp(self.cloud_pressure + cloud_delta)

        self.recent_novelty = clamp(0.65 * self.recent_novelty + 0.35 * novelty_score)
        self.last_action_idx = action_idx
        self.steps += 1

        collapse_score = 0.5 * self.threat_level + 0.3 * self.service_pressure + 0.2 * self.cloud_pressure
        terminated = self.steps >= self.max_steps or collapse_score >= 0.98
        truncated = False

        info = {
            "action_name": action_name,
            "actual_label": actual_label,
            "base_reward": round(float(base_reward), 4),
            "constraint_penalty": round(float(constraint_penalty), 4),
            "underreaction_penalty": round(float(underreaction_penalty), 4),
            "false_positive_penalty": round(float(false_positive_penalty), 4),
            "expert_alignment": round(float(expert_alignment), 4),
            "threat_level": round(float(self.threat_level), 4),
            "service_pressure": round(float(self.service_pressure), 4),
            "cloud_pressure": round(float(self.cloud_pressure), 4),
            "collapse_score": round(float(collapse_score), 4),
            "network_collapse": bool(collapse_score >= 0.98),
        }

        self.current_idx = self._sample_next_index()
        return self._get_obs(), float(reward), terminated, truncated, info
