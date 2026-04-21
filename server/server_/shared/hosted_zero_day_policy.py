from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from stable_baselines3 import DQN

from shared.data_loader import FEATURE_COLS
from shared.zero_day_defense import (
    ZERO_DAY_ACTIONS,
    build_semantic_state,
    clamp,
    label_to_default_action,
    normalize_action_scores,
    protective_fallback_action,
    to_float,
)
from shared.zero_day_policy_common import DYNAMIC_STATE_COLS
from shared.zero_day_replay import EXPERT_PRIOR_COLS, SEMANTIC_REPLAY_COLS, ZERO_DAY_REPLAY_FEATURE_COLS, stable_bucket


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(ROOT_DIR, "models")
ZERO_DAY_MODEL_PATH = os.path.join(MODEL_DIR, "zero_day_fog_dqn")
ZERO_DAY_SCALER_PATH = os.path.join(MODEL_DIR, "zero_day_fog_scaler.npz")


def _policy_prior(expert_policy: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(expert_policy, dict):
        return normalize_action_scores({})
    return normalize_action_scores(expert_policy.get("policyPrior", {}))


def build_zero_day_feature_row(
    attack_record: dict[str, Any],
    translated_flow: dict[str, Any],
    expert_policy: dict[str, Any] | None = None,
) -> dict[str, float]:
    semantic_state = (
        expert_policy.get("semanticState", {})
        if isinstance(expert_policy, dict) and isinstance(expert_policy.get("semanticState"), dict)
        else build_semantic_state(attack_record, translated_flow, [])
    )
    topology = semantic_state.get("topologySnapshot", {}) if isinstance(semantic_state, dict) else {}
    severity = str(semantic_state.get("severity", "medium"))
    policy_prior = _policy_prior(expert_policy)

    row: dict[str, float] = {}
    for col in FEATURE_COLS:
        row[col] = to_float(translated_flow.get(col, 0.0))

    row.update(
        {
            "semantic_risk_score": to_float(semantic_state.get("riskScore", 0.0)),
            "semantic_novelty_score": to_float(semantic_state.get("noveltyScore", 0.0)),
            "semantic_traffic_pressure": to_float(semantic_state.get("trafficPressure", 0.0)),
            "semantic_mobility_pressure": to_float(semantic_state.get("mobilityPressure", 0.0)),
            "semantic_network_pressure": to_float(semantic_state.get("networkPressure", 0.0)),
            "semantic_attack_context_hits": to_float(semantic_state.get("attackContextHits", 0.0)),
            "semantic_benign_context_hits": to_float(semantic_state.get("benignContextHits", 0.0)),
            "semantic_nearest_context_distance": to_float(semantic_state.get("nearestContextDistance", 1.0), 1.0),
            "semantic_severity_score": 0.9 if severity == "high" else 0.6 if severity == "medium" else 0.25,
            "topology_city_zone_bucket": stable_bucket(topology.get("cityZone")),
            "topology_base_station_bucket": stable_bucket(topology.get("baseStationId")),
            "topology_edge_server_bucket": stable_bucket(topology.get("edgeServerId")),
            "topology_fog_node_bucket": stable_bucket(topology.get("fogNodeId")),
            "expert_policy_available": float(int(bool(expert_policy))),
            "expert_constraint_strength": to_float((expert_policy or {}).get("constraintStrength", 0.0)),
            "expert_js_budget": to_float((expert_policy or {}).get("jsBudget", 0.0)),
        }
    )

    for action in ZERO_DAY_ACTIONS:
        row[f"expert_prior__{action}"] = float(policy_prior.get(action, 0.0))

    for col in SEMANTIC_REPLAY_COLS + EXPERT_PRIOR_COLS + ["expert_policy_available", "expert_constraint_strength", "expert_js_budget"]:
        row.setdefault(col, 0.0)

    return {col: float(row.get(col, 0.0)) for col in ZERO_DAY_REPLAY_FEATURE_COLS}


def heuristic_zero_day_action(
    attack_record: dict[str, Any],
    translated_flow: dict[str, Any],
    expert_policy: dict[str, Any] | None = None,
) -> str:
    semantic_state = (
        expert_policy.get("semanticState", {})
        if isinstance(expert_policy, dict) and isinstance(expert_policy.get("semanticState"), dict)
        else build_semantic_state(attack_record, translated_flow, [])
    )
    risk_score = clamp(to_float(semantic_state.get("riskScore", 0.0)))
    novelty_score = clamp(to_float(semantic_state.get("noveltyScore", 0.0)))

    if isinstance(expert_policy, dict) and expert_policy.get("expertAction"):
        expert_action = str(expert_policy["expertAction"])
        if expert_action in ZERO_DAY_ACTIONS:
            return expert_action

    if risk_score >= 0.85:
        return "block_flow"
    if risk_score >= 0.65 or novelty_score >= 0.7:
        return "quarantine_device"
    if novelty_score >= 0.5:
        return "mirror_to_deep_inspection"

    default_action = label_to_default_action(1, attack_record, translated_flow)
    if risk_score < 0.25:
        return "allow_and_monitor"
    return default_action or protective_fallback_action(attack_record, translated_flow)


class LocalZeroDayDrlPolicyRuntime:
    def __init__(self):
        self.model = None
        self.mean = None
        self.std = None

        try:
            if os.path.exists(f"{ZERO_DAY_MODEL_PATH}.zip") and os.path.exists(ZERO_DAY_SCALER_PATH):
                self.model = DQN.load(ZERO_DAY_MODEL_PATH)
                with np.load(ZERO_DAY_SCALER_PATH, allow_pickle=True) as scaler:
                    self.mean = np.asarray(scaler["mean"], dtype=np.float32)
                    raw_std = np.asarray(scaler["std"], dtype=np.float32)
                    self.std = np.where(raw_std == 0, 1.0, raw_std)
        except Exception as error:
            print(f"[Hosted DRL Warning] Failed to load zero-day DRL model: {error}")
            self.model = None
            self.mean = None
            self.std = None

    @property
    def available(self) -> bool:
        return self.model is not None and self.mean is not None and self.std is not None

    def _build_observation(
        self,
        feature_row: dict[str, float],
        agent_state: dict[str, Any] | None,
    ) -> np.ndarray:
        values = np.asarray([to_float(feature_row.get(col, 0.0)) for col in ZERO_DAY_REPLAY_FEATURE_COLS], dtype=np.float32)
        scaled = (values - self.mean) / self.std
        state = agent_state or {}
        dynamic = np.asarray(
            [
                clamp(to_float(state.get("threat_level", 0.15))),
                clamp(to_float(state.get("service_pressure", 0.05))),
                clamp(to_float(state.get("cloud_pressure", 0.05))),
                clamp(to_float(state.get("last_action_idx_norm", 0.0))),
                clamp(to_float(state.get("recent_novelty", 0.0))),
                clamp(to_float(state.get("episode_progress", 0.0))),
            ],
            dtype=np.float32,
        )
        return np.concatenate([scaled, dynamic]).astype(np.float32)

    def predict(
        self,
        attack_record: dict[str, Any],
        translated_flow: dict[str, Any],
        *,
        fog_node_id: str,
        agent_state: dict[str, Any] | None,
        expert_policy: dict[str, Any] | None = None,
        routing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        feature_row = build_zero_day_feature_row(attack_record, translated_flow, expert_policy=expert_policy)

        if not self.available:
            action = heuristic_zero_day_action(attack_record, translated_flow, expert_policy)
            return {
                "fogNodeId": fog_node_id,
                "action": action,
                "actionIndex": ZERO_DAY_ACTIONS.index(action),
                "confidence": round(float(_policy_prior(expert_policy).get(action, 0.5)), 4),
                "policySource": "heuristic_zero_day_policy_fallback",
                "featureRow": feature_row,
                "agentState": dict(agent_state or {}),
            }

        obs = self._build_observation(feature_row, agent_state)
        action_idx, _ = self.model.predict(obs, deterministic=True)
        action_idx = int(action_idx)
        action = ZERO_DAY_ACTIONS[action_idx]

        confidence = 0.5
        q_values = None
        try:
            with torch.no_grad():
                obs_tensor = torch.tensor(obs.reshape(1, -1), dtype=torch.float32)
                q_values = self.model.q_net(obs_tensor).detach().cpu().numpy()[0].tolist()
            ordered = sorted(float(v) for v in q_values)
            if len(ordered) >= 2:
                margin = ordered[-1] - ordered[-2]
                confidence = float(clamp(1.0 / (1.0 + np.exp(-margin))))
        except Exception:
            q_values = None

        return {
            "fogNodeId": fog_node_id,
            "action": action,
            "actionIndex": action_idx,
            "confidence": round(float(confidence), 4),
            "policySource": "local_zero_day_drl_runtime",
            "qValues": q_values,
            "featureRow": feature_row,
            "agentState": dict(agent_state or {}),
            "routing": routing or {},
        }


def normalize_drl_response(
    response_body: dict[str, Any],
    *,
    fallback_action: str = "mirror_to_deep_inspection",
) -> dict[str, Any]:
    action = str(response_body.get("action", fallback_action))
    if action not in ZERO_DAY_ACTIONS:
        action = fallback_action

    try:
        action_index = int(response_body.get("actionIndex", ZERO_DAY_ACTIONS.index(action)))
    except Exception:
        action_index = ZERO_DAY_ACTIONS.index(action)

    if action_index < 0 or action_index >= len(ZERO_DAY_ACTIONS):
        action_index = ZERO_DAY_ACTIONS.index(action)

    return {
        **response_body,
        "action": action,
        "actionIndex": action_index,
        "confidence": round(float(to_float(response_body.get("confidence", 0.5), 0.5)), 4),
    }
