from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from shared.data_loader import FEATURE_COLS
from shared.zero_day_defense import (
    HIGH_RISK_ACTIONS,
    ZERO_DAY_ACTIONS,
    build_semantic_state,
    clamp,
    normalize_action_scores,
    to_float,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
LOG_DIR = os.path.join(ROOT_DIR, "logs")
ZERO_DAY_REPLAY_BUFFER_FILE = os.getenv(
    "ZERO_DAY_REPLAY_BUFFER_FILE",
    os.path.join(LOG_DIR, "zero_day_replay_buffer.csv"),
)
ZERO_DAY_REPLAY_EVENT_FILE = os.getenv(
    "ZERO_DAY_REPLAY_EVENT_FILE",
    os.path.join(LOG_DIR, "zero_day_replay_events.jsonl"),
)

EXPERT_PRIOR_COLS = [f"expert_prior__{action}" for action in ZERO_DAY_ACTIONS]
SEMANTIC_REPLAY_COLS = [
    "semantic_risk_score",
    "semantic_novelty_score",
    "semantic_traffic_pressure",
    "semantic_mobility_pressure",
    "semantic_network_pressure",
    "semantic_attack_context_hits",
    "semantic_benign_context_hits",
    "semantic_nearest_context_distance",
    "semantic_severity_score",
    "topology_city_zone_bucket",
    "topology_base_station_bucket",
    "topology_edge_server_bucket",
    "topology_fog_node_bucket",
]
DECISION_REPLAY_COLS = [
    "expert_policy_available",
    "expert_constraint_strength",
    "expert_js_budget",
    "expert_alignment_score",
    "constraint_cost",
    "drl_action_idx",
    "expert_action_idx",
    "applied_action_idx",
    "expert_used_bin",
    "cloud_used_bin",
    "final_decision_bin",
    "actual_label_bin",
    "reward_target",
    "fog_time_ms",
    "cloud_time_ms",
    "total_latency_ms",
]
ZERO_DAY_REPLAY_FEATURE_COLS = FEATURE_COLS + SEMANTIC_REPLAY_COLS + EXPERT_PRIOR_COLS + [
    "expert_policy_available",
    "expert_constraint_strength",
    "expert_js_budget",
]


def action_to_index(action: str | None) -> int:
    if not action:
        return -1
    try:
        return ZERO_DAY_ACTIONS.index(str(action))
    except ValueError:
        return -1


def stable_bucket(value: str | None, buckets: int = 257) -> int:
    text = str(value or "unknown")
    total = sum(ord(ch) for ch in text)
    return total % buckets


def severity_to_score(severity: str | None) -> float:
    severity_text = str(severity or "").strip().lower()
    if severity_text == "high":
        return 0.9
    if severity_text == "medium":
        return 0.6
    if severity_text == "low":
        return 0.25
    return 0.4


def estimate_reward_target(
    actual_label: int,
    applied_action: str,
    severity: str,
    final_decision: int,
    expert_alignment_score: float,
    cloud_used: bool,
) -> float:
    attack_rewards = {
        "allow_and_monitor": -3.0,
        "rate_limit": 1.2,
        "mirror_to_deep_inspection": 0.8,
        "quarantine_device": 2.4,
        "block_flow": 3.0,
        "handover_to_cloud_analysis": 1.0,
        "broadcast_local_alert": 0.9,
        "push_temporary_policy_rule": 2.0,
    }
    benign_rewards = {
        "allow_and_monitor": 1.0,
        "rate_limit": -0.6,
        "mirror_to_deep_inspection": 0.35,
        "quarantine_device": -2.0,
        "block_flow": -3.0,
        "handover_to_cloud_analysis": -0.15,
        "broadcast_local_alert": -0.8,
        "push_temporary_policy_rule": -1.6,
    }

    if int(actual_label) == 1:
        base_reward = attack_rewards.get(applied_action, -1.0)
    else:
        base_reward = benign_rewards.get(applied_action, -1.0)

    if int(actual_label) == 1 and severity == "high" and applied_action in HIGH_RISK_ACTIONS:
        base_reward += 0.35
    if int(final_decision) != int(actual_label):
        base_reward -= 0.75
    if cloud_used:
        base_reward -= 0.05

    base_reward += 0.2 * clamp(expert_alignment_score)
    return round(base_reward, 4)


def _policy_prior(expert_policy: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(expert_policy, dict):
        return normalize_action_scores({})
    return normalize_action_scores(expert_policy.get("policyPrior", {}))


def _semantic_state(
    attack_record: dict[str, Any],
    translated_flow: dict[str, Any],
    expert_policy: dict[str, Any] | None,
) -> dict[str, Any]:
    if isinstance(expert_policy, dict) and isinstance(expert_policy.get("semanticState"), dict):
        return expert_policy["semanticState"]
    return build_semantic_state(attack_record, translated_flow, [])


def build_zero_day_replay_row(
    attack_record: dict[str, Any],
    translated_flow: dict[str, Any],
    fog_decision: dict[str, Any],
    arbitration: dict[str, Any],
    *,
    actual_label: int,
    final_decision: int,
    decision_source: str,
    fog_time_ms: float,
    cloud_time_ms: float,
    note: str = "",
    expert_policy: dict[str, Any] | None = None,
    cloud_decision: dict[str, Any] | None = None,
    received_at: str | None = None,
) -> dict[str, Any]:
    semantic_state = _semantic_state(attack_record, translated_flow, expert_policy)
    policy_prior = _policy_prior(expert_policy)
    topology = semantic_state.get("topologySnapshot", {}) if isinstance(semantic_state, dict) else {}

    applied_action = str(arbitration.get("appliedAction", "allow_and_monitor"))
    drl_action = arbitration.get("drlAction")
    expert_action = arbitration.get("expertAction")
    expert_alignment_score = clamp(policy_prior.get(applied_action, 0.0))
    constraint_cost = round(1.0 - expert_alignment_score, 4)

    severity = str(semantic_state.get("severity", "medium"))
    cloud_used = bool(cloud_time_ms > 0.0 or "Cloud" in str(decision_source))
    reward_target = estimate_reward_target(
        actual_label=actual_label,
        applied_action=applied_action,
        severity=severity,
        final_decision=final_decision,
        expert_alignment_score=expert_alignment_score,
        cloud_used=cloud_used,
    )

    row = {
        "timestamp": received_at or datetime.now(timezone.utc).isoformat(),
        "virtual_device_id": str(attack_record.get("virtualDeviceId", "unknown-device")),
        "attack_type": str(semantic_state.get("attackType", attack_record.get("attack", {}).get("label", "unknown-attack"))),
        "attack_family": str(semantic_state.get("attackFamily", attack_record.get("attack", {}).get("family", "unknown-attack"))),
        "protocol": str(semantic_state.get("protocol", translated_flow.get("Protocol", translated_flow.get("Protocol Type", "Unknown")))),
        "decision_source": str(decision_source),
        "note": str(note),
        "applied_action": applied_action,
        "drl_action": "" if drl_action is None else str(drl_action),
        "expert_action": "" if expert_action is None else str(expert_action),
        "arbitration_mode": str(arbitration.get("mode", "unknown")),
        "expert_policy_available": int(bool(expert_policy)),
        "expert_constraint_strength": to_float((expert_policy or {}).get("constraintStrength", 0.0)),
        "expert_js_budget": to_float((expert_policy or {}).get("jsBudget", 0.0)),
        "expert_alignment_score": expert_alignment_score,
        "constraint_cost": constraint_cost,
        "drl_action_idx": action_to_index(None if drl_action is None else str(drl_action)),
        "expert_action_idx": action_to_index(None if expert_action is None else str(expert_action)),
        "applied_action_idx": action_to_index(applied_action),
        "expert_used_bin": int(bool(expert_policy) and applied_action == str(expert_action or "")),
        "cloud_used_bin": int(cloud_used),
        "final_decision_bin": int(final_decision),
        "actual_label_bin": int(actual_label),
        "reward_target": reward_target,
        "fog_time_ms": round(float(fog_time_ms), 4),
        "cloud_time_ms": round(float(cloud_time_ms), 4),
        "total_latency_ms": round(float(fog_time_ms + cloud_time_ms), 4),
        "semantic_risk_score": to_float(semantic_state.get("riskScore", 0.0)),
        "semantic_novelty_score": to_float(semantic_state.get("noveltyScore", 0.0)),
        "semantic_traffic_pressure": to_float(semantic_state.get("trafficPressure", 0.0)),
        "semantic_mobility_pressure": to_float(semantic_state.get("mobilityPressure", 0.0)),
        "semantic_network_pressure": to_float(semantic_state.get("networkPressure", 0.0)),
        "semantic_attack_context_hits": to_float(semantic_state.get("attackContextHits", 0.0)),
        "semantic_benign_context_hits": to_float(semantic_state.get("benignContextHits", 0.0)),
        "semantic_nearest_context_distance": to_float(semantic_state.get("nearestContextDistance", 1.0), 1.0),
        "semantic_severity_score": severity_to_score(severity),
        "topology_city_zone_bucket": stable_bucket(topology.get("cityZone")),
        "topology_base_station_bucket": stable_bucket(topology.get("baseStationId")),
        "topology_edge_server_bucket": stable_bucket(topology.get("edgeServerId")),
        "topology_fog_node_bucket": stable_bucket(topology.get("fogNodeId")),
    }

    for col in FEATURE_COLS:
        row[col] = to_float(translated_flow.get(col, 0.0))

    for action in ZERO_DAY_ACTIONS:
        row[f"expert_prior__{action}"] = round(policy_prior.get(action, 0.0), 6)

    if cloud_decision:
        row["cloud_label"] = int(cloud_decision.get("label", final_decision))
        row["cloud_reason"] = str(cloud_decision.get("reason", ""))
    else:
        row["cloud_label"] = ""
        row["cloud_reason"] = ""

    return row


def append_zero_day_replay_sample(
    attack_record: dict[str, Any],
    translated_flow: dict[str, Any],
    fog_decision: dict[str, Any],
    arbitration: dict[str, Any],
    *,
    actual_label: int,
    final_decision: int,
    decision_source: str,
    fog_time_ms: float,
    cloud_time_ms: float,
    note: str = "",
    expert_policy: dict[str, Any] | None = None,
    cloud_decision: dict[str, Any] | None = None,
    received_at: str | None = None,
) -> dict[str, Any]:
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)

    row = build_zero_day_replay_row(
        attack_record,
        translated_flow,
        fog_decision,
        arbitration,
        actual_label=actual_label,
        final_decision=final_decision,
        decision_source=decision_source,
        fog_time_ms=fog_time_ms,
        cloud_time_ms=cloud_time_ms,
        note=note,
        expert_policy=expert_policy,
        cloud_decision=cloud_decision,
        received_at=received_at,
    )

    header = not os.path.exists(ZERO_DAY_REPLAY_BUFFER_FILE)
    pd.DataFrame([row]).to_csv(
        ZERO_DAY_REPLAY_BUFFER_FILE,
        mode="a",
        header=header,
        index=False,
    )

    event_record = {
        "timestamp": row["timestamp"],
        "attackRecord": attack_record,
        "translatedFlow": translated_flow,
        "fogDecision": fog_decision,
        "cloudDecision": cloud_decision,
        "expertPolicy": expert_policy,
        "arbitration": arbitration,
        "replayRow": row,
    }
    with open(ZERO_DAY_REPLAY_EVENT_FILE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(event_record) + "\n")

    return row


def load_zero_day_replay_buffer(path: str | None = None) -> pd.DataFrame:
    target = path or ZERO_DAY_REPLAY_BUFFER_FILE
    if not os.path.exists(target):
        return pd.DataFrame()

    df = pd.read_csv(target)
    numeric_cols = FEATURE_COLS + SEMANTIC_REPLAY_COLS + EXPERT_PRIOR_COLS + DECISION_REPLAY_COLS
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    return df
