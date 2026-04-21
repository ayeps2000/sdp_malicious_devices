from __future__ import annotations


DYNAMIC_STATE_COLS = [
    "threat_level",
    "service_pressure",
    "cloud_pressure",
    "last_action_idx_norm",
    "recent_novelty",
    "episode_progress",
]

ACTION_CONTAINMENT_STRENGTH = {
    "allow_and_monitor": 0.0,
    "rate_limit": 0.35,
    "mirror_to_deep_inspection": 0.2,
    "quarantine_device": 0.75,
    "block_flow": 0.95,
    "handover_to_cloud_analysis": 0.5,
    "broadcast_local_alert": 0.25,
    "push_temporary_policy_rule": 0.85,
}

ACTION_DISRUPTION_COST = {
    "allow_and_monitor": 0.0,
    "rate_limit": 0.2,
    "mirror_to_deep_inspection": 0.1,
    "quarantine_device": 0.7,
    "block_flow": 0.95,
    "handover_to_cloud_analysis": 0.15,
    "broadcast_local_alert": 0.08,
    "push_temporary_policy_rule": 0.6,
}

NOVEL_RESPONSE_ACTIONS = {
    "mirror_to_deep_inspection",
    "quarantine_device",
    "block_flow",
    "handover_to_cloud_analysis",
    "push_temporary_policy_rule",
}
