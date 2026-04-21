from __future__ import annotations

import os
import sys
import time
from typing import Any


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from shared.hosted_zero_day_policy import LocalZeroDayDrlPolicyRuntime, build_zero_day_feature_row
from shared.zero_day_defense import ZERO_DAY_ACTIONS, build_semantic_state, clamp, normalize_action_scores, to_float


class StaticDemoDrlModel:
    def __init__(
        self,
        *,
        latency_ms: float = 85.0,
        prefer_trained_runtime: bool = True,
        profile_name: str = "local_demo",
    ):
        self.latency_ms = max(0.0, float(latency_ms))
        self.prefer_trained_runtime = bool(prefer_trained_runtime)
        self.profile_name = profile_name
        self.trained_runtime = LocalZeroDayDrlPolicyRuntime() if self.prefer_trained_runtime else None

    def _score_actions(
        self,
        attack_record: dict[str, Any],
        translated_flow: dict[str, Any],
        *,
        agent_state: dict[str, Any] | None,
        expert_policy: dict[str, Any] | None,
        trained_action: str | None,
    ) -> dict[str, float]:
        semantic_state = (
            expert_policy.get("semanticState", {})
            if isinstance(expert_policy, dict) and isinstance(expert_policy.get("semanticState"), dict)
            else build_semantic_state(attack_record, translated_flow, [])
        )
        expert_prior = normalize_action_scores((expert_policy or {}).get("policyPrior", {}))

        risk = clamp(to_float(semantic_state.get("riskScore", 0.5)))
        novelty = clamp(to_float(semantic_state.get("noveltyScore", 0.5)))
        threat = clamp(to_float((agent_state or {}).get("threat_level", 0.15)))
        service_pressure = clamp(to_float((agent_state or {}).get("service_pressure", 0.05)))
        cloud_pressure = clamp(to_float((agent_state or {}).get("cloud_pressure", 0.05)))

        raw_scores = {action: 0.03 + (0.56 * expert_prior.get(action, 0.0)) for action in ZERO_DAY_ACTIONS}

        if trained_action in ZERO_DAY_ACTIONS:
            raw_scores[trained_action] += 0.24

        if risk >= 0.82:
            raw_scores["block_flow"] += 0.24
            raw_scores["quarantine_device"] += 0.18
        elif risk >= 0.58:
            raw_scores["quarantine_device"] += 0.18
            raw_scores["rate_limit"] += 0.10
            raw_scores["mirror_to_deep_inspection"] += 0.08
        else:
            raw_scores["allow_and_monitor"] += 0.14
            raw_scores["mirror_to_deep_inspection"] += 0.09

        if novelty >= 0.72:
            raw_scores["mirror_to_deep_inspection"] += 0.15
            raw_scores["handover_to_cloud_analysis"] += 0.12
            raw_scores["push_temporary_policy_rule"] += 0.08

        if threat >= 0.65:
            raw_scores["broadcast_local_alert"] += 0.08
            raw_scores["push_temporary_policy_rule"] += 0.06

        if service_pressure >= 0.60 and risk < 0.84:
            raw_scores["block_flow"] = max(0.0, raw_scores["block_flow"] - 0.12)
            raw_scores["rate_limit"] += 0.14
            raw_scores["mirror_to_deep_inspection"] += 0.08

        if cloud_pressure >= 0.72:
            raw_scores["handover_to_cloud_analysis"] = max(0.0, raw_scores["handover_to_cloud_analysis"] - 0.10)
            raw_scores["push_temporary_policy_rule"] += 0.06

        for forbidden_action in (expert_policy or {}).get("forbiddenActions", []) if isinstance(expert_policy, dict) else []:
            if forbidden_action in raw_scores:
                raw_scores[forbidden_action] = 0.0

        return normalize_action_scores(raw_scores)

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
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)

        trained_result = None
        if self.trained_runtime is not None and self.trained_runtime.available:
            trained_result = self.trained_runtime.predict(
                attack_record,
                translated_flow,
                fog_node_id=fog_node_id,
                agent_state=agent_state,
                expert_policy=expert_policy,
                routing=routing,
            )

        trained_action = str((trained_result or {}).get("action", "")) or None
        action_scores = self._score_actions(
            attack_record,
            translated_flow,
            agent_state=agent_state,
            expert_policy=expert_policy,
            trained_action=trained_action,
        )
        action = max(action_scores, key=action_scores.get)
        feature_row = (
            (trained_result or {}).get("featureRow")
            or build_zero_day_feature_row(attack_record, translated_flow, expert_policy=expert_policy)
        )

        return {
            "fogNodeId": fog_node_id,
            "action": action,
            "actionIndex": ZERO_DAY_ACTIONS.index(action),
            "confidence": round(float(action_scores.get(action, 0.5)), 4),
            "policySource": "static_demo_drl_v1",
            "profileName": self.profile_name,
            "routing": routing or {},
            "runtimeAction": trained_action,
            "expertAction": str((expert_policy or {}).get("expertAction", "")),
            "actionScores": {key: round(float(value), 4) for key, value in action_scores.items()},
            "featureRow": feature_row,
            "agentState": dict(agent_state or {}),
        }
