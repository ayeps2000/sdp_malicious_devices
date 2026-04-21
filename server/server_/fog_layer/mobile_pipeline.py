from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import requests


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
CLOUD_LAYER_DIR = os.path.join(ROOT_DIR, "cloud_layer")
if CLOUD_LAYER_DIR not in sys.path:
    sys.path.append(CLOUD_LAYER_DIR)

from mobile_attack_adapter import convert_mobile_attack_to_legacy_flow
from shared.logical_fog import LogicalFogStateStore, assign_logical_fog_node, attach_logical_fog_metadata
from shared.data_loader import FEATURE_COLS
from shared.runtime_backend_config import describe_runtime_profile, resolve_runtime_profile
from shared.zero_day_replay import append_zero_day_replay_sample
from fog_layer_node import FogLayerNode
from hosted_clients import build_hosted_clients_from_env, env_flag
from zero_day_arbitrator import arbitrate_zero_day_action


LOG_DIR = os.path.join(BASE_DIR, "../logs")
LOG_FILE = os.path.join(LOG_DIR, "system_logs.csv")
EXPERIENCE_BUFFER_FILE = os.path.join(LOG_DIR, "llm_experience_buffer.csv")
CLOUD_API_URL = os.getenv("CLOUD_API_URL", "http://localhost:5001/ingest/attack")
ZERO_DAY_HOSTED_MODE = env_flag("ZERO_DAY_HOSTED_MODE", False)


if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)


def normalize_binary_label(raw_label: Any, default: int = 1) -> int:
    if isinstance(raw_label, (int, float)):
        return 1 if int(raw_label) == 1 else 0

    text = str(raw_label).strip().lower()
    if text in {"1", "attack", "malicious", "malicious_attack", "threat", "true"}:
        return 1
    if text in {"0", "benign", "normal", "normal_traffic", "false"}:
        return 0
    return default


def infer_actual_label(attack_record: dict[str, Any]) -> int:
    attack = attack_record.get("attack", {})
    attack_label = str(attack.get("label", "")).strip().lower()
    attack_family = str(attack.get("family", "")).strip().lower()

    if attack_label in {"benign", "normal", "normal_traffic"}:
        return 0
    if attack_family in {"benign", "normal", "normal-traffic"}:
        return 0
    return 1


def save_to_experience_buffer(flow: dict[str, Any], label: int):
    row_data = {col: flow.get(col, 0.0) for col in FEATURE_COLS}
    row_data["label_bin"] = label

    df = pd.DataFrame([row_data])
    header = not os.path.exists(EXPERIENCE_BUFFER_FILE)
    df.to_csv(EXPERIENCE_BUFFER_FILE, mode="a", header=header, index=False)


def log_event(
    timestamp: str,
    flow_id: str,
    source: str,
    decision: int,
    actual: int,
    fog_time: float,
    cloud_time: float,
    note: str = "",
    attack_type: str = "",
    virtual_device_id: str = "",
    applied_action: str = "",
    drl_action: str = "",
    expert_action: str = "",
    arbitration_mode: str = "",
    assigned_fog_node: str = "",
):
    headers = not os.path.isfile(LOG_FILE)
    total_latency = fog_time + cloud_time

    data = {
        "timestamp": [timestamp],
        "flow_id": [flow_id],
        "decision_source": [source],
        "decision": [decision],
        "actual": [actual],
        "fog_time_ms": [fog_time],
        "cloud_time_ms": [cloud_time],
        "total_latency_ms": [total_latency],
        "note": [note],
        "attack_type": [attack_type],
        "virtual_device_id": [virtual_device_id],
        "applied_action": [applied_action],
        "drl_action": [drl_action],
        "expert_action": [expert_action],
        "arbitration_mode": [arbitration_mode],
        "assigned_fog_node": [assigned_fog_node],
    }
    pd.DataFrame(data).to_csv(LOG_FILE, mode="a", header=headers, index=False)


class MobileHybridPipeline:
    def __init__(
        self,
        fog_node: FogLayerNode | None = None,
        cloud_api_url: str | None = None,
        hosted_mode: bool | None = None,
    ):
        self.runtime_profile = resolve_runtime_profile()
        self.runtime_summary = describe_runtime_profile(self.runtime_profile)
        default_hosted_mode = bool(self.runtime_summary.get("hostedMode", ZERO_DAY_HOSTED_MODE))
        self.hosted_mode = default_hosted_mode if hosted_mode is None else bool(hosted_mode)
        self.fog_node = fog_node or (None if self.hosted_mode else FogLayerNode())
        self.cloud_api_url = cloud_api_url or CLOUD_API_URL
        self.llm_client, self.drl_client = build_hosted_clients_from_env(self.runtime_profile)
        self.logical_fog_state = LogicalFogStateStore(node_count=int(self.runtime_summary.get("logicalFogNodeCount", 8)))

    def _build_cloud_payload(
        self,
        attack_record: dict[str, Any],
        translated_flow: dict[str, Any],
        timestamp: str,
        fog_best_guess: int,
        fog_escalation_reason: str,
    ) -> dict[str, Any]:
        payload = dict(attack_record)
        payload["timestamp"] = timestamp
        payload["fog_best_guess"] = fog_best_guess
        payload["fog_escalation_reason"] = fog_escalation_reason
        payload["legacyFlow"] = translated_flow
        return payload

    def _persist_zero_day_replay(
        self,
        attack_record: dict[str, Any],
        translated_flow: dict[str, Any],
        fog_decision: dict[str, Any],
        arbitration: dict[str, Any],
        *,
        actual_label: int,
        final_decision: int,
        decision_source: str,
        fog_latency: float,
        cloud_latency: float,
        note: str,
        expert_policy: dict[str, Any] | None = None,
        cloud_decision: dict[str, Any] | None = None,
        timestamp: str,
    ):
        try:
            append_zero_day_replay_sample(
                attack_record,
                translated_flow,
                fog_decision,
                arbitration,
                actual_label=actual_label,
                final_decision=final_decision,
                decision_source=decision_source,
                fog_time_ms=fog_latency,
                cloud_time_ms=cloud_latency,
                note=note,
                expert_policy=expert_policy,
                cloud_decision=cloud_decision,
                received_at=timestamp,
            )
        except Exception as error:
            print(f"[Fog Replay Warning] Failed to persist zero-day replay sample: {error}")

    def _prepare_hosted_attack_record(
        self,
        attack_record: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        routing = assign_logical_fog_node(attack_record, node_count=self.logical_fog_state.node_count)
        enriched_attack_record = attach_logical_fog_metadata(attack_record, routing)
        return enriched_attack_record, routing

    def _run_hosted_zero_day_pipeline(
        self,
        attack_record: dict[str, Any],
        *,
        timestamp: str,
        flow_id: str,
        actual_label: int,
        attack_type: str,
        virtual_device_id: str,
    ) -> dict[str, Any]:
        routed_attack_record, routing = self._prepare_hosted_attack_record(attack_record)
        assigned_fog_node = routing["fogNodeId"]

        t_llm0 = time.time()
        translated_flow = convert_mobile_attack_to_legacy_flow(routed_attack_record)
        llm_result = self.llm_client.analyze(
            routed_attack_record,
            translated_flow,
            routing=routing,
            event_id=flow_id,
        )
        llm_latency = (time.time() - t_llm0) * 1000
        expert_policy = llm_result.get("expertPolicy") if isinstance(llm_result, dict) else None

        agent_state = self.logical_fog_state.get_state(assigned_fog_node)

        t_drl0 = time.time()
        drl_result = self.drl_client.predict(
            routed_attack_record,
            translated_flow,
            fog_node_id=assigned_fog_node,
            agent_state=agent_state,
            expert_policy=expert_policy,
            routing=routing,
            event_id=flow_id,
        )
        drl_latency = (time.time() - t_drl0) * 1000

        drl_action = str(drl_result.get("action", "mirror_to_deep_inspection"))
        final_decision = 0 if drl_action == "allow_and_monitor" else 1
        fog_decision = {
            "label": final_decision,
            "reason": str(drl_result.get("policySource", "hosted_drl_policy")),
            "action": drl_action,
            "actionIndex": int(drl_result.get("actionIndex", -1)),
            "confidence": float(drl_result.get("confidence", 0.5)),
            "fogNodeId": assigned_fog_node,
        }
        decision_source = "Hosted-ZeroDay-Orchestrator"
        arbitration = arbitrate_zero_day_action(
            routed_attack_record,
            translated_flow,
            fog_decision,
            decision_source,
            drl_action_override=drl_action,
            expert_policy=expert_policy,
        )
        applied_action = arbitration["appliedAction"]
        final_decision = 0 if applied_action == "allow_and_monitor" else 1

        semantic_state = {}
        if isinstance(expert_policy, dict):
            semantic_state = expert_policy.get("semanticState", {}) or {}
        updated_agent_state = self.logical_fog_state.update_state(
            assigned_fog_node,
            semantic_state=semantic_state,
            applied_action=applied_action,
            final_decision=final_decision,
            remote_llm_used=bool(getattr(self.llm_client, "remote_inference", bool(self.llm_client.enabled))),
            remote_drl_used=bool(getattr(self.drl_client, "remote_inference", bool(self.drl_client.enabled))),
        )

        note = str(llm_result.get("reason", "Centralized hosted LLM guidance applied."))
        cloud_decision = {
            "label": int(llm_result.get("label", 1)),
            "reason": note,
            "expertPolicy": expert_policy,
            "semanticState": llm_result.get("semanticState", {}),
            "graphRagView": llm_result.get("graphRagView", {}),
            "policySource": llm_result.get("policySource", "hf_llm_endpoint"),
        }

        self._persist_zero_day_replay(
            routed_attack_record,
            translated_flow,
            fog_decision,
            arbitration,
            actual_label=actual_label,
            final_decision=final_decision,
            decision_source=decision_source,
            fog_latency=drl_latency,
            cloud_latency=llm_latency,
            note=note,
            expert_policy=expert_policy,
            cloud_decision=cloud_decision,
            timestamp=timestamp,
        )

        log_event(
            timestamp,
            flow_id,
            decision_source,
            final_decision,
            actual_label,
            drl_latency,
            llm_latency,
            note=note,
            attack_type=attack_type,
            virtual_device_id=virtual_device_id,
            applied_action=applied_action,
            drl_action=arbitration["drlAction"],
            expert_action=arbitration.get("expertAction", "") or "",
            arbitration_mode=arbitration["mode"],
            assigned_fog_node=assigned_fog_node,
        )

        return {
            "accepted": True,
            "receivedAt": timestamp,
            "attackType": attack_type,
            "virtualDeviceId": virtual_device_id,
            "assignedFogNode": assigned_fog_node,
            "routing": routing,
            "decisionSource": decision_source,
            "translatedFlow": translated_flow,
            "fogDecision": fog_decision,
            "cloudDecision": cloud_decision,
            "expertPolicy": expert_policy,
            "finalDecision": final_decision,
            "appliedAction": applied_action,
            "arbitration": arbitration,
            "hostedServices": {
                "llmPolicySource": llm_result.get("policySource", "local_cloud_fallback"),
                "drlPolicySource": drl_result.get("policySource", "local_zero_day_drl_runtime"),
                "llmLatencyMs": round(float(llm_latency), 3),
                "drlLatencyMs": round(float(drl_latency), 3),
                "llmExecutionMode": "remote_http" if getattr(self.llm_client, "remote_inference", False) else "local_demo",
                "drlExecutionMode": "remote_http" if getattr(self.drl_client, "remote_inference", False) else "local_demo",
                "agentStateBefore": agent_state,
                "agentStateAfter": updated_agent_state,
            },
            "runtimeProfile": self.runtime_summary,
        }

    def analyze_mobile_attack(self, attack_record: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(attack_record, dict):
            raise ValueError("Request body must be an object")
        if attack_record.get("simulatedAttack") is not True:
            raise ValueError("Expected simulatedAttack=true")

        timestamp = datetime.now(timezone.utc).isoformat()
        attack = attack_record.get("attack", {})
        attack_type = str(attack.get("label", "unknown-attack"))
        virtual_device_id = str(attack_record.get("virtualDeviceId", "unknown-device"))
        flow_id = f"{virtual_device_id}:{attack_type}:{timestamp}"
        actual_label = infer_actual_label(attack_record)

        if self.hosted_mode:
            return self._run_hosted_zero_day_pipeline(
                attack_record,
                timestamp=timestamp,
                flow_id=flow_id,
                actual_label=actual_label,
                attack_type=attack_type,
                virtual_device_id=virtual_device_id,
            )

        t0 = time.time()
        action, source, fog_guess, translated_flow = self.fog_node.predict_mobile_attack(attack_record)
        fog_latency = (time.time() - t0) * 1000

        fog_decision = {
            "label": action if action != 2 else fog_guess,
            "reason": source,
        }
        arbitration = arbitrate_zero_day_action(
            attack_record,
            translated_flow,
            fog_decision,
            source,
            expert_policy=None,
        )

        if action != 2:
            self._persist_zero_day_replay(
                attack_record,
                translated_flow,
                fog_decision,
                arbitration,
                actual_label=actual_label,
                final_decision=action,
                decision_source=source,
                fog_latency=fog_latency,
                cloud_latency=0.0,
                note="Resolved at Edge",
                expert_policy=None,
                cloud_decision=None,
                timestamp=timestamp,
            )
            log_event(
                timestamp,
                flow_id,
                source,
                action,
                actual_label,
                fog_latency,
                0,
                note="Resolved at Edge",
                attack_type=attack_type,
                virtual_device_id=virtual_device_id,
                applied_action=arbitration["appliedAction"],
                drl_action=arbitration["drlAction"],
                expert_action="",
                arbitration_mode=arbitration["mode"],
            )
            return {
                "accepted": True,
                "receivedAt": timestamp,
                "attackType": attack_type,
                "virtualDeviceId": virtual_device_id,
                "decisionSource": source,
                "translatedFlow": translated_flow,
                "fogDecision": fog_decision,
                "cloudDecision": None,
                "finalDecision": action,
                "appliedAction": arbitration["appliedAction"],
                "arbitration": arbitration,
            }

        cloud_payload = self._build_cloud_payload(
            attack_record,
            translated_flow,
            timestamp,
            fog_guess,
            source,
        )

        try:
            t1 = time.time()
            response = requests.post(self.cloud_api_url, json=cloud_payload, timeout=60)
            cloud_latency = (time.time() - t1) * 1000

            if 200 <= response.status_code < 300:
                response_body = response.json()
                cloud_decision = response_body.get("cloudDecision", response_body)
                expert_policy = cloud_decision.get("expertPolicy") if isinstance(cloud_decision, dict) else None
                arbitration = arbitrate_zero_day_action(
                    attack_record,
                    translated_flow,
                    fog_decision,
                    source,
                    expert_policy=expert_policy,
                )
                final_decision = normalize_binary_label(cloud_decision.get("label", 1), default=1)
                note = str(cloud_decision.get("reason", ""))
                final_source = "Cloud-Confirmed"

                if "System Error" not in note and "Fail-closed" not in note:
                    save_to_experience_buffer(translated_flow, final_decision)

                self._persist_zero_day_replay(
                    attack_record,
                    translated_flow,
                    fog_decision,
                    arbitration,
                    actual_label=actual_label,
                    final_decision=final_decision,
                    decision_source=final_source,
                    fog_latency=fog_latency,
                    cloud_latency=cloud_latency,
                    note=note,
                    expert_policy=expert_policy,
                    cloud_decision=cloud_decision,
                    timestamp=timestamp,
                )

                log_event(
                    timestamp,
                    flow_id,
                    final_source,
                    final_decision,
                    actual_label,
                    fog_latency,
                    cloud_latency,
                    note=note,
                    attack_type=attack_type,
                    virtual_device_id=virtual_device_id,
                    applied_action=arbitration["appliedAction"],
                    drl_action=arbitration["drlAction"],
                    expert_action=arbitration.get("expertAction", "") or "",
                    arbitration_mode=arbitration["mode"],
                )

                return {
                    "accepted": True,
                    "receivedAt": timestamp,
                    "attackType": attack_type,
                    "virtualDeviceId": virtual_device_id,
                    "decisionSource": final_source,
                    "translatedFlow": translated_flow,
                    "fogDecision": fog_decision,
                    "cloudDecision": cloud_decision,
                    "finalDecision": final_decision,
                    "appliedAction": arbitration["appliedAction"],
                    "arbitration": arbitration,
                }

            note = f"Cloud Error ({response.status_code})"
            final_source = "Cloud-Error"
            final_decision = 1
        except Exception:
            cloud_latency = 0.0
            note = "Cloud Unreachable"
            final_source = "Fail-Safe-Block"
            final_decision = 1

        arbitration = arbitrate_zero_day_action(
            attack_record,
            translated_flow,
            fog_decision,
            final_source,
            expert_policy=None,
        )

        self._persist_zero_day_replay(
            attack_record,
            translated_flow,
            fog_decision,
            arbitration,
            actual_label=actual_label,
            final_decision=final_decision,
            decision_source=final_source,
            fog_latency=fog_latency,
            cloud_latency=cloud_latency,
            note=note,
            expert_policy=None,
            cloud_decision=None,
            timestamp=timestamp,
        )

        log_event(
            timestamp,
            flow_id,
            final_source,
            final_decision,
            actual_label,
            fog_latency,
            cloud_latency,
            note=note,
            attack_type=attack_type,
            virtual_device_id=virtual_device_id,
            applied_action=arbitration["appliedAction"],
            drl_action=arbitration["drlAction"],
            expert_action="",
            arbitration_mode=arbitration["mode"],
        )

        return {
            "accepted": True,
            "receivedAt": timestamp,
            "attackType": attack_type,
            "virtualDeviceId": virtual_device_id,
            "decisionSource": final_source,
            "translatedFlow": translated_flow,
            "fogDecision": fog_decision,
            "cloudDecision": {"label": final_decision, "reason": note},
            "finalDecision": final_decision,
            "appliedAction": arbitration["appliedAction"],
            "arbitration": arbitration,
        }
