from __future__ import annotations

import copy
import os
from typing import Any

from shared.zero_day_defense import ZERO_DAY_ACTIONS, clamp, stable_index, to_float
from shared.zero_day_policy_common import ACTION_CONTAINMENT_STRENGTH, ACTION_DISRUPTION_COST


DEFAULT_LOGICAL_FOG_NODE_COUNT = int(os.getenv("LOGICAL_FOG_NODE_COUNT", "8"))


def build_logical_fog_node_id(agent_index: int) -> str:
    return f"fog-{int(agent_index) + 1:02d}"


def assign_logical_fog_node(
    attack_record: dict[str, Any],
    *,
    node_count: int = DEFAULT_LOGICAL_FOG_NODE_COUNT,
) -> dict[str, Any]:
    network_context = attack_record.get("networkContext", {}) if isinstance(attack_record, dict) else {}
    attack = attack_record.get("attack", {}) if isinstance(attack_record, dict) else {}
    virtual_device_id = str(attack_record.get("virtualDeviceId", "unknown-device")) if isinstance(attack_record, dict) else "unknown-device"
    city_zone = str(network_context.get("cityZone") or f"zone-{stable_index(f'{virtual_device_id}:zone', 6) + 1}")
    base_station_id = str(network_context.get("baseStationId") or f"base-station-{stable_index(f'{virtual_device_id}:bs', 16) + 1:02d}")
    edge_server_id = str(network_context.get("edgeServerId") or f"edge-server-{stable_index(f'{virtual_device_id}:edge', 8) + 1:02d}")

    requested_fog_node = str(network_context.get("fogNodeId", "")).strip()
    if requested_fog_node.startswith("fog-"):
        fog_node_id = requested_fog_node
        agent_index = stable_index(requested_fog_node, max(node_count, 1))
    else:
        seed = "|".join(
            [
                virtual_device_id,
                str(attack.get("label", "unknown-attack")),
                city_zone,
                base_station_id,
                edge_server_id,
            ]
        )
        agent_index = stable_index(seed, max(node_count, 1))
        fog_node_id = build_logical_fog_node_id(agent_index)

    return {
        "fogNodeId": fog_node_id,
        "agentIndex": int(agent_index),
        "nodeCount": int(max(node_count, 1)),
        "cityZone": city_zone,
        "baseStationId": base_station_id,
        "edgeServerId": edge_server_id,
    }


def attach_logical_fog_metadata(
    attack_record: dict[str, Any],
    routing: dict[str, Any],
) -> dict[str, Any]:
    complete_routing = dict(assign_logical_fog_node(attack_record, node_count=int(routing.get("nodeCount", DEFAULT_LOGICAL_FOG_NODE_COUNT))))
    complete_routing.update({key: value for key, value in routing.items() if value not in (None, "")})

    enriched = copy.deepcopy(attack_record)
    network_context = enriched.setdefault("networkContext", {})
    network_context.setdefault("cityZone", complete_routing["cityZone"])
    network_context.setdefault("baseStationId", complete_routing["baseStationId"])
    network_context.setdefault("edgeServerId", complete_routing["edgeServerId"])
    network_context["fogNodeId"] = complete_routing["fogNodeId"]
    enriched["logicalFog"] = {
        "fogNodeId": complete_routing["fogNodeId"],
        "agentIndex": complete_routing["agentIndex"],
        "nodeCount": complete_routing["nodeCount"],
    }
    return enriched


class LogicalFogStateStore:
    def __init__(self, node_count: int = DEFAULT_LOGICAL_FOG_NODE_COUNT):
        self.node_count = max(1, int(node_count))
        self._state: dict[str, dict[str, float]] = {}

    def _default_state(self) -> dict[str, float]:
        return {
            "threat_level": 0.15,
            "service_pressure": 0.05,
            "cloud_pressure": 0.05,
            "last_action_idx_norm": 0.0,
            "recent_novelty": 0.0,
            "episode_progress": 0.0,
            "eventsHandled": 0.0,
        }

    def get_state(self, fog_node_id: str) -> dict[str, float]:
        state = self._state.get(fog_node_id)
        if state is None:
            state = self._default_state()
            self._state[fog_node_id] = state
        return dict(state)

    def update_state(
        self,
        fog_node_id: str,
        *,
        semantic_state: dict[str, Any] | None,
        applied_action: str,
        final_decision: int,
        remote_llm_used: bool,
        remote_drl_used: bool,
    ) -> dict[str, float]:
        state = self.get_state(fog_node_id)
        semantic_state = semantic_state or {}

        risk_score = clamp(to_float(semantic_state.get("riskScore", 0.5)))
        novelty_score = clamp(to_float(semantic_state.get("noveltyScore", 0.5)))
        containment = ACTION_CONTAINMENT_STRENGTH.get(applied_action, 0.25)
        disruption = ACTION_DISRUPTION_COST.get(applied_action, 0.1)

        threat_level = clamp(state["threat_level"] + (0.22 * risk_score) + (0.12 * novelty_score) - (0.20 * containment))
        service_pressure = clamp(state["service_pressure"] + (0.20 * disruption) - (0.06 * containment))
        cloud_pressure = clamp(
            state["cloud_pressure"]
            + (0.08 if remote_llm_used else 0.0)
            + (0.06 if remote_drl_used else 0.0)
            + (0.12 if applied_action == "handover_to_cloud_analysis" else -0.04)
        )
        recent_novelty = clamp((0.65 * state["recent_novelty"]) + (0.35 * novelty_score))

        try:
            last_action_idx = ZERO_DAY_ACTIONS.index(applied_action)
        except ValueError:
            last_action_idx = 0

        events_handled = state.get("eventsHandled", 0.0) + 1.0
        next_state = {
            "threat_level": round(float(threat_level), 4),
            "service_pressure": round(float(service_pressure), 4),
            "cloud_pressure": round(float(cloud_pressure), 4),
            "last_action_idx_norm": round(float(last_action_idx / max(len(ZERO_DAY_ACTIONS) - 1, 1)), 4),
            "recent_novelty": round(float(recent_novelty), 4),
            "episode_progress": round(float(min(events_handled / 50.0, 1.0)), 4),
            "eventsHandled": round(float(events_handled), 2),
        }

        if int(final_decision) == 0:
            next_state["threat_level"] = round(float(clamp(next_state["threat_level"] - 0.05)), 4)

        self._state[fog_node_id] = next_state
        return dict(next_state)
