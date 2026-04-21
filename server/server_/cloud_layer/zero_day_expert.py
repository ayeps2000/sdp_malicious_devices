from __future__ import annotations

import os
import sys
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from shared.zero_day_defense import (
    ZERO_DAY_ACTIONS,
    build_semantic_state,
    clamp,
    label_to_default_action,
    normalize_action_scores,
    to_float,
)


def _rank_actions(action_scores: dict[str, float]) -> list[dict[str, Any]]:
    ranked = sorted(action_scores.items(), key=lambda item: item[1], reverse=True)
    return [
        {"action": action, "score": round(float(score), 4)}
        for action, score in ranked
        if action in ZERO_DAY_ACTIONS
    ]


def _build_graph_rag_view(
    attack_record: dict[str, Any],
    semantic_state: dict[str, Any],
    context_entries: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    topology = semantic_state["topologySnapshot"]
    base_station_id = topology["baseStationId"]
    edge_server_id = topology["edgeServerId"]
    fog_node_id = topology["fogNodeId"]
    attack_type = semantic_state["attackType"]
    virtual_device_id = str(attack_record.get("virtualDeviceId", "unknown-device"))

    nodes = [
        {"id": topology["cityZone"], "type": "city_zone"},
        {"id": base_station_id, "type": "base_station"},
        {"id": edge_server_id, "type": "edge_server"},
        {"id": fog_node_id, "type": "fog_node"},
        {"id": virtual_device_id, "type": "iot_device"},
        {"id": attack_type, "type": "attack_event"},
    ]
    edges = [
        {"source": topology["cityZone"], "target": base_station_id, "relation": "contains"},
        {"source": base_station_id, "target": edge_server_id, "relation": "uplink_to"},
        {"source": edge_server_id, "target": fog_node_id, "relation": "managed_by"},
        {"source": virtual_device_id, "target": base_station_id, "relation": "attached_to"},
        {"source": virtual_device_id, "target": attack_type, "relation": "emits"},
    ]

    retrieved_memories = []
    for index, entry in enumerate(context_entries or [], start=1):
        if not isinstance(entry, dict):
            continue

        memory_id = f"retrieved-memory-{index}"
        distance = entry.get("distance")
        try:
            distance = float(distance) if distance is not None else None
        except (TypeError, ValueError):
            distance = None

        category = "attack" if entry.get("is_attack", False) else "benign" if entry.get("is_benign", False) else "unknown"
        nodes.append({"id": memory_id, "type": "retrieved_incident", "category": category})
        edges.append({"source": attack_type, "target": memory_id, "relation": "similar_to"})
        retrieved_memories.append(
            {
                "id": memory_id,
                "category": category,
                "distance": distance,
                "summary": str(entry.get("document", ""))[:180],
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "retrievedMemories": retrieved_memories,
    }


def _build_prompt_payload(
    semantic_state: dict[str, Any],
    llm_result: dict[str, Any],
    graph_rag_view: dict[str, Any],
) -> dict[str, str]:
    nearest_distance = semantic_state.get("nearestContextDistance")
    nearest_text = "none" if nearest_distance is None else f"{nearest_distance:.4f}"
    system_prompt = (
        "You are a zero-day semantic expert for a fog-enabled IoT defense controller. "
        "You must recommend actions that minimize containment latency while avoiding unsafe false negatives."
    )
    scenario_prompt = (
        f"Attack type={semantic_state['attackType']}; protocol={semantic_state['protocol']}; "
        f"severity={semantic_state['severity']}; novelty={semantic_state['noveltyScore']:.2f}; "
        f"risk={semantic_state['riskScore']:.2f}; nearest_context_distance={nearest_text}; "
        f"llm_label={llm_result.get('label', 1)}; llm_reason={llm_result.get('reason', '')}; "
        f"graph_nodes={len(graph_rag_view['nodes'])}; graph_edges={len(graph_rag_view['edges'])}."
    )
    return {
        "systemPrompt": system_prompt,
        "scenarioPrompt": scenario_prompt,
    }


def _build_action_scores(
    attack_record: dict[str, Any],
    flow: dict[str, Any],
    semantic_state: dict[str, Any],
    llm_result: dict[str, Any],
) -> dict[str, float]:
    label = int(llm_result.get("label", 1))
    novelty = semantic_state["noveltyScore"]
    risk = semantic_state["riskScore"]
    context_attacks = semantic_state["attackContextHits"]
    context_benign = semantic_state["benignContextHits"]
    severity = semantic_state["severity"]
    default_action = label_to_default_action(label, attack_record, flow)

    scores = {action: 0.01 for action in ZERO_DAY_ACTIONS}
    scores[default_action] += 0.32
    scores["handover_to_cloud_analysis"] += 0.10 + (0.18 * novelty)
    scores["mirror_to_deep_inspection"] += 0.14 + (0.14 * novelty)
    scores["broadcast_local_alert"] += 0.05 + (0.08 * risk)

    if label == 0:
        scores["allow_and_monitor"] += 0.42
        scores["mirror_to_deep_inspection"] += 0.08
        if novelty >= 0.65:
            scores["allow_and_monitor"] -= 0.16
            scores["mirror_to_deep_inspection"] += 0.12
            scores["handover_to_cloud_analysis"] += 0.08
    else:
        scores["rate_limit"] += 0.15 + (0.08 * risk)
        scores["quarantine_device"] += 0.18 + (0.14 * risk)
        scores["block_flow"] += 0.08 + (0.18 * risk)
        scores["push_temporary_policy_rule"] += 0.05 + (0.10 * novelty)

        if severity == "high":
            scores["block_flow"] += 0.16
            scores["quarantine_device"] += 0.10
        elif severity == "medium":
            scores["rate_limit"] += 0.08

        if context_attacks > context_benign:
            scores["quarantine_device"] += 0.08
            scores["block_flow"] += 0.05

    if semantic_state["mobilityPressure"] >= 0.55:
        scores["broadcast_local_alert"] += 0.07
        scores["push_temporary_policy_rule"] += 0.04

    if to_float(flow.get("Rate", 0.0)) >= 18000 or to_float(flow.get("Tot sum", 0.0)) >= 800000:
        scores["block_flow"] += 0.15
        scores["allow_and_monitor"] = 0.0

    return normalize_action_scores(scores)


def build_zero_day_expert_policy(
    attack_record: dict[str, Any],
    flow: dict[str, Any],
    context_entries: list[dict[str, Any]] | None,
    llm_result: dict[str, Any],
) -> dict[str, Any]:
    semantic_state = build_semantic_state(attack_record, flow, context_entries)
    graph_rag_view = _build_graph_rag_view(attack_record, semantic_state, context_entries)
    prompt_payload = _build_prompt_payload(semantic_state, llm_result, graph_rag_view)
    action_scores = _build_action_scores(attack_record, flow, semantic_state, llm_result)
    ranked_actions = _rank_actions(action_scores)
    top_action = ranked_actions[0]["action"] if ranked_actions else "mirror_to_deep_inspection"

    constraint_strength = clamp(
        0.25
        + (0.35 * semantic_state["noveltyScore"])
        + (0.20 * semantic_state["riskScore"])
        + (0.10 if int(llm_result.get("label", 1)) == 1 else 0.0)
    )
    js_budget = round(clamp(0.55 - (0.45 * constraint_strength), 0.05, 0.55), 3)

    forbidden_actions = []
    if int(llm_result.get("label", 1)) == 1 and semantic_state["riskScore"] >= 0.65:
        forbidden_actions.append("allow_and_monitor")
    if semantic_state["riskScore"] >= 0.85:
        forbidden_actions.append("rate_limit")

    return {
        "policySource": "zero_day_semantic_expert_v1",
        "expertAction": top_action,
        "policyPrior": action_scores,
        "recommendedActions": ranked_actions[:4],
        "forbiddenActions": sorted(set(forbidden_actions)),
        "constraintStrength": round(constraint_strength, 3),
        "jsBudget": js_budget,
        "semanticState": semantic_state,
        "graphRagView": graph_rag_view,
        "promptPayload": prompt_payload,
        "reason": (
            f"Expert policy prioritizes {top_action} for {semantic_state['attackType']} "
            f"with risk={semantic_state['riskScore']:.2f} and novelty={semantic_state['noveltyScore']:.2f}."
        ),
    }
