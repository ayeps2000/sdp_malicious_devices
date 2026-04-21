from __future__ import annotations

from typing import Any


ZERO_DAY_ACTIONS = [
    "allow_and_monitor",
    "rate_limit",
    "mirror_to_deep_inspection",
    "quarantine_device",
    "block_flow",
    "handover_to_cloud_analysis",
    "broadcast_local_alert",
    "push_temporary_policy_rule",
]

HIGH_RISK_ACTIONS = {
    "quarantine_device",
    "block_flow",
    "push_temporary_policy_rule",
}

SAFE_LOCAL_ACTIONS = {
    "allow_and_monitor",
    "rate_limit",
    "mirror_to_deep_inspection",
    "broadcast_local_alert",
}


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def stable_index(seed: str, size: int) -> int:
    text = str(seed or "seed")
    total = sum(ord(ch) for ch in text)
    if size <= 0:
        return 0
    return total % size


def normalize_action_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    total = 0.0

    for action in ZERO_DAY_ACTIONS:
        score = max(0.0, to_float(raw_scores.get(action), 0.0))
        cleaned[action] = score
        total += score

    if total <= 0.0:
        uniform = 1.0 / len(ZERO_DAY_ACTIONS)
        return {action: uniform for action in ZERO_DAY_ACTIONS}

    return {action: score / total for action, score in cleaned.items()}


def derive_severity_text(attack_record: dict[str, Any], flow: dict[str, Any]) -> str:
    attack = attack_record.get("attack", {}) if isinstance(attack_record, dict) else {}
    explicit = str(attack.get("severity", "")).strip().lower()
    if explicit in {"low", "medium", "high"}:
        return explicit

    rate = to_float(flow.get("Rate", 0.0))
    total_sum = to_float(flow.get("Tot sum", 0.0))

    if rate >= 20000 or total_sum >= 900000:
        return "high"
    if rate >= 6000 or total_sum >= 250000:
        return "medium"
    return "low"


def build_topology_snapshot(attack_record: dict[str, Any]) -> dict[str, Any]:
    network_context = attack_record.get("networkContext", {}) if isinstance(attack_record, dict) else {}
    virtual_device_id = str(attack_record.get("virtualDeviceId", "unknown-device")) if isinstance(attack_record, dict) else "unknown-device"
    zone_index = stable_index(virtual_device_id, 4)
    bs_index = stable_index(f"{virtual_device_id}:bs", 8)
    edge_index = stable_index(f"{virtual_device_id}:edge", 4)
    fog_index = stable_index(f"{virtual_device_id}:fog", 3)

    base_station_id = str(network_context.get("baseStationId") or f"base-station-{bs_index + 1:02d}")
    edge_server_id = str(network_context.get("edgeServerId") or f"edge-server-{edge_index + 1:02d}")
    fog_node_id = str(network_context.get("fogNodeId") or f"fog-node-{fog_index + 1:02d}")

    return {
        "cityZone": str(network_context.get("cityZone") or f"zone-{zone_index + 1}"),
        "baseStationId": base_station_id,
        "edgeServerId": edge_server_id,
        "fogNodeId": fog_node_id,
        "neighbors": {
            "baseStations": [base_station_id, f"base-station-{((bs_index + 1) % 8) + 1:02d}"],
            "edgeServers": [edge_server_id, f"edge-server-{((edge_index + 1) % 4) + 1:02d}"],
            "fogNodes": [fog_node_id, f"fog-node-{((fog_index + 1) % 3) + 1:02d}"],
        },
    }


def summarize_context(context_entries: list[dict[str, Any]] | None) -> dict[str, Any]:
    nearest_distance = None
    attack_hits = 0
    benign_hits = 0

    for entry in context_entries or []:
        if not isinstance(entry, dict):
            continue

        distance = entry.get("distance")
        try:
            distance = float(distance) if distance is not None else None
        except (TypeError, ValueError):
            distance = None

        if distance is not None and (nearest_distance is None or distance < nearest_distance):
            nearest_distance = distance

        attack_hits += int(bool(entry.get("is_attack", False)))
        benign_hits += int(bool(entry.get("is_benign", False)))

    novelty_score = 1.0 if nearest_distance is None else clamp(nearest_distance / 0.65)

    return {
        "nearestDistance": nearest_distance,
        "attackHits": attack_hits,
        "benignHits": benign_hits,
        "noveltyScore": novelty_score,
    }


def build_semantic_state(
    attack_record: dict[str, Any],
    flow: dict[str, Any],
    context_entries: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    attack = attack_record.get("attack", {}) if isinstance(attack_record, dict) else {}
    mobility = attack_record.get("mobility", {}) if isinstance(attack_record, dict) else {}
    network_context = attack_record.get("networkContext", {}) if isinstance(attack_record, dict) else {}
    context_summary = summarize_context(context_entries)
    topology_snapshot = build_topology_snapshot(attack_record)
    severity = derive_severity_text(attack_record, flow)

    rate = to_float(flow.get("Rate", 0.0))
    total_sum = to_float(flow.get("Tot sum", 0.0))
    variance = to_float(flow.get("Variance", 0.0))
    speed_kph = to_float(mobility.get("speedKph", 0.0))
    handover_count = to_float(mobility.get("handoverCount", 0.0))
    latency_ms = to_float(network_context.get("latencyMs", 0.0))
    jitter_ms = to_float(network_context.get("jitterMs", 0.0))

    traffic_pressure = clamp((rate / 25000.0) * 0.45 + (total_sum / 1000000.0) * 0.45 + (variance / 500000.0) * 0.10)
    mobility_pressure = clamp((speed_kph / 120.0) * 0.55 + (handover_count / 8.0) * 0.45)
    network_pressure = clamp((latency_ms / 120.0) * 0.55 + (jitter_ms / 30.0) * 0.45)
    severity_pressure = {"low": 0.25, "medium": 0.6, "high": 0.9}[severity]
    risk_score = clamp(
        0.35 * traffic_pressure
        + 0.2 * mobility_pressure
        + 0.15 * network_pressure
        + 0.15 * context_summary["noveltyScore"]
        + 0.15 * severity_pressure
    )

    return {
        "attackType": str(attack.get("label", "unknown-attack")),
        "attackFamily": str(attack.get("family", attack.get("label", "unknown-attack"))),
        "protocol": str(flow.get("Protocol", flow.get("Protocol Type", "Unknown"))),
        "severity": severity,
        "packetRate": rate,
        "totalTraffic": total_sum,
        "variance": variance,
        "speedKph": speed_kph,
        "handoverCount": handover_count,
        "latencyMs": latency_ms,
        "jitterMs": jitter_ms,
        "attackContextHits": context_summary["attackHits"],
        "benignContextHits": context_summary["benignHits"],
        "nearestContextDistance": context_summary["nearestDistance"],
        "noveltyScore": context_summary["noveltyScore"],
        "trafficPressure": traffic_pressure,
        "mobilityPressure": mobility_pressure,
        "networkPressure": network_pressure,
        "riskScore": risk_score,
        "topologySnapshot": topology_snapshot,
    }


def label_to_default_action(label: int, attack_record: dict[str, Any], flow: dict[str, Any]) -> str:
    if int(label) == 0:
        return "allow_and_monitor"

    severity = derive_severity_text(attack_record, flow)
    rate = to_float(flow.get("Rate", 0.0))
    total_sum = to_float(flow.get("Tot sum", 0.0))

    if severity == "high" or rate >= 18000 or total_sum >= 800000:
        return "block_flow"
    if severity == "medium" or rate >= 7000 or total_sum >= 250000:
        return "quarantine_device"
    return "rate_limit"


def protective_fallback_action(attack_record: dict[str, Any], flow: dict[str, Any]) -> str:
    severity = derive_severity_text(attack_record, flow)
    rate = to_float(flow.get("Rate", 0.0))

    if severity == "high" or rate >= 12000:
        return "quarantine_device"
    return "mirror_to_deep_inspection"
