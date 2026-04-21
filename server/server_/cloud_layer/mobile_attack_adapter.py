from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int_flag(value: bool) -> int:
    return 1 if value else 0


def _normalize_protocol(attack: dict[str, Any]) -> str:
    transport = str(attack.get("transport", "")).strip().lower()

    if transport == "http":
        return "HTTP"
    if transport == "https":
        return "HTTPS"
    if transport == "tcp":
        return "TCP"
    if transport == "udp":
        return "UDP"
    if transport == "dns":
        return "DNS"
    if transport == "icmp":
        return "ICMP"
    if transport == "mixed":
        semantic_hint = str(attack.get("semanticHint", "")).lower()
        if "dns" in semantic_hint:
            return "DNS"
        if "http" in semantic_hint:
            return "HTTP"
        return "TCP"

    return "Unknown"


def _severity_weight(severity: str) -> float:
    severity_text = str(severity).strip().lower()
    if severity_text == "high":
        return 3.0
    if severity_text == "medium":
        return 2.0
    if severity_text == "low":
        return 1.0
    return 1.5


def _extract_mobile_attack(body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    attack = body.get("attack")
    mobility = body.get("mobility")

    if body.get("simulatedAttack") is not True:
        raise ValueError("Expected simulatedAttack=true")

    if not isinstance(attack, dict):
        raise ValueError("attack must be an object")

    if not isinstance(mobility, dict):
        raise ValueError("mobility must be an object")

    return attack, attack.get("features", {}) or {}, body.get("networkContext", {}) or {}


def convert_mobile_attack_to_legacy_flow(body: dict[str, Any]) -> dict[str, Any]:
    attack, features, network_context = _extract_mobile_attack(body)
    mobility = body["mobility"]

    protocol = _normalize_protocol(attack)
    flow_duration_ms = max(
        1.0,
        _to_float(features.get("flowDurationMs"))
        or _to_float(features.get("beaconIntervalMs"))
        or _to_float(network_context.get("latencyMs")) * 25
        or 1000.0,
    )
    packet_rate = max(
        0.0,
        _to_float(features.get("packetRatePps"))
        or (_to_float(features.get("requestRateRps")) * 8.0)
        or (_to_float(features.get("failedAuthBurst")) * 2.0)
        or 0.0,
    )
    request_rate = max(0.0, _to_float(features.get("requestRateRps")))
    payload_bytes = max(0.0, _to_float(features.get("payloadBytes")) or 64.0)
    unique_dest_ports = max(1.0, _to_float(features.get("uniqueDestPorts")) or 1.0)
    fanout = max(
        1.0,
        _to_float(features.get("fanout"))
        or unique_dest_ports
        or _to_float(features.get("uniquePaths"))
        or 1.0,
    )
    jitter_ms = max(0.0, _to_float(network_context.get("jitterMs")) or _to_float(features.get("jitterMs")))
    latency_ms = max(0.0, _to_float(network_context.get("latencyMs")) or _to_float(features.get("latencyShiftMs")))
    packet_loss_pct = max(0.0, _to_float(network_context.get("packetLossPct")))
    handover_count = max(0.0, _to_float(mobility.get("handoverCount")))
    speed_kph = max(0.0, _to_float(mobility.get("speedKph")))
    distance_skew = max(0.0, _to_float(features.get("distanceSkewMeters")))
    tcp_syn_ratio = max(0.0, min(1.0, _to_float(features.get("tcpSynRatio"))))
    reset_ratio = max(0.0, min(1.0, _to_float(features.get("resetRatio"))))
    response_ratio = max(0.0, min(1.0, _to_float(features.get("responseRatio"))))
    retry_rate = max(0.0, _to_float(features.get("retryRate")))
    header_variance = max(0.0, _to_float(features.get("headerVariance")))
    uri_entropy = max(0.0, _to_float(features.get("uriEntropy")))
    suspicious_param_count = max(0.0, _to_float(features.get("suspiciousParamCount")))
    failed_auth_burst = max(0.0, _to_float(features.get("failedAuthBurst")))
    severity_weight = _severity_weight(attack.get("severity", ""))

    total_sum = max(
        payload_bytes * max(packet_rate, 1.0),
        payload_bytes * max(request_rate, 1.0) * max(fanout, 1.0),
        payload_bytes,
    )
    avg_size = payload_bytes
    min_size = max(1.0, payload_bytes * (0.45 if protocol in {"TCP", "UDP"} else 0.65))
    max_size = max(payload_bytes, payload_bytes * (1.2 + (fanout / 25.0)))
    std_size = max(1.0, jitter_ms + (header_variance * 10.0) + (uri_entropy * 4.0))
    variance = max(0.0, std_size * std_size)
    iat = max(0.0, latency_ms if latency_ms else (1000.0 / max(packet_rate, 1.0)))
    number = max(1.0, fanout)
    magnitude = max(packet_rate, request_rate, 1.0) * severity_weight
    radius = max(distance_skew, handover_count + packet_loss_pct, 1.0)
    covariance = max(0.0, jitter_ms * max(latency_ms, 1.0))
    weight = max(speed_kph, severity_weight * 10.0)

    syn_count = round(packet_rate * tcp_syn_ratio)
    ack_count = round(packet_rate * response_ratio)
    rst_count = round(packet_rate * reset_ratio)
    fin_count = round(packet_rate * min(retry_rate, 1.0))
    urg_count = round(failed_auth_burst + suspicious_param_count)

    return {
        "flow_duration": flow_duration_ms,
        "Header_Length": max(1.0, min(payload_bytes, 1500.0)),
        "Protocol Type": protocol,
        "Protocol": protocol,
        "Duration": flow_duration_ms / 1000.0,
        "Rate": packet_rate or request_rate,
        "Srate": request_rate or packet_rate,
        "Drate": max(packet_rate * fanout, request_rate * unique_dest_ports),
        "fin_flag_number": fin_count,
        "syn_flag_number": syn_count,
        "rst_flag_number": rst_count,
        "psh_flag_number": round(packet_rate * 0.2 if protocol in {"HTTP", "HTTPS", "TCP"} else 0.0),
        "ack_flag_number": ack_count,
        "ece_flag_number": round(packet_loss_pct),
        "cwr_flag_number": round(jitter_ms / 5.0),
        "ack_count": ack_count,
        "syn_count": syn_count,
        "fin_count": fin_count,
        "urg_count": urg_count,
        "rst_count": rst_count,
        "HTTP": _to_int_flag(protocol == "HTTP"),
        "HTTPS": _to_int_flag(protocol == "HTTPS"),
        "DNS": _to_int_flag(protocol == "DNS"),
        "Telnet": 0,
        "SMTP": 0,
        "SSH": 0,
        "IRC": 0,
        "TCP": _to_int_flag(protocol == "TCP"),
        "UDP": _to_int_flag(protocol == "UDP"),
        "DHCP": 0,
        "ARP": _to_int_flag(str(attack.get("label", "")).upper() == "MITM"),
        "ICMP": _to_int_flag(protocol == "ICMP"),
        "IPv": 1,
        "LLC": 0,
        "Tot sum": total_sum,
        "Min": min_size,
        "Max": max_size,
        "AVG": avg_size,
        "Std": std_size,
        "Tot size": payload_bytes,
        "IAT": iat,
        "Number": number,
        "Magnitue": magnitude,
        "Radius": radius,
        "Covariance": covariance,
        "Variance": variance,
        "Weight": weight,
    }


def extract_flow_payload(body: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValueError("Request body must be an object")

    if isinstance(body.get("flow"), dict):
        return body["flow"]

    if body.get("simulatedAttack") is True:
        return convert_mobile_attack_to_legacy_flow(body)

    raise ValueError("Invalid payload format: expected either flow or simulatedAttack payload")


def build_mobile_ingest_response(body: dict[str, Any], analysis: dict[str, Any]) -> dict[str, Any]:
    attack = body.get("attack", {}) if isinstance(body, dict) else {}

    return {
        "accepted": True,
        "receivedAt": datetime.now(timezone.utc).isoformat(),
        "attackType": attack.get("label", "unknown-attack"),
        "virtualDeviceId": body.get("virtualDeviceId", "unknown-device") if isinstance(body, dict) else "unknown-device",
        "cloudDecision": analysis,
    }
