from __future__ import annotations

import json
import os
import sys
import time
from typing import Any


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
CLOUD_LAYER_DIR = os.path.join(ROOT_DIR, "cloud_layer")
if CLOUD_LAYER_DIR not in sys.path:
    sys.path.append(CLOUD_LAYER_DIR)

from mobile_attack_adapter import convert_mobile_attack_to_legacy_flow
from shared.zero_day_defense import build_semantic_state, clamp
from zero_day_expert import build_zero_day_expert_policy


DEFAULT_MEMORY_CATALOG_PATH = os.path.join(BASE_DIR, "demo_memory_catalog.json")


def load_demo_memory_catalog(catalog_path: str | None = None) -> list[dict[str, Any]]:
    path = catalog_path or DEFAULT_MEMORY_CATALOG_PATH
    with open(path, "r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    return [entry for entry in loaded if isinstance(entry, dict)]


class StaticDemoLlmModel:
    def __init__(
        self,
        *,
        latency_ms: float = 260.0,
        catalog_path: str | None = None,
        profile_name: str = "local_demo",
    ):
        self.latency_ms = max(0.0, float(latency_ms))
        self.profile_name = profile_name
        self.catalog = load_demo_memory_catalog(catalog_path)

    def _select_context_entries(
        self,
        attack_record: dict[str, Any],
        flow: dict[str, Any],
        routing: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        semantic_probe = build_semantic_state(attack_record, flow, [])
        attack_type = str(semantic_probe.get("attackType", "Unknown_Attack")).upper()
        protocol = str(semantic_probe.get("protocol", "UNKNOWN")).upper()
        severity = str(semantic_probe.get("severity", "medium")).lower()
        zone = str((routing or {}).get("cityZone") or semantic_probe.get("topologySnapshot", {}).get("cityZone", "zone-1"))

        ranked: list[tuple[float, dict[str, Any]]] = []
        for memory in self.catalog:
            relevance = 0.06
            attack_types = {str(item).upper() for item in memory.get("attackTypes", [])}
            protocols = {str(item).upper() for item in memory.get("protocols", [])}
            zones = {str(item) for item in memory.get("zones", [])}

            if attack_type in attack_types:
                relevance += 0.48
            elif "UNKNOWN_ATTACK" in attack_types and attack_type not in {"BENIGN", "NORMAL", "NORMAL_TRAFFIC"}:
                relevance += 0.22

            if protocol in protocols:
                relevance += 0.14
            if zone in zones:
                relevance += 0.10
            if severity == str(memory.get("severity", "")).lower():
                relevance += 0.08
            if memory.get("category") == "benign" and attack_type in {"BENIGN", "NORMAL", "NORMAL_TRAFFIC"}:
                relevance += 0.24

            if relevance <= 0.18:
                continue

            distance = round(max(0.05, 0.92 - relevance), 3)
            ranked.append(
                (
                    distance,
                    {
                        "document": str(memory.get("summary", "")),
                        "distance": distance,
                        "is_attack": memory.get("category") == "attack",
                        "is_benign": memory.get("category") == "benign",
                        "memoryId": str(memory.get("id", "")),
                        "memoryCategory": str(memory.get("category", "unknown")),
                    },
                )
            )

        ranked.sort(key=lambda item: item[0])
        selected = [entry for _, entry in ranked[:4]]
        if selected:
            return selected

        return [
            {
                "document": "Fallback demo memory: novel traffic pattern requires semantic inspection and constrained containment.",
                "distance": 0.78,
                "is_attack": True,
                "is_benign": False,
                "memoryId": "fallback-memory",
                "memoryCategory": "attack",
            }
        ]

    def analyze(
        self,
        attack_record: dict[str, Any],
        translated_flow: dict[str, Any] | None = None,
        *,
        routing: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        if self.latency_ms > 0:
            time.sleep(self.latency_ms / 1000.0)

        flow = translated_flow or convert_mobile_attack_to_legacy_flow(attack_record)
        context_entries = self._select_context_entries(attack_record, flow, routing)
        semantic_state = build_semantic_state(attack_record, flow, context_entries)

        attack_text = str(semantic_state.get("attackType", "unknown-attack")).strip().lower()
        is_benign = attack_text in {"benign", "normal", "normal_traffic"}
        risk_score = float(semantic_state.get("riskScore", 0.5))
        novelty_score = float(semantic_state.get("noveltyScore", 0.5))
        label = 0 if is_benign and risk_score < 0.35 else 1
        confidence = round(clamp(0.52 + (0.28 * risk_score) + (0.16 * novelty_score)), 4)

        llm_result = {
            "label": label,
            "confidence": confidence,
            "reason": (
                f"Static demo LLM matched {len(context_entries)} memory cards for "
                f"{semantic_state['attackType']} in {semantic_state['topologySnapshot']['cityZone']}; "
                f"risk={risk_score:.2f}, novelty={novelty_score:.2f}."
            ),
            "modelName": "static-demo-llm-v1",
            "eventId": event_id,
            "retrievedContexts": context_entries,
        }
        expert_policy = build_zero_day_expert_policy(attack_record, flow, context_entries, llm_result)
        expert_policy = {
            **expert_policy,
            "policySource": "static_demo_semantic_expert_v1",
        }

        return {
            **llm_result,
            "expertPolicy": expert_policy,
            "semanticState": expert_policy.get("semanticState", {}),
            "graphRagView": expert_policy.get("graphRagView", {}),
            "policySource": "static_demo_llm_v1",
            "profileName": self.profile_name,
            "routing": routing or {},
        }
