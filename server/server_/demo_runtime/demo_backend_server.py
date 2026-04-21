from __future__ import annotations

import os
import sys

from flask import Flask, jsonify, request


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
CLOUD_LAYER_DIR = os.path.join(ROOT_DIR, "cloud_layer")
if CLOUD_LAYER_DIR not in sys.path:
    sys.path.append(CLOUD_LAYER_DIR)

from mobile_attack_adapter import convert_mobile_attack_to_legacy_flow, extract_flow_payload
from shared.logical_fog import assign_logical_fog_node, attach_logical_fog_metadata
from shared.runtime_backend_config import describe_runtime_profile, resolve_runtime_profile
from static_drl import StaticDemoDrlModel
from static_llm import StaticDemoLlmModel


profile = resolve_runtime_profile()
profile_summary = describe_runtime_profile(profile)
demo_server_cfg = profile_summary.get("demoServer", {})
DEMO_HOST = os.getenv("ZERO_DAY_DEMO_SERVER_HOST", demo_server_cfg.get("host", "127.0.0.1"))
DEMO_PORT = int(os.getenv("ZERO_DAY_DEMO_SERVER_PORT", str(demo_server_cfg.get("port", 5102))))

llm_model = StaticDemoLlmModel(
    latency_ms=profile_summary.get("llm", {}).get("latencyMs", 260.0),
    profile_name=profile_summary.get("name", "local_demo"),
)
drl_model = StaticDemoDrlModel(
    latency_ms=profile_summary.get("drl", {}).get("latencyMs", 85.0),
    prefer_trained_runtime=bool(profile_summary.get("drl", {}).get("preferTrainedRuntime", True)),
    profile_name=profile_summary.get("name", "local_demo"),
)
app = Flask(__name__)


def _resolve_request_components(request_body: dict) -> tuple[dict, dict, dict]:
    attack_record = request_body.get("attackRecord") if isinstance(request_body, dict) else None
    if not isinstance(attack_record, dict):
        attack_record = request_body if isinstance(request_body, dict) else {}

    routing = request_body.get("routing") if isinstance(request_body, dict) and isinstance(request_body.get("routing"), dict) else None
    if not isinstance(routing, dict):
        routing = assign_logical_fog_node(
            attack_record,
            node_count=int(profile_summary.get("logicalFogNodeCount", 8)),
        )

    if attack_record.get("simulatedAttack") is True:
        attack_record = attach_logical_fog_metadata(attack_record, routing)

    flow = request_body.get("legacyFlow") if isinstance(request_body, dict) and isinstance(request_body.get("legacyFlow"), dict) else None
    if not isinstance(flow, dict):
        flow = extract_flow_payload(attack_record) if attack_record else {}
    if not flow:
        flow = convert_mobile_attack_to_legacy_flow(attack_record)

    return attack_record, flow, routing


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "service": "sdp-demo-backend",
            "profile": profile_summary,
            "routes": {
                "llmExpert": "/demo/llm-expert",
                "drlPolicy": "/demo/drl-policy",
                "hostedLlmAlias": "/hosted/llm-expert",
                "hostedDrlAlias": "/hosted/drl-policy",
            },
        }
    )


@app.route("/demo/llm-expert", methods=["POST"])
@app.route("/hosted/llm-expert", methods=["POST"])
def demo_llm_expert():
    payload = request.get_json(silent=True) or {}
    attack_record, flow, routing = _resolve_request_components(payload)
    result = llm_model.analyze(
        attack_record,
        flow,
        routing=routing,
        event_id=payload.get("eventId"),
    )
    return jsonify(result)


@app.route("/demo/drl-policy", methods=["POST"])
@app.route("/hosted/drl-policy", methods=["POST"])
def demo_drl_policy():
    payload = request.get_json(silent=True) or {}
    attack_record, flow, routing = _resolve_request_components(payload)
    fog_node_id = str(
        payload.get("fogNodeId")
        or routing.get("fogNodeId")
        or attack_record.get("networkContext", {}).get("fogNodeId")
        or "fog-01"
    )
    result = drl_model.predict(
        attack_record,
        flow,
        fog_node_id=fog_node_id,
        agent_state=payload.get("agentState", {}),
        expert_policy=payload.get("expertPolicy", {}),
        routing=routing,
    )
    return jsonify(result)


if __name__ == "__main__":
    print("=== SDP Demo Backend Starting ===")
    print(f"[Demo Backend] Active profile: {profile_summary.get('name')}")
    print(f"[Demo Backend] Host: {DEMO_HOST}  Port: {DEMO_PORT}")
    app.run(host=DEMO_HOST, port=DEMO_PORT)
