import os
import sys

from flask import Flask, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from cloud_layer_llm import analyze_with_llm
from cloud_layer_rag import collection, retrieve_context, store_new_threat
from mobile_attack_adapter import build_mobile_ingest_response, convert_mobile_attack_to_legacy_flow, extract_flow_payload
from shared.hosted_zero_day_policy import LocalZeroDayDrlPolicyRuntime, normalize_drl_response
from shared.logical_fog import assign_logical_fog_node, attach_logical_fog_metadata
from zero_day_expert import build_zero_day_expert_policy

app = Flask(__name__)
local_zero_day_runtime = LocalZeroDayDrlPolicyRuntime()

AUTO_STORE_ATTACKS = os.getenv("AUTO_STORE_ATTACKS", "0").strip().lower() in {"1", "true", "yes", "on"}
AUTO_STORE_MIN_ATTACK_MATCHES = int(os.getenv("AUTO_STORE_MIN_ATTACK_MATCHES", "2"))
AUTO_STORE_MAX_BENIGN_MATCHES = int(os.getenv("AUTO_STORE_MAX_BENIGN_MATCHES", "0"))
AUTO_STORE_MAX_MATCH_DISTANCE = float(os.getenv("AUTO_STORE_MAX_MATCH_DISTANCE", "0.45"))

def to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}

def has_system_error(result: dict) -> bool:
    reason = str(result.get("reason", ""))
    return "system error" in reason.lower()

def count_strong_context_hits(context_entries, max_distance):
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

        if distance is None or distance > max_distance:
            continue

        attack_hits += int(bool(entry.get("is_attack", False)))
        benign_hits += int(bool(entry.get("is_benign", False)))

    return attack_hits, benign_hits


def run_cloud_analysis(request_body: dict):
    flow = extract_flow_payload(request_body)
    context_entries = retrieve_context(flow)
    llm_result = analyze_with_llm(flow, context_entries)
    expert_policy = build_zero_day_expert_policy(request_body, flow, context_entries, llm_result)
    result = dict(llm_result)
    result["expertPolicy"] = expert_policy
    result["semanticState"] = expert_policy.get("semanticState", {})
    result["graphRagView"] = expert_policy.get("graphRagView", {})

    analyst_verified = to_bool(request_body.get("analyst_verified", False))
    is_attack = int(llm_result.get("label", 1)) == 1
    cloud_error = has_system_error(llm_result)

    if is_attack and not cloud_error:
        should_store = analyst_verified

        if not should_store and AUTO_STORE_ATTACKS:
            attack_hits, benign_hits = count_strong_context_hits(
                context_entries,
                AUTO_STORE_MAX_MATCH_DISTANCE
            )
            should_store = (
                attack_hits >= AUTO_STORE_MIN_ATTACK_MATCHES
                and benign_hits <= AUTO_STORE_MAX_BENIGN_MATCHES
            )

        if should_store:
            store_new_threat(flow, llm_result.get("reason", ""))

    return flow, context_entries, result


def resolve_attack_record_and_flow(request_body: dict) -> tuple[dict, dict]:
    attack_record = request_body.get("attackRecord") if isinstance(request_body, dict) else None
    if not isinstance(attack_record, dict):
        attack_record = request_body or {}

    if isinstance(request_body, dict) and isinstance(request_body.get("legacyFlow"), dict):
        flow = request_body["legacyFlow"]
    else:
        flow = extract_flow_payload(attack_record)

    if attack_record.get("simulatedAttack") is True:
        routing = request_body.get("routing") if isinstance(request_body, dict) else None
        if not isinstance(routing, dict):
            routing = assign_logical_fog_node(attack_record)
        attack_record = attach_logical_fog_metadata(attack_record, routing)

    return attack_record, flow


def build_hosted_llm_response(request_body: dict) -> dict:
    attack_record, flow = resolve_attack_record_and_flow(request_body)
    context_entries = retrieve_context(flow)
    llm_result = analyze_with_llm(flow, context_entries)
    expert_policy = build_zero_day_expert_policy(attack_record, flow, context_entries, llm_result)

    return {
        **llm_result,
        "expertPolicy": expert_policy,
        "semanticState": expert_policy.get("semanticState", {}),
        "graphRagView": expert_policy.get("graphRagView", {}),
        "policySource": "local_hosted_llm_endpoint",
    }


def build_hosted_drl_response(request_body: dict) -> dict:
    attack_record, flow = resolve_attack_record_and_flow(request_body)
    routing = request_body.get("routing") if isinstance(request_body, dict) else {}
    fog_node_id = str(
        request_body.get("fogNodeId")
        or routing.get("fogNodeId")
        or attack_record.get("networkContext", {}).get("fogNodeId")
        or "fog-01"
    )
    agent_state = request_body.get("agentState", {}) if isinstance(request_body, dict) else {}
    expert_policy = request_body.get("expertPolicy", {}) if isinstance(request_body, dict) else {}

    response_body = local_zero_day_runtime.predict(
        attack_record,
        flow,
        fog_node_id=fog_node_id,
        agent_state=agent_state,
        expert_policy=expert_policy,
    )
    return normalize_drl_response(
        {
            **response_body,
            "policySource": "local_hosted_drl_endpoint",
        }
    )


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "service": "sdp-cloud-layer",
        "hostedEndpoints": {
            "llmExpert": "/hosted/llm-expert",
            "drlPolicy": "/hosted/drl-policy",
        },
    })

@app.route('/sdp/api/analyze', methods=['POST'])
def analyze_flow():
    data = request.json
    try:
        _, _, result = run_cloud_analysis(data or {})
        return jsonify(result)
    except ValueError as error:
        return jsonify({"label": 1, "reason": str(error)}), 400


@app.route('/ingest/attack', methods=['POST'])
def ingest_mobile_attack():
    data = request.json
    try:
        _, _, result = run_cloud_analysis(data or {})
        return jsonify(build_mobile_ingest_response(data or {}, result)), 202
    except ValueError as error:
        return jsonify({"accepted": False, "error": str(error)}), 400


@app.route('/hosted/llm-expert', methods=['POST'])
def hosted_llm_expert():
    data = request.json or {}
    try:
        return jsonify(build_hosted_llm_response(data))
    except ValueError as error:
        return jsonify({"label": 1, "reason": str(error)}), 400


@app.route('/hosted/drl-policy', methods=['POST'])
def hosted_drl_policy():
    data = request.json or {}
    try:
        return jsonify(build_hosted_drl_response(data))
    except ValueError as error:
        return jsonify({"action": "mirror_to_deep_inspection", "reason": str(error)}), 400

if __name__ == '__main__':
    print("=== SDP Cloud Server Starting ===")
    if collection.count() == 0:
        print("[Cloud Server] Vector DB is empty. Initializing Threat Intel via seek_knowledge.py...")
        try:
            import seek_knowledge

            seek_knowledge.seed_database()
        except Exception as error:
            print(f"[Cloud Server Warning] Threat seeding skipped: {error}")
    else:
        print(f"[Cloud Server] Vector DB loaded with {collection.count()} threat memories.")
        
    app.run(host='0.0.0.0', port=5001)
