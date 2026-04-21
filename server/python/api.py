import inspect
import json
from datetime import datetime, timezone
from typing import Any

from fastapi import Body, FastAPI, HTTPException


def _assert_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def _prune_nullish(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {key: item for key, item in value.items() if item is not None}


def _is_normalized_attack_record(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and bool(value.get("virtualDeviceId"))
        and isinstance(value.get("featureVector"), dict)
        and isinstance(value.get("mobility"), dict)
    )


def read_attack_record(request_body: dict[str, Any]) -> dict[str, Any]:
    body = _assert_object(request_body, "Request body")
    attack = _assert_object(body.get("attack"), "attack")
    mobility = _assert_object(body.get("mobility"), "mobility")

    if body.get("simulatedAttack") is not True:
        raise ValueError("Expected simulatedAttack=true")

    virtual_device_id = body.get("virtualDeviceId")
    if not virtual_device_id:
        raise ValueError("virtualDeviceId is required")

    attack_label = attack.get("label")
    if not attack_label:
        raise ValueError("attack.label is required")

    return {
        "receivedAt": datetime.now(timezone.utc).isoformat(),
        "sessionId": body.get("sessionId", "unknown-session"),
        "virtualDeviceId": virtual_device_id,
        "attackType": attack_label,
        "attackFamily": attack.get("family", "unknown-family"),
        "severity": attack.get("severity", "unknown-severity"),
        "datasets": attack.get("sourceDatasets", []),
        "featureVector": attack.get("features", {}),
        "mobility": mobility,
        "networkContext": body.get("networkContext", {}),
        "raw": body,
    }


def build_packet_telemetry_view(record_or_body: dict[str, Any]) -> dict[str, Any]:
    record = record_or_body if _is_normalized_attack_record(record_or_body) else read_attack_record(record_or_body)
    raw = _prune_nullish(record.get("raw"))
    source_device = _prune_nullish(raw.get("sourceDevice"))
    attack = _prune_nullish(raw.get("attack"))

    return {
        "packetSourceNote": (
            "Structured mobile telemetry derived from simulated packet and flow features. "
            "This is not a raw PCAP capture."
        ),
        "observedAt": raw.get("observedAt", record["receivedAt"]),
        "receivedAt": record["receivedAt"],
        "sessionId": record["sessionId"],
        "virtualDeviceId": record["virtualDeviceId"],
        "sourceDevice": _prune_nullish(
            {
                "physicalDeviceType": source_device.get("physicalDeviceType", "phone"),
                "emulatedRole": source_device.get("emulatedRole"),
                "budgetMode": source_device.get("budgetMode"),
            }
        ),
        "attack": _prune_nullish(
            {
                "type": record["attackType"],
                "family": record["attackFamily"],
                "severity": record["severity"],
                "transport": attack.get("transport"),
                "semanticHint": attack.get("semanticHint"),
            }
        ),
        "packetFeatures": _prune_nullish(record.get("featureVector")),
        "mobility": _prune_nullish(record.get("mobility")),
        "networkContext": _prune_nullish(record.get("networkContext")),
        "sourceDatasets": record.get("datasets", []),
        "sourcePapers": attack.get("sourcePapers", []),
    }


def build_llm_packet_input(
    record_or_body: dict[str, Any],
    question: str = (
        "Analyze this mobile-device telemetry, explain the most likely malicious behavior, "
        "list the strongest indicators, describe any mobility impact, and recommend the "
        "next containment step."
    ),
    response_format: str = (
        "Return JSON with keys summary, suspectedAttack, confidence, indicators, "
        "mobilityImpact, and recommendedAction."
    ),
) -> dict[str, Any]:
    packet_view = build_packet_telemetry_view(record_or_body)
    system_prompt = (
        "You analyze packet-like telemetry from a mobile attack simulator. "
        "The input is structured JSON, not raw packet capture. Treat packetFeatures as "
        "extracted flow and packet measurements, then combine them with mobility and network context."
    )
    user_prompt = (
        f"{question}\n\n"
        f"{response_format}\n\n"
        f"Mobile packet telemetry:\n{json.dumps(packet_view, indent=2)}"
    )

    return {
        "packetView": packet_view,
        "systemPrompt": system_prompt,
        "userPrompt": user_prompt,
        "developerPrompt": system_prompt,
        "messages": [
            {"role": "developer", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "suggestedResponseShape": {
            "summary": "string",
            "suspectedAttack": "string",
            "confidence": "number between 0 and 1",
            "indicators": ["string"],
            "mobilityImpact": "string",
            "recommendedAction": "string",
        },
    }


async def analyze_attack_record_with_llm(
    record_or_body: dict[str, Any],
    analyze_with_llm,
    question: str = (
        "Analyze this mobile-device telemetry, explain the most likely malicious behavior, "
        "list the strongest indicators, describe any mobility impact, and recommend the "
        "next containment step."
    ),
    response_format: str = (
        "Return JSON with keys summary, suspectedAttack, confidence, indicators, "
        "mobilityImpact, and recommendedAction."
    ),
) -> dict[str, Any]:
    if not callable(analyze_with_llm):
        raise ValueError("analyze_with_llm must be callable")

    record = record_or_body if _is_normalized_attack_record(record_or_body) else read_attack_record(record_or_body)
    llm_input = build_llm_packet_input(record, question=question, response_format=response_format)
    analysis = analyze_with_llm(llm_input, record)

    if inspect.isawaitable(analysis):
        analysis = await analysis

    return {
        "record": record,
        "llmInput": llm_input,
        "analysis": analysis,
    }


def build_custom_model_packet_input(
    record_or_body: dict[str, Any],
    question: str = (
        "Analyze this mobile-device telemetry, explain the most likely malicious behavior, "
        "list the strongest indicators, describe any mobility impact, and recommend the "
        "next containment step."
    ),
    response_format: str = (
        "Return JSON with keys summary, suspectedAttack, confidence, indicators, "
        "mobilityImpact, and recommendedAction."
    ),
) -> dict[str, Any]:
    return build_llm_packet_input(record_or_body, question=question, response_format=response_format)


async def analyze_attack_record_with_custom_model(
    record_or_body: dict[str, Any],
    analyze_with_model,
    question: str = (
        "Analyze this mobile-device telemetry, explain the most likely malicious behavior, "
        "list the strongest indicators, describe any mobility impact, and recommend the "
        "next containment step."
    ),
    response_format: str = (
        "Return JSON with keys summary, suspectedAttack, confidence, indicators, "
        "mobilityImpact, and recommendedAction."
    ),
) -> dict[str, Any]:
    return await analyze_attack_record_with_llm(
        record_or_body,
        analyze_with_model,
        question=question,
        response_format=response_format,
    )


app = FastAPI(title="Attack Ingest API", version="1.0.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "attack-ingest-python",
        "time": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/ingest/attack", status_code=202)
async def ingest_attack(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    try:
        record = read_attack_record(body)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    model_input = build_custom_model_packet_input(record)

    print(
        {
            "message": "attack received",
            "attackType": record["attackType"],
            "virtualDeviceId": record["virtualDeviceId"],
            "edgeNodeHint": record["mobility"].get("edgeNodeHint"),
            "fogNodeHint": record["mobility"].get("fogNodeHint"),
            "modelPacketFeatureKeys": list(model_input["packetView"]["packetFeatures"].keys()),
        }
    )

    # Plug the student's custom model in here.
    # Example:
    # result = await analyze_attack_record_with_custom_model(record, your_model_callback)
    # print("custom model analysis", result["analysis"])
    #
    # Optional OpenAI example:
    # from openai_client import create_openai_packet_analyzer
    # analyze_with_openai = create_openai_packet_analyzer()
    # result = await analyze_attack_record_with_custom_model(record, analyze_with_openai)

    return {
        "accepted": True,
        "attackType": record["attackType"],
        "virtualDeviceId": record["virtualDeviceId"],
        "receivedAt": record["receivedAt"],
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=3000, reload=True)
