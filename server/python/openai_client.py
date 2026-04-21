import json
import os
from typing import Any
from urllib import request
from urllib.error import HTTPError, URLError

try:
    from .api import build_custom_model_packet_input
except ImportError:
    from api import build_custom_model_packet_input


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for message in messages:
        normalized.append(
            {
                "role": "developer" if message.get("role") == "system" else message.get("role"),
                "content": message.get("content"),
            }
        )
    return normalized


def _extract_output_text(response_body: dict[str, Any]) -> str:
    output_text = response_body.get("output_text")
    if isinstance(output_text, str) and output_text:
        return output_text

    text_parts: list[str] = []
    for output_item in response_body.get("output", []):
        if isinstance(output_item, dict):
            if isinstance(output_item.get("text"), str):
                text_parts.append(output_item["text"])

            for content_part in output_item.get("content", []):
                if isinstance(content_part, dict) and isinstance(content_part.get("text"), str):
                    text_parts.append(content_part["text"])

    return "\n".join(text_parts).strip()


def _try_parse_json(text: str) -> Any:
    if not text:
        return None

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def build_openai_responses_body(
    record_or_llm_input: dict[str, Any],
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    llm_input = (
        record_or_llm_input
        if isinstance(record_or_llm_input, dict) and isinstance(record_or_llm_input.get("messages"), list)
        else build_custom_model_packet_input(record_or_llm_input)
    )

    return {
        "model": model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini"),
        "reasoning": {"effort": reasoning_effort or os.getenv("OPENAI_REASONING_EFFORT", "low")},
        "input": _normalize_messages(llm_input.get("messages", [])),
    }


def analyze_packet_with_openai(
    record_or_llm_input: dict[str, Any],
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
    if not resolved_api_key:
        raise ValueError("OPENAI_API_KEY is required to use the optional OpenAI packet analyzer")

    resolved_base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    request_body = build_openai_responses_body(
        record_or_llm_input,
        model=model,
        reasoning_effort=reasoning_effort,
    )
    payload = json.dumps(request_body).encode("utf-8")

    http_request = request.Request(
        f"{resolved_base_url}/responses",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_api_key}",
        },
        method="POST",
    )

    try:
        with request.urlopen(http_request) as response:
            response_body = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        error_body = error.read().decode("utf-8")
        try:
            decoded = json.loads(error_body)
            detail = decoded.get("error", {}).get("message") or error_body
        except json.JSONDecodeError:
            detail = error_body or str(error)
        raise ValueError(f"OpenAI request failed: {detail}") from error
    except URLError as error:
        raise ValueError(f"OpenAI request failed: {error.reason}") from error

    output_text = _extract_output_text(response_body)

    return {
        "provider": "openai",
        "model": request_body["model"],
        "reasoningEffort": request_body["reasoning"]["effort"],
        "outputText": output_text,
        "parsedJson": _try_parse_json(output_text),
        "rawResponse": response_body,
    }


def create_openai_packet_analyzer(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
):
    def analyze_with_openai(llm_input: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
        analysis = analyze_packet_with_openai(
            llm_input or record,
            api_key=api_key,
            base_url=base_url,
            model=model,
            reasoning_effort=reasoning_effort,
        )
        return {
            **analysis,
            "attackType": record.get("attackType"),
            "virtualDeviceId": record.get("virtualDeviceId"),
        }

    return analyze_with_openai
