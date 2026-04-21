from __future__ import annotations

import copy
import json
import os
from typing import Any


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_DIR = os.path.join(ROOT_DIR, "config")
DEFAULT_CONFIG_PATH = os.path.join(CONFIG_DIR, "runtime_profiles.json")

DEFAULT_RUNTIME_CONFIG: dict[str, Any] = {
    "defaultProfile": "local_demo",
    "profiles": {
        "local_demo": {
            "description": "Local static demo endpoints that behave like hosted LLM/DRL services.",
            "hostedMode": True,
            "logicalFogNodeCount": 8,
            "demoServer": {
                "host": "127.0.0.1",
                "port": 5102,
            },
            "llm": {
                "provider": "demo_static",
                "endpointUrl": "http://127.0.0.1:5102/demo/llm-expert",
                "timeoutSeconds": 10,
                "latencyMs": 260,
            },
            "drl": {
                "provider": "demo_static",
                "endpointUrl": "http://127.0.0.1:5102/demo/drl-policy",
                "timeoutSeconds": 10,
                "latencyMs": 85,
                "preferTrainedRuntime": True,
            },
        },
        "cloud_hosted": {
            "description": "Cloud-hosted endpoints such as Hugging Face or other managed APIs.",
            "hostedMode": True,
            "logicalFogNodeCount": 8,
            "llm": {
                "provider": "huggingface",
                "endpointUrl": "",
                "timeoutSeconds": 30,
                "latencyMs": 0,
            },
            "drl": {
                "provider": "huggingface",
                "endpointUrl": "",
                "timeoutSeconds": 30,
                "latencyMs": 0,
                "preferTrainedRuntime": False,
            },
        },
    },
}


def _to_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_runtime_config(config_path: str | None = None) -> dict[str, Any]:
    path = config_path or os.getenv("ZERO_DAY_BACKEND_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    config = copy.deepcopy(DEFAULT_RUNTIME_CONFIG)

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            config = _deep_merge(config, loaded)

    return config


def resolve_runtime_profile(
    profile_name: str | None = None,
    *,
    config_path: str | None = None,
) -> dict[str, Any]:
    config = load_runtime_config(config_path)
    default_name = str(config.get("defaultProfile", "local_demo"))
    requested = str(profile_name or os.getenv("ZERO_DAY_BACKEND_PROFILE") or default_name)
    profiles = config.get("profiles", {})

    if requested not in profiles:
        requested = default_name

    profile = copy.deepcopy(profiles.get(requested, {}))
    profile.setdefault("llm", {})
    profile.setdefault("drl", {})
    profile.setdefault("demoServer", {})
    profile["name"] = requested

    if os.getenv("ZERO_DAY_HOSTED_MODE") is not None:
        profile["hostedMode"] = _to_bool(os.getenv("ZERO_DAY_HOSTED_MODE"), default=_to_bool(profile.get("hostedMode"), True))

    if os.getenv("LOGICAL_FOG_NODE_COUNT"):
        try:
            profile["logicalFogNodeCount"] = max(1, int(os.getenv("LOGICAL_FOG_NODE_COUNT", "8")))
        except ValueError:
            profile["logicalFogNodeCount"] = max(1, int(profile.get("logicalFogNodeCount", 8)))
    else:
        profile["logicalFogNodeCount"] = max(1, int(profile.get("logicalFogNodeCount", 8)))

    hf_token = (
        os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGINGFACE_API_TOKEN", "").strip()
        or str(profile.get("authToken", "")).strip()
    )
    if hf_token:
        profile["authToken"] = hf_token

    llm_cfg = profile["llm"]
    drl_cfg = profile["drl"]

    llm_cfg.setdefault("provider", "demo_static" if requested == "local_demo" else "huggingface")
    drl_cfg.setdefault("provider", llm_cfg.get("provider", "huggingface"))
    llm_cfg.setdefault("timeoutSeconds", 30)
    drl_cfg.setdefault("timeoutSeconds", 30)
    llm_cfg.setdefault("latencyMs", 0)
    drl_cfg.setdefault("latencyMs", 0)
    drl_cfg.setdefault("preferTrainedRuntime", True)

    if os.getenv("HF_ZERO_DAY_LLM_ENDPOINT_URL"):
        llm_cfg["endpointUrl"] = os.getenv("HF_ZERO_DAY_LLM_ENDPOINT_URL", "").strip()
    if os.getenv("HF_ZERO_DAY_DRL_ENDPOINT_URL"):
        drl_cfg["endpointUrl"] = os.getenv("HF_ZERO_DAY_DRL_ENDPOINT_URL", "").strip()
    if os.getenv("HF_ZERO_DAY_TIMEOUT_SECONDS"):
        try:
            timeout = float(os.getenv("HF_ZERO_DAY_TIMEOUT_SECONDS", "30"))
        except ValueError:
            timeout = 30.0
        llm_cfg["timeoutSeconds"] = timeout
        drl_cfg["timeoutSeconds"] = timeout

    return profile


def describe_runtime_profile(profile: dict[str, Any]) -> dict[str, Any]:
    llm_cfg = profile.get("llm", {})
    drl_cfg = profile.get("drl", {})
    demo_cfg = profile.get("demoServer", {})
    return {
        "name": str(profile.get("name", "unknown")),
        "description": str(profile.get("description", "")),
        "hostedMode": _to_bool(profile.get("hostedMode"), True),
        "logicalFogNodeCount": max(1, int(profile.get("logicalFogNodeCount", 8))),
        "llm": {
            "provider": str(llm_cfg.get("provider", "unknown")),
            "endpointUrl": str(llm_cfg.get("endpointUrl", "")),
            "timeoutSeconds": float(llm_cfg.get("timeoutSeconds", 30)),
            "latencyMs": float(llm_cfg.get("latencyMs", 0)),
        },
        "drl": {
            "provider": str(drl_cfg.get("provider", "unknown")),
            "endpointUrl": str(drl_cfg.get("endpointUrl", "")),
            "timeoutSeconds": float(drl_cfg.get("timeoutSeconds", 30)),
            "latencyMs": float(drl_cfg.get("latencyMs", 0)),
            "preferTrainedRuntime": _to_bool(drl_cfg.get("preferTrainedRuntime"), True),
        },
        "demoServer": {
            "host": str(demo_cfg.get("host", "127.0.0.1")),
            "port": int(demo_cfg.get("port", 5102)),
        },
    }
