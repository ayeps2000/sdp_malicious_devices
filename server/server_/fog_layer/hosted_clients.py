from __future__ import annotations

import os
import sys
from typing import Any

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
CLOUD_LAYER_DIR = os.path.join(ROOT_DIR, "cloud_layer")
if CLOUD_LAYER_DIR not in sys.path:
    sys.path.append(CLOUD_LAYER_DIR)

from cloud_layer_llm import analyze_with_llm
from cloud_layer_rag import retrieve_context
from demo_runtime.static_drl import StaticDemoDrlModel
from demo_runtime.static_llm import StaticDemoLlmModel
from mobile_attack_adapter import convert_mobile_attack_to_legacy_flow
from shared.hosted_zero_day_policy import LocalZeroDayDrlPolicyRuntime, normalize_drl_response
from shared.runtime_backend_config import resolve_runtime_profile
from zero_day_expert import build_zero_day_expert_policy


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


class HostedEndpointClientBase:
    def __init__(
        self,
        endpoint_url: str | None,
        *,
        token: str | None = None,
        timeout: float = 30.0,
        fallback_runtime: Any | None = None,
        provider_name: str = "http",
        remote_inference: bool = True,
    ):
        self.endpoint_url = (endpoint_url or "").strip()
        self.token = (token or "").strip()
        self.timeout = float(timeout)
        self.fallback_runtime = fallback_runtime
        self.provider_name = str(provider_name or "http")
        self.remote_inference = bool(remote_inference and self.endpoint_url)

    @property
    def enabled(self) -> bool:
        return bool(self.endpoint_url or self.fallback_runtime is not None)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            self.endpoint_url,
            json=payload,
            headers=self._headers(),
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()


class HostedLlmExpertClient(HostedEndpointClientBase):
    def analyze(
        self,
        attack_record: dict[str, Any],
        translated_flow: dict[str, Any] | None = None,
        *,
        routing: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        flow = translated_flow or convert_mobile_attack_to_legacy_flow(attack_record)
        payload = {
            "eventId": event_id,
            "attackRecord": attack_record,
            "legacyFlow": flow,
            "routing": routing or {},
        }

        if self.enabled:
            try:
                if self.endpoint_url:
                    response_body = self._post(payload)
                    response_body.setdefault("policySource", "hf_llm_endpoint")
                    return response_body
            except Exception as error:
                if self.fallback_runtime is not None:
                    print(f"[Hosted LLM Warning] Falling back to local demo expert path: {error}")
                    return self.fallback_runtime.analyze(
                        attack_record,
                        flow,
                        routing=routing,
                        event_id=event_id,
                    )
                print(f"[Hosted LLM Warning] Falling back to local expert path: {error}")

        if self.fallback_runtime is not None:
            return self.fallback_runtime.analyze(
                attack_record,
                flow,
                routing=routing,
                event_id=event_id,
            )

        context_entries = retrieve_context(flow)
        llm_result = analyze_with_llm(flow, context_entries)
        expert_policy = build_zero_day_expert_policy(attack_record, flow, context_entries, llm_result)
        return {
            **llm_result,
            "expertPolicy": expert_policy,
            "semanticState": expert_policy.get("semanticState", {}),
            "graphRagView": expert_policy.get("graphRagView", {}),
            "policySource": "local_cloud_fallback",
        }


class HostedDrlPolicyClient(HostedEndpointClientBase):
    def __init__(
        self,
        endpoint_url: str | None,
        *,
        token: str | None = None,
        timeout: float = 30.0,
        fallback_runtime: Any | None = None,
        provider_name: str = "http",
        remote_inference: bool = True,
    ):
        super().__init__(
            endpoint_url,
            token=token,
            timeout=timeout,
            fallback_runtime=fallback_runtime,
            provider_name=provider_name,
            remote_inference=remote_inference,
        )
        self.local_runtime = LocalZeroDayDrlPolicyRuntime()

    def predict(
        self,
        attack_record: dict[str, Any],
        translated_flow: dict[str, Any] | None = None,
        *,
        fog_node_id: str,
        agent_state: dict[str, Any] | None,
        expert_policy: dict[str, Any] | None,
        routing: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        flow = translated_flow or convert_mobile_attack_to_legacy_flow(attack_record)
        payload = {
            "eventId": event_id,
            "attackRecord": attack_record,
            "legacyFlow": flow,
            "fogNodeId": fog_node_id,
            "agentState": agent_state or {},
            "expertPolicy": expert_policy or {},
            "routing": routing or {},
        }

        if self.enabled:
            try:
                if self.endpoint_url:
                    response_body = self._post(payload)
                    return normalize_drl_response(response_body)
            except Exception as error:
                if self.fallback_runtime is not None:
                    print(f"[Hosted DRL Warning] Falling back to local demo DRL path: {error}")
                    return normalize_drl_response(
                        self.fallback_runtime.predict(
                            attack_record,
                            flow,
                            fog_node_id=fog_node_id,
                            agent_state=agent_state,
                            expert_policy=expert_policy,
                            routing=routing,
                        )
                    )
                print(f"[Hosted DRL Warning] Falling back to local zero-day policy: {error}")

        if self.fallback_runtime is not None:
            return normalize_drl_response(
                self.fallback_runtime.predict(
                    attack_record,
                    flow,
                    fog_node_id=fog_node_id,
                    agent_state=agent_state,
                    expert_policy=expert_policy,
                    routing=routing,
                )
            )

        return self.local_runtime.predict(
            attack_record,
            flow,
            fog_node_id=fog_node_id,
            agent_state=agent_state,
            expert_policy=expert_policy,
            routing=routing,
        )


def build_hosted_clients_from_env(
    profile: dict[str, Any] | None = None,
) -> tuple[HostedLlmExpertClient, HostedDrlPolicyClient]:
    profile = profile or resolve_runtime_profile()
    llm_cfg = profile.get("llm", {})
    drl_cfg = profile.get("drl", {})

    token = (
        os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGINGFACE_API_TOKEN", "").strip()
        or str(profile.get("authToken", "")).strip()
    )
    llm_url = str(llm_cfg.get("endpointUrl", "")).strip()
    drl_url = str(drl_cfg.get("endpointUrl", "")).strip()
    llm_timeout = float(llm_cfg.get("timeoutSeconds", os.getenv("HF_ZERO_DAY_TIMEOUT_SECONDS", "30")))
    drl_timeout = float(drl_cfg.get("timeoutSeconds", os.getenv("HF_ZERO_DAY_TIMEOUT_SECONDS", "30")))
    llm_provider = str(llm_cfg.get("provider", "huggingface")).strip().lower()
    drl_provider = str(drl_cfg.get("provider", "huggingface")).strip().lower()

    llm_fallback = None
    if llm_provider == "demo_static":
        llm_fallback = StaticDemoLlmModel(
            latency_ms=float(llm_cfg.get("latencyMs", 0.0)),
            profile_name=str(profile.get("name", "local_demo")),
        )

    drl_fallback = None
    if drl_provider == "demo_static":
        drl_fallback = StaticDemoDrlModel(
            latency_ms=float(drl_cfg.get("latencyMs", 0.0)),
            prefer_trained_runtime=env_flag("ZERO_DAY_DEMO_PREFER_TRAINED_RUNTIME", bool(drl_cfg.get("preferTrainedRuntime", True))),
            profile_name=str(profile.get("name", "local_demo")),
        )

    return (
        HostedLlmExpertClient(
            llm_url,
            token=token,
            timeout=llm_timeout,
            fallback_runtime=llm_fallback,
            provider_name=llm_provider,
            remote_inference=llm_provider not in {"demo_static", "local"},
        ),
        HostedDrlPolicyClient(
            drl_url,
            token=token,
            timeout=drl_timeout,
            fallback_runtime=drl_fallback,
            provider_name=drl_provider,
            remote_inference=drl_provider not in {"demo_static", "local"},
        ),
    )
