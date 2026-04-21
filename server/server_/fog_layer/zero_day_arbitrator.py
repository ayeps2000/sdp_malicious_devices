from __future__ import annotations

import os
import sys
from typing import Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from shared.zero_day_defense import (
    HIGH_RISK_ACTIONS,
    label_to_default_action,
    protective_fallback_action,
    to_float,
)


def _top_expert_action(expert_policy: dict[str, Any] | None) -> str | None:
    if not isinstance(expert_policy, dict):
        return None

    explicit = expert_policy.get("expertAction")
    if explicit:
        return str(explicit)

    recommendations = expert_policy.get("recommendedActions", [])
    if recommendations and isinstance(recommendations[0], dict):
        action = recommendations[0].get("action")
        if action:
            return str(action)

    return None


def map_fog_decision_to_action(
    attack_record: dict[str, Any],
    translated_flow: dict[str, Any],
    fog_decision: dict[str, Any],
    uncertain: bool = False,
) -> str:
    if uncertain:
        return protective_fallback_action(attack_record, translated_flow)

    label = int(fog_decision.get("label", 1))
    return label_to_default_action(label, attack_record, translated_flow)


def arbitrate_zero_day_action(
    attack_record: dict[str, Any],
    translated_flow: dict[str, Any],
    fog_decision: dict[str, Any],
    decision_source: str,
    drl_action_override: str | None = None,
    expert_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    source_text = str(decision_source or "")
    fog_uncertain = "Cloud-Escalation" in source_text or "Fail-Safe" in source_text or "Cloud-Error" in source_text
    drl_action = (
        str(drl_action_override)
        if drl_action_override
        else map_fog_decision_to_action(
            attack_record,
            translated_flow,
            fog_decision,
            uncertain=fog_uncertain,
        )
    )
    expert_action = _top_expert_action(expert_policy)

    if not expert_policy:
        return {
            "appliedAction": drl_action,
            "drlAction": drl_action,
            "expertAction": None,
            "mode": "drl_only" if not fog_uncertain else "protective_fallback",
            "reason": "No expert policy available; using DRL-derived action." if not fog_uncertain else "No expert policy available during uncertain state; using protective fallback action.",
        }

    forbidden_actions = {str(action) for action in expert_policy.get("forbiddenActions", [])}
    constraint_strength = to_float(expert_policy.get("constraintStrength", 0.0))

    if drl_action in forbidden_actions and expert_action:
        applied_action = expert_action
        mode = "expert_override"
        reason = f"DRL proposed forbidden action {drl_action}; expert override applied."
    elif constraint_strength >= 0.75 and expert_action:
        applied_action = expert_action
        mode = "expert_constrained"
        reason = f"High expert constraint strength ({constraint_strength:.2f}) triggered expert-preferred action."
    elif fog_uncertain and expert_action:
        applied_action = expert_action
        mode = "uncertain_state_expert"
        reason = "Fog decision was uncertain, so the expert action was preferred."
    elif expert_action in HIGH_RISK_ACTIONS and drl_action not in HIGH_RISK_ACTIONS:
        applied_action = expert_action
        mode = "risk_elevated"
        reason = f"Expert policy elevated response from {drl_action} to {expert_action}."
    else:
        applied_action = drl_action
        mode = "drl_preferred"
        reason = "DRL action remained within expert policy safety envelope."

    return {
        "appliedAction": applied_action,
        "drlAction": drl_action,
        "expertAction": expert_action,
        "mode": mode,
        "reason": reason,
        "constraintStrength": round(constraint_strength, 3),
        "recommendedActions": expert_policy.get("recommendedActions", []),
    }
