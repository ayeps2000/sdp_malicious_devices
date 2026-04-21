import requests
import json
import re

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3:8b"

try:
    from cloud_layer_rag import SIMILARITY_THRESHOLD as RAG_SIMILARITY_THRESHOLD
except Exception:
    RAG_SIMILARITY_THRESHOLD = 0.65

# Keep prompt-context filtering aligned with RAG retrieval cutoff.
CONTEXT_DISTANCE_THRESHOLD = float(RAG_SIMILARITY_THRESHOLD)
STRONG_MATCH_THRESHOLD = max(0.0, CONTEXT_DISTANCE_THRESHOLD - 0.05)

def to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0

def normalize_context(context):
    entries = []
    for item in context or []:
        if isinstance(item, dict):
            doc = str(item.get("document", ""))
            distance = item.get("distance")
            try:
                distance = float(distance) if distance is not None else None
            except (TypeError, ValueError):
                distance = None
            is_attack = bool(item.get("is_attack", False))
            is_benign = bool(item.get("is_benign", False))
        else:
            doc = str(item)
            distance = None
            is_attack = False
            is_benign = False

        upper_doc = doc.upper()
        is_attack = is_attack or ("MALICIOUS ATTACK" in upper_doc)
        is_benign = is_benign or ("BENIGN TRAFFIC" in upper_doc)

        entries.append({
            "document": doc,
            "distance": distance,
            "is_attack": is_attack,
            "is_benign": is_benign
        })

    return entries

def build_context_str(context_entries):
    if not context_entries:
        return "No prior history."

    lines = []
    for entry in context_entries:
        distance = entry["distance"]
        
        # Filter out weaker matches to keep context signal clean.
        if distance is not None and distance > CONTEXT_DISTANCE_THRESHOLD:
            continue

        tag = "ATTACK" if entry["is_attack"] else "BENIGN" if entry["is_benign"] else "UNKNOWN"
        distance_txt = f"{distance:.4f}" if distance is not None else "n/a"
        lines.append(f"- [distance={distance_txt}] [context={tag}] {entry['document']}")

    if not lines:
        return "No prior history."

    return "\n".join(lines)

def parse_label(raw_label):
    if isinstance(raw_label, (int, float)):
        return 1 if int(raw_label) == 1 else 0

    text = str(raw_label).strip().lower()
    if text in {"1", "attack", "malicious", "malicious_attack", "threat", "true"}:
        return 1
    if text in {"0", "benign", "normal", "normal_traffic", "false"}:
        return 0

    raise ValueError(f"Unsupported label value: {raw_label}")

def hard_attack_reason(flow):
    rate = to_float(flow.get("Rate", 0))
    total = to_float(flow.get("Tot sum", 0))

    if rate > 25000 or total > 1000000:
        return "hard-rule volumetric anomaly (extremely high Rate or Tot sum)"

    return ""

def apply_fail_closed_guardrails(label, reason, flow, context_entries):
    if label != 0:
        return label, reason

    hard_reason = hard_attack_reason(flow)
    if hard_reason:
        return 1, f"Fail-closed override: {hard_reason}."

    strong_attack_hits = sum(
        1 for entry in context_entries
        if entry["is_attack"] and entry["distance"] is not None and entry["distance"] <= STRONG_MATCH_THRESHOLD
    )
    strong_benign_hits = sum(
        1 for entry in context_entries
        if entry["is_benign"] and entry["distance"] is not None and entry["distance"] <= STRONG_MATCH_THRESHOLD
    )

    if strong_attack_hits > strong_benign_hits and strong_attack_hits > 0:
        return 1, "Fail-closed override: strong ATTACK context matches outnumber BENIGN matches."

    return label, reason

def analyze_with_llm(flow, context):
    context_entries = normalize_context(context)
    context_str = build_context_str(context_entries)

    prompt = f"""You are an advanced Cybersecurity AI.

Live Flow (JSON):
{json.dumps(flow, indent=2)}

RAG Context (nearest historical flows):
{context_str}

YOUR DIRECTIVE:
You must determine if the live flow is Benign (0) or an Attack (1). Follow this 2-step reasoning process.

STEP 1: RAG CONTEXT EVALUATION (PRIMARY)
- If the RAG Context shows a [context=ATTACK] history, classify as Attack (1).
- If the RAG Context shows a [context=BENIGN] history, classify as Benign (0).

STEP 2: FIXED LOGIC RULES (FALLBACK)
If the context says "No prior history.", evaluate the JSON flow manually:
- If 'Rate' and 'Tot sum' are extremely high, it is a Volumetric Flood -> Attack (1).
- If 'Rate', 'Variance', and 'Tot sum' are low/moderate and look like normal web traffic -> Benign (0).
- Do NOT assume a flow is benign just because 'Rate' is low. Application-layer attacks often use low rates, so look for irregular variances.

Respond STRICTLY with valid JSON in this exact format, with no markdown formatting:
{{"label": <0 for Benign, 1 for Attack>, "reason": "<A brief 1-sentence explanation. If you used RAG Context, you MUST explicitly state the exact distance number (e.g., 'distance=0.4521') in this sentence.>"}}
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=30)
        resp.raise_for_status() 
        
        result_text = resp.json().get("response", "")
        
        match = re.search(r'\{.*\}', result_text, re.DOTALL)
        if not match:
            return {"label": 1, "reason": "System Error: Invalid JSON format from LLM."}

        parsed = json.loads(match.group(0))
        label = parse_label(parsed.get("label", 1))
        reason = str(parsed.get("reason", "No reason provided.")).strip() or "No reason provided."
        
        label, reason = apply_fail_closed_guardrails(label, reason, flow, context_entries)

        return {
            "label": label,
            "reason": reason
        }

    except Exception as e:
        print(f"[LLM Error] {e}")
        return {"label": 1, "reason": "System Error: Connection Failed. Fallback to Zero-Trust Block."}
