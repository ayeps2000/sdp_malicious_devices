import time
import pandas as pd
import requests
import os
import sys
from datetime import datetime
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from shared.data_loader import load_sdp_dataset, get_balanced_sample, FEATURE_COLS
from fog_layer_node import FogLayerNode

LOG_DIR = os.path.join(BASE_DIR, "../logs")
LOG_FILE = os.path.join(LOG_DIR, "system_logs.csv")
CLOUD_API_URL = os.getenv("CLOUD_API_URL", "http://localhost:5001/sdp/api/analyze")
EXPERIENCE_BUFFER_FILE = os.path.join(LOG_DIR, "llm_experience_buffer.csv") # <--- NEW: Buffer File

if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

def normalize_binary_label(raw_label, default=1):
    if isinstance(raw_label, (int, float)):
        return 1 if int(raw_label) == 1 else 0

    text = str(raw_label).strip().lower()
    if text in {"1", "attack", "malicious", "malicious_attack", "threat", "true"}:
        return 1
    if text in {"0", "benign", "normal", "normal_traffic", "false"}:
        return 0
    return default

def log_event(timestamp, flow_id, source, decision, actual, fog_time, cloud_time, note=""):
    headers = not os.path.isfile(LOG_FILE)
    total_latency = fog_time + cloud_time
    
    data = {
        "timestamp": [timestamp],
        "flow_id": [flow_id],
        "decision_source": [source],
        "decision": [decision],
        "actual": [actual],
        "fog_time_ms": [fog_time],
        "cloud_time_ms": [cloud_time],
        "total_latency_ms": [total_latency],
        "note": [note]
    }
    pd.DataFrame(data).to_csv(LOG_FILE, mode='a', header=headers, index=False)
    
    verdict = "ATTACK" if decision == 1 else "BENIGN"
    match = "✅" if decision == actual else "❌"
    print(f"[{source}] Flow {flow_id} -> {verdict} {match} | Latency: {total_latency:.1f}ms | {note[:60]}...")

# ---> NEW: Save to offline training buffer <---
def save_to_experience_buffer(flow, label):
    """Saves the LLM's highly confident decision for offline DRL training."""
    row_data = {col: flow.get(col, 0.0) for col in FEATURE_COLS}
    row_data["label_bin"] = label
    
    df = pd.DataFrame([row_data])
    header = not os.path.exists(EXPERIENCE_BUFFER_FILE)
    df.to_csv(EXPERIENCE_BUFFER_FILE, mode='a', header=header, index=False)

def start_simulation():
    if os.path.exists(LOG_FILE): 
        os.remove(LOG_FILE)
        
    print(f"=== Starting SDP Hybrid IDS (Zero-Day Attack Test) ===")
    fog_node = FogLayerNode()
    
    df = load_sdp_dataset("test", only_zero_days=True)
    if df.empty: return

    batch = get_balanced_sample(df, n_per_class=2500) 
    
    for i, row in batch.iterrows():
        flow = row.to_dict()
        actual_label = int(row["label_bin"])
        timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        
        t0 = time.time()
        action, source, fog_guess = fog_node.predict_packet(flow)
        t1 = time.time()
        fog_latency = (t1 - t0) * 1000
        
        if action != 2:
            log_event(timestamp, i, source, action, actual_label, fog_latency, 0, "Resolved at Edge")
        else:
            distilled_payload = fog_node.distill_flow(flow)
            
            try:
                t2_start = time.time()
                resp = requests.post(
                    CLOUD_API_URL,
                    json={
                        "flow": distilled_payload,
                        "timestamp": timestamp,
                        "fog_best_guess": fog_guess,
                        "fog_escalation_reason": source
                    },
                    timeout=60
                )
                
                if resp.status_code == 200:
                    res = resp.json()
                    cloud_decision = normalize_binary_label(res.get("label", 1), default=1)
                    note = res.get("reason", "")
                    
                    final_decision = cloud_decision
                    final_source = "Cloud-Confirmed"

                    # ---> NEW: Save verified zero-days to the DRL experience buffer <---
                    if "System Error" not in note and "Fail-closed" not in note:
                        save_to_experience_buffer(flow, cloud_decision)
                        
                else:
                    final_decision = 1
                    note = f"Cloud Error ({resp.status_code})"
                    final_source = "Cloud-Error"
                
                cloud_latency = (time.time() - t2_start) * 1000
                log_event(timestamp, i, final_source, final_decision, actual_label, fog_latency, cloud_latency, note)
                
            except Exception as e:
                log_event(timestamp, i, "Fail-Safe-Block", 1, actual_label, fog_latency, 0, "Cloud Unreachable")

        # ---> NEW: Trigger offline retraining periodically <---
        if i > 0 and i % 100 == 0:
            fog_node.retrain_on_new_experience()

if __name__ == "__main__":
    start_simulation()