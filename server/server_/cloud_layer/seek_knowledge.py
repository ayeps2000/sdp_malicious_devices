import pandas as pd
import chromadb
import os
import uuid

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "../data/train/train.csv")
DB_PATH = os.path.join(BASE_DIR, "chroma_db_cloud")

DEFAULT_ATTACK_SAMPLES_PER_LABEL = int(os.getenv("SEED_ATTACK_PER_LABEL", "80"))
DEFAULT_BENIGN_TARGET = int(os.getenv("SEED_BENIGN_TARGET", "3000"))
DEFAULT_BATCH_SIZE = int(os.getenv("SEED_BATCH_SIZE", "500"))
DEFAULT_RANDOM_STATE = int(os.getenv("SEED_RANDOM_STATE", "42"))
DEFAULT_RESET_COLLECTION = os.getenv("SEED_RESET_COLLECTION", "0").strip().lower() in {
    "1", "true", "yes", "on"
}

def build_fingerprint(flow_data: dict) -> str:
    """Builds a dense, 46-dimensional string representation of the packet"""
    keys = [
        # 1. High Priority Volumetric & Variance Features
        "Rate", "Variance", "Tot sum", "IAT", "flow_duration", "Covariance",
        "AVG", "Std", "Min", "Max", "Weight", "Srate", "Drate",
        # 2. Protocol Flags
        "HTTP", "HTTPS", "TCP", "UDP", "DNS", "ICMP", "SSH", "Telnet", 
        # 3. Packet Counts and TCP Flags
        "Number", "Tot size", "Magnitue", "Radius", "ack_count", "syn_count",
        "fin_count", "urg_count", "rst_count", "fin_flag_number", "syn_flag_number", 
        "rst_flag_number", "psh_flag_number", "ack_flag_number", "ece_flag_number",
        "cwr_flag_number", "SMTP", "IRC", "DHCP", "ARP", "IPv", "LLC", "Header_Length", "Duration"
    ]
    protocol = flow_data.get("Protocol", flow_data.get("Protocol Type", "Unknown"))
    parts = [f"Protocol:{protocol}"]
    
    for k in keys:
        try:
            v = float(flow_data.get(k, 0.0))
            parts.append(f"{k}:{v:.2f}")
        except:
            parts.append(f"{k}:0.00")
            
    return " | ".join(parts)

def safe_int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)

def sample_rows(df: pd.DataFrame, n: int, random_state: int) -> pd.DataFrame:
    if df.empty or n <= 0:
        return df.iloc[0:0]

    n = min(n, len(df))
    return df.sample(n=n, replace=False, random_state=random_state)

def build_records(sample_df: pd.DataFrame, label_str: str, is_benign: bool):
    docs, metadatas, ids = [], [], []

    verdict = "BENIGN TRAFFIC" if is_benign else "MALICIOUS ATTACK"
    label_key = "Traffic Type" if is_benign else "Attack Type"
    category = "BENIGN" if is_benign else "ATTACK"

    for i, row in sample_df.iterrows():
        row_dict = row.to_dict()
        doc_text = build_fingerprint(row_dict)
        docs.append(doc_text)
        metadatas.append({
            "type": "seed_example",
            "label": label_str,
            "category": category,
            "prefix": f"VERDICT: [{verdict}] | {label_key}: {label_str} | "
        })
        ids.append(f"seed_{label_str}_{i}_{uuid.uuid4().hex[:8]}")

    return docs, metadatas, ids

def add_in_batches(collection, docs, metadatas, ids, batch_size: int):
    if not docs:
        return

    total = len(docs)
    for start in range(0, total, max(1, batch_size)):
        end = min(total, start + max(1, batch_size))
        collection.add(
            documents=docs[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end]
        )

def seed_database(
    attack_samples_per_label: int = DEFAULT_ATTACK_SAMPLES_PER_LABEL,
    benign_target: int = DEFAULT_BENIGN_TARGET,
    batch_size: int = DEFAULT_BATCH_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    reset_collection: bool = DEFAULT_RESET_COLLECTION,
):
    print(f"Loading dataset from {DATA_PATH}...")
    if not os.path.exists(DATA_PATH):
        print("❌ Error: Dataset not found. Check path.")
        return

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    
    client = chromadb.PersistentClient(path=DB_PATH)
    collection_name = "sdp_threat_intel"

    if reset_collection:
        try:
            client.delete_collection(name=collection_name)
            print("[Seed] Existing collection removed due to reset option.")
        except Exception:
            pass

    collection = client.get_or_create_collection(name=collection_name)

    if "label" not in df.columns:
        print("❌ Error: 'label' column not found.")
        return

    attack_samples_per_label = max(0, safe_int(attack_samples_per_label, DEFAULT_ATTACK_SAMPLES_PER_LABEL))
    benign_target = max(0, safe_int(benign_target, DEFAULT_BENIGN_TARGET))
    batch_size = max(1, safe_int(batch_size, DEFAULT_BATCH_SIZE))
    random_state = safe_int(random_state, DEFAULT_RANDOM_STATE)

    labels_series = df["label"].astype(str).str.strip()
    benign_mask = labels_series.str.contains("Benign", case=False, na=False)
    benign_df = df[benign_mask]
    attack_df = df[~benign_mask]

    docs, metadatas, ids = [], [], []
    benign_seeded = 0
    attack_seeded = 0

    print("Extracting balanced examples to expand RAG Memory...")
    if benign_target > 0 and not benign_df.empty:
        benign_samples = sample_rows(benign_df, benign_target, random_state=random_state)
        b_docs, b_meta, b_ids = build_records(benign_samples, "BenignTraffic", is_benign=True)
        docs.extend(b_docs)
        metadatas.extend(b_meta)
        ids.extend(b_ids)
        benign_seeded = len(b_docs)

    attack_labels = sorted(attack_df["label"].astype(str).str.strip().unique().tolist())
    for idx, label in enumerate(attack_labels):
        attack_label_df = attack_df[attack_df["label"].astype(str).str.strip() == label]
        attack_samples = sample_rows(
            attack_label_df,
            attack_samples_per_label,
            random_state=(random_state + idx),
        )
        a_docs, a_meta, a_ids = build_records(attack_samples, label, is_benign=False)
        docs.extend(a_docs)
        metadatas.extend(a_meta)
        ids.extend(a_ids)
        attack_seeded += len(a_docs)

    if not docs:
        print("❌ No records prepared for seeding.")
        return

    try:
        add_in_batches(collection, docs, metadatas, ids, batch_size=batch_size)
        print(
            "✅ Seeding complete | "
            f"BENIGN={benign_seeded}, ATTACK={attack_seeded}, TOTAL={len(docs)}"
        )
    except Exception as e:
        print(f"❌ Error injecting data: {e}")

if __name__ == "__main__":
    seed_database()
