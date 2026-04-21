import os
import uuid
from difflib import SequenceMatcher

try:
    import chromadb
except Exception as error:
    chromadb = None
    CHROMADB_IMPORT_ERROR = error
else:
    CHROMADB_IMPORT_ERROR = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db_cloud")
SIMILARITY_THRESHOLD = 0.65
DUPLICATE_DISTANCE_THRESHOLD = 0.05
DEFAULT_N_RESULTS = 5


class InMemoryCollection:
    def __init__(self):
        self._items: list[dict] = []

    def count(self):
        return len(self._items)

    def add(self, documents, metadatas, ids):
        for document, metadata, item_id in zip(documents, metadatas, ids):
            self._items.append(
                {
                    "id": item_id,
                    "document": document,
                    "metadata": metadata or {},
                }
            )

    def query(self, query_texts, n_results=DEFAULT_N_RESULTS):
        documents = []
        metadatas = []
        distances = []

        for query_text in query_texts:
            ranked = []
            for item in self._items:
                similarity = SequenceMatcher(None, query_text, item["document"]).ratio()
                distance = 1.0 - similarity
                ranked.append((distance, item))

            ranked.sort(key=lambda pair: pair[0])
            selected = ranked[:n_results]
            documents.append([item["document"] for _, item in selected])
            metadatas.append([item["metadata"] for _, item in selected])
            distances.append([distance for distance, _ in selected])

        return {
            "documents": documents,
            "metadatas": metadatas,
            "distances": distances,
        }


if chromadb is not None:
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name="sdp_threat_intel")
else:
    print(f"[Cloud RAG Warning] Falling back to in-memory collection: {CHROMADB_IMPORT_ERROR}")
    client = None
    collection = InMemoryCollection()

def build_fingerprint(flow_data: dict) -> str:
    """Must match the seed script perfectly for accurate embedding distances"""
    keys = [
        "Rate", "Variance", "Tot sum", "IAT", "flow_duration", "Covariance",
        "AVG", "Std", "Min", "Max", "Weight", "Srate", "Drate",
        "HTTP", "HTTPS", "TCP", "UDP", "DNS", "ICMP", "SSH", "Telnet", 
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

def retrieve_context(flow_data: dict, n_results=DEFAULT_N_RESULTS):
    query_text = build_fingerprint(flow_data)
    
    if collection.count() == 0:
        return []
        
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results
    )
    
    context = []
    if results and results['documents'] and len(results['documents'][0]) > 0:
        for i in range(len(results['documents'][0])):
            doc = results['documents'][0][i]
            dist = results['distances'][0][i]
            meta = results['metadatas'][0][i] or {}
            
            if dist <= SIMILARITY_THRESHOLD:
                prefix = meta.get("prefix", "")
                full_text = prefix + doc
                is_attack = meta.get("category") == "ATTACK"
                is_benign = meta.get("category") == "BENIGN"
                
                context.append({
                    "document": full_text,
                    "distance": float(dist),
                    "is_attack": is_attack,
                    "is_benign": is_benign
                })
                
    return context

def is_near_duplicate(doc_text: str, distance_threshold: float = DUPLICATE_DISTANCE_THRESHOLD) -> bool:
    if collection.count() == 0:
        return False

    try:
        existing = collection.query(query_texts=[doc_text], n_results=1)
    except Exception:
        return False

    if not existing or not existing.get("distances") or not existing["distances"][0]:
        return False

    nearest_dist = existing["distances"][0][0]
    try:
        nearest_dist = float(nearest_dist)
    except (TypeError, ValueError):
        return False

    return nearest_dist <= distance_threshold

def store_new_threat(flow_data: dict, reason: str):
    doc_text = build_fingerprint(flow_data)

    if is_near_duplicate(doc_text):
        print("[Cloud RAG] Skipped storing dynamic threat: near-duplicate fingerprint.")
        return None

    threat_id = f"threat_{uuid.uuid4().hex}"
    
    collection.add(
        documents=[doc_text],
        metadatas=[{
            "type": "dynamic_zero_day", 
            "reason": reason,
            "category": "ATTACK",
            "prefix": "VERDICT: [MALICIOUS ATTACK] | Dynamic Zero-Day | "
        }],
        ids=[threat_id]
    )
    print(f"[Cloud RAG] New Zero-Day Threat memorized! ID: {threat_id}")
    return threat_id
