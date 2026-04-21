# SDP Hybrid IDS (Fog + Cloud)

This project implements a hybrid intrusion detection workflow:
- `fog_layer/`: DRL-based edge inference and traffic simulation.
- `cloud_layer/`: RAG + LLM cloud confirmation service.
- `shared/`: shared data loaders and utilities.
- `benchmarks/`: DRL, LLM, RAG, hybrid, and system-log evaluation scripts.

The zero-day expert-constrained DRL design plan for the next phase lives in `ZERO_DAY_EXPERT_DRL_PLAN.md`.

## Project Structure

```text
.
├── cloud_layer/           # Cloud layer (Flask API, RAG, LLM integration)
├── config/                # Runtime backend profiles for cloud vs local demo
├── demo_runtime/          # Static local demo LLM/DRL services and memory cards
├── fog_layer/             # Fog layer (DRL model, simulation, dashboard)
│   └── pages/             # Streamlit multipage views, including City GraphRAG
├── shared/                # Shared/data utility scripts
├── benchmarks/            # Benchmark scripts
├── data/                  # train/test/validation CSVs
├── logs/                  # runtime logs + generated figures
├── models/                # trained fog model + scaler
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. If you want the older cloud-layer LLM path, make sure Ollama is running locally with model `llama3:8b`:

```bash
ollama run llama3:8b
```

## Run

From the project root:

1. Start Cloud API:

```bash
python cloud_layer/cloud_layer_server.py
```

2. Start Fog mobile-ingest API:

```bash
python fog_layer/mobile_ingest_server.py
```

By default the fog API listens on `http://localhost:5000/ingest/attack` and escalates uncertain attacks to the cloud API at `http://localhost:5001/ingest/attack`.
Override those defaults with `FOG_API_PORT` and `CLOUD_API_URL` when the fog and cloud services run on different hosts.

3. Run hybrid simulation:

```bash
python fog_layer/main.py
```

4. Open dashboard (optional):

```bash
streamlit run fog_layer/ids_dashboard.py
```

The Streamlit app now includes a dedicated **City GraphRAG** page in the sidebar navigation. It uses dummy city-scale data to visualize how GraphRAG could connect analyst queries, retrieved evidence, attack entities, base stations, edge servers, and fog nodes.

## API compatibility

The cloud and fog layers now support the newer mobile attack-ingest shape, while the cloud layer also keeps the original legacy SDP API for older clients.

The first zero-day implementation slice is also in place:

- the cloud layer now produces a structured `expertPolicy`
- the expert policy includes a semantic state, GraphRAG view, and ranked response actions
- the fog layer now arbitrates between the DRL proposal and the expert guidance to choose an `appliedAction`
- the fog layer now writes a replay buffer for offline warm-start in `logs/zero_day_replay_buffer.csv`
- full event records are also written to `logs/zero_day_replay_events.jsonl`
- a replay-driven zero-day DRL environment now lives in `fog_layer/zero_day_ids_environment.py`
- the new replay-driven trainer now lives in `fog_layer/train_zero_day_drl.py`
- the fog pipeline can now run in `8 logical fog agents + centralized hosted endpoints` mode

To build train/validation/test splits for a future zero-day DRL policy, run:

```bash
python fog_layer/build_zero_day_replay_dataset.py
```

This exports replay-driven datasets under `data/zero_day_replay/`.

To train the new multi-action zero-day fog policy on those replay features, run:

```bash
python fog_layer/train_zero_day_drl.py --rebuild-dataset
```

The trainer saves:
- `models/zero_day_fog_dqn`
- `models/zero_day_fog_scaler.npz`
- `models/zero_day_fog_metadata.json`

This path is separate from the older binary fog classifier, so you can keep the legacy `fog_layer_train.py` baseline while iterating on the expert-constrained zero-day policy.

### Runtime profiles: local demo vs cloud hosted

The zero-day path now supports profile-based backend switching through:

- `config/runtime_profiles.json`
- `ZERO_DAY_BACKEND_PROFILE`

The default profile is `local_demo`, which points the fog pipeline at a separate local demo service that exposes:

- `POST /demo/llm-expert`
- `POST /demo/drl-policy`

Those endpoints consume the same real-time JSON payloads as the hosted contracts, so the fog API can behave like it is talking to online services even during an offline demo.

Start the local demo backend with:

```bash
python demo_runtime/demo_backend_server.py
```

Then start the fog API:

```bash
python fog_layer/mobile_ingest_server.py
```

The local demo profile already points at:

```text
http://127.0.0.1:5102/demo/llm-expert
http://127.0.0.1:5102/demo/drl-policy
```

If you want to switch to cloud endpoints, change the active profile or export:

```bash
export ZERO_DAY_BACKEND_PROFILE=cloud_hosted
export HF_TOKEN=hf_xxx
export HF_ZERO_DAY_LLM_ENDPOINT_URL=https://<your-llm-endpoint>
export HF_ZERO_DAY_DRL_ENDPOINT_URL=https://<your-drl-endpoint>
```

### Hosted 8-agent mode

To run the project as `8 logical fog agents backed by centralized cloud endpoints`, enable:

```bash
export ZERO_DAY_HOSTED_MODE=1
export LOGICAL_FOG_NODE_COUNT=8
```

If you already have Hugging Face endpoints, set:

```bash
export HF_TOKEN=hf_xxx
export HF_ZERO_DAY_LLM_ENDPOINT_URL=https://<your-llm-endpoint>
export HF_ZERO_DAY_DRL_ENDPOINT_URL=https://<your-drl-endpoint>
```

For local development, you can point those hosted URLs at the cloud server’s built-in hosted-style routes:

```bash
export HF_ZERO_DAY_LLM_ENDPOINT_URL=http://localhost:5001/hosted/llm-expert
export HF_ZERO_DAY_DRL_ENDPOINT_URL=http://localhost:5001/hosted/drl-policy
```

You can also keep `ZERO_DAY_BACKEND_PROFILE=local_demo` and run the local demo backend instead. In that mode:

- the demo LLM is a static semantic expert with a local memory catalog in `demo_runtime/demo_memory_catalog.json`
- the demo DRL service is a static local policy wrapper that can blend the saved zero-day DRL model with expert priors
- both services still accept live API requests and return the same response schema as cloud-hosted endpoints

In this architecture:
- `fog-01` through `fog-08` are logical agents selected by the router from device and topology context
- one centralized LLM endpoint builds GraphRAG-aware expert guidance
- one centralized DRL endpoint returns a fog-conditioned action
- the fog pipeline arbitrates and applies the final action

The fog API response now includes:
- `assignedFogNode`
- `routing`
- `expertPolicy`
- `hostedServices`
- `runtimeProfile`

The centralized endpoint contracts implemented in this repo are:

- `POST /hosted/llm-expert`
  Request:

```json
{
  "eventId": "device-1:DDoS_HTTP:...",
  "attackRecord": { "...": "mobile attack payload" },
  "legacyFlow": { "...": "translated flow features" },
  "routing": {
    "fogNodeId": "fog-03",
    "agentIndex": 2,
    "nodeCount": 8
  }
}
```

- `POST /hosted/drl-policy`
  Request:

```json
{
  "eventId": "device-1:DDoS_HTTP:...",
  "attackRecord": { "...": "mobile attack payload" },
  "legacyFlow": { "...": "translated flow features" },
  "fogNodeId": "fog-03",
  "agentState": {
    "threat_level": 0.2,
    "service_pressure": 0.05,
    "cloud_pressure": 0.05,
    "last_action_idx_norm": 0.0,
    "recent_novelty": 0.1,
    "episode_progress": 0.1
  },
  "expertPolicy": { "...": "LLM/GraphRAG guidance" }
}
```

These routes are designed to mirror the JSON contracts you would later deploy in Hugging Face custom endpoints.

### Demo backend API

The local demo backend exposes the same hosted-style contract plus demo-specific aliases:

- `POST /demo/llm-expert`
- `POST /demo/drl-policy`
- `POST /hosted/llm-expert`
- `POST /hosted/drl-policy`

This makes it easy to switch between:

- local static demo models
- local cloud-layer hosted-style routes
- external cloud endpoints

without changing the fog pipeline request shape.

### Fog-first mobile ingest

- `POST /ingest/attack` on the fog server
  Mobile clients should post to the fog endpoint first:

```json
{
  "simulatedAttack": true,
  "virtualDeviceId": "virtual-1",
  "attack": {
    "label": "DDoS_HTTP",
    "transport": "http",
    "features": {
      "packetRatePps": 420,
      "payloadBytes": 512,
      "flowDurationMs": 9000
    }
  },
  "mobility": {
    "speedKph": 78.3,
    "handoverCount": 3
  },
  "networkContext": {
    "latencyMs": 22,
    "jitterMs": 6
  }
}
```

The fog API translates the mobile telemetry into the legacy tabular flow schema, runs the DRL classifier locally, and only escalates low-confidence cases to the cloud `/ingest/attack` route for RAG + LLM confirmation.

For the profile-driven zero-day path, the same fog API can now instead send those translated features to:

- the local demo backend from `demo_runtime/`
- the cloud layer hosted-style routes
- external hosted endpoints such as Hugging Face

### Cloud compatibility routes

- `POST /sdp/api/analyze`
  Accepts the original payload format:

```json
{
  "flow": {
    "Rate": 1200,
    "Tot sum": 50000,
    "Protocol": "TCP"
  }
}
```

- `POST /ingest/attack`
  Accepts the same mobile simulator payload when the client needs to target the cloud service directly:

```json
{
  "simulatedAttack": true,
  "virtualDeviceId": "virtual-1",
  "attack": {
    "label": "DDoS_HTTP",
    "transport": "http",
    "features": {
      "packetRatePps": 420,
      "payloadBytes": 512,
      "flowDurationMs": 9000
    }
  },
  "mobility": {
    "speedKph": 78.3,
    "handoverCount": 3
  },
  "networkContext": {
    "latencyMs": 22,
    "jitterMs": 6
  }
}
```

The cloud `/ingest/attack` route translates the mobile packet telemetry into the legacy tabular flow schema before sending it through the existing RAG + LLM cloud analysis pipeline.

## Optional Scripts

- Train fog DRL model:

```bash
python fog_layer/fog_layer_train.py
```

- Train replay-driven zero-day DRL model:

```bash
python fog_layer/train_zero_day_drl.py --rebuild-dataset
```

- Fog-only benchmark:

```bash
python benchmarks/drl_benchmark.py
```

- Cloud-only benchmark (LLM + RAG):

```bash
python benchmarks/rag_llm_benchmark.py
```

- LLM-only benchmark (no RAG):

```bash
python benchmarks/llm_only_benchmark.py
```

- Full hybrid benchmark (DRL + LLM + RAG):

```bash
python benchmarks/hybrid_drl_rag_llm_benchmark.py
```

- Benchmark directly from system log file (`logs/sdp_system_logs.csv`):

```bash
python benchmarks/system_logs_benchmark.py
```

Notes:
- LLM-related benchmarks default to `--n-per-class 30` for laptop-friendly runtime.
- Override sample size as needed, for example: `python benchmarks/rag_llm_benchmark.py --n-per-class 100`
- Benchmarks save figures under `logs/benchmark_figures/<benchmark_name>/<scenario>/`.

## Notes

- Runtime log file: `logs/sdp_system_logs.csv`
- Cloud vector DB: `cloud_layer/chroma_db_cloud/`
- Shared loader: `shared/data_loader.py`
