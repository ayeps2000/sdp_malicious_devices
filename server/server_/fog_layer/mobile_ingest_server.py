import os

from flask import Flask, jsonify, request

from mobile_pipeline import MobileHybridPipeline


FOG_API_PORT = int(os.getenv("FOG_API_PORT", "5000"))
pipeline = MobileHybridPipeline()
app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "service": "sdp-fog-mobile-ingest",
            "cloudApiUrl": pipeline.cloud_api_url,
            "hostedMode": pipeline.hosted_mode,
            "runtimeProfile": pipeline.runtime_summary,
            "logicalFogNodes": pipeline.logical_fog_state.node_count,
            "hostedLlmEndpoint": pipeline.llm_client.endpoint_url or "",
            "hostedDrlEndpoint": pipeline.drl_client.endpoint_url or "",
        }
    )


@app.route("/ingest/attack", methods=["POST"])
def ingest_mobile_attack():
    data = request.get_json(silent=True)

    try:
        result = pipeline.analyze_mobile_attack(data)
        return jsonify(result), 202
    except ValueError as error:
        return jsonify({"accepted": False, "error": str(error)}), 400
    except Exception as error:
        return (
            jsonify(
                {
                    "accepted": False,
                    "error": "Fog pipeline failed",
                    "details": str(error),
                }
            ),
            500,
        )


if __name__ == "__main__":
    print("=== SDP Fog Mobile Ingest Server Starting ===")
    print(f"[Fog API] Cloud escalation target: {pipeline.cloud_api_url}")
    print(f"[Fog API] Hosted zero-day mode: {pipeline.hosted_mode}")
    app.run(host="0.0.0.0", port=FOG_API_PORT)
