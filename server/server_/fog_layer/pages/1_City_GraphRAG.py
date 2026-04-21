import html
import pandas as pd
import streamlit as st


PAGE_TITLE = "City GraphRAG Explorer"

NODE_DOMAIN = ["query", "evidence", "attack", "base_station", "edge_server", "fog_node"]
NODE_RANGE = ["#c08400", "#ea580c", "#b91c1c", "#2563eb", "#0f766e", "#7c3aed"]
STATUS_DOMAIN = ["hot", "watch", "normal"]
STATUS_RANGE = ["#ef4444", "#f59e0b", "#94a3b8"]
RELATION_DOMAIN = ["topology", "retrieval", "supports", "targets", "routes"]
RELATION_RANGE = ["#8ba6c1", "#f59e0b", "#9f1239", "#dc2626", "#16a34a"]


st.set_page_config(page_title=PAGE_TITLE, layout="wide")

st.markdown(
    """
<style>
html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top right, #f3f8ff 0%, #eef4fb 45%, #e8f0f8 100%);
    color: #0f172a;
    font-family: "Avenir Next", "Trebuchet MS", "Gill Sans", sans-serif;
}
[data-testid="stHeader"] {
    background: transparent;
}
.main .block-container {
    max-width: 1480px;
    padding-top: 1.2rem;
    padding-bottom: 1.5rem;
}
.hero {
    border: 1px solid #d9e5f0;
    border-radius: 18px;
    padding: 1.1rem 1.2rem;
    background: linear-gradient(135deg, #ffffff 0%, #edf6ff 55%, #eef1ff 100%);
    box-shadow: 0 16px 32px rgba(15, 23, 42, 0.06);
    margin-bottom: 0.85rem;
}
.hero h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.95rem;
    color: #0f3d66;
}
.hero p {
    margin: 0;
    color: #486581;
    max-width: 1100px;
}
.strip {
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid #d9e5f0;
    border-radius: 14px;
    padding: 0.65rem 0.85rem;
    margin-bottom: 0.75rem;
    color: #334e68;
}
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid #d9e5f0;
    border-radius: 16px;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.06);
    padding: 0.55rem 0.8rem;
}
[data-testid="stDataFrame"] {
    border: 1px solid #d9e5f0;
    border-radius: 14px;
}
</style>
""",
    unsafe_allow_html=True,
)


def infrastructure_nodes():
    return [
        {"id": "fog-west", "label": "Fog West", "node_type": "fog_node", "district": "Metro Core", "x": 24, "y": 18, "size": 1100},
        {"id": "fog-central", "label": "Fog Central", "node_type": "fog_node", "district": "Metro Core", "x": 50, "y": 12, "size": 1180},
        {"id": "fog-east", "label": "Fog East", "node_type": "fog_node", "district": "Metro Core", "x": 76, "y": 18, "size": 1100},
        {"id": "edge-west-1", "label": "Edge West 1", "node_type": "edge_server", "district": "North West", "x": 14, "y": 36, "size": 900},
        {"id": "edge-west-2", "label": "Edge West 2", "node_type": "edge_server", "district": "South West", "x": 30, "y": 42, "size": 900},
        {"id": "edge-central-1", "label": "Edge Central 1", "node_type": "edge_server", "district": "North Central", "x": 42, "y": 34, "size": 940},
        {"id": "edge-central-2", "label": "Edge Central 2", "node_type": "edge_server", "district": "South Central", "x": 58, "y": 34, "size": 940},
        {"id": "edge-east-1", "label": "Edge East 1", "node_type": "edge_server", "district": "North East", "x": 70, "y": 42, "size": 900},
        {"id": "edge-east-2", "label": "Edge East 2", "node_type": "edge_server", "district": "South East", "x": 86, "y": 36, "size": 900},
        {"id": "bs-nw-1", "label": "BS NW-1", "node_type": "base_station", "district": "North West", "x": 8, "y": 56, "size": 560},
        {"id": "bs-nw-2", "label": "BS NW-2", "node_type": "base_station", "district": "North West", "x": 18, "y": 60, "size": 560},
        {"id": "bs-sw-1", "label": "BS SW-1", "node_type": "base_station", "district": "South West", "x": 24, "y": 72, "size": 560},
        {"id": "bs-sw-2", "label": "BS SW-2", "node_type": "base_station", "district": "South West", "x": 34, "y": 78, "size": 560},
        {"id": "bs-nc-1", "label": "BS NC-1", "node_type": "base_station", "district": "North Central", "x": 38, "y": 58, "size": 560},
        {"id": "bs-nc-2", "label": "BS NC-2", "node_type": "base_station", "district": "North Central", "x": 48, "y": 62, "size": 560},
        {"id": "bs-sc-1", "label": "BS SC-1", "node_type": "base_station", "district": "South Central", "x": 52, "y": 72, "size": 560},
        {"id": "bs-sc-2", "label": "BS SC-2", "node_type": "base_station", "district": "South Central", "x": 62, "y": 78, "size": 560},
        {"id": "bs-ne-1", "label": "BS NE-1", "node_type": "base_station", "district": "North East", "x": 66, "y": 58, "size": 560},
        {"id": "bs-ne-2", "label": "BS NE-2", "node_type": "base_station", "district": "North East", "x": 76, "y": 62, "size": 560},
        {"id": "bs-se-1", "label": "BS SE-1", "node_type": "base_station", "district": "South East", "x": 82, "y": 72, "size": 560},
        {"id": "bs-se-2", "label": "BS SE-2", "node_type": "base_station", "district": "South East", "x": 92, "y": 78, "size": 560},
    ]


def topology_edges():
    return [
        ("edge-west-1", "fog-west"),
        ("edge-west-2", "fog-west"),
        ("edge-central-1", "fog-central"),
        ("edge-central-2", "fog-central"),
        ("edge-east-1", "fog-east"),
        ("edge-east-2", "fog-east"),
        ("bs-nw-1", "edge-west-1"),
        ("bs-nw-2", "edge-west-1"),
        ("bs-sw-1", "edge-west-2"),
        ("bs-sw-2", "edge-west-2"),
        ("bs-nc-1", "edge-central-1"),
        ("bs-nc-2", "edge-central-1"),
        ("bs-sc-1", "edge-central-2"),
        ("bs-sc-2", "edge-central-2"),
        ("bs-ne-1", "edge-east-1"),
        ("bs-ne-2", "edge-east-1"),
        ("bs-se-1", "edge-east-2"),
        ("bs-se-2", "edge-east-2"),
    ]


def district_blocks():
    return pd.DataFrame(
        [
            {"district": "North West", "x1": 0, "x2": 33, "y1": 28, "y2": 66, "shade": "North"},
            {"district": "North Central", "x1": 33, "x2": 66, "y1": 28, "y2": 66, "shade": "North"},
            {"district": "North East", "x1": 66, "x2": 100, "y1": 28, "y2": 66, "shade": "North"},
            {"district": "South West", "x1": 0, "x2": 33, "y1": 66, "y2": 100, "shade": "South"},
            {"district": "South Central", "x1": 33, "x2": 66, "y1": 66, "y2": 100, "shade": "South"},
            {"district": "South East", "x1": 66, "x2": 100, "y1": 66, "y2": 100, "shade": "South"},
        ]
    )


def scenario_catalog():
    return {
        "Metro HTTP Flood": {
            "query": "Which zones show a coordinated application-layer flood and where should mitigation start?",
            "summary": "Dummy city-wide DDoS_HTTP burst where the GraphRAG chain links west and central radio sites to edge congestion and fog-level mitigation memory.",
            "attack_nodes": [
                {"id": "attack-ddos", "label": "DDoS_HTTP Burst", "node_type": "attack", "district": "Citywide", "x": 94, "y": 20, "size": 980},
            ],
            "evidence_nodes": [
                {"id": "query-1", "label": "Analyst Query", "node_type": "query", "district": "Control", "x": 50, "y": 4, "size": 880},
                {"id": "ev-1", "label": "Telemetry Chunk: BS SW-1", "node_type": "evidence", "district": "South West", "x": 7, "y": 18, "size": 760},
                {"id": "ev-2", "label": "Edge Queue Spike: West 2", "node_type": "evidence", "district": "South West", "x": 7, "y": 34, "size": 760},
                {"id": "ev-3", "label": "Fog Playbook: L7 Rate Limit", "node_type": "evidence", "district": "Control", "x": 10, "y": 50, "size": 760},
                {"id": "ev-4", "label": "Mobility Corridor Alert", "node_type": "evidence", "district": "Central", "x": 10, "y": 66, "size": 760},
            ],
            "hot_nodes": ["bs-sw-1", "bs-sw-2", "bs-nc-2", "edge-west-2", "edge-central-1", "fog-central"],
            "watch_nodes": ["bs-nc-1", "edge-west-1", "fog-west"],
            "relations": [
                ("query-1", "ev-1", "retrieval", "retrieves"),
                ("query-1", "ev-2", "retrieval", "retrieves"),
                ("query-1", "ev-3", "retrieval", "retrieves"),
                ("query-1", "ev-4", "retrieval", "retrieves"),
                ("ev-1", "attack-ddos", "supports", "describes"),
                ("ev-2", "attack-ddos", "supports", "describes"),
                ("ev-3", "fog-central", "supports", "mitigation"),
                ("ev-4", "bs-nc-2", "routes", "handover"),
                ("attack-ddos", "bs-sw-1", "targets", "targets"),
                ("attack-ddos", "bs-sw-2", "targets", "targets"),
                ("attack-ddos", "bs-nc-2", "targets", "targets"),
                ("attack-ddos", "edge-west-2", "targets", "escalates-to"),
                ("attack-ddos", "edge-central-1", "targets", "escalates-to"),
            ],
            "context_rows": [
                {"Retrieved Evidence": "BS SW-1 telemetry chunk", "Type": "packet evidence", "Signal": "packetRatePps=420, payloadBytes=512", "Confidence": 0.95},
                {"Retrieved Evidence": "Edge West 2 queue spike", "Type": "node observation", "Signal": "Drate and cloud escalation burst", "Confidence": 0.92},
                {"Retrieved Evidence": "Fog mitigation playbook", "Type": "policy memory", "Signal": "L7 rate-limit and geo-fencing", "Confidence": 0.88},
            ],
        },
        "Roaming Botnet Corridor": {
            "query": "Which mobility corridors suggest a roaming botnet pivoting between base stations and edge nodes?",
            "summary": "Dummy roaming botnet case where the retrieval chain fuses handover evidence, beacon patterns, and east-side fog memory into one city graph.",
            "attack_nodes": [
                {"id": "attack-bot", "label": "Roaming Botnet", "node_type": "attack", "district": "Citywide", "x": 94, "y": 42, "size": 980},
            ],
            "evidence_nodes": [
                {"id": "query-2", "label": "Analyst Query", "node_type": "query", "district": "Control", "x": 50, "y": 4, "size": 880},
                {"id": "ev-5", "label": "Beacon Chain Memory", "node_type": "evidence", "district": "North East", "x": 8, "y": 22, "size": 760},
                {"id": "ev-6", "label": "Handover Burst: SE Ring", "node_type": "evidence", "district": "South East", "x": 8, "y": 40, "size": 760},
                {"id": "ev-7", "label": "RAG Entity: Device Swarm", "node_type": "evidence", "district": "Control", "x": 10, "y": 58, "size": 760},
                {"id": "ev-8", "label": "Fog Memory: East Containment", "node_type": "evidence", "district": "East", "x": 10, "y": 76, "size": 760},
            ],
            "hot_nodes": ["bs-ne-2", "bs-se-1", "bs-se-2", "edge-east-1", "edge-east-2", "fog-east"],
            "watch_nodes": ["bs-ne-1", "edge-central-2"],
            "relations": [
                ("query-2", "ev-5", "retrieval", "retrieves"),
                ("query-2", "ev-6", "retrieval", "retrieves"),
                ("query-2", "ev-7", "retrieval", "retrieves"),
                ("query-2", "ev-8", "retrieval", "retrieves"),
                ("ev-5", "attack-bot", "supports", "describes"),
                ("ev-6", "attack-bot", "supports", "describes"),
                ("ev-7", "attack-bot", "supports", "entity-link"),
                ("ev-8", "fog-east", "supports", "mitigation"),
                ("attack-bot", "bs-ne-2", "targets", "targets"),
                ("attack-bot", "bs-se-1", "targets", "targets"),
                ("attack-bot", "bs-se-2", "targets", "targets"),
                ("attack-bot", "edge-east-1", "targets", "escalates-to"),
                ("attack-bot", "edge-east-2", "targets", "escalates-to"),
            ],
            "context_rows": [
                {"Retrieved Evidence": "Beacon chain memory", "Type": "historical attack", "Signal": "commandJitterMs + dnsEntropy", "Confidence": 0.93},
                {"Retrieved Evidence": "SE handover burst", "Type": "mobility evidence", "Signal": "handoverCount=9 over 4 cells", "Confidence": 0.89},
                {"Retrieved Evidence": "East containment policy", "Type": "fog runbook", "Signal": "quarantine and route dampening", "Confidence": 0.86},
            ],
        },
        "Distributed Port Scan Sweep": {
            "query": "Show the reconnaissance sweep path across base stations, edge servers, and fog zones.",
            "summary": "Dummy port scanning story where GraphRAG ties together light-rate probes, port entropy, and cross-district node observations before cloud confirmation.",
            "attack_nodes": [
                {"id": "attack-scan", "label": "Port Scan Sweep", "node_type": "attack", "district": "Citywide", "x": 94, "y": 64, "size": 980},
            ],
            "evidence_nodes": [
                {"id": "query-3", "label": "Analyst Query", "node_type": "query", "district": "Control", "x": 50, "y": 4, "size": 880},
                {"id": "ev-9", "label": "Port Entropy Chunk", "node_type": "evidence", "district": "North West", "x": 8, "y": 26, "size": 760},
                {"id": "ev-10", "label": "Edge Correlation: Central 2", "node_type": "evidence", "district": "South Central", "x": 8, "y": 44, "size": 760},
                {"id": "ev-11", "label": "RAG Memory: Scan Playbook", "node_type": "evidence", "district": "Control", "x": 10, "y": 62, "size": 760},
                {"id": "ev-12", "label": "Threat Intel: Recon Wave", "node_type": "evidence", "district": "Control", "x": 10, "y": 80, "size": 760},
            ],
            "hot_nodes": ["bs-nw-1", "bs-nc-1", "bs-ne-1", "edge-central-2", "fog-central"],
            "watch_nodes": ["edge-central-1", "edge-east-1", "fog-west"],
            "relations": [
                ("query-3", "ev-9", "retrieval", "retrieves"),
                ("query-3", "ev-10", "retrieval", "retrieves"),
                ("query-3", "ev-11", "retrieval", "retrieves"),
                ("query-3", "ev-12", "retrieval", "retrieves"),
                ("ev-9", "attack-scan", "supports", "describes"),
                ("ev-10", "attack-scan", "supports", "describes"),
                ("ev-11", "fog-central", "supports", "playbook"),
                ("ev-12", "attack-scan", "supports", "threat-intel"),
                ("attack-scan", "bs-nw-1", "targets", "targets"),
                ("attack-scan", "bs-nc-1", "targets", "targets"),
                ("attack-scan", "bs-ne-1", "targets", "targets"),
                ("attack-scan", "edge-central-2", "targets", "escalates-to"),
            ],
            "context_rows": [
                {"Retrieved Evidence": "Port entropy chunk", "Type": "packet evidence", "Signal": "uniqueDestPorts spike + low payloads", "Confidence": 0.9},
                {"Retrieved Evidence": "Central 2 edge correlation", "Type": "node observation", "Signal": "multi-sector scan consolidation", "Confidence": 0.87},
                {"Retrieved Evidence": "Recon response playbook", "Type": "policy memory", "Signal": "rate shaping and sinkholing", "Confidence": 0.84},
            ],
        },
    }


def build_graph(scenario_name: str):
    infra = infrastructure_nodes()
    scenarios = scenario_catalog()
    scenario = scenarios[scenario_name]
    nodes = {item["id"]: {**item, "status": "normal"} for item in infra}

    for node_id in scenario["watch_nodes"]:
        if node_id in nodes:
            nodes[node_id]["status"] = "watch"

    for node_id in scenario["hot_nodes"]:
        if node_id in nodes:
            nodes[node_id]["status"] = "hot"
            nodes[node_id]["size"] = nodes[node_id]["size"] * 1.18

    for item in scenario["attack_nodes"] + scenario["evidence_nodes"]:
        nodes[item["id"]] = {**item, "status": "hot" if item["node_type"] == "attack" else "watch"}

    edge_rows = []
    for source, target in topology_edges():
        edge_rows.append({"source": source, "target": target, "kind": "topology", "relation": "served-by", "width": 2.0})

    for source, target, kind, relation in scenario["relations"]:
        edge_rows.append({"source": source, "target": target, "kind": kind, "relation": relation, "width": 3.3 if kind != "topology" else 2.0})

    nodes_df = pd.DataFrame(nodes.values())
    edges_df = pd.DataFrame(edge_rows)
    coords = nodes_df.set_index("id")[["x", "y"]]
    edges_df["x"] = edges_df["source"].map(coords["x"])
    edges_df["y"] = edges_df["source"].map(coords["y"])
    edges_df["x2"] = edges_df["target"].map(coords["x"])
    edges_df["y2"] = edges_df["target"].map(coords["y"])
    context_df = pd.DataFrame(scenario["context_rows"])
    return nodes_df, edges_df, context_df, scenario


def graph_chart(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, show_labels: bool, show_relations: bool):
    width = 1100
    height = 760
    pad_x = 36
    pad_y = 34
    usable_width = width - (pad_x * 2)
    usable_height = height - (pad_y * 2)

    node_color = dict(zip(NODE_DOMAIN, NODE_RANGE))
    status_color = dict(zip(STATUS_DOMAIN, STATUS_RANGE))
    relation_color = dict(zip(RELATION_DOMAIN, RELATION_RANGE))

    def project_x(value: float) -> float:
        return pad_x + (float(value) / 100.0) * usable_width

    def project_y(value: float) -> float:
        return pad_y + (float(value) / 100.0) * usable_height

    def scaled_radius(size: float) -> float:
        return 8.0 + ((float(size) - 520.0) / 660.0) * 20.0

    def node_shape(node: dict) -> str:
        x = project_x(node["x"])
        y = project_y(node["y"])
        radius = max(8.0, scaled_radius(node["size"]))
        color = node_color.get(node["node_type"], "#64748b")

        if node["node_type"] == "edge_server":
            return (
                f'<rect x="{x - radius:.1f}" y="{y - radius:.1f}" width="{radius * 2:.1f}" height="{radius * 2:.1f}" '
                f'rx="{radius * 0.28:.1f}" fill="{color}" stroke="#ffffff" stroke-width="2"/>'
            )

        if node["node_type"] == "fog_node":
            points = [
                (x, y - radius),
                (x + radius * 0.9, y - radius * 0.3),
                (x + radius * 0.9, y + radius * 0.3),
                (x, y + radius),
                (x - radius * 0.9, y + radius * 0.3),
                (x - radius * 0.9, y - radius * 0.3),
            ]
            point_text = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
            return f'<polygon points="{point_text}" fill="{color}" stroke="#ffffff" stroke-width="2"/>'

        if node["node_type"] == "attack":
            points = [
                (x, y - radius * 1.15),
                (x + radius * 1.05, y),
                (x, y + radius * 1.15),
                (x - radius * 1.05, y),
            ]
            point_text = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
            return f'<polygon points="{point_text}" fill="{color}" stroke="#ffffff" stroke-width="2"/>'

        if node["node_type"] == "query":
            return (
                f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{radius * 1.15:.1f}" ry="{radius * 0.82:.1f}" '
                f'fill="{color}" stroke="#ffffff" stroke-width="2"/>'
            )

        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{color}" stroke="#ffffff" stroke-width="2"/>'

    svg_parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg">',
        """
        <defs>
          <filter id="softShadow" x="-30%" y="-30%" width="160%" height="160%">
            <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="#94a3b8" flood-opacity="0.25"/>
          </filter>
        </defs>
        """,
        f'<rect x="8" y="8" width="{width - 16}" height="{height - 16}" rx="24" fill="rgba(255,255,255,0.78)" stroke="#d9e5f0" stroke-width="2"/>',
    ]

    shade_color = {"North": "#dcedff", "South": "#eef7ec"}
    for district in district_blocks().to_dict("records"):
        x = project_x(district["x1"])
        y = project_y(district["y1"])
        w = project_x(district["x2"]) - x
        h = project_y(district["y2"]) - y
        svg_parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="18" '
            f'fill="{shade_color[district["shade"]]}" fill-opacity="0.38" stroke="#dbe5f0" stroke-width="1.4"/>'
        )
        svg_parts.append(
            f'<text x="{x + 12:.1f}" y="{y + 20:.1f}" fill="#5b7083" font-size="13" font-weight="700">'
            f'{html.escape(district["district"])}</text>'
        )

    for edge in edges_df.to_dict("records"):
        x1 = project_x(edge["x"])
        y1 = project_y(edge["y"])
        x2 = project_x(edge["x2"])
        y2 = project_y(edge["y2"])
        color = relation_color.get(edge["kind"], "#94a3b8")
        width_px = 1.4 if edge["kind"] == "topology" else 2.8
        opacity = 0.55 if edge["kind"] == "topology" else 0.84
        svg_parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width_px:.1f}" stroke-linecap="round" opacity="{opacity:.2f}"/>'
        )
        if show_relations:
            mx = (x1 + x2) / 2.0
            my = (y1 + y2) / 2.0
            svg_parts.append(
                f'<text x="{mx:.1f}" y="{my - 4:.1f}" fill="#5b7083" font-size="10" text-anchor="middle">'
                f'{html.escape(str(edge["relation"]))}</text>'
            )

    for node in nodes_df.to_dict("records"):
        x = project_x(node["x"])
        y = project_y(node["y"])
        radius = max(8.0, scaled_radius(node["size"]))
        status = node["status"]

        if status != "normal":
            halo_color = status_color.get(status, "#94a3b8")
            svg_parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius + 8:.1f}" fill="none" '
                f'stroke="{halo_color}" stroke-width="4" opacity="0.75"/>'
            )

        svg_parts.append(f'<g filter="url(#softShadow)">{node_shape(node)}</g>')

        if show_labels:
            svg_parts.append(
                f'<text x="{x + radius + 6:.1f}" y="{y - radius - 3:.1f}" fill="#12263a" font-size="11" font-weight="600">'
                f'{html.escape(str(node["label"]))}</text>'
            )

    svg_parts.append("</svg>")
    return "".join(svg_parts)


st.markdown(
    """
<div class="hero">
  <h1>City GraphRAG Explorer</h1>
  <p>
    Dummy city-scale GraphRAG visualization inspired by the idea of linking retrieval context, attack entities,
    and infrastructure observations into one graph. Here, the graph centers on <b>base stations</b>, <b>edge servers</b>,
    and <b>fog nodes</b>, with attack and evidence nodes showing how an LLM-backed RAG layer could reason across the city.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="strip">
  Graph pattern: <b>Analyst query -> retrieved evidence -> attack entity -> infrastructure impact</b>.
  This page uses dummy data for layout and storytelling, but it is shaped so we can later replace the evidence and
  relationship sets with live GraphRAG outputs from the cloud layer.
</div>
""",
    unsafe_allow_html=True,
)

scenarios = list(scenario_catalog().keys())
c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
with c1:
    scenario_name = st.selectbox("Scenario", scenarios, index=0)
with c2:
    show_labels = st.checkbox("Show Node Labels", value=True)
with c3:
    show_relations = st.checkbox("Show Relation Labels", value=False)

nodes_df, edges_df, context_df, scenario = build_graph(scenario_name)

impacted_base = int(((nodes_df["node_type"] == "base_station") & (nodes_df["status"] == "hot")).sum())
impacted_edge = int(((nodes_df["node_type"] == "edge_server") & (nodes_df["status"] == "hot")).sum())
impacted_fog = int(((nodes_df["node_type"] == "fog_node") & (nodes_df["status"] == "hot")).sum())
retrieved_items = int((nodes_df["node_type"] == "evidence").sum())

m1, m2, m3, m4 = st.columns(4)
m1.metric("Hot Base Stations", impacted_base)
m2.metric("Hot Edge Servers", impacted_edge)
m3.metric("Hot Fog Nodes", impacted_fog)
m4.metric("Retrieved Evidence Nodes", retrieved_items)

left, right = st.columns([1.9, 1.0], gap="large")

with left:
    st.subheader("City Graph")
    st.markdown(graph_chart(nodes_df, edges_df, show_labels, show_relations), unsafe_allow_html=True)

with right:
    st.subheader("Scenario Brief")
    st.write(scenario["summary"])
    st.caption("Dummy analyst prompt")
    st.code(scenario["query"], language="text")

    st.subheader("Node Legend")
    legend_df = pd.DataFrame(
        [
            {"Node Type": "Base station", "Meaning": "Radio access location or sector anchor in the city"},
            {"Node Type": "Edge server", "Meaning": "Regional compute node handling escalations from access sites"},
            {"Node Type": "Fog node", "Meaning": "Higher-order orchestration node for policy and memory"},
            {"Node Type": "Attack", "Meaning": "LLM-extracted attack entity or incident cluster"},
            {"Node Type": "Evidence", "Meaning": "Retrieved context chunk, memory, or operational observation"},
            {"Node Type": "Query", "Meaning": "Analyst question that seeds GraphRAG retrieval"},
        ]
    )
    st.dataframe(legend_df, use_container_width=True, hide_index=True)

st.subheader("Retrieved Context and Attack Story")
st.dataframe(context_df, use_container_width=True, hide_index=True)

story_left, story_right = st.columns([1.2, 1.1], gap="large")

with story_left:
    st.subheader("GraphRAG reading path")
    story_df = pd.DataFrame(
        [
            {"Step": "1. Retrieval", "What happens": "The analyst query pulls evidence chunks tied to packet telemetry, node observations, and mitigation memory."},
            {"Step": "2. Entity linking", "What happens": "The LLM links those chunks to an attack entity such as a flood, scan, or roaming botnet."},
            {"Step": "3. Infrastructure grounding", "What happens": "Attack nodes point to impacted base stations, edge servers, and fog nodes."},
            {"Step": "4. Operational context", "What happens": "Fog memory and edge observations add city-scale color for decisions, not just similarity search."},
        ]
    )
    st.dataframe(story_df, use_container_width=True, hide_index=True)

with story_right:
    st.subheader("Next live-data wiring")
    st.markdown(
        """
1. Replace dummy evidence nodes with actual retrieved RAG chunks from the cloud layer.
2. Add node metadata for `base_station`, `edge_server`, and `fog_node` inventories.
3. Persist attack-to-node and evidence-to-node edges after cloud analysis.
4. Render the returned graph directly in this page instead of generating scenario data locally.
"""
    )

st.caption(
    "Visual direction reference: Graphlit's GraphRAG visualization pattern for query, content, entity, and relationship graphs."
)
