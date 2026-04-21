import os
import re
import subprocess
import sys
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
LOG_FILE = os.path.abspath(os.path.join(BASE_DIR, "../logs/system_logs.csv"))
SERVER_SCRIPT = os.path.abspath(os.path.join(BASE_DIR, "../cloud_layer/cloud_layer_server.py"))
DEMO_BACKEND_SCRIPT = os.path.abspath(os.path.join(BASE_DIR, "../demo_runtime/demo_backend_server.py"))
FOG_API_SCRIPT = os.path.abspath(os.path.join(BASE_DIR, "mobile_ingest_server.py"))
MAIN_SCRIPT = os.path.abspath(os.path.join(BASE_DIR, "main.py"))

from shared.runtime_backend_config import describe_runtime_profile, resolve_runtime_profile

PAGE_TITLE = "A RAG-Assisted DRL Framework for On-Demand Intrusion Detection and Security Task Offloading in Fog-Enabled IoT Networks"
DEFAULT_COLUMNS = [
    "timestamp",
    "flow_id",
    "decision_source",
    "decision",
    "actual",
    "fog_time_ms",
    "cloud_time_ms",
    "total_latency_ms",
    "note",
]

SOURCE_DOMAIN = ["Fog", "Cloud", "Fail-Safe", "Other"]
SOURCE_RANGE = ["#1772d0", "#0f766e", "#be123c", "#64748b"]
CLASS_DOMAIN = ["Benign", "Attack"]
CLASS_RANGE = ["#15803d", "#b91c1c"]

st.set_page_config(page_title=PAGE_TITLE, layout="wide")

st.markdown(
    """
<style>
:root {
    --bg: #f2f6fb;
    --bg-soft: #f8fbff;
    --panel: #ffffff;
    --accent: #0f4f7a;
    --accent-soft: #e4f0fb;
    --danger: #b42318;
    --good: #117a4b;
    --ink: #0f172a;
    --ink-soft: #475569;
    --line: #dbe8f5;
    --shadow: 0 10px 22px rgba(15, 23, 42, 0.06);
}
html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top right, #e7f2ff 0%, var(--bg) 60%);
    color: var(--ink);
    font-family: "Avenir Next", "Trebuchet MS", "Gill Sans", sans-serif;
}
[data-testid="stHeader"] {
    background: transparent;
}
.main .block-container {
    max-width: 1450px;
    padding-top: 1.2rem;
    padding-bottom: 1.4rem;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f2238 0%, #17375c 100%);
}
[data-testid="stSidebar"] * {
    color: #eef4fb !important;
}
[data-testid="stSidebar"] button {
    color: #12385c !important;
    background: linear-gradient(180deg, #ffffff 0%, #edf4ff 100%) !important;
    border: 1px solid #d7e4f2 !important;
    box-shadow: 0 8px 18px rgba(15, 23, 42, 0.14);
}
[data-testid="stSidebar"] button:hover {
    border-color: #8fbef0 !important;
    background: linear-gradient(180deg, #ffffff 0%, #e3f0ff 100%) !important;
}
[data-testid="stSidebar"] button p {
    color: #12385c !important;
    font-weight: 700 !important;
}
.hero {
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.05rem 1.15rem;
    background: linear-gradient(130deg, #ffffff 0%, #eef6ff 100%);
    box-shadow: var(--shadow);
    margin-bottom: 0.7rem;
}
.hero h2 { margin: 0 0 0.2rem 0; color: #0b4f7c; letter-spacing: 0.2px; }
.hero p { margin: 0; color: #486581; }
[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    box-shadow: var(--shadow);
    padding: 0.55rem 0.75rem;
}
[data-testid="stMetricValue"] {
    color: var(--ink);
    font-weight: 750;
}
[data-testid="stMetricLabel"] {
    color: var(--ink-soft);
    font-weight: 600;
}
[data-baseweb="tab-list"] {
    gap: 0.35rem;
}
button[data-baseweb="tab"] {
    border-radius: 999px;
    background: #edf2f7;
    border: 1px solid #d6e0ec;
    padding: 0.35rem 0.8rem;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: #dcedff;
    border-color: #9ec7f5;
}
[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: 12px;
}
.info-strip {
    background: linear-gradient(90deg, #f7fbff 0%, #eef6ff 100%);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.55rem;
    color: #274c73;
    font-size: 0.93rem;
}
</style>
""",
    unsafe_allow_html=True,
)


if "server_process" not in st.session_state:
    st.session_state.server_process = None
if "sim_process" not in st.session_state:
    st.session_state.sim_process = None
if "demo_process" not in st.session_state:
    st.session_state.demo_process = None
if "fog_process" not in st.session_state:
    st.session_state.fog_process = None


def source_family(source: str) -> str:
    text = str(source or "")
    if text.startswith("Fog-Confident"):
        return "Fog"
    if "Cloud" in text:
        return "Cloud"
    if "Fail-Safe" in text or "Error" in text:
        return "Fail-Safe"
    return "Other"


def parse_confidence(source: str):
    match = re.search(r"Conf:\s*([0-9]*\.?[0-9]+)", str(source))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def safe_div(a: float, b: float) -> float:
    return (a / b) if b else 0.0


def load_data() -> pd.DataFrame:
    if not os.path.exists(LOG_FILE):
        return pd.DataFrame(columns=DEFAULT_COLUMNS)

    try:
        df = pd.read_csv(LOG_FILE)
    except Exception:
        return pd.DataFrame(columns=DEFAULT_COLUMNS)

    for col in DEFAULT_COLUMNS:
        if col not in df.columns:
            df[col] = None

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["decision"] = pd.to_numeric(df["decision"], errors="coerce").fillna(1).astype(int)
    df["actual"] = pd.to_numeric(df["actual"], errors="coerce").fillna(1).astype(int)
    df["fog_time_ms"] = pd.to_numeric(df["fog_time_ms"], errors="coerce").fillna(0.0)
    df["cloud_time_ms"] = pd.to_numeric(df["cloud_time_ms"], errors="coerce").fillna(0.0)
    df["total_latency_ms"] = pd.to_numeric(df["total_latency_ms"], errors="coerce").fillna(0.0)
    df["note"] = df["note"].fillna("").astype(str)
    df["decision_source"] = df["decision_source"].fillna("Unknown").astype(str)

    df["source_family"] = df["decision_source"].map(source_family)
    df["decision_label"] = df["decision"].map({0: "Benign", 1: "Attack"}).fillna("Unknown")
    df["actual_label"] = df["actual"].map({0: "Benign", 1: "Attack"}).fillna("Unknown")
    df["is_correct"] = (df["decision"] == df["actual"]).astype(int)
    df["error_type"] = "Correct"
    df.loc[(df["actual"] == 0) & (df["decision"] == 1), "error_type"] = "False Positive"
    df.loc[(df["actual"] == 1) & (df["decision"] == 0), "error_type"] = "False Negative"
    df["fog_confidence"] = df["decision_source"].map(parse_confidence)
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def start_server():
    proc = st.session_state.server_process
    if proc is None or proc.poll() is not None:
        st.session_state.server_process = subprocess.Popen([sys.executable, SERVER_SCRIPT])
        time.sleep(2)


def start_demo_backend():
    proc = st.session_state.demo_process
    if proc is None or proc.poll() is not None:
        st.session_state.demo_process = subprocess.Popen([sys.executable, DEMO_BACKEND_SCRIPT])
        time.sleep(2)


def start_fog_api():
    proc = st.session_state.fog_process
    if proc is None or proc.poll() is not None:
        st.session_state.fog_process = subprocess.Popen([sys.executable, FOG_API_SCRIPT])
        time.sleep(2)


def start_simulation():
    proc = st.session_state.sim_process
    if proc is None or proc.poll() is not None:
        st.session_state.sim_process = subprocess.Popen([sys.executable, MAIN_SCRIPT])


def stop_all():
    for key in ("sim_process", "server_process", "demo_process", "fog_process"):
        proc = st.session_state.get(key)
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
            st.session_state[key] = None


def status_of(proc) -> str:
    return "Running" if proc is not None and proc.poll() is None else "Offline"


def derive_health_url(endpoint_url: str) -> str:
    value = str(endpoint_url or "").strip()
    for suffix in ("/demo/llm-expert", "/demo/drl-policy", "/hosted/llm-expert", "/hosted/drl-policy"):
        if value.endswith(suffix):
            return f"{value[:-len(suffix)]}/health"
    return value


def http_status(url: str) -> str:
    if not url:
        return "Not Configured"
    try:
        response = requests.get(url, timeout=1.5)
        if response.ok:
            return "Online"
        return f"Error {response.status_code}"
    except Exception:
        return "Offline"


runtime_profile = describe_runtime_profile(resolve_runtime_profile())
llm_health = http_status(derive_health_url(runtime_profile.get("llm", {}).get("endpointUrl", "")))
drl_health = http_status(derive_health_url(runtime_profile.get("drl", {}).get("endpointUrl", "")))
fog_health = http_status("http://127.0.0.1:5000/health")
cloud_health = http_status("http://127.0.0.1:5001/health")


st.sidebar.title("System Controls")
if st.sidebar.button("Start Cloud Server", use_container_width=True):
    start_server()
if st.sidebar.button("Start Fog API", use_container_width=True):
    start_fog_api()
if st.sidebar.button("Start Demo Backend", use_container_width=True):
    start_demo_backend()
if st.sidebar.button("Run Simulation", use_container_width=True):
    start_simulation()
if st.sidebar.button("Stop All Processes", use_container_width=True):
    stop_all()

st.sidebar.divider()
st.sidebar.subheader("Runtime Profile")
st.sidebar.caption(f"Active Profile: {runtime_profile.get('name', 'unknown')}")
st.sidebar.caption(f"LLM Provider: {runtime_profile.get('llm', {}).get('provider', 'unknown')}")
st.sidebar.caption(f"DRL Provider: {runtime_profile.get('drl', {}).get('provider', 'unknown')}")
st.sidebar.caption(f"Logical Fog Nodes: {runtime_profile.get('logicalFogNodeCount', 8)}")

st.sidebar.divider()
st.sidebar.subheader("Refresh")
auto_refresh = st.sidebar.checkbox("Auto Refresh", value=True)
refresh_seconds = st.sidebar.slider("Refresh Interval (sec)", min_value=1, max_value=10, value=2)

st.sidebar.divider()
st.sidebar.subheader("Process Status")
st.sidebar.caption(f"Cloud API: {cloud_health} | Proc: {status_of(st.session_state.server_process)}")
st.sidebar.caption(f"Fog API: {fog_health} | Proc: {status_of(st.session_state.fog_process)}")
st.sidebar.caption(f"Demo Backend: {llm_health if runtime_profile.get('llm', {}).get('provider') == 'demo_static' else drl_health} | Proc: {status_of(st.session_state.demo_process)}")
st.sidebar.caption(f"Simulation: {status_of(st.session_state.sim_process)}")
st.sidebar.caption(f"LLM Endpoint: {llm_health}")
st.sidebar.caption(f"DRL Endpoint: {drl_health}")
st.sidebar.caption(f"Active Log: {os.path.basename(LOG_FILE)}")

df = load_data()

st.markdown(
    """
<div class="hero">
  <h2>A RAG-Assisted DRL Framework for On-Demand Intrusion Detection and Security Task Offloading in Fog-Enabled IoT Networks</h2>
  <p>Interactive analytics over the active runtime log only: <b>system_logs.csv</b>.</p>
</div>
""",
    unsafe_allow_html=True,
)

if df.empty:
    st.info("No active records yet in logs/system_logs.csv. Start the cloud server and simulation from the sidebar.")
    if auto_refresh:
        time.sleep(refresh_seconds)
        st.rerun()
    st.stop()

st.sidebar.divider()
st.sidebar.subheader("Filters")
max_rows = st.sidebar.slider("Rows to Analyze (latest)", min_value=50, max_value=5000, value=500, step=50)
source_options = sorted(df["source_family"].dropna().unique().tolist())
selected_sources = st.sidebar.multiselect("Source Family", options=source_options, default=source_options)
actual_options = sorted(df["actual_label"].dropna().unique().tolist())
selected_actual = st.sidebar.multiselect("Actual Label", options=actual_options, default=actual_options)
decision_options = sorted(df["decision_label"].dropna().unique().tolist())
selected_decision = st.sidebar.multiselect("Predicted Label", options=decision_options, default=decision_options)
only_errors = st.sidebar.checkbox("Only Misclassifications", value=False)
note_filter = st.sidebar.text_input("Reason Contains")

filtered = df.tail(max_rows).copy()
if selected_sources:
    filtered = filtered[filtered["source_family"].isin(selected_sources)]
if selected_actual:
    filtered = filtered[filtered["actual_label"].isin(selected_actual)]
if selected_decision:
    filtered = filtered[filtered["decision_label"].isin(selected_decision)]
if only_errors:
    filtered = filtered[filtered["is_correct"] == 0]
if note_filter.strip():
    filtered = filtered[filtered["note"].str.contains(note_filter.strip(), case=False, na=False)]

if filtered.empty:
    st.warning("No rows match the selected filters.")
    if auto_refresh:
        time.sleep(refresh_seconds)
        st.rerun()
    st.stop()

total = len(filtered)
correct = int(filtered["is_correct"].sum())
accuracy = 100.0 * safe_div(correct, total)
cloud_count = int((filtered["source_family"] == "Cloud").sum())
fog_count = int((filtered["source_family"] == "Fog").sum())
escalation_rate = 100.0 * safe_div(cloud_count, total)

tn = int(((filtered["actual"] == 0) & (filtered["decision"] == 0)).sum())
fp = int(((filtered["actual"] == 0) & (filtered["decision"] == 1)).sum())
fn = int(((filtered["actual"] == 1) & (filtered["decision"] == 0)).sum())
tp = int(((filtered["actual"] == 1) & (filtered["decision"] == 1)).sum())

attack_precision = 100.0 * safe_div(tp, tp + fp)
attack_recall = 100.0 * safe_div(tp, tp + fn)
benign_precision = 100.0 * safe_div(tn, tn + fn)
benign_recall = 100.0 * safe_div(tn, tn + fp)

lat_p95 = filtered["total_latency_ms"].quantile(0.95)
cloud_mean = filtered.loc[filtered["cloud_time_ms"] > 0, "cloud_time_ms"].mean()
cloud_mean = 0.0 if pd.isna(cloud_mean) else cloud_mean

time_start = filtered["timestamp"].min()
time_end = filtered["timestamp"].max()
time_txt = "n/a"
if pd.notna(time_start) and pd.notna(time_end):
    time_txt = f"{time_start.strftime('%Y-%m-%d %H:%M:%S')} -> {time_end.strftime('%Y-%m-%d %H:%M:%S')}"

st.markdown(
    f"""
<div class="info-strip">
  Window: <b>{len(filtered):,}</b> rows (from latest {max_rows:,}) |
  Time span: <b>{time_txt}</b> |
  Mean cloud latency (escalated only): <b>{cloud_mean:.1f} ms</b>
</div>
""",
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("Flows", f"{total:,}")
m2.metric("Accuracy", f"{accuracy:.2f}%")
m3.metric("Cloud Escalation", f"{escalation_rate:.2f}%")
m4.metric("False Positives", f"{fp}")
m5.metric("False Negatives", f"{fn}")
m6.metric("P95 Latency", f"{lat_p95:.1f} ms")

t1, t2, t3, t4, t5, t6 = st.tabs(
    [
        "Metrics Overview",
        "Live Packet Stream",
        "Latency Lab",
        "Error Intelligence",
        "Cloud Forensics",
        "Log Explorer",
    ]
)

with t1:
    top_left, top_right = st.columns([1.0, 1.0])

    with top_left:
        st.subheader("Decision Distribution")
        source_counts = (
            filtered["source_family"]
            .value_counts()
            .rename_axis("source")
            .reset_index(name="count")
        )
        source_counts["pct"] = (100.0 * source_counts["count"] / source_counts["count"].sum()).round(2)
        source_chart = (
            alt.Chart(source_counts)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("source:N", title="Decision Source", sort="-y"),
                y=alt.Y("count:Q", title="Flows"),
                color=alt.Color(
                    "source:N",
                    scale=alt.Scale(
                        domain=SOURCE_DOMAIN,
                        range=SOURCE_RANGE,
                    ),
                    legend=None,
                ),
                tooltip=["source:N", "count:Q", alt.Tooltip("pct:Q", title="% of flows")],
            )
            .properties(height=280)
        )
        st.altair_chart(source_chart, use_container_width=True)

    with top_right:
        st.subheader("Traffic Composition")
        actual_counts = (
            filtered["actual_label"]
            .value_counts()
            .rename_axis("label")
            .reset_index(name="count")
        )
        traffic_chart = (
            alt.Chart(actual_counts)
            .mark_arc(innerRadius=58)
            .encode(
                theta=alt.Theta("count:Q", title="Flows"),
                color=alt.Color(
                    "label:N",
                    scale=alt.Scale(domain=CLASS_DOMAIN, range=CLASS_RANGE),
                    title="Actual Class",
                ),
                tooltip=["label:N", "count:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(traffic_chart, use_container_width=True)

    st.subheader("Flow Source Timeline")
    timeline = filtered.copy()
    timeline["second"] = timeline["timestamp"].dt.floor("S")
    timeline_agg = (
        timeline.groupby(["second", "source_family"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    timeline_chart = (
        alt.Chart(timeline_agg)
        .mark_area(opacity=0.78)
        .encode(
            x=alt.X("second:T", title="Time"),
            y=alt.Y("count:Q", title="Flow Count", stack="zero"),
            color=alt.Color(
                "source_family:N",
                scale=alt.Scale(
                    domain=SOURCE_DOMAIN,
                    range=SOURCE_RANGE,
                ),
                title="Source",
            ),
            tooltip=["second:T", "source_family:N", "count:Q"],
        )
        .properties(height=300)
        .interactive()
    )
    st.altair_chart(timeline_chart, use_container_width=True)

    st.subheader("Classification Detail")
    class_stats = pd.DataFrame(
        [
            {"Metric": "Attack Precision (%)", "Value": round(attack_precision, 2)},
            {"Metric": "Attack Recall (%)", "Value": round(attack_recall, 2)},
            {"Metric": "Benign Precision (%)", "Value": round(benign_precision, 2)},
            {"Metric": "Benign Recall (%)", "Value": round(benign_recall, 2)},
            {"Metric": "Fog Decisions (%)", "Value": round(100.0 * safe_div(fog_count, total), 2)},
            {"Metric": "Cloud Decisions (%)", "Value": round(100.0 * safe_div(cloud_count, total), 2)},
            {"Metric": "Mean Fog Latency (ms)", "Value": round(filtered["fog_time_ms"].mean(), 2)},
            {"Metric": "Mean Cloud Latency (ms)", "Value": round(cloud_mean, 2)},
        ]
    )
    st.dataframe(class_stats, use_container_width=True, hide_index=True)

with t2:
    st.subheader("Live Packet Stream")
    max_stream_rows = max(1, min(1000, len(filtered)))
    default_stream_rows = min(200, max_stream_rows)
    stream_window = st.slider(
        "Rows in Live Stream",
        min_value=1,
        max_value=max_stream_rows,
        value=default_stream_rows,
        step=1,
        key="stream_window_slider",
    )

    recent = filtered.tail(stream_window).copy()
    show_cols = [
        "timestamp",
        "flow_id",
        "decision_source",
        "decision_label",
        "actual_label",
        "total_latency_ms",
        "error_type",
        "note",
    ]

    def color_rows(row):
        if row["error_type"] == "False Positive":
            return ["background-color: #ffe5ea"] * len(row)
        if row["error_type"] == "False Negative":
            return ["background-color: #fff4dc"] * len(row)
        if row["source_family"] == "Cloud":
            return ["background-color: #eaf5ff"] * len(row)
        return [""] * len(row)

    styled = recent[show_cols + ["source_family"]].style.apply(color_rows, axis=1)
    st.dataframe(styled.hide(axis="columns", subset=["source_family"]), use_container_width=True, hide_index=True)

    cloud_recent = recent[recent["source_family"] == "Cloud"]
    if not cloud_recent.empty:
        latest_cloud = cloud_recent.iloc[-1]
        st.caption(
            f"Latest cloud escalation -> Flow {latest_cloud['flow_id']} | "
            f"Cloud time: {latest_cloud['cloud_time_ms']:.1f} ms"
        )
        st.text_area("Latest Cloud Reason", latest_cloud["note"], height=120, key="live_latest_cloud_reason")

with t3:
    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.subheader("Latency Distribution by Source")
        latency_hist = (
            alt.Chart(filtered)
            .mark_bar(opacity=0.75)
            .encode(
                x=alt.X("total_latency_ms:Q", bin=alt.Bin(maxbins=45), title="Total Latency (ms)"),
                y=alt.Y("count():Q", title="Flows"),
                color=alt.Color(
                    "source_family:N",
                    scale=alt.Scale(domain=SOURCE_DOMAIN, range=SOURCE_RANGE),
                ),
                tooltip=[alt.Tooltip("count():Q", title="Flows")],
            )
            .properties(height=320)
            .interactive()
        )
        st.altair_chart(latency_hist, use_container_width=True)

    with c2:
        st.subheader("Latency Quantiles")
        q = filtered.groupby("source_family", as_index=False)["total_latency_ms"].agg(
            count="count",
            mean="mean",
            median="median",
            p90=lambda s: s.quantile(0.90),
            p95=lambda s: s.quantile(0.95),
            max="max",
        )
        for col in ["mean", "median", "p90", "p95", "max"]:
            q[col] = q[col].round(2)
        st.dataframe(q.sort_values("count", ascending=False), use_container_width=True, hide_index=True)

    st.subheader("Fog vs Cloud Stage Latency")
    long_latency = filtered.melt(
        id_vars=["flow_id", "source_family", "actual_label", "decision_label"],
        value_vars=["fog_time_ms", "cloud_time_ms", "total_latency_ms"],
        var_name="latency_stage",
        value_name="latency_ms",
    )
    stage_chart = (
        alt.Chart(long_latency)
        .mark_boxplot(size=18)
        .encode(
            x=alt.X("latency_stage:N", title="Latency Stage"),
            y=alt.Y("latency_ms:Q", title="Latency (ms)"),
            color=alt.Color("latency_stage:N", legend=None),
        )
        .properties(height=280)
    )
    st.altair_chart(stage_chart, use_container_width=True)

with t4:
    st.subheader("Misclassification Breakdown")
    errors = filtered[filtered["error_type"] != "Correct"].copy()
    if errors.empty:
        st.success("No misclassifications in the current filtered view.")
    else:
        err_counts = (
            errors.groupby(["source_family", "error_type"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        err_chart = (
            alt.Chart(err_counts)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("source_family:N", title="Source"),
                y=alt.Y("count:Q", title="Errors"),
                color=alt.Color(
                    "error_type:N",
                    scale=alt.Scale(domain=["False Positive", "False Negative"], range=["#d7263d", "#f59e0b"]),
                ),
                tooltip=["source_family:N", "error_type:N", "count:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(err_chart, use_container_width=True)

        st.subheader("Top Error Reasons")
        reason_df = (
            errors.assign(reason_short=errors["note"].str.slice(0, 110))
            .groupby("reason_short", as_index=False)
            .size()
            .rename(columns={"size": "count"})
            .sort_values("count", ascending=False)
            .head(10)
        )
        st.dataframe(reason_df, use_container_width=True, hide_index=True)

        st.subheader("Error Log Table")
        show_cols = [
            "timestamp",
            "flow_id",
            "source_family",
            "error_type",
            "decision_label",
            "actual_label",
            "total_latency_ms",
            "note",
        ]
        st.dataframe(errors[show_cols], use_container_width=True, hide_index=True)

with t5:
    st.subheader("Cloud Decision Forensics")
    cloud = filtered[filtered["source_family"] == "Cloud"].copy()
    if cloud.empty:
        st.info("No cloud escalations in the selected window.")
    else:
        cloud["flow_id"] = cloud["flow_id"].astype(str)
        options = [
            f"Flow {row.flow_id} | {row.timestamp} | pred={row.decision_label} | actual={row.actual_label}"
            for row in cloud.itertuples()
        ]
        pick = st.selectbox("Select Cloud Event", options=options, index=len(options) - 1)
        selected = cloud.iloc[options.index(pick)]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Flow ID", str(selected["flow_id"]))
        c2.metric("Cloud Time", f"{selected['cloud_time_ms']:.1f} ms")
        c3.metric("Total Time", f"{selected['total_latency_ms']:.1f} ms")
        c4.metric("Outcome", f"{selected['decision_label']} / {selected['actual_label']}")

        st.text_area("Cloud Reason", selected["note"], height=150)
        cloud_reason_lengths = cloud["note"].str.len()
        st.caption(
            f"Cloud events in view: {len(cloud)} | "
            f"Mean reason length: {cloud_reason_lengths.mean():.1f} chars"
        )

with t6:
    st.subheader("Raw Log Explorer")
    view_cols = [
        "timestamp",
        "flow_id",
        "decision_source",
        "source_family",
        "decision_label",
        "actual_label",
        "fog_time_ms",
        "cloud_time_ms",
        "total_latency_ms",
        "error_type",
        "note",
    ]
    st.dataframe(filtered[view_cols], use_container_width=True, hide_index=True)
    st.download_button(
        label="Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_system_logs.csv",
        mime="text/csv",
    )

st.caption(
    f"Active file: {LOG_FILE} | Rows loaded: {len(df):,} | "
    f"Rows after filters: {len(filtered):,}"
)

if auto_refresh:
    time.sleep(refresh_seconds)
    st.rerun()
