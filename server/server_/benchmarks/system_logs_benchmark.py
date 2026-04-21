import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))
LOG_DIR = os.path.join(ROOT_DIR, "logs")
DEFAULT_LOG_FILE = os.path.join(LOG_DIR, "system_logs.csv")

# Allow local benchmark helpers to import when script is run from root.
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from benchmark_viz import (
    ensure_dir,
    save_class_distribution,
    save_confusion_matrix,
    save_escalation_rate,
    save_latency_distribution,
    save_source_distribution,
)


def percentile(values, p):
    if len(values) == 0:
        return 0.0
    return float(np.percentile(np.array(values, dtype=float), p))


def validate_columns(df):
    # Enforce required schema so metric calculations do not silently misbehave.
    required = {
        "timestamp",
        "flow_id",
        "decision_source",
        "decision",
        "actual",
        "fog_time_ms",
        "cloud_time_ms",
        "total_latency_ms",
    }
    missing = sorted(required - set(df.columns))
    return missing


def save_error_breakdown(cm, out_path, title):
    tn, fp, fn, tp = cm.ravel()
    labels = ["TP", "TN", "FP", "FN"]
    values = [tp, tn, fp, fn]
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    plt.figure(figsize=(6, 5))
    plt.bar(labels, values, color=colors)
    plt.title(title)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_accuracy_timeline(df, out_path, title):
    timeline = df.copy()
    timeline["correct"] = (timeline["decision"] == timeline["actual"]).astype(int)
    # Expanding mean gives a stable trend of performance over flow order.
    timeline["cumulative_accuracy"] = timeline["correct"].expanding().mean()

    plt.figure(figsize=(8, 5))
    plt.plot(timeline.index, timeline["cumulative_accuracy"], color="#2E86AB")
    plt.ylim(0, 1)
    plt.title(title)
    plt.xlabel("Flow Index")
    plt.ylabel("Cumulative Accuracy")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_latency_timeline(df, out_path, title):
    timeline = df.copy()
    timeline["rolling_total_latency"] = timeline["total_latency_ms"].rolling(window=30, min_periods=1).mean()

    plt.figure(figsize=(9, 5))
    plt.plot(timeline.index, timeline["total_latency_ms"], alpha=0.35, label="Total Latency")
    plt.plot(timeline.index, timeline["rolling_total_latency"], linewidth=2.0, label="Rolling Mean (30)")
    plt.title(title)
    plt.xlabel("Flow Index")
    plt.ylabel("Latency (ms)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def run_system_logs_benchmark(log_file):
    if not os.path.exists(log_file):
        print(f"Error: Log file not found: {log_file}")
        return

    df = pd.read_csv(log_file)
    if df.empty:
        print(f"Error: Log file is empty: {log_file}")
        return

    missing = validate_columns(df)
    if missing:
        print(f"Error: Missing required columns in log file: {missing}")
        return

    # Normalize numeric fields because CSV logs can contain mixed types.
    for col in ["decision", "actual", "fog_time_ms", "cloud_time_ms", "total_latency_ms"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["decision", "actual", "total_latency_ms"])
    df["decision"] = df["decision"].astype(int)
    df["actual"] = df["actual"].astype(int)
    df = df.sort_values("timestamp").reset_index(drop=True)

    y_true = df["actual"].tolist()
    y_pred = df["decision"].tolist()
    sample_count = len(df)

    # Fixed matrix layout: [[TN, FP], [FN, TP]].
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)
    attack_precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    benign_precision = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    benign_recall = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    benign_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    class_dist = df["actual"].value_counts().to_dict()
    pred_dist = df["decision"].value_counts().to_dict()
    source_counts = df["decision_source"].fillna("Unknown").value_counts().to_dict()

    has_both_classes = len(set(y_true)) > 1
    balanced_acc = balanced_accuracy_score(y_true, y_pred) if has_both_classes else None
    mcc = matthews_corrcoef(y_true, y_pred) if has_both_classes else None
    fnr = (fn / (fn + tp)) if (fn + tp) > 0 else None
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else None

    # Escalation is inferred from any source label containing "Cloud".
    cloud_mask = df["decision_source"].astype(str).str.contains("Cloud", case=False, na=False)
    escalation_count = int(cloud_mask.sum())
    escalation_rate = escalation_count / sample_count

    fog_latency = df["fog_time_ms"].fillna(0).tolist()
    cloud_latency = df.loc[df["cloud_time_ms"] > 0, "cloud_time_ms"].tolist()
    total_latency = df["total_latency_ms"].tolist()

    print("\n" + "=" * 80)
    print(" SYSTEM LOGS BENCHMARK (FROM sdp_system_logs.csv)")
    print("=" * 80)
    print(f"Rows: {sample_count}")
    print(f"True Class Distribution: Benign(0)={class_dist.get(0, 0)}, Attack(1)={class_dist.get(1, 0)}")
    print(f"Pred Class Distribution: Benign(0)={pred_dist.get(0, 0)}, Attack(1)={pred_dist.get(1, 0)}")
    print(f"Escalation Rate (decision_source contains 'Cloud'): {escalation_rate * 100:.2f}%")

    print("\nCore Metrics:")
    print(f"  - Accuracy: {accuracy * 100:.2f}%")
    print(f"  - Attack Precision: {attack_precision * 100:.2f}%")
    print(f"  - Attack Recall: {attack_recall * 100:.2f}%")
    print(f"  - Attack F1: {attack_f1 * 100:.2f}%")
    print(f"  - Benign Precision: {benign_precision * 100:.2f}%")
    print(f"  - Benign Recall: {benign_recall * 100:.2f}%")
    print(f"  - Benign F1: {benign_f1 * 100:.2f}%")

    if balanced_acc is not None:
        print(f"  - Balanced Accuracy: {balanced_acc * 100:.2f}%")
        print(f"  - Matthews CorrCoef: {mcc:.4f}")
    else:
        print("  - Balanced Accuracy: N/A (single-class ground truth)")
        print("  - Matthews CorrCoef: N/A (single-class ground truth)")

    if fnr is not None:
        print(f"  - False Negative Rate: {fnr * 100:.2f}%")
    if fpr is not None:
        print(f"  - False Positive Rate: {fpr * 100:.2f}%")

    print("\nLatency (ms):")
    print(f"  - Fog Mean: {float(np.mean(fog_latency)):.4f} | P95: {percentile(fog_latency, 95):.4f}")
    if cloud_latency:
        print(f"  - Cloud Mean (escalated): {float(np.mean(cloud_latency)):.4f} | P95: {percentile(cloud_latency, 95):.4f}")
    else:
        print("  - Cloud Mean (escalated): N/A")
    print(f"  - End-to-End Mean: {float(np.mean(total_latency)):.4f}")
    print(f"  - End-to-End P50: {percentile(total_latency, 50):.4f}")
    print(f"  - End-to-End P95: {percentile(total_latency, 95):.4f}")
    print(f"  - End-to-End P99: {percentile(total_latency, 99):.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Benign (0)", "Attack (1)"],
            zero_division=0,
        )
    )

    summary_row = {
        "samples": sample_count,
        "accuracy": accuracy,
        "attack_precision": attack_precision,
        "attack_recall": attack_recall,
        "attack_f1": attack_f1,
        "benign_precision": benign_precision,
        "benign_recall": benign_recall,
        "benign_f1": benign_f1,
        "balanced_accuracy": balanced_acc if balanced_acc is not None else np.nan,
        "mcc": mcc if mcc is not None else np.nan,
        "false_negative_rate": fnr if fnr is not None else np.nan,
        "false_positive_rate": fpr if fpr is not None else np.nan,
        "escalation_rate": escalation_rate,
        "fog_latency_mean_ms": float(np.mean(fog_latency)),
        "cloud_latency_mean_ms_escalated": float(np.mean(cloud_latency)) if cloud_latency else np.nan,
        "end_to_end_latency_mean_ms": float(np.mean(total_latency)),
        "end_to_end_latency_p95_ms": percentile(total_latency, 95),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    ensure_dir(LOG_DIR)
    summary_path = os.path.join(LOG_DIR, "system_logs_benchmark_summary.csv")
    pd.DataFrame([summary_row]).to_csv(summary_path, index=False)
    print(f"\nSaved summary metrics to: {summary_path}")

    figure_dir = os.path.join(LOG_DIR, "benchmark_figures", "system_logs")
    ensure_dir(figure_dir)

    save_confusion_matrix(
        y_true,
        y_pred,
        os.path.join(figure_dir, "confusion_matrix.png"),
        "System Logs Confusion Matrix",
    )
    save_class_distribution(
        y_true,
        y_pred,
        os.path.join(figure_dir, "class_distribution.png"),
        "System Logs Class Distribution",
    )
    save_source_distribution(
        source_counts,
        os.path.join(figure_dir, "source_distribution.png"),
        "System Logs Decision Source Distribution",
    )
    save_escalation_rate(
        escalation_count,
        sample_count,
        os.path.join(figure_dir, "escalation_rate.png"),
        "System Logs Escalation Rate",
    )
    # Plot all latency layers together to compare fog, cloud, and end-to-end costs.
    save_latency_distribution(
        {
            "Fog": fog_latency,
            "Cloud (Escalated)": cloud_latency,
            "End-to-End": total_latency,
        },
        os.path.join(figure_dir, "latency_distribution.png"),
        "System Logs Latency Distribution",
    )
    save_error_breakdown(
        cm,
        os.path.join(figure_dir, "error_breakdown.png"),
        "System Logs Error Breakdown (TP/TN/FP/FN)",
    )
    save_accuracy_timeline(
        df,
        os.path.join(figure_dir, "accuracy_timeline.png"),
        "System Logs Cumulative Accuracy Timeline",
    )
    save_latency_timeline(
        df,
        os.path.join(figure_dir, "latency_timeline.png"),
        "System Logs End-to-End Latency Timeline",
    )

    print(f"Saved figures to: {figure_dir}")
    print("\n=== System Logs Benchmark Complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compute benchmark metrics and figures directly from logs/sdp_system_logs.csv."
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=DEFAULT_LOG_FILE,
        help=f"Path to the log CSV file (default: {DEFAULT_LOG_FILE}).",
    )
    args = parser.parse_args()
    run_system_logs_benchmark(args.log_file)
