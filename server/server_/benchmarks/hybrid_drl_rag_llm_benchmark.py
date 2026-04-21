import argparse
import os
import sys
import time
from collections import Counter, defaultdict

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
FOG_DIR = os.path.join(ROOT_DIR, "fog_layer")
CLOUD_DIR = os.path.join(ROOT_DIR, "cloud_layer")
LOG_DIR = os.path.join(ROOT_DIR, "logs")

# Ensure both fog and cloud modules resolve for end-to-end evaluation.
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
if FOG_DIR not in sys.path:
    sys.path.append(FOG_DIR)
if CLOUD_DIR not in sys.path:
    sys.path.append(CLOUD_DIR)

from cloud_layer_llm import analyze_with_llm
from cloud_layer_rag import retrieve_context
from shared.data_loader import get_balanced_sample, load_sdp_dataset
from fog_layer_node import FogLayerNode
from benchmark_viz import (
    prepare_scenario_dir,
    save_class_distribution,
    save_confusion_matrix,
    save_escalation_rate,
    save_histogram,
    save_latency_distribution,
    save_source_distribution,
)


def percentile(values, p):
    if not values:
        return 0.0
    return float(np.percentile(np.array(values, dtype=float), p))


def normalize_binary_label(raw_label, default=1):
    if isinstance(raw_label, (int, float)):
        return 1 if int(raw_label) == 1 else 0

    text = str(raw_label).strip().lower()
    if text in {"1", "attack", "malicious", "malicious_attack", "threat", "true"}:
        return 1
    if text in {"0", "benign", "normal", "normal_traffic", "false"}:
        return 0
    return default


def build_label_breakdown(y_true, y_pred, label_names):
    breakdown = defaultdict(
        lambda: {
            "count": 0,
            "correct": 0,
            "pred_attack": 0,
            "pred_benign": 0,
            "true_label": None,
        }
    )

    for truth, pred, label in zip(y_true, y_pred, label_names):
        row = breakdown[label]
        row["count"] += 1
        row["true_label"] = int(truth)
        row["correct"] += int(truth == pred)
        row["pred_attack"] += int(pred == 1)
        row["pred_benign"] += int(pred == 0)

    rows = []
    for label, data in breakdown.items():
        n = data["count"]
        true_label = data["true_label"]
        hit_rate = (data["pred_attack"] / n) if true_label == 1 else (data["pred_benign"] / n)
        rows.append(
            {
                "label": label,
                "true_bin": true_label,
                "samples": n,
                "accuracy": data["correct"] / n,
                "class_hit_rate": hit_rate,
                "pred_attack": data["pred_attack"],
                "pred_benign": data["pred_benign"],
            }
        )

    rows.sort(key=lambda x: x["samples"], reverse=True)
    return rows


def print_label_breakdown(rows, top_k=12):
    if not rows:
        print("    No label-level breakdown available.")
        return

    print("    Label-Level Breakdown (top by sample count):")
    print("    label | true_bin | n | accuracy | class_hit_rate | pred_attack | pred_benign")
    for row in rows[:top_k]:
        print(
            f"    {row['label']} | {row['true_bin']} | {row['samples']} | "
            f"{row['accuracy']*100:.2f}% | {row['class_hit_rate']*100:.2f}% | "
            f"{row['pred_attack']} | {row['pred_benign']}"
        )


def evaluate_batch(fog_node, batch_df):
    y_true = []
    y_pred = []
    label_names = []

    final_sources = []
    fog_sources = []

    fog_lat_ms = []
    cloud_rag_lat_ms = []
    cloud_llm_lat_ms = []
    cloud_total_lat_ms = []
    total_lat_ms = []

    escalated_flags = []
    system_error_flags = []

    context_sizes = []
    context_attack_counts = []
    context_benign_counts = []

    for _, row in batch_df.iterrows():
        flow = row.to_dict()
        actual_label = int(row["label_bin"])
        label_name = str(row.get("label", "Unknown"))

        fog_start = time.time()
        action, fog_source, fog_guess = fog_node.predict_packet(flow)
        fog_ms = (time.time() - fog_start) * 1000

        final_source = "Fog-Resolved"
        cloud_rag_ms = 0.0
        cloud_llm_ms = 0.0
        cloud_ms = 0.0
        context_size = 0
        context_attack = 0
        context_benign = 0
        system_error = False

        # Fog confident decisions are resolved locally with no cloud latency.
        if action != 2:
            final_decision = int(action)
            escalated = False
        else:
            # Uncertain fog decisions are escalated to cloud RAG + LLM analysis.
            escalated = True
            final_source = "Cloud-Confirmed"

            distilled = fog_node.distill_flow(flow)
            try:
                rag_start = time.time()
                context_entries = retrieve_context(distilled)
                cloud_rag_ms = (time.time() - rag_start) * 1000

                llm_start = time.time()
                result = analyze_with_llm(distilled, context_entries)
                cloud_llm_ms = (time.time() - llm_start) * 1000

                cloud_ms = cloud_rag_ms + cloud_llm_ms
                final_decision = normalize_binary_label(result.get("label", 1), default=1)
                reason = str(result.get("reason", ""))
                system_error = "System Error" in reason

                if context_entries:
                    context_size = len(context_entries)
                    for entry in context_entries:
                        if isinstance(entry, dict):
                            context_attack += int(bool(entry.get("is_attack", False)))
                            context_benign += int(bool(entry.get("is_benign", False)))
            except Exception:
                final_source = "Cloud-Error"
                final_decision = 1
                system_error = True

        # Total decision latency is fog inference plus optional cloud processing.
        end_to_end_ms = fog_ms + cloud_ms

        y_true.append(actual_label)
        y_pred.append(final_decision)
        label_names.append(label_name)
        final_sources.append(final_source)
        fog_sources.append(fog_source)
        fog_lat_ms.append(fog_ms)
        cloud_rag_lat_ms.append(cloud_rag_ms)
        cloud_llm_lat_ms.append(cloud_llm_ms)
        cloud_total_lat_ms.append(cloud_ms)
        total_lat_ms.append(end_to_end_ms)
        escalated_flags.append(escalated)
        system_error_flags.append(system_error)
        context_sizes.append(context_size)
        context_attack_counts.append(context_attack)
        context_benign_counts.append(context_benign)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "label_names": label_names,
        "final_sources": final_sources,
        "fog_sources": fog_sources,
        "fog_lat_ms": fog_lat_ms,
        "cloud_rag_lat_ms": cloud_rag_lat_ms,
        "cloud_llm_lat_ms": cloud_llm_lat_ms,
        "cloud_total_lat_ms": cloud_total_lat_ms,
        "total_lat_ms": total_lat_ms,
        "escalated_flags": escalated_flags,
        "system_error_flags": system_error_flags,
        "context_sizes": context_sizes,
        "context_attack_counts": context_attack_counts,
        "context_benign_counts": context_benign_counts,
    }


def summarize_metrics(name, eval_data):
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]
    label_names = eval_data["label_names"]

    final_sources = eval_data["final_sources"]
    fog_sources = eval_data["fog_sources"]
    fog_lat_ms = eval_data["fog_lat_ms"]
    cloud_rag_lat_ms = eval_data["cloud_rag_lat_ms"]
    cloud_llm_lat_ms = eval_data["cloud_llm_lat_ms"]
    cloud_total_lat_ms = eval_data["cloud_total_lat_ms"]
    total_lat_ms = eval_data["total_lat_ms"]
    escalated_flags = eval_data["escalated_flags"]
    system_error_flags = eval_data["system_error_flags"]
    context_sizes = eval_data["context_sizes"]
    context_attack_counts = eval_data["context_attack_counts"]
    context_benign_counts = eval_data["context_benign_counts"]

    sample_count = len(y_true)
    class_dist = Counter(y_true)
    pred_dist = Counter(y_pred)
    final_source_dist = Counter(final_sources)
    fog_source_dist = Counter(fog_sources)

    escalation_count = sum(escalated_flags)
    fog_resolved = sample_count - escalation_count
    system_error_count = sum(system_error_flags)

    # Fixed matrix layout for consistent dashboard/report parsing.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)
    attack_precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    benign_precision = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    benign_recall = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    benign_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    has_both_classes = len(class_dist) > 1
    balanced_acc = balanced_accuracy_score(y_true, y_pred) if has_both_classes else None
    mcc = matthews_corrcoef(y_true, y_pred) if has_both_classes else None

    fnr = (fn / (fn + tp)) if (fn + tp) > 0 else None
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else None

    # Keep escalated-only cloud latency separate from end-to-end latency.
    escalated_cloud_lat = [cloud_total_lat_ms[i] for i, flag in enumerate(escalated_flags) if flag]
    escalated_rag_lat = [cloud_rag_lat_ms[i] for i, flag in enumerate(escalated_flags) if flag]
    escalated_llm_lat = [cloud_llm_lat_ms[i] for i, flag in enumerate(escalated_flags) if flag]

    escalated_context_sizes = [context_sizes[i] for i, flag in enumerate(escalated_flags) if flag]
    escalated_context_attack = [context_attack_counts[i] for i, flag in enumerate(escalated_flags) if flag]
    escalated_context_benign = [context_benign_counts[i] for i, flag in enumerate(escalated_flags) if flag]

    context_hit_rate = (
        sum(c > 0 for c in escalated_context_sizes) / escalation_count if escalation_count > 0 else 0.0
    )
    attack_context_rate = (
        sum(c > 0 for c in escalated_context_attack) / escalation_count if escalation_count > 0 else 0.0
    )
    benign_context_rate = (
        sum(c > 0 for c in escalated_context_benign) / escalation_count if escalation_count > 0 else 0.0
    )

    label_breakdown = build_label_breakdown(y_true, y_pred, label_names)

    print("\n" + "=" * 80)
    print(f" DRL + LLM + RAG HYBRID BENCHMARK: {name}")
    print("=" * 80)
    print(f"Samples: {sample_count}")
    print(f"True Class Distribution: Benign(0)={class_dist.get(0, 0)}, Attack(1)={class_dist.get(1, 0)}")
    print(f"Pred Class Distribution: Benign(0)={pred_dist.get(0, 0)}, Attack(1)={pred_dist.get(1, 0)}")

    print("\nOffloading Stats:")
    print(f"  - Fog Resolved: {fog_resolved} ({(fog_resolved / sample_count) * 100:.2f}%)")
    print(f"  - Cloud Escalated: {escalation_count} ({(escalation_count / sample_count) * 100:.2f}%)")
    print(f"  - Cloud System Errors: {system_error_count} ({(system_error_count / sample_count) * 100:.2f}%)")
    print(f"  - Final Source Distribution: {dict(final_source_dist)}")
    print(f"  - Fog Source Distribution: {dict(fog_source_dist)}")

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

    print("\nConfusion Matrix (rows=true, cols=pred):")
    print("  [[TN, FP],")
    print("   [FN, TP]]")
    print(f"  {cm.tolist()}")

    print("\nLatency (ms):")
    print(f"  - Fog Mean: {float(np.mean(fog_lat_ms)):.4f} | P95: {percentile(fog_lat_ms, 95):.4f}")
    if escalated_cloud_lat:
        print(
            f"  - Cloud Mean (escalated only): {float(np.mean(escalated_cloud_lat)):.4f} "
            f"| P95: {percentile(escalated_cloud_lat, 95):.4f}"
        )
        print(
            f"  - Cloud RAG Mean: {float(np.mean(escalated_rag_lat)):.4f} "
            f"| Cloud LLM Mean: {float(np.mean(escalated_llm_lat)):.4f}"
        )
    else:
        print("  - Cloud Mean (escalated only): N/A")
    print(f"  - End-to-End Mean: {float(np.mean(total_lat_ms)):.4f}")
    print(f"  - End-to-End P50: {percentile(total_lat_ms, 50):.4f}")
    print(f"  - End-to-End P95: {percentile(total_lat_ms, 95):.4f}")
    print(f"  - End-to-End P99: {percentile(total_lat_ms, 99):.4f}")
    print(f"  - End-to-End Max: {float(np.max(total_lat_ms)):.4f}")

    print("\nRAG Context Stats (for escalated flows):")
    print(f"  - Context Hit Rate: {context_hit_rate * 100:.2f}%")
    print(f"  - Attack Context Presence Rate: {attack_context_rate * 100:.2f}%")
    print(f"  - Benign Context Presence Rate: {benign_context_rate * 100:.2f}%")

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

    print_label_breakdown(label_breakdown, top_k=12)

    summary_row = {
        "scenario": name,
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
        "fog_resolved": fog_resolved,
        "cloud_escalated": escalation_count,
        "escalation_rate": escalation_count / sample_count,
        "system_error_rate": system_error_count / sample_count,
        "context_hit_rate_escalated": context_hit_rate,
        "attack_context_presence_rate_escalated": attack_context_rate,
        "benign_context_presence_rate_escalated": benign_context_rate,
        "fog_latency_mean_ms": float(np.mean(fog_lat_ms)),
        "fog_latency_p95_ms": percentile(fog_lat_ms, 95),
        "cloud_latency_mean_ms_escalated": float(np.mean(escalated_cloud_lat)) if escalated_cloud_lat else np.nan,
        "cloud_latency_p95_ms_escalated": percentile(escalated_cloud_lat, 95) if escalated_cloud_lat else np.nan,
        "end_to_end_latency_mean_ms": float(np.mean(total_lat_ms)),
        "end_to_end_latency_p50_ms": percentile(total_lat_ms, 50),
        "end_to_end_latency_p95_ms": percentile(total_lat_ms, 95),
        "end_to_end_latency_p99_ms": percentile(total_lat_ms, 99),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return summary_row, label_breakdown


def save_hybrid_figures(fig_root_dir, scenario_name, eval_data):
    scenario_dir = prepare_scenario_dir(fig_root_dir, scenario_name)
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]
    final_source_counts = Counter(eval_data["final_sources"])
    fog_source_counts = Counter(eval_data["fog_sources"])
    escalation_count = sum(eval_data["escalated_flags"])

    escalated_cloud_latency = [
        eval_data["cloud_total_lat_ms"][i]
        for i, flag in enumerate(eval_data["escalated_flags"])
        if flag and eval_data["cloud_total_lat_ms"][i] > 0
    ]
    escalated_context_sizes = [
        eval_data["context_sizes"][i]
        for i, flag in enumerate(eval_data["escalated_flags"])
        if flag
    ]

    save_confusion_matrix(
        y_true,
        y_pred,
        os.path.join(scenario_dir, "confusion_matrix.png"),
        f"Hybrid DRL+RAG+LLM Confusion Matrix - {scenario_name}",
    )
    save_class_distribution(
        y_true,
        y_pred,
        os.path.join(scenario_dir, "class_distribution.png"),
        f"Hybrid DRL+RAG+LLM Class Distribution - {scenario_name}",
    )
    save_latency_distribution(
        {
            "Fog": eval_data["fog_lat_ms"],
            "Cloud (Escalated)": escalated_cloud_latency,
            "End-to-End": eval_data["total_lat_ms"],
        },
        os.path.join(scenario_dir, "latency_distribution.png"),
        f"Hybrid Latency Distribution - {scenario_name}",
    )
    save_source_distribution(
        final_source_counts,
        os.path.join(scenario_dir, "final_source_distribution.png"),
        f"Hybrid Final Source Distribution - {scenario_name}",
    )
    save_source_distribution(
        fog_source_counts,
        os.path.join(scenario_dir, "fog_source_distribution.png"),
        f"Hybrid Fog Source Distribution - {scenario_name}",
    )
    save_escalation_rate(
        escalation_count,
        len(y_true),
        os.path.join(scenario_dir, "escalation_rate.png"),
        f"Hybrid Escalation Rate - {scenario_name}",
    )
    save_histogram(
        escalated_context_sizes,
        os.path.join(scenario_dir, "context_size_distribution.png"),
        f"Hybrid Escalated Flow Context Size - {scenario_name}",
        "Retrieved Context Count",
        bins=20,
    )
    return scenario_dir


def run_hybrid_benchmark(n_per_class=250):
    print("=== Starting DRL + LLM + RAG Hybrid Benchmark ===")
    fog_node = FogLayerNode()
    os.makedirs(LOG_DIR, exist_ok=True)
    figure_root_dir = os.path.join(LOG_DIR, "benchmark_figures", "hybrid_drl_rag_llm")
    os.makedirs(figure_root_dir, exist_ok=True)

    # Run both attack-focused and mixed-traffic scenarios.
    scenario_defs = [
        {
            "name": "Zero-Day Only (Attack-Focused Stress Test)",
            "load_kwargs": {"split_name": "test", "only_zero_days": True},
        },
        {
            "name": "Mixed Test Traffic (Balanced Benign vs Attack)",
            "load_kwargs": {"split_name": "test"},
        },
    ]

    summary_rows = []
    label_rows = []

    for scenario in scenario_defs:
        df = load_sdp_dataset(**scenario["load_kwargs"])
        if df.empty:
            print(f"\nSkipping scenario '{scenario['name']}' because dataset is empty.")
            continue

        batch = get_balanced_sample(df, n_per_class=n_per_class)
        if batch.empty:
            print(f"\nSkipping scenario '{scenario['name']}' because sampled batch is empty.")
            continue

        print(f"\nEvaluating scenario: {scenario['name']}")
        print(f"Sampled rows: {len(batch)}")
        eval_data = evaluate_batch(fog_node, batch)
        summary_row, label_breakdown = summarize_metrics(scenario["name"], eval_data)
        summary_rows.append(summary_row)
        figure_dir = save_hybrid_figures(figure_root_dir, scenario["name"], eval_data)
        print(f"Saved figures to: {figure_dir}")

        for row in label_breakdown:
            row_copy = dict(row)
            row_copy["scenario"] = scenario["name"]
            label_rows.append(row_copy)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(LOG_DIR, "hybrid_drl_rag_llm_benchmark_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSaved summary metrics to: {summary_path}")

    if label_rows:
        label_df = pd.DataFrame(label_rows)
        label_path = os.path.join(LOG_DIR, "hybrid_drl_rag_llm_benchmark_label_breakdown.csv")
        label_df.to_csv(label_path, index=False)
        print(f"Saved label-level metrics to: {label_path}")

    print("\n=== DRL + LLM + RAG Hybrid Benchmark Complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run full hybrid benchmark (Fog DRL + Cloud RAG/LLM) with detailed statistics."
    )
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=30,
        help="Number of samples per class for balanced sampling (default: 30, laptop-friendly).",
    )
    args = parser.parse_args()
    run_hybrid_benchmark(n_per_class=args.n_per_class)
