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
CLOUD_DIR = os.path.join(ROOT_DIR, "cloud_layer")
LOG_DIR = os.path.join(ROOT_DIR, "logs")

# Ensure cloud modules resolve when running this benchmark as a standalone script.
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
if CLOUD_DIR not in sys.path:
    sys.path.append(CLOUD_DIR)

from cloud_layer_llm import analyze_with_llm
from cloud_layer_rag import retrieve_context
from shared.data_loader import get_balanced_sample, load_sdp_dataset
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


def distill_flow(flow):
    # Match hybrid runtime payload shape for fair benchmark comparisons.
    distilled = flow.copy()
    distilled["Protocol"] = flow.get("Protocol", flow.get("Protocol Type", "Unknown"))
    return distilled


def get_context_stats(context_entries):
    if not context_entries:
        return 0, 0, 0

    attack_count = 0
    benign_count = 0
    for entry in context_entries:
        if isinstance(entry, dict):
            attack_count += int(bool(entry.get("is_attack", False)))
            benign_count += int(bool(entry.get("is_benign", False)))
    return len(context_entries), attack_count, benign_count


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


def evaluate_batch(batch_df):
    y_true = []
    y_pred = []
    label_names = []

    rag_lat_ms = []
    llm_lat_ms = []
    total_lat_ms = []

    context_sizes = []
    context_attack_counts = []
    context_benign_counts = []

    status_tags = []

    for _, row in batch_df.iterrows():
        flow = row.to_dict()
        distilled = distill_flow(flow)
        actual_label = int(row["label_bin"])
        label_name = str(row.get("label", "Unknown"))

        # Measure retrieval and generation separately to isolate bottlenecks.
        rag_start = time.time()
        context_entries = retrieve_context(distilled)
        rag_ms = (time.time() - rag_start) * 1000

        llm_start = time.time()
        result = analyze_with_llm(distilled, context_entries)
        llm_ms = (time.time() - llm_start) * 1000

        total_ms = rag_ms + llm_ms
        decision = normalize_binary_label(result.get("label", 1), default=1)
        reason = str(result.get("reason", ""))

        context_size, context_attack, context_benign = get_context_stats(context_entries)
        # Track model/system failures explicitly to avoid hiding them in accuracy.
        status = "System-Error" if "System Error" in reason else "Cloud-OK"

        y_true.append(actual_label)
        y_pred.append(decision)
        label_names.append(label_name)
        rag_lat_ms.append(rag_ms)
        llm_lat_ms.append(llm_ms)
        total_lat_ms.append(total_ms)
        context_sizes.append(context_size)
        context_attack_counts.append(context_attack)
        context_benign_counts.append(context_benign)
        status_tags.append(status)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "label_names": label_names,
        "rag_lat_ms": rag_lat_ms,
        "llm_lat_ms": llm_lat_ms,
        "total_lat_ms": total_lat_ms,
        "context_sizes": context_sizes,
        "context_attack_counts": context_attack_counts,
        "context_benign_counts": context_benign_counts,
        "status_tags": status_tags,
    }


def summarize_metrics(name, eval_data):
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]
    label_names = eval_data["label_names"]

    rag_lat_ms = eval_data["rag_lat_ms"]
    llm_lat_ms = eval_data["llm_lat_ms"]
    total_lat_ms = eval_data["total_lat_ms"]
    context_sizes = eval_data["context_sizes"]
    context_attack_counts = eval_data["context_attack_counts"]
    context_benign_counts = eval_data["context_benign_counts"]
    status_tags = eval_data["status_tags"]

    sample_count = len(y_true)
    class_dist = Counter(y_true)
    pred_dist = Counter(y_pred)
    status_dist = Counter(status_tags)

    # Keep matrix layout fixed as [[TN, FP], [FN, TP]] across scenarios.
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

    # Retrieval coverage metrics help explain strong/weak LLM performance.
    context_hit_rate = (sum(c > 0 for c in context_sizes) / sample_count) if sample_count > 0 else 0.0
    attack_context_rate = (sum(c > 0 for c in context_attack_counts) / sample_count) if sample_count > 0 else 0.0
    benign_context_rate = (sum(c > 0 for c in context_benign_counts) / sample_count) if sample_count > 0 else 0.0
    system_error_rate = status_dist.get("System-Error", 0) / sample_count if sample_count > 0 else 0.0

    label_breakdown = build_label_breakdown(y_true, y_pred, label_names)

    print("\n" + "=" * 72)
    print(f" LLM + RAG BENCHMARK: {name}")
    print("=" * 72)
    print(f"Samples: {sample_count}")
    print(f"True Class Distribution: Benign(0)={class_dist.get(0, 0)}, Attack(1)={class_dist.get(1, 0)}")
    print(f"Pred Class Distribution: Benign(0)={pred_dist.get(0, 0)}, Attack(1)={pred_dist.get(1, 0)}")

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

    print("\nRAG Context Stats:")
    print(f"  - Context Hit Rate: {context_hit_rate * 100:.2f}%")
    print(f"  - Attack Context Presence Rate: {attack_context_rate * 100:.2f}%")
    print(f"  - Benign Context Presence Rate: {benign_context_rate * 100:.2f}%")
    print(f"  - Mean Retrieved Context Size: {float(np.mean(context_sizes)):.4f}")
    print(f"  - Cloud System Error Rate: {system_error_rate * 100:.2f}%")

    print("\nLatency (ms):")
    print(f"  - RAG Mean: {float(np.mean(rag_lat_ms)):.4f} | P95: {percentile(rag_lat_ms, 95):.4f}")
    print(f"  - LLM Mean: {float(np.mean(llm_lat_ms)):.4f} | P95: {percentile(llm_lat_ms, 95):.4f}")
    print(f"  - Total Mean: {float(np.mean(total_lat_ms)):.4f}")
    print(f"  - Total P50: {percentile(total_lat_ms, 50):.4f}")
    print(f"  - Total P95: {percentile(total_lat_ms, 95):.4f}")
    print(f"  - Total P99: {percentile(total_lat_ms, 99):.4f}")
    print(f"  - Total Max: {float(np.max(total_lat_ms)):.4f}")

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
        "context_hit_rate": context_hit_rate,
        "attack_context_presence_rate": attack_context_rate,
        "benign_context_presence_rate": benign_context_rate,
        "system_error_rate": system_error_rate,
        "rag_latency_mean_ms": float(np.mean(rag_lat_ms)),
        "rag_latency_p95_ms": percentile(rag_lat_ms, 95),
        "llm_latency_mean_ms": float(np.mean(llm_lat_ms)),
        "llm_latency_p95_ms": percentile(llm_lat_ms, 95),
        "total_latency_mean_ms": float(np.mean(total_lat_ms)),
        "total_latency_p50_ms": percentile(total_lat_ms, 50),
        "total_latency_p95_ms": percentile(total_lat_ms, 95),
        "total_latency_p99_ms": percentile(total_lat_ms, 99),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return summary_row, label_breakdown


def run_rag_llm_benchmark(n_per_class=30):
    print("=== Starting LLM + RAG Benchmark (Cloud Only) ===")
    os.makedirs(LOG_DIR, exist_ok=True)
    figure_root_dir = os.path.join(LOG_DIR, "benchmark_figures", "rag_llm")
    os.makedirs(figure_root_dir, exist_ok=True)

    # Evaluate both attack-stress and mixed-traffic conditions.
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

        # Keep class balance controlled for fair metric comparisons.
        batch = get_balanced_sample(df, n_per_class=n_per_class)
        if batch.empty:
            print(f"\nSkipping scenario '{scenario['name']}' because sampled batch is empty.")
            continue

        print(f"\nEvaluating scenario: {scenario['name']}")
        print(f"Sampled rows: {len(batch)}")
        eval_data = evaluate_batch(batch)
        summary_row, label_breakdown = summarize_metrics(scenario["name"], eval_data)
        summary_rows.append(summary_row)
        scenario_dir = prepare_scenario_dir(figure_root_dir, scenario["name"])
        save_confusion_matrix(
            eval_data["y_true"],
            eval_data["y_pred"],
            os.path.join(scenario_dir, "confusion_matrix.png"),
            f"LLM + RAG Confusion Matrix - {scenario['name']}",
        )
        save_class_distribution(
            eval_data["y_true"],
            eval_data["y_pred"],
            os.path.join(scenario_dir, "class_distribution.png"),
            f"LLM + RAG Class Distribution - {scenario['name']}",
        )
        save_latency_distribution(
            {
                "RAG": eval_data["rag_lat_ms"],
                "LLM": eval_data["llm_lat_ms"],
                "Total": eval_data["total_lat_ms"],
            },
            os.path.join(scenario_dir, "latency_distribution.png"),
            f"LLM + RAG Latency Distribution - {scenario['name']}",
        )
        save_source_distribution(
            Counter(eval_data["status_tags"]),
            os.path.join(scenario_dir, "status_distribution.png"),
            f"LLM + RAG Status Distribution - {scenario['name']}",
        )
        save_escalation_rate(
            len(eval_data["y_true"]),
            len(eval_data["y_true"]),
            os.path.join(scenario_dir, "pipeline_coverage.png"),
            f"Cloud Processing Coverage - {scenario['name']}",
        )
        save_histogram(
            eval_data["context_sizes"],
            os.path.join(scenario_dir, "context_size_distribution.png"),
            f"RAG Retrieved Context Size - {scenario['name']}",
            "Retrieved Context Count",
            bins=20,
        )
        print(f"Saved figures to: {scenario_dir}")

        for row in label_breakdown:
            row_copy = dict(row)
            row_copy["scenario"] = scenario["name"]
            label_rows.append(row_copy)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(LOG_DIR, "rag_llm_benchmark_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSaved summary metrics to: {summary_path}")

    if label_rows:
        label_df = pd.DataFrame(label_rows)
        label_path = os.path.join(LOG_DIR, "rag_llm_benchmark_label_breakdown.csv")
        label_df.to_csv(label_path, index=False)
        print(f"Saved label-level metrics to: {label_path}")

    print("\n=== LLM + RAG Benchmark Complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Cloud-only LLM + RAG benchmark with detailed statistics.")
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=30,
        help="Number of samples per class for balanced sampling (default: 30, laptop-friendly).",
    )
    args = parser.parse_args()
    run_rag_llm_benchmark(n_per_class=args.n_per_class)
