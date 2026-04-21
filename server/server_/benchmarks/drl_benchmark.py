import argparse
import os
import re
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
LOG_DIR = os.path.join(ROOT_DIR, "logs")

# Ensure local project modules resolve when running the file directly.
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)
if FOG_DIR not in sys.path:
    sys.path.append(FOG_DIR)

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


def parse_uncertainty(source_text):
    match = re.search(r"Conf:\s*([0-9]*\.?[0-9]+)", str(source_text))
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def source_category(source_text):
    source = str(source_text)
    if source.startswith("Cloud-Escalation"):
        return "Cloud-Escalation"
    return source


def evaluate_batch(fog_node, batch_df):
    y_true = []
    y_pred = []
    latencies_ms = []
    source_categories = []
    label_names = []
    escalation_uncertainty = []

    for _, row in batch_df.iterrows():
        flow = row.to_dict()
        actual_label = int(row["label_bin"])
        label_name = str(row.get("label", "Unknown"))

        t0 = time.time()
        action, source, fog_guess = fog_node.predict_packet(flow)
        t1 = time.time()

        # Fog escalation uses the model guess as the local-only fallback decision.
        final_decision = fog_guess if action == 2 else action
        latency_ms = (t1 - t0) * 1000

        y_true.append(actual_label)
        y_pred.append(final_decision)
        latencies_ms.append(latency_ms)
        source_categories.append(source_category(source))
        label_names.append(label_name)

        if action == 2:
            uncertainty = parse_uncertainty(source)
            if uncertainty is not None:
                escalation_uncertainty.append(uncertainty)

    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "latencies_ms": latencies_ms,
        "source_categories": source_categories,
        "label_names": label_names,
        "escalation_uncertainty": escalation_uncertainty,
    }


def build_label_breakdown(y_true, y_pred, label_names):
    breakdown = defaultdict(lambda: {"count": 0, "correct": 0, "pred_attack": 0, "pred_benign": 0, "true_label": None})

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
        correct = data["correct"]
        true_label = data["true_label"]
        hit_rate = (data["pred_attack"] / n) if true_label == 1 else (data["pred_benign"] / n)
        rows.append(
            {
                "label": label,
                "true_bin": true_label,
                "samples": n,
                "accuracy": correct / n,
                "class_hit_rate": hit_rate,
                "pred_attack": data["pred_attack"],
                "pred_benign": data["pred_benign"],
            }
        )

    rows.sort(key=lambda x: x["samples"], reverse=True)
    return rows


def print_label_breakdown(rows, top_k=10):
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


def summarize_metrics(name, eval_data):
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]
    latencies = eval_data["latencies_ms"]
    source_categories = eval_data["source_categories"]
    uncertainty = eval_data["escalation_uncertainty"]
    label_names = eval_data["label_names"]

    sample_count = len(y_true)
    class_dist = Counter(y_true)
    pred_dist = Counter(y_pred)
    source_dist = Counter(source_categories)
    escalation_count = source_dist.get("Cloud-Escalation", 0)

    # Keep matrix layout fixed as [[TN, FP], [FN, TP]].
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)
    attack_precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    attack_f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    benign_precision = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    benign_recall = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    benign_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)

    # Some scenarios can be single-class (for example, zero-day-only attack sets).
    has_both_classes = len(class_dist) > 1
    balanced_acc = balanced_accuracy_score(y_true, y_pred) if has_both_classes else None
    mcc = matthews_corrcoef(y_true, y_pred) if has_both_classes else None

    fnr = (fn / (fn + tp)) if (fn + tp) > 0 else None
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else None

    label_breakdown = build_label_breakdown(y_true, y_pred, label_names)

    print("\n" + "=" * 72)
    print(f" DRL BENCHMARK: {name}")
    print("=" * 72)
    print(f"Samples: {sample_count}")
    print(f"True Class Distribution: Benign(0)={class_dist.get(0, 0)}, Attack(1)={class_dist.get(1, 0)}")
    print(f"Pred Class Distribution: Benign(0)={pred_dist.get(0, 0)}, Attack(1)={pred_dist.get(1, 0)}")
    print(f"Escalation Ratio (action=2 before fog fallback): {escalation_count / sample_count * 100:.2f}%")

    if source_dist:
        print("Source Distribution:")
        for source, count in source_dist.most_common():
            print(f"  - {source}: {count}")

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
    print(f"  - Mean: {float(np.mean(latencies)):.4f}")
    print(f"  - Median (P50): {percentile(latencies, 50):.4f}")
    print(f"  - P90: {percentile(latencies, 90):.4f}")
    print(f"  - P95: {percentile(latencies, 95):.4f}")
    print(f"  - P99: {percentile(latencies, 99):.4f}")
    print(f"  - Max: {float(np.max(latencies)):.4f}")

    if uncertainty:
        print("\nEscalation Uncertainty (parsed from source Conf):")
        print(f"  - Mean: {float(np.mean(uncertainty)):.4f}")
        print(f"  - P90: {percentile(uncertainty, 90):.4f}")
        print(f"  - P95: {percentile(uncertainty, 95):.4f}")
    else:
        print("\nEscalation Uncertainty: N/A")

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
        "escalation_rate": escalation_count / sample_count,
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    return summary_row, label_breakdown


def save_drl_figures(fig_root_dir, scenario_name, eval_data):
    scenario_dir = prepare_scenario_dir(fig_root_dir, scenario_name)
    y_true = eval_data["y_true"]
    y_pred = eval_data["y_pred"]
    source_counts = Counter(eval_data["source_categories"])
    escalation_count = source_counts.get("Cloud-Escalation", 0)

    save_confusion_matrix(
        y_true,
        y_pred,
        os.path.join(scenario_dir, "confusion_matrix.png"),
        f"DRL Confusion Matrix - {scenario_name}",
    )
    save_class_distribution(
        y_true,
        y_pred,
        os.path.join(scenario_dir, "class_distribution.png"),
        f"DRL Class Distribution - {scenario_name}",
    )
    # DRL benchmark has only fog latency stage, so a single-stage distribution is enough.
    save_latency_distribution(
        {"Fog Inference": eval_data["latencies_ms"]},
        os.path.join(scenario_dir, "latency_distribution.png"),
        f"DRL Latency Distribution - {scenario_name}",
    )
    save_source_distribution(
        source_counts,
        os.path.join(scenario_dir, "source_distribution.png"),
        f"DRL Decision Source Distribution - {scenario_name}",
    )
    save_escalation_rate(
        escalation_count,
        len(y_true),
        os.path.join(scenario_dir, "escalation_rate.png"),
        f"DRL Escalation Rate - {scenario_name}",
    )
    save_histogram(
        eval_data["escalation_uncertainty"],
        os.path.join(scenario_dir, "escalation_uncertainty.png"),
        f"DRL Escalation Uncertainty - {scenario_name}",
        "Uncertainty",
        bins=20,
    )
    return scenario_dir


def run_drl_benchmark(n_per_class=2500):
    print("=== Starting DRL Benchmark (Fog Layer Only) ===")
    fog_node = FogLayerNode()
    os.makedirs(LOG_DIR, exist_ok=True)
    figure_root_dir = os.path.join(LOG_DIR, "benchmark_figures", "drl")
    os.makedirs(figure_root_dir, exist_ok=True)

    # Run both stress-test and mixed-traffic views for balanced interpretation.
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

        # Balanced sampling avoids metric inflation when class priors are skewed.
        batch = get_balanced_sample(df, n_per_class=n_per_class)
        if batch.empty:
            print(f"\nSkipping scenario '{scenario['name']}' because sampled batch is empty.")
            continue

        print(f"\nEvaluating scenario: {scenario['name']}")
        print(f"Sampled rows: {len(batch)}")
        eval_data = evaluate_batch(fog_node, batch)
        summary_row, label_breakdown = summarize_metrics(scenario["name"], eval_data)
        summary_rows.append(summary_row)
        figure_dir = save_drl_figures(figure_root_dir, scenario["name"], eval_data)
        print(f"Saved figures to: {figure_dir}")

        for row in label_breakdown:
            row_copy = dict(row)
            row_copy["scenario"] = scenario["name"]
            label_rows.append(row_copy)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_path = os.path.join(LOG_DIR, "drl_benchmark_summary.csv")
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSaved summary metrics to: {summary_path}")

    if label_rows:
        label_df = pd.DataFrame(label_rows)
        label_path = os.path.join(LOG_DIR, "drl_benchmark_label_breakdown.csv")
        label_df.to_csv(label_path, index=False)
        print(f"Saved label-level metrics to: {label_path}")

    print("\n=== DRL Benchmark Complete ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Fog-only DRL benchmark with detailed statistics.")
    parser.add_argument(
        "--n-per-class",
        type=int,
        default=2500,
        help="Number of samples per class for balanced sampling (default: 2500).",
    )
    args = parser.parse_args()
    run_drl_benchmark(n_per_class=args.n_per_class)
