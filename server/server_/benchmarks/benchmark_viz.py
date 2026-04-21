import os
import re

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


def ensure_dir(path):
    # Centralized directory creation keeps all benchmark outputs predictable.
    os.makedirs(path, exist_ok=True)
    return path


def slugify(text):
    # Normalize scenario names so each run maps to a stable folder path.
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return slug or "scenario"


def prepare_scenario_dir(base_dir, scenario_name):
    ensure_dir(base_dir)
    scenario_dir = os.path.join(base_dir, slugify(scenario_name))
    ensure_dir(scenario_dir)
    return scenario_dir


def save_confusion_matrix(y_true, y_pred, out_path, title):
    # Force label order so confusion matrices stay comparable across runs.
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign (0)", "Attack (1)"],
        yticklabels=["Benign (0)", "Attack (1)"],
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_class_distribution(y_true, y_pred, out_path, title):
    true_counts = pd.Series(y_true).value_counts().reindex([0, 1], fill_value=0)
    pred_counts = pd.Series(y_pred).value_counts().reindex([0, 1], fill_value=0)

    df = pd.DataFrame(
        {
            "Class": ["Benign (0)", "Attack (1)", "Benign (0)", "Attack (1)"],
            "Count": [true_counts[0], true_counts[1], pred_counts[0], pred_counts[1]],
            "Type": ["Actual", "Actual", "Predicted", "Predicted"],
        }
    )

    plt.figure(figsize=(7, 5))
    sns.barplot(data=df, x="Class", y="Count", hue="Type", palette="Set2")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_latency_distribution(latency_map, out_path, title):
    # Flatten multi-stage latency series into a single plotting frame.
    records = []
    for label, values in latency_map.items():
        for value in values:
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if value < 0:
                continue
            records.append({"Latency (ms)": value, "Stage": label})

    if not records:
        return

    df = pd.DataFrame(records)
    # Boxplot highlights tails and outliers better than a simple mean table.
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Stage", y="Latency (ms)", palette="Set3")
    plt.title(title)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    hist_path = out_path.replace(".png", "_hist.png")
    # Histogram complements the boxplot with shape and modality.
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Latency (ms)", hue="Stage", kde=True, element="step", stat="density", common_norm=False)
    plt.title(f"{title} (Histogram)")
    plt.tight_layout()
    plt.savefig(hist_path, dpi=150)
    plt.close()


def save_source_distribution(source_counts, out_path, title):
    if not source_counts:
        return

    df = pd.DataFrame(
        {
            "Source": list(source_counts.keys()),
            "Count": list(source_counts.values()),
        }
    ).sort_values("Count", ascending=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="Source", y="Count", palette="mako")
    plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_escalation_rate(escalated_count, total_count, out_path, title):
    if total_count <= 0:
        return

    # Split local vs escalated to visualize offloading behavior at a glance.
    local_count = max(total_count - escalated_count, 0)
    labels = ["Local/Fog", "Escalated/Cloud"]
    values = [local_count, escalated_count]

    plt.figure(figsize=(6, 5))
    plt.pie(
        values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#66b3ff", "#ff9999"],
        explode=(0.03, 0.08),
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_histogram(values, out_path, title, xlabel, bins=20):
    clean_values = []
    for value in values:
        try:
            clean_values.append(float(value))
        except (TypeError, ValueError):
            continue

    if not clean_values:
        return

    plt.figure(figsize=(7, 5))
    sns.histplot(clean_values, bins=bins, kde=True, color="#4C72B0")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
