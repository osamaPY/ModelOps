"""Train tiny threshold classifiers, register them, gate promotions, and roll back."""

import json
import random
import tempfile
from pathlib import Path

from modelops import (
    MaxRegression,
    MinMetric,
    PromotionError,
    Registry,
    ks_2samp,
    population_stability_index,
)


def make_data(seed, n, noise):
    rng = random.Random(seed)
    features = [rng.random() for _ in range(n)]
    labels = []
    for x in features:
        label = 1 if x > 0.5 else 0
        if rng.random() < noise:
            label = 1 - label
        labels.append(label)
    return features, labels


def train_threshold(features, labels):
    best_threshold = 0.5
    best_correct = -1
    for threshold in sorted(set(features)):
        correct = sum(
            (1 if x > threshold else 0) == y for x, y in zip(features, labels)
        )
        if correct > best_correct:
            best_correct = correct
            best_threshold = threshold
    return best_threshold


def evaluate(threshold, features, labels):
    tp = fp = fn = 0
    correct = 0
    for x, y in zip(features, labels):
        prediction = 1 if x > threshold else 0
        correct += prediction == y
        if prediction == 1 and y == 1:
            tp += 1
        elif prediction == 1:
            fp += 1
        elif y == 1:
            fn += 1
    accuracy = correct / len(labels)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": round(accuracy, 4), "f1": round(f1, 4)}


def main():
    test_features, test_labels = make_data(seed=99, n=500, noise=0.12)
    gates = [
        MinMetric("accuracy", 0.80),
        MaxRegression("accuracy", 0.02),
        MaxRegression("f1", 0.02),
    ]
    runs = [
        ("v1", 1, 60, 0.20),
        ("v2", 2, 400, 0.10),
        ("v3", 3, 400, 0.50),
    ]
    with tempfile.TemporaryDirectory() as directory:
        registry = Registry(directory)
        artifacts = Path(directory) / "artifacts"
        artifacts.mkdir()
        for label, seed, n, noise in runs:
            features, labels = make_data(seed=seed, n=n, noise=noise)
            threshold = train_threshold(features, labels)
            metrics = evaluate(threshold, test_features, test_labels)
            artifact = f"artifacts/threshold-{label}.json"
            (Path(directory) / artifact).write_text(
                json.dumps({"threshold": threshold}) + "\n", encoding="utf-8"
            )
            record = registry.register("churn", metrics, artifact=artifact)
            print(
                f"registered churn v{record.version}: "
                f"accuracy {record.metrics['accuracy']:g}, f1 {record.metrics['f1']:g}"
            )
            try:
                registry.promote("churn", record.version, gates)
            except PromotionError as exc:
                print(f"promotion rejected: {'; '.join(exc.failures)}")
            else:
                print(f"promoted churn v{record.version}")
        print(f"active before rollback: v{registry.active('churn').version}")
        restored = registry.rollback("churn")
        print(f"rolled back to v{restored.version}")

    reference, _ = make_data(seed=2, n=400, noise=0.10)
    shifted = [x + 0.25 for x in test_features]
    batches = [("same distribution", test_features), ("shifted by 0.25", shifted)]
    for label, batch in batches:
        psi = population_stability_index(reference, batch)
        result = ks_2samp(reference, batch)
        print(
            f"drift {label}: psi {psi:.4f}, "
            f"ks {result.statistic:.4f} (p {result.p_value:.4g})"
        )


if __name__ == "__main__":
    main()
