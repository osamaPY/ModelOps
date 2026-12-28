"""Train threshold classifiers, gate promotions, roll back, and retrain after drift."""

import json
import random
import tempfile
from pathlib import Path

from modelops import (
    MaxRegression,
    MinMetric,
    PromotionError,
    Registry,
    retrain_if_drifted,
)


def make_data(seed, n, noise, shift=0.0):
    rng = random.Random(seed)
    features = [rng.random() + shift for _ in range(n)]
    boundary = 0.5 + shift
    labels = []
    for x in features:
        label = 1 if x > boundary else 0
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

        # Simulated drift incident: the feature distribution shifts by 0.25.
        reference, _ = make_data(seed=2, n=400, noise=0.10)
        shifted = [x + 0.25 for x in test_features]
        active = registry.active("churn")
        with (Path(directory) / active.artifact).open(encoding="utf-8") as handle:
            threshold = json.load(handle)["threshold"]
        before = evaluate(threshold, shifted, test_labels)
        print(
            f"active v{active.version} accuracy on shifted batch: "
            f"{before['accuracy']:g}"
        )

        def train_shifted():
            features, labels = make_data(seed=4, n=400, noise=0.10, shift=0.25)
            new_threshold = train_threshold(features, labels)
            artifact = "artifacts/threshold-drifted.json"
            (Path(directory) / artifact).write_text(
                json.dumps({"threshold": new_threshold}) + "\n", encoding="utf-8"
            )
            return evaluate(new_threshold, shifted, test_labels), artifact

        for label, batch in [
            ("same distribution", test_features),
            ("shifted by 0.25", shifted),
        ]:
            result = retrain_if_drifted(
                registry, "churn", reference, batch, train_shifted, gates
            )
            summary = (
                f"batch {label}: psi {result.drift.psi:.4f}, "
                f"ks {result.drift.ks:.4f} (p {result.drift.p_value:.4g})"
            )
            if result.version is None:
                print(f"{summary}, no drift, skipped retraining")
            else:
                print(
                    f"{summary}, retrained v{result.version}, "
                    f"promoted {result.promoted}, "
                    f"active v{registry.active('churn').version}"
                )


if __name__ == "__main__":
    main()
