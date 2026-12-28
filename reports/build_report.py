"""Build the static ModelOps dashboard.

Run from the repo root:

    python reports/build_report.py

The scenario is fixed-seed: register three versions, reject one on the gates,
roll back, then run two drift batches where the second retrains and promotes a
new version. The output has no external assets and is written to
``docs/index.html``.
"""

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.demo import evaluate, make_data, train_threshold
from modelops import (
    DriftSummary,
    MaxRegression,
    MinMetric,
    PromotionError,
    Registry,
    build_status,
    render_dashboard,
    retrain_if_drifted,
)

DEFAULT_OUTPUT = ROOT / "docs" / "index.html"


@dataclass(frozen=True)
class Scenario:
    status: dict
    drift: tuple[DriftSummary, ...]


def run_scenario():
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
            try:
                registry.promote("churn", record.version, gates)
            except PromotionError:
                pass
        registry.rollback("churn")

        reference, _ = make_data(seed=2, n=400, noise=0.10)
        shifted = [x + 0.25 for x in test_features]

        def train_shifted():
            features, labels = make_data(seed=4, n=400, noise=0.10, shift=0.25)
            new_threshold = train_threshold(features, labels)
            artifact = "artifacts/threshold-drifted.json"
            (Path(directory) / artifact).write_text(
                json.dumps({"threshold": new_threshold}) + "\n", encoding="utf-8"
            )
            return evaluate(new_threshold, shifted, test_labels), artifact

        drift_rows = []
        for label, batch in [
            ("same distribution", test_features),
            ("shifted by 0.25", shifted),
        ]:
            result = retrain_if_drifted(
                registry, "churn", reference, batch, train_shifted, gates
            )
            if result.version is None:
                action = "skipped retraining"
            else:
                action = f"retrained v{result.version}, promoted {result.promoted}"
            drift_rows.append(
                DriftSummary(
                    batch=label,
                    psi=result.drift.psi,
                    ks=result.drift.ks,
                    p_value=result.drift.p_value,
                    drifted=result.drift.drifted,
                    action=action,
                )
            )
        return Scenario(status=build_status(directory), drift=tuple(drift_rows))


def render_report():
    scenario = run_scenario()
    return render_dashboard(scenario.status, scenario.drift)


def build_report(output=DEFAULT_OUTPUT):
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(), encoding="utf-8")
    return path


def main():
    path = build_report()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
