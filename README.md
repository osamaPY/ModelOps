# ModelOps

Small Python model registry with versions, promotion gates and rollback. The
whole registry is one JSON file inside a directory you choose, so you can read
it, diff it and back it up without a database or a server.

## What it does

- `Registry(directory).register(name, metrics, artifact=None)` stores a new
  version of a model. Versions start at 1 and increase per model name. Metrics
  are stored as floats, `artifact` is an optional string path, and the record
  gets a UTC timestamp.
- `promote(name, version, gates=())` runs each gate on the candidate metrics
  and the active model's metrics. If every gate passes, the version becomes
  active and the previous active version is kept as the rollback target.
  Otherwise `PromotionError` lists all failed gates and the registry is left
  unchanged.
- `rollback(name)` makes the previous active version active again and clears
  the previous slot.
- `active(name)`, `versions(name)`, `get(name, version)` and `history(name)`
  read the state. History records each promotion and rollback.

Gates:

- `MinMetric(metric, floor)` requires the candidate's metric to be at least
  `floor`. A missing metric fails the gate.
- `MaxRegression(metric, tolerance)` allows the candidate's metric to trail the
  active model's metric by at most `tolerance`. A drop equal to the tolerance
  passes. The gate passes when no version is active or the active model does
  not have that metric, and fails when the candidate does not have the metric.

## Install

Requires Python 3.10+ and has no runtime dependencies.

Install the tagged release from GitHub:

```powershell
pip install "modelops @ git+https://github.com/osamaPY/ModelOps.git@v0.1.0"
```

For development:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python examples/demo.py
```

## Example

```python
from modelops import MaxRegression, MinMetric, PromotionError, Registry

registry = Registry("models")
v1 = registry.register("churn", {"accuracy": 0.82}, artifact="models/churn-v1.pkl")
registry.promote("churn", v1.version, [MinMetric("accuracy", 0.80)])

v2 = registry.register("churn", {"accuracy": 0.84})
gates = [MinMetric("accuracy", 0.80), MaxRegression("accuracy", 0.02)]
try:
    registry.promote("churn", v2.version, gates)
except PromotionError as exc:
    print(exc.failures)
else:
    print("active", registry.active("churn").version)  # active 2

print("rolled back to", registry.rollback("churn").version)  # rolled back to 1
```

`examples/demo.py` trains a one-feature threshold classifier on seeded
synthetic data: v1 on 60 noisy samples, v2 on 400 cleaner samples and v3 on 400
samples with mostly flipped labels. It scores all three on the same 500-point
test set, registers them, runs the gates and rolls back from the active v2 to
v1. The registry and artifacts live in a temporary directory.

```text
registered churn v1: accuracy 0.872, f1 0.8661
promoted churn v1
registered churn v2: accuracy 0.878, f1 0.8737
promoted churn v2
registered churn v3: accuracy 0.508, f1 0.663
promotion rejected: accuracy 0.508 is below floor 0.8; accuracy 0.508 regressed from 0.878 by more than 0.02; f1 0.663 regressed from 0.8737 by more than 0.02
active before rollback: v2
rolled back to v1
```

## Rules

- State lives in `<directory>/registry.json`. Writes go to a temporary file in
  the same directory and replace the registry file atomically. There is no
  locking, so use one writer at a time.
- Metrics must be a non-empty mapping from non-empty string names to finite
  numbers. Booleans are rejected.
- Promoting the version that is already active raises `ValueError`. Promoting
  any other existing version works, including an older one, and sets the
  previous active version as the rollback target.
- `rollback` needs a previous active version. After a rollback that slot is
  empty until the next promotion.
- A history event has `event` (`promote` or `rollback`), `version` (the version
  that became active) and `previous` (the version that was active before, or
  `None`).
- Failed promotions raise `PromotionError` with `.name`, `.version` and
  `.failures`. They do not change the active version or history.
- Loading a registry file that is not valid JSON or has an unexpected shape
  raises `ValueError`.

## Tests

```powershell
pytest
```

The suite covers version numbering per model, validation of names, metrics,
artifacts and gates, gate boundaries, failure collection and unchanged state on
rejection, promotion and rollback history, persistence across `Registry`
instances, atomic saves leaving no temp files, and errors for corrupt JSON or
invalid registry files.

## Limitations

- One JSON file, no locking and no concurrent-writer protection. It fits a
  single process and a small number of versions, not a shared model store.
- `artifact` is only a stored path label. The registry does not copy, load or
  validate model files.
- No drift detection, retraining workflow, HTTP API or dashboard yet.
- History only records promotions and rollbacks, not registrations or rejected
  promotions.
