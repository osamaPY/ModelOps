# ModelOps

Live dashboard: <https://osamapy.github.io/ModelOps/>

Small Python model registry with versions, promotion gates, rollback, feature
drift checks and drift-triggered retraining. The whole registry is one JSON
file inside a directory you choose, so you can read it, diff it and back it up
without a database or a server.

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
- `active(name)`, `previous(name)`, `versions(name)`, `get(name, version)`,
  `names()` and `history(name)` read the state. History records each promotion
  and rollback.
- `population_stability_index(expected, actual, bins=10, eps=1e-6)` compares
  two samples over bins cut at interior quantiles of `expected`.
- `ks_2samp(reference, current)` returns `KSResult(statistic, p_value)` for the
  two-sample Kolmogorov-Smirnov test.
- `check_drift(reference, current, psi_threshold=0.2, alpha=0.05)` runs both
  checks on the same samples and returns `DriftCheck(psi, ks, p_value, drifted)`.
  It flags drift when PSI exceeds `psi_threshold` or the KS p-value is below
  `alpha`.
- `retrain_if_drifted(registry, name, reference, current, trainer, gates=(), ...)`
  checks drift first. If drift is detected it calls `trainer()` (which returns
  `(metrics, artifact)`), registers the candidate and promotes it through the
  gates. It returns `RetrainResult(drift, version, promoted, failures)`;
  `version` is `None` when nothing was retrained.
- `build_status(directory)` and `render_dashboard(status, drift_summaries=())`
  turn a registry directory into JSON-serializable status data and a plain HTML
  page. `python -m modelops.monitor --registry <dir>` serves that page at `/`
  the status at `/status.json`, and Prometheus text metrics at `/metrics`.
- `render_metrics(status)` formats that status as Prometheus text metrics:
  `modelops_model_versions` (gauge), `modelops_model_active_version` (gauge,
  omitted for models without an active version), and `modelops_events_total`
  (counter per event type).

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
pip install "modelops @ git+https://github.com/osamaPY/ModelOps.git@v0.5.1"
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
v1. It then simulates a drift incident: the active v1 model drops to 68%
accuracy on test features shifted by 0.25, the unchanged batch is skipped, and
the shifted batch triggers retraining on fresh data, which registers v4 and
promotes it. The registry and artifacts live in a temporary directory.

```text
registered churn v1: accuracy 0.872, f1 0.8661
promoted churn v1
registered churn v2: accuracy 0.878, f1 0.8737
promoted churn v2
registered churn v3: accuracy 0.508, f1 0.663
promotion rejected: accuracy 0.508 is below floor 0.8; accuracy 0.508 regressed from 0.878 by more than 0.02; f1 0.663 regressed from 0.8737 by more than 0.02
active before rollback: v2
rolled back to v1
active v1 accuracy on shifted batch: 0.68
batch same distribution: psi 0.0309, ks 0.0695 (p 0.2249), no drift, skipped retraining
batch shifted by 0.25: psi 2.6310, ks 0.2505 (p 9.574e-13), retrained v4, promoted True, active v4
```

## Drift checks

```python
from modelops import check_drift, ks_2samp, population_stability_index

psi = population_stability_index(reference, current)
result = ks_2samp(reference, current)
report = check_drift(reference, current)
print(psi, result.statistic, result.p_value, report.drifted)
```

- PSI bins are left-closed intervals cut at interior quantiles of `expected`
  (linear interpolation), with duplicate edges dropped and open-ended first
  and last bins. Shares are `count / len(sample)`, clipped at `eps` before
  taking logs. A constant `expected` sample is rejected because quantile bins
  are meaningless for it.
- `ks_2samp` uses the maximum distance between the empirical CDFs. Ties are
  handled by comparing both CDFs after all observations of a value. The p-value
  comes from the asymptotic Kolmogorov distribution with the Stephens
  small-sample correction.
- Drift functions accept any iterable of finite numbers, including generators.

## Retraining workflow

```python
result = retrain_if_drifted(registry, "churn", reference, batch, train, gates)
if result.version is None:
    print("no drift")
elif result.promoted:
    print(f"promoted v{result.version}")
else:
    print(result.failures)
```

`train()` takes no arguments and returns `(metrics, artifact)`, where `artifact`
may be `None`. The candidate is registered only when drift is detected. If a
gate rejects it, the active version stays and the gate messages are in
`result.failures`.

## Dashboard and deployment

The static dashboard in `docs/index.html` is built from the same fixed scenario
as the demo (three versions, one gate rejection, one rollback, then two drift
batches where the second one retrains and promotes):

```powershell
python reports/build_report.py
```

Serve a live, read-only view of any registry directory:

```powershell
python -m modelops.monitor --registry models
```

`GET /` returns the HTML dashboard and `GET /status.json` returns the same
status as JSON. The registry is read on every request, so a promotion or
rollback shows up on the next refresh. A corrupt registry file returns HTTP 500
with the error text. `GET /metrics` returns Prometheus text metrics for
scraping:

```text
modelops_model_versions{model="churn"} 2
modelops_model_active_version{model="churn"} 2
modelops_events_total{model="churn",event="promote"} 2
modelops_events_total{model="churn",event="rollback"} 0
```

Metric labels escape backslashes, quotes and newlines, and models are listed
in name order.

The included Dockerfile and `docker-compose.yml` run the same service on port
8000 with the host `./data` directory mounted at `/data`:

```powershell
docker compose up --build
```

Put a registry in `./data` (for example `Registry("./data")`) and open
<http://localhost:8000/>. CI builds the image and checks both endpoints.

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
- Drift samples must be non-empty iterables of finite numbers; booleans and
  non-numbers are rejected. `bins` must be an integer of at least 2, `eps` must
  be in `(0, 1)`, and `expected` must contain at least two distinct values.
- `check_drift` uses the default `bins` and `eps` for PSI. `psi_threshold` must
  be a non-negative finite number and `alpha` must be in `(0, 1)`. It reads each
  sample once, so generators work.
- `trainer` must be callable. When no drift is detected it is not called and
  nothing is registered.

## Tests

```powershell
pytest
```

The suite covers version numbering per model, validation of names, metrics,
artifacts and gates, gate boundaries, failure collection and unchanged state on
rejection, promotion and rollback history, persistence across `Registry`
instances, atomic saves leaving no temp files, errors for corrupt JSON or
invalid registry files, PSI manual formulas and edge cases, and KS statistics on
ties, reference p-values and input validation, plus combined drift checks and the
retraining workflow (skipped on no drift, promotion, gate rejection and threshold
handling), the dashboard renderer and HTTP endpoints, and the static report
scenario, plus the Prometheus metrics output, label escaping and `/metrics`
endpoint.

## Limitations

- One JSON file, no locking and no concurrent-writer protection. It fits a
  single process and a small number of versions, not a shared model store.
- `artifact` is only a stored path label. The registry does not copy, load or
  validate model files.
- Drift checks and retraining are offline functions over batches. Nothing ties
  them to a registered model's reference data automatically. The monitor
  service shows registry state only; the static dashboard also shows the two
  drift checks from the fixed report scenario.
- The monitor service has no authentication. `/metrics` exposes registry state
  only (version counts, active version and event counts), not drift, latency or
  request metrics, and there is no Grafana provisioning. The compose file is a
  local deployment example, not a production setup.
- `ks_2samp` returns an asymptotic p-value with the Stephens correction, not an
  exact small-sample p-value. PSI depends on the binning choice and has no
  built-in drift threshold.
- Flagging drift when either PSI or KS fires raises more false alarms than
  either test alone. The thresholds are plain defaults, not tuned on data.
- The workflow registers and promotes a candidate when gates pass. It does not
  schedule periodic retraining or roll back automatically if live metrics
  degrade; that stays a manual `registry.rollback(name)` call.
- History only records promotions and rollbacks, not registrations or rejected
  promotions.
