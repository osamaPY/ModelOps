"""File-backed model registry with promotion gates and rollback."""

import json
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_name(name):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("model name must be a non-empty string")
    return name


def _validate_version(version):
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("version must be a positive integer")
    return version


def _validate_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{label} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _validate_metrics(metrics, label="metrics"):
    if not isinstance(metrics, Mapping) or not metrics:
        raise ValueError(f"{label} must be a non-empty mapping")
    clean = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{label} keys must be non-empty strings")
        clean[key] = _validate_number(value, f"{label}[{key!r}]")
    return clean


def _validate_artifact(artifact):
    if artifact is not None and (not isinstance(artifact, str) or not artifact.strip()):
        raise ValueError("artifact must be a non-empty string or None")
    return artifact


def _known_version(value, numbers):
    return not isinstance(value, bool) and isinstance(value, int) and value in numbers


@dataclass(frozen=True)
class MinMetric:
    """Promotion gate: candidate metric must be at least ``floor``."""

    metric: str
    floor: float

    def __post_init__(self):
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ValueError("metric must be a non-empty string")
        object.__setattr__(self, "floor", _validate_number(self.floor, "floor"))

    def failure(self, metrics, active):
        if self.metric not in metrics:
            return f"metric {self.metric} is missing"
        if metrics[self.metric] < self.floor:
            return f"{self.metric} {metrics[self.metric]:g} is below floor {self.floor:g}"
        return None


@dataclass(frozen=True)
class MaxRegression:
    """Promotion gate: candidate may trail the active model by at most ``tolerance``."""

    metric: str
    tolerance: float

    def __post_init__(self):
        if not isinstance(self.metric, str) or not self.metric.strip():
            raise ValueError("metric must be a non-empty string")
        tolerance = _validate_number(self.tolerance, "tolerance")
        if tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        object.__setattr__(self, "tolerance", tolerance)

    def failure(self, metrics, active):
        if self.metric not in metrics:
            return f"metric {self.metric} is missing"
        if active is None or self.metric not in active:
            return None
        drop = active[self.metric] - metrics[self.metric]
        # subtraction can overshoot an exact tolerance boundary
        if drop > self.tolerance and not math.isclose(
            drop, self.tolerance, rel_tol=1e-12, abs_tol=0.0
        ):
            return (
                f"{self.metric} {metrics[self.metric]:g} regressed from "
                f"{active[self.metric]:g} by more than {self.tolerance:g}"
            )
        return None


@dataclass(frozen=True)
class ModelVersion:
    version: int
    metrics: dict
    artifact: str | None
    created_at: str


@dataclass(frozen=True)
class Event:
    """One promotion or rollback: ``version`` became active, ``previous`` was active before."""

    event: str
    version: int
    previous: int | None
    at: str


class PromotionError(RuntimeError):
    """Raised when a version fails one or more promotion gates."""

    def __init__(self, name, version, failures):
        self.name = name
        self.version = version
        self.failures = tuple(failures)
        super().__init__(
            f"cannot promote {name} version {version}: " + "; ".join(self.failures)
        )


def _as_version(record):
    return ModelVersion(
        version=record["version"],
        metrics=dict(record["metrics"]),
        artifact=record["artifact"],
        created_at=record["created_at"],
    )


def _validate_state(data, path):
    def fail(message):
        raise ValueError(f"invalid registry file {path}: {message}")

    if (
        not isinstance(data, dict)
        or "models" not in data
        or not isinstance(data["models"], dict)
    ):
        fail("expected an object with a models mapping")
    for name, model in data["models"].items():
        if not isinstance(name, str) or not name.strip():
            fail("model names must be non-empty strings")
        if not isinstance(model, dict):
            fail(f"model {name!r} must be an object")
        if not {"versions", "active", "previous", "history"} <= set(model):
            fail(f"model {name!r} is missing required fields")
        versions = model.get("versions")
        if not isinstance(versions, list) or not versions:
            fail(f"model {name!r} must have a non-empty versions list")
        numbers = set()
        for record in versions:
            if not isinstance(record, dict) or not {
                "version",
                "metrics",
                "artifact",
                "created_at",
            } <= set(record):
                fail(f"model {name!r} has an invalid version record")
            number = record.get("version")
            if isinstance(number, bool) or not isinstance(number, int) or number < 1:
                fail(f"model {name!r} has an invalid version number")
            if number in numbers:
                fail(f"model {name!r} has duplicate version {number}")
            numbers.add(number)
            try:
                record["metrics"] = _validate_metrics(record.get("metrics"))
            except ValueError as exc:
                fail(f"model {name!r} version {number}: {exc}")
            try:
                _validate_artifact(record.get("artifact"))
            except ValueError as exc:
                fail(f"model {name!r} version {number}: {exc}")
            created_at = record.get("created_at")
            if not isinstance(created_at, str) or not created_at.strip():
                fail(f"model {name!r} version {number} has an invalid created_at")

        active = model.get("active")
        previous = model.get("previous")
        for label, value in (("active", active), ("previous", previous)):
            if value is not None and not _known_version(value, numbers):
                fail(f"model {name!r} has an invalid {label} version")
        if active is None and previous is not None:
            fail(f"model {name!r} has a previous version without an active version")
        history = model.get("history")
        if not isinstance(history, list):
            fail(f"model {name!r} must have a history list")
        for event in history:
            if not isinstance(event, dict) or event.get("event") not in ("promote", "rollback"):
                fail(f"model {name!r} has an invalid history event")
            if not _known_version(event.get("version"), numbers):
                fail(f"model {name!r} has an invalid history event version")
            event_previous = event.get("previous")
            if event_previous is not None and not _known_version(event_previous, numbers):
                fail(f"model {name!r} has an invalid history event previous version")
            at = event.get("at")
            if not isinstance(at, str) or not at.strip():
                fail(f"model {name!r} has a history event without a timestamp")
    return data


class Registry:
    """Model versions, the active version, and promotion history in one JSON file.

    Mutating calls read and write ``registry.json`` inside ``directory``. Writes
    replace the file atomically. There is no locking, so use one writer at a
    time.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.path = self.directory / "registry.json"

    def _load(self):
        if not self.path.exists():
            return {"models": {}}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid registry file {self.path}: {exc}") from exc
        return _validate_state(data, self.path)

    def _save(self, state):
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(state, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            dir=self.directory, prefix=".registry-", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, self.path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def _model(self, state, name):
        name = _validate_name(name)
        if name not in state["models"]:
            raise KeyError(f"unknown model {name!r}")
        return name, state["models"][name]

    def _record(self, model, version):
        version = _validate_version(version)
        for record in model["versions"]:
            if record["version"] == version:
                return record
        raise KeyError(f"unknown version {version}")

    def register(self, name, metrics, artifact=None):
        name = _validate_name(name)
        clean_metrics = _validate_metrics(metrics)
        artifact = _validate_artifact(artifact)
        state = self._load()
        model = state["models"].setdefault(
            name, {"versions": [], "active": None, "previous": None, "history": []}
        )
        version = max((r["version"] for r in model["versions"]), default=0) + 1
        record = {
            "version": version,
            "metrics": clean_metrics,
            "artifact": artifact,
            "created_at": _now(),
        }
        model["versions"].append(record)
        self._save(state)
        return _as_version(record)

    def versions(self, name):
        state = self._load()
        _, model = self._model(state, name)
        return [_as_version(record) for record in model["versions"]]

    def names(self):
        state = self._load()
        return sorted(state["models"])

    def get(self, name, version):
        state = self._load()
        _, model = self._model(state, name)
        return _as_version(self._record(model, version))

    def active(self, name):
        state = self._load()
        _, model = self._model(state, name)
        if model["active"] is None:
            return None
        return _as_version(self._record(model, model["active"]))

    def previous(self, name):
        state = self._load()
        _, model = self._model(state, name)
        if model["previous"] is None:
            return None
        return _as_version(self._record(model, model["previous"]))

    def history(self, name):
        state = self._load()
        _, model = self._model(state, name)
        return [
            Event(
                event=entry["event"],
                version=entry["version"],
                previous=entry["previous"],
                at=entry["at"],
            )
            for entry in model["history"]
        ]

    def promote(self, name, version, gates=()):
        state = self._load()
        name, model = self._model(state, name)
        candidate = self._record(model, version)
        if model["active"] == candidate["version"]:
            raise ValueError(
                f"version {candidate['version']} is already active for {name!r}"
            )
        gate_list = list(gates)
        for gate in gate_list:
            if not callable(getattr(gate, "failure", None)):
                raise TypeError("gates must provide failure(metrics, active)")
        active_record = None if model["active"] is None else self._record(model, model["active"])
        active_metrics = None if active_record is None else active_record["metrics"]
        failures = []
        for gate in gate_list:
            message = gate.failure(candidate["metrics"], active_metrics)
            if message is not None:
                failures.append(message)
        if failures:
            raise PromotionError(name, candidate["version"], failures)
        previous = model["active"]
        model["active"] = candidate["version"]
        model["previous"] = previous
        model["history"].append(
            {
                "event": "promote",
                "version": candidate["version"],
                "previous": previous,
                "at": _now(),
            }
        )
        self._save(state)
        return _as_version(candidate)

    def rollback(self, name):
        state = self._load()
        name, model = self._model(state, name)
        previous = model["previous"]
        if previous is None:
            raise ValueError(f"model {name!r} has no previous active version")
        current = model["active"]
        record = self._record(model, previous)
        model["active"] = previous
        model["previous"] = None
        model["history"].append(
            {
                "event": "rollback",
                "version": previous,
                "previous": current,
                "at": _now(),
            }
        )
        self._save(state)
        return _as_version(record)
