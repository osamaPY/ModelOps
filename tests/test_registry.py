import json
import math
from datetime import datetime

import pytest

from modelops import (
    Event,
    MaxRegression,
    MinMetric,
    ModelVersion,
    PromotionError,
    Registry,
)


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "store")


def write_state(registry, state):
    registry.directory.mkdir(parents=True, exist_ok=True)
    registry.path.write_text(json.dumps(state), encoding="utf-8")


def version_record(number=1, metrics=None, artifact=None):
    return {
        "version": number,
        "metrics": {"accuracy": 0.8} if metrics is None else metrics,
        "artifact": artifact,
        "created_at": "2026-01-01T00:00:00+00:00",
    }


def model_state(**overrides):
    record = {
        "versions": [version_record()],
        "active": None,
        "previous": None,
        "history": [],
    }
    record.update(overrides)
    return {"models": {"churn": record}}


def test_register_assigns_increasing_versions(registry):
    first = registry.register("churn", {"accuracy": 0.8})
    second = registry.register("churn", {"accuracy": 0.85})
    assert isinstance(first, ModelVersion)
    assert first.version == 1
    assert second.version == 2
    assert [v.version for v in registry.versions("churn")] == [1, 2]


def test_register_keeps_versions_per_model(registry):
    registry.register("churn", {"accuracy": 0.8})
    other = registry.register("fraud", {"accuracy": 0.7})
    assert other.version == 1


def test_register_converts_metrics_to_floats_and_copies_input(registry):
    metrics = {"accuracy": 1}
    record = registry.register("churn", metrics)
    metrics["accuracy"] = 0.1
    assert record.metrics == {"accuracy": 1.0}
    assert registry.get("churn", 1).metrics == {"accuracy": 1.0}


def test_register_stores_artifact_and_timestamp(registry):
    record = registry.register("churn", {"accuracy": 0.8}, artifact="models/churn.pkl")
    assert record.artifact == "models/churn.pkl"
    parsed = datetime.fromisoformat(record.created_at)
    assert parsed.utcoffset().total_seconds() == 0
    assert registry.get("churn", 1).artifact == "models/churn.pkl"


def test_register_creates_directory_and_json_file(registry):
    assert not registry.directory.exists()
    registry.register("churn", {"accuracy": 0.8})
    data = json.loads(registry.path.read_text(encoding="utf-8"))
    assert data["models"]["churn"]["versions"][0]["metrics"] == {"accuracy": 0.8}
    assert sorted(p.name for p in registry.directory.iterdir()) == ["registry.json"]


def test_returned_metrics_do_not_change_stored_state(registry):
    registry.register("churn", {"accuracy": 0.8})
    record = registry.get("churn", 1)
    record.metrics["accuracy"] = 0.1
    assert registry.get("churn", 1).metrics == {"accuracy": 0.8}


@pytest.mark.parametrize("name", ["", "   ", None, 5])
def test_register_rejects_bad_names(registry, name):
    with pytest.raises(ValueError):
        registry.register(name, {"accuracy": 0.8})


@pytest.mark.parametrize(
    "metrics",
    [
        {},
        [],
        {"": 1.0},
        {3: 1.0},
        {"accuracy": "high"},
        {"accuracy": True},
        {"accuracy": math.nan},
        {"accuracy": math.inf},
        {"accuracy": -math.inf},
        {"accuracy": 10**400},
    ],
)
def test_register_rejects_bad_metrics(registry, metrics):
    with pytest.raises(ValueError):
        registry.register("churn", metrics)


@pytest.mark.parametrize("artifact", ["", "  ", 7])
def test_register_rejects_bad_artifact(registry, artifact):
    with pytest.raises(ValueError):
        registry.register("churn", {"accuracy": 0.8}, artifact=artifact)


def test_unknown_model_raises_key_error(registry):
    with pytest.raises(KeyError):
        registry.versions("missing")
    with pytest.raises(KeyError):
        registry.get("missing", 1)
    with pytest.raises(KeyError):
        registry.active("missing")
    with pytest.raises(KeyError):
        registry.history("missing")
    with pytest.raises(KeyError):
        registry.promote("missing", 1)
    with pytest.raises(KeyError):
        registry.rollback("missing")


def test_unknown_version_raises_key_error(registry):
    registry.register("churn", {"accuracy": 0.8})
    with pytest.raises(KeyError):
        registry.get("churn", 9)
    with pytest.raises(KeyError):
        registry.promote("churn", 9)


@pytest.mark.parametrize("version", [0, -1, True, "1", 1.0])
def test_get_and_promote_reject_bad_version_types(registry, version):
    registry.register("churn", {"accuracy": 0.8})
    with pytest.raises(ValueError):
        registry.get("churn", version)
    with pytest.raises(ValueError):
        registry.promote("churn", version)


def test_active_is_none_before_promotion(registry):
    registry.register("churn", {"accuracy": 0.8})
    assert registry.active("churn") is None
    assert registry.history("churn") == []


def test_promote_sets_active_and_previous(registry):
    registry.register("churn", {"accuracy": 0.8})
    registry.register("churn", {"accuracy": 0.85})
    first = registry.promote("churn", 1)
    assert first.version == 1
    second = registry.promote("churn", 2)
    assert second.version == 2
    assert registry.active("churn").version == 2
    events = registry.history("churn")
    assert [(e.event, e.version, e.previous) for e in events] == [
        ("promote", 1, None),
        ("promote", 2, 1),
    ]


def test_promote_without_gates_passes(registry):
    registry.register("churn", {"accuracy": 0.8})
    assert registry.promote("churn", 1).version == 1


def test_promote_rejects_metric_below_floor(registry):
    registry.register("churn", {"accuracy": 0.79})
    with pytest.raises(PromotionError) as info:
        registry.promote("churn", 1, [MinMetric("accuracy", 0.8)])
    error = info.value
    assert error.name == "churn"
    assert error.version == 1
    assert len(error.failures) == 1
    assert "accuracy" in error.failures[0]
    assert "0.79" in error.failures[0]
    assert "0.8" in error.failures[0]
    assert registry.active("churn") is None
    assert registry.history("churn") == []


def test_promote_accepts_metric_at_floor(registry):
    registry.register("churn", {"accuracy": 0.8})
    assert registry.promote("churn", 1, [MinMetric("accuracy", 0.8)]).version == 1


def test_promote_min_metric_fails_when_metric_missing(registry):
    registry.register("churn", {"accuracy": 0.8})
    with pytest.raises(PromotionError) as info:
        registry.promote("churn", 1, [MinMetric("f1", 0.5)])
    assert "f1" in info.value.failures[0]


def test_promote_max_regression_passes_without_active_model(registry):
    registry.register("churn", {"accuracy": 0.1})
    assert registry.promote("churn", 1, [MaxRegression("accuracy", 0.0)]).version == 1


def test_promote_max_regression_skips_missing_active_metric(registry):
    registry.register("churn", {"accuracy": 0.8})
    registry.promote("churn", 1)
    registry.register("churn", {"accuracy": 0.7, "f1": 0.6})
    assert registry.promote("churn", 2, [MaxRegression("f1", 0.0)]).version == 2


def test_promote_max_regression_within_tolerance_passes(registry):
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 1)
    registry.register("churn", {"accuracy": 0.88})
    assert registry.promote("churn", 2, [MaxRegression("accuracy", 0.02)]).version == 2


def test_promote_max_regression_beyond_tolerance_fails(registry):
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 1)
    registry.register("churn", {"accuracy": 0.85})
    with pytest.raises(PromotionError) as info:
        registry.promote("churn", 2, [MaxRegression("accuracy", 0.02)])
    assert "accuracy" in info.value.failures[0]
    assert registry.active("churn").version == 1


def test_promote_max_regression_fails_when_candidate_metric_missing(registry):
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 1)
    registry.register("churn", {"loss": 0.1})
    with pytest.raises(PromotionError) as info:
        registry.promote("churn", 2, [MaxRegression("accuracy", 0.5)])
    assert "accuracy" in info.value.failures[0]


def test_promote_collects_failures_in_gate_order(registry):
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 1)
    registry.register("churn", {"accuracy": 0.5})
    gates = [
        MinMetric("accuracy", 0.8),
        MaxRegression("accuracy", 0.1),
        MinMetric("f1", 0.5),
    ]
    with pytest.raises(PromotionError) as info:
        registry.promote("churn", 2, gates)
    failures = info.value.failures
    assert len(failures) == 3
    assert "below floor" in failures[0]
    assert "regressed" in failures[1]
    assert "f1" in failures[2]


def test_failed_promotion_leaves_active_and_history_unchanged(registry):
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 1)
    registry.register("churn", {"accuracy": 0.5})
    with pytest.raises(PromotionError):
        registry.promote("churn", 2, [MinMetric("accuracy", 0.8)])
    assert registry.active("churn").version == 1
    assert len(registry.history("churn")) == 1


def test_promote_rejects_already_active_version(registry):
    registry.register("churn", {"accuracy": 0.8})
    registry.promote("churn", 1)
    with pytest.raises(ValueError):
        registry.promote("churn", 1)


def test_promote_older_version_sets_it_as_previous(registry):
    for accuracy in (0.8, 0.9, 0.95):
        registry.register("churn", {"accuracy": accuracy})
    registry.promote("churn", 1)
    registry.promote("churn", 3)
    registry.promote("churn", 2)
    assert registry.active("churn").version == 2
    assert registry.rollback("churn").version == 3


def test_promote_rejects_objects_without_failure_method(registry):
    registry.register("churn", {"accuracy": 0.8})
    with pytest.raises(TypeError):
        registry.promote("churn", 1, [object()])
    assert registry.active("churn") is None


def test_rollback_restores_previous_version(registry):
    registry.register("churn", {"accuracy": 0.8})
    registry.register("churn", {"accuracy": 0.7})
    registry.promote("churn", 1)
    registry.promote("churn", 2)
    restored = registry.rollback("churn")
    assert restored.version == 1
    assert registry.active("churn").version == 1
    events = registry.history("churn")
    assert isinstance(events[-1], Event)
    assert (events[-1].event, events[-1].version, events[-1].previous) == (
        "rollback",
        1,
        2,
    )


def test_rollback_twice_raises_value_error(registry):
    registry.register("churn", {"accuracy": 0.8})
    registry.register("churn", {"accuracy": 0.7})
    registry.promote("churn", 1)
    registry.promote("churn", 2)
    registry.rollback("churn")
    with pytest.raises(ValueError):
        registry.rollback("churn")


def test_rollback_without_previous_raises_value_error(registry):
    registry.register("churn", {"accuracy": 0.8})
    registry.promote("churn", 1)
    with pytest.raises(ValueError):
        registry.rollback("churn")


def test_state_survives_new_registry_instance(tmp_path):
    directory = tmp_path / "store"
    first = Registry(directory)
    first.register("churn", {"accuracy": 0.8})
    first.register("churn", {"accuracy": 0.7})
    first.promote("churn", 1)
    first.promote("churn", 2)
    second = Registry(directory)
    assert second.active("churn").version == 2
    assert second.rollback("churn").version == 1
    assert [v.version for v in second.versions("churn")] == [1, 2]


@pytest.mark.parametrize(
    "build_gate",
    [
        lambda: MinMetric("", 0.5),
        lambda: MinMetric(3, 0.5),
        lambda: MinMetric("accuracy", "0.5"),
        lambda: MinMetric("accuracy", True),
        lambda: MinMetric("accuracy", math.nan),
        lambda: MinMetric("accuracy", math.inf),
        lambda: MinMetric("accuracy", 10**400),
        lambda: MaxRegression("", 0.1),
        lambda: MaxRegression("accuracy", -0.1),
        lambda: MaxRegression("accuracy", "0.1"),
        lambda: MaxRegression("accuracy", False),
        lambda: MaxRegression("accuracy", math.nan),
        lambda: MaxRegression("accuracy", math.inf),
        lambda: MaxRegression("accuracy", 10**400),
    ],
)
def test_gate_validation(build_gate):
    with pytest.raises(ValueError):
        build_gate()


def test_corrupt_json_raises_value_error(registry):
    registry.directory.mkdir(parents=True)
    registry.path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid registry file"):
        registry.versions("churn")


@pytest.mark.parametrize(
    "state",
    [
        {},
        {"models": []},
        {"models": {"churn": "bad"}},
        {"models": {"": model_state()["models"]["churn"]}},
        {"models": {"churn": {"versions": [], "active": None, "previous": None, "history": []}}},
        model_state(versions=[version_record(1), version_record(1)]),
        {
            "models": {
                "churn": {
                    "versions": [
                        {"version": 1, "metrics": {"accuracy": 0.8}, "created_at": "x"}
                    ],
                    "active": None,
                    "previous": None,
                    "history": [],
                }
            }
        },
        {"models": {"churn": {"versions": [version_record()], "previous": None, "history": []}}},
        {"models": {"churn": {"versions": [version_record()], "active": None, "history": []}}},
        {"models": {"churn": {"versions": [version_record()], "active": None, "previous": None}}},
        model_state(versions=[version_record(0)]),
        model_state(versions=[version_record(1, metrics={})]),
        model_state(versions=[version_record(1, metrics={"accuracy": 10**400})]),
        model_state(versions=[version_record(1, artifact="")]),
        model_state(versions=[{**version_record(), "created_at": ""}]),
        model_state(active=2),
        model_state(active=1, previous=2),
        model_state(previous=1),
        model_state(history="no"),
        model_state(history=[{"event": "delete", "version": 1, "previous": None, "at": "x"}]),
        model_state(history=[{"event": "promote", "version": 2, "previous": None, "at": "x"}]),
        model_state(history=[{"event": "promote", "version": 1, "previous": 2, "at": "x"}]),
        model_state(history=[{"event": "promote", "version": 1, "previous": None, "at": ""}]),
    ],
)
def test_invalid_state_raises_value_error(registry, state):
    write_state(registry, state)
    with pytest.raises(ValueError, match="invalid registry file"):
        registry.versions("churn")


def test_empty_models_state_is_valid(registry):
    write_state(registry, {"models": {}})
    assert registry.register("churn", {"accuracy": 0.8}).version == 1


def test_names_lists_models_sorted(registry):
    assert registry.names() == []
    registry.register("zebra", {"accuracy": 0.8})
    registry.register("alpha", {"accuracy": 0.8})
    assert registry.names() == ["alpha", "zebra"]


def test_previous_tracks_rollback_target(registry):
    registry.register("churn", {"accuracy": 0.8})
    registry.register("churn", {"accuracy": 0.9})
    assert registry.previous("churn") is None
    registry.promote("churn", 1)
    assert registry.previous("churn") is None
    registry.promote("churn", 2)
    assert registry.previous("churn").version == 1
    registry.rollback("churn")
    assert registry.previous("churn") is None
    with pytest.raises(KeyError):
        registry.previous("missing")
