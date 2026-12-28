import pytest

from modelops import (
    MaxRegression,
    MinMetric,
    Registry,
    RetrainResult,
    check_drift,
    retrain_if_drifted,
)

REFERENCE = [i / 100 for i in range(100)]
SHIFTED = [x + 0.25 for x in REFERENCE]


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "store")


class Trainer:
    def __init__(self, metrics=None, artifact="models/candidate.json"):
        self.metrics = {"accuracy": 0.9} if metrics is None else metrics
        self.artifact = artifact
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.metrics, self.artifact


def test_no_drift_skips_trainer_and_registration(registry):
    trainer = Trainer()
    result = retrain_if_drifted(registry, "churn", REFERENCE, REFERENCE, trainer)
    assert isinstance(result, RetrainResult)
    assert result.drift == check_drift(REFERENCE, REFERENCE)
    assert result.version is None
    assert result.promoted is False
    assert result.failures == ()
    assert trainer.calls == 0
    with pytest.raises(KeyError):
        registry.versions("churn")


def test_detected_drift_registers_and_promotes(registry):
    trainer = Trainer({"accuracy": 0.91}, "models/v1.json")
    result = retrain_if_drifted(registry, "churn", REFERENCE, SHIFTED, trainer)
    assert result.drift.drifted is True
    assert result.version == 1
    assert result.promoted is True
    assert result.failures == ()
    assert trainer.calls == 1
    active = registry.active("churn")
    assert active.version == 1
    assert active.metrics == {"accuracy": 0.91}
    assert active.artifact == "models/v1.json"


def test_trainer_artifact_may_be_none(registry):
    result = retrain_if_drifted(
        registry, "churn", REFERENCE, SHIFTED, Trainer(artifact=None)
    )
    assert result.promoted is True
    assert registry.active("churn").artifact is None


def test_gate_failure_keeps_active_version(registry):
    registry.register("churn", {"accuracy": 0.9})
    registry.promote("churn", 1)
    trainer = Trainer({"accuracy": 0.5})
    result = retrain_if_drifted(
        registry,
        "churn",
        REFERENCE,
        SHIFTED,
        trainer,
        gates=[MinMetric("accuracy", 0.8)],
    )
    assert result.version == 2
    assert result.promoted is False
    assert result.failures == ("accuracy 0.5 is below floor 0.8",)
    assert registry.active("churn").version == 1
    assert [v.version for v in registry.versions("churn")] == [1, 2]


def test_promotes_over_active_when_gates_pass(registry):
    registry.register("churn", {"accuracy": 0.88})
    registry.promote("churn", 1)
    result = retrain_if_drifted(
        registry,
        "churn",
        REFERENCE,
        SHIFTED,
        Trainer({"accuracy": 0.87}),
        gates=[MinMetric("accuracy", 0.8), MaxRegression("accuracy", 0.02)],
    )
    assert result.version == 2
    assert result.promoted is True
    assert registry.active("churn").version == 2
    assert registry.history("churn")[-1].event == "promote"


def test_custom_thresholds_control_retraining(registry):
    trainer = Trainer()
    skipped = retrain_if_drifted(
        registry,
        "churn",
        REFERENCE,
        SHIFTED,
        trainer,
        psi_threshold=100,
        alpha=1e-6,
    )
    assert skipped.version is None
    assert trainer.calls == 0
    ks_only = retrain_if_drifted(
        registry, "churn", REFERENCE, SHIFTED, trainer, psi_threshold=100, alpha=0.05
    )
    assert ks_only.version == 1
    assert trainer.calls == 1


def test_retrain_result_is_frozen(registry):
    result = retrain_if_drifted(registry, "churn", REFERENCE, REFERENCE, Trainer())
    with pytest.raises(AttributeError):
        result.version = 2


def test_trainer_must_be_callable(registry):
    with pytest.raises(ValueError):
        retrain_if_drifted(registry, "churn", REFERENCE, REFERENCE, None)


def test_bad_samples_fail_before_trainer_runs(registry):
    trainer = Trainer()
    with pytest.raises(ValueError):
        retrain_if_drifted(registry, "churn", [], REFERENCE, trainer)
    assert trainer.calls == 0


def test_bad_threshold_fails_before_trainer_runs(registry):
    trainer = Trainer()
    with pytest.raises(ValueError):
        retrain_if_drifted(registry, "churn", REFERENCE, REFERENCE, trainer, alpha=1.0)
    assert trainer.calls == 0
