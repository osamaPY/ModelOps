"""Drift-triggered retraining workflow."""

from dataclasses import dataclass

from .drift import DriftCheck, check_drift
from .registry import PromotionError


@dataclass(frozen=True)
class RetrainResult:
    """Outcome of one drift-triggered retraining attempt.

    ``version`` is None when no drift was detected. When a candidate was
    registered but rejected by a gate, ``version`` is its number, ``promoted``
    is False and ``failures`` lists the gate messages.
    """

    drift: DriftCheck
    version: int | None
    promoted: bool
    failures: tuple[str, ...]


def retrain_if_drifted(
    registry,
    name,
    reference,
    current,
    trainer,
    gates=(),
    psi_threshold=0.2,
    alpha=0.05,
):
    """Retrain and promote only when drift is detected.

    ``trainer()`` is called with no arguments and returns ``(metrics, artifact)``
    where ``artifact`` may be None. The candidate is registered and passed
    through ``registry.promote(name, version, gates)``.
    """
    if not callable(trainer):
        raise ValueError("trainer must be callable")
    drift = check_drift(reference, current, psi_threshold=psi_threshold, alpha=alpha)
    if not drift.drifted:
        return RetrainResult(drift=drift, version=None, promoted=False, failures=())
    metrics, artifact = trainer()
    candidate = registry.register(name, metrics, artifact=artifact)
    try:
        registry.promote(name, candidate.version, gates)
    except PromotionError as exc:
        return RetrainResult(
            drift=drift,
            version=candidate.version,
            promoted=False,
            failures=exc.failures,
        )
    return RetrainResult(
        drift=drift, version=candidate.version, promoted=True, failures=()
    )
