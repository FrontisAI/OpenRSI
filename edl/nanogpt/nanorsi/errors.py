"""Delivery/transport problems must never masquerade as technical code repairs."""


class DeliveryError(RuntimeError):
    """Preserve generated artifacts and resume the same delivery, without redesign."""


class CandidateError(ValueError):
    """A concrete code/protocol/runtime defect that may require technical repair."""


class IntentError(RuntimeError):
    """The requested experiment is missing; return to planning without a code repair."""
