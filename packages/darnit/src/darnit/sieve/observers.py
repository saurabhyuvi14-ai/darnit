"""Step observers: a supported way to watch each verification step.

The orchestrator reports every step it executes for a control: the handler's
own outcome, the step's effective set (feature 041), and whether the step
concluded the control. Tools that measure checks, such as the adversarial
fixture corpus (framework-design section 5.5), read these events instead of
patching orchestrator internals, so they keep working when the orchestrator
changes.

Observing never changes a result. An observer only receives events; it has no
way to alter the step, its evidence, or the control's verdict. An observer
that raises is not silenced: the exception propagates, so a broken
measurement fails loudly instead of reporting nothing.

Observers are registered for the current context with :func:`observe_steps`
and are not shared across threads or other contexts::

    from darnit.sieve.observers import observe_steps

    events = []
    with observe_steps(events.append):
        run_sieve_audit(...)
"""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass(frozen=True)
class StepEvent:
    """One executed verification step of one control.

    Attributes:
        control_id: The control the step belongs to.
        step_index: The step's position in the control's handler invocation
            list (the same index a ``promotion`` or a corpus label refers to).
        handler: The step type, e.g. ``"file_exists"``.
        outcome: The handler's own outcome, upper case: ``PASS``, ``FAIL``,
            ``WARN``, ``ERROR`` or ``INCONCLUSIVE``.
        allowed: The step's effective set: the outcomes it may conclude.
        disposition: What the orchestrator did with the result, a
            ``StepDisposition`` value such as ``"conclude_pass"``.
        concluded: Whether this step concluded the control.
    """

    control_id: str
    step_index: int
    handler: str
    outcome: str
    allowed: frozenset[str]
    disposition: str
    concluded: bool


StepObserver = Callable[[StepEvent], None]

_observers: contextvars.ContextVar[tuple[StepObserver, ...]] = contextvars.ContextVar(
    "darnit_step_observers", default=()
)


@contextmanager
def observe_steps(observer: StepObserver) -> Iterator[None]:
    """Call ``observer`` with a :class:`StepEvent` for every step executed in this block.

    Blocks nest: every active observer receives every event, and each block
    removes only its own observer when it exits, even on an exception.
    """
    token = _observers.set((*_observers.get(), observer))
    try:
        yield
    finally:
        _observers.reset(token)


def has_observers() -> bool:
    """Whether any observer is active, so callers can skip building events."""
    return bool(_observers.get())


def notify(event: StepEvent) -> None:
    """Deliver ``event`` to every active observer, in registration order."""
    for observer in _observers.get():
        observer(event)


__all__ = ["StepEvent", "StepObserver", "has_observers", "notify", "observe_steps"]
