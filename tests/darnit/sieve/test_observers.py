"""Step observers report every executed step without changing any result."""

from __future__ import annotations

import pytest

from darnit.config.framework_schema import HandlerInvocation
from darnit.sieve.handler_registry import HandlerResult, HandlerResultStatus, get_sieve_handler_registry
from darnit.sieve.models import CheckContext, ControlSpec
from darnit.sieve.observers import StepEvent, has_observers, observe_steps
from darnit.sieve.orchestrator import SieveOrchestrator


def _control(control_id: str, handlers: list[str]) -> ControlSpec:
    return ControlSpec(
        control_id=control_id,
        level=1,
        domain="TEST",
        name="Test",
        description="Test",
        metadata={"handler_invocations": [HandlerInvocation(handler=h) for h in handlers]},
    )


def _context() -> CheckContext:
    return CheckContext(owner="o", repo="r", local_path="/tmp", default_branch="main", control_id="test")


def _register(name: str, status: HandlerResultStatus, ceiling: set[str]) -> None:
    def handler(config, context):  # noqa: ARG001
        return HandlerResult(status=status, message=f"{name} says {status.value}", evidence={name: status.value})

    get_sieve_handler_registry().register(name, "deterministic", handler, ceiling=ceiling)


@pytest.fixture
def two_step_control() -> ControlSpec:
    """A PASS from a step that may not conclude, then a PASS from one that may."""
    _register("observer_test_evidence_only", HandlerResultStatus.PASS, ceiling=set())
    _register("observer_test_dispositive", HandlerResultStatus.PASS, ceiling={"pass", "fail"})
    return _control("OBS-01", ["observer_test_evidence_only", "observer_test_dispositive"])


def test_every_executed_step_is_reported_in_order(two_step_control):
    events: list[StepEvent] = []
    with observe_steps(events.append):
        result = SieveOrchestrator().verify(two_step_control, _context())

    assert result.status == "PASS"
    assert [(e.step_index, e.handler, e.outcome, e.concluded) for e in events] == [
        (0, "observer_test_evidence_only", "PASS", False),
        (1, "observer_test_dispositive", "PASS", True),
    ]
    assert events[0].allowed == frozenset()
    assert events[0].disposition == "attach_and_continue"
    assert "pass" in events[1].allowed
    assert events[1].disposition == "conclude_pass"
    assert {e.control_id for e in events} == {"OBS-01"}


def test_observing_does_not_change_the_result(two_step_control):
    unobserved = SieveOrchestrator().verify(two_step_control, _context())
    with observe_steps(lambda event: None):
        observed = SieveOrchestrator().verify(two_step_control, _context())

    assert (observed.status, observed.message, observed.evidence) == (
        unobserved.status,
        unobserved.message,
        unobserved.evidence,
    )


def test_nested_observers_all_receive_events_and_are_removed_on_exit(two_step_control):
    outer: list[StepEvent] = []
    inner: list[StepEvent] = []
    with observe_steps(outer.append):
        with observe_steps(inner.append):
            SieveOrchestrator().verify(two_step_control, _context())
        assert has_observers()
        SieveOrchestrator().verify(two_step_control, _context())

    assert len(inner) == 2
    assert len(outer) == 4
    assert not has_observers()


def test_observer_is_removed_when_the_block_raises():
    with pytest.raises(RuntimeError), observe_steps(lambda event: None):
        raise RuntimeError("boom")
    assert not has_observers()


def test_a_failing_observer_is_not_silenced(two_step_control):
    def broken(event: StepEvent) -> None:
        raise ValueError("broken measurement")

    with pytest.raises(ValueError, match="broken measurement"), observe_steps(broken):
        SieveOrchestrator().verify(two_step_control, _context())
