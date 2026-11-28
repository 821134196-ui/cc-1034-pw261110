"""Worked scenarios for the local scaling model.

Each scenario drives the model the way a controller would and returns
``(model, transcript)``; the transcript is a list of ``(step, result)`` pairs
so a failure points at the exact transition it happened on.

The two boundary scenarios are the same scale-down replayed twice, parked on
either side of the volume deletion:

* ``scenario_undo_before_deletion`` -- the grace window has expired and the
  volume is with the reclaimer but not yet deleted, so the undo is refused;
* ``scenario_undo_after_deletion``  -- the deletion has landed, so the uid is
  permanently dead and the ordinal must come back on a fresh volume.

Both then replay an old mount receipt once the ordinal is re-occupied, to show
that readiness is keyed to the volume identity and the binding epoch, not to
the ordinal number.
"""

from __future__ import annotations

from typing import List, Tuple

from .model import (
    BindingState,
    ModelError,
    PlacementModel,
    ReceiptOutcome,
    VolumeAlreadyReclaimed,
    VolumeIdentityReused,
)

Transcript = List[Tuple[str, str]]


def _transcript(step: str, value: object) -> Tuple[str, str]:
    if isinstance(value, ReceiptOutcome):
        value = value.value
    elif isinstance(value, BindingState):
        value = value.value
    return step, str(value)


def _mount(model: PlacementModel, ordinals, start_rv: int, now: float):
    """Create ordinals 0..n-1, each bound and ready, at ``start_rv``."""
    model.reconcile(ordinals, rv=start_rv, now=now)
    rv = start_rv + 1
    for ordinal in ordinals:
        model.bind(ordinal, f"vol-{ordinal}", rv=rv)
        rv += 1
    model.observe(rv)
    for ordinal in ordinals:
        model.record_receipt(ordinal, f"vol-{ordinal}", rv=rv)
    return rv + 1


def scenario_undo_within_grace(grace: float = 30.0):
    """Scale 0,1,2 -> 0,1; undo ordinal 2 at t=20, still inside the window."""
    model = PlacementModel(grace=grace)
    log: Transcript = []

    rv = _mount(model, [0, 1, 2], start_rv=1, now=0.0)
    log.append(("mount 0,1,2", "ready"))

    # Scale down at t=10: vol-2 enters grace until t=40.
    report = model.reconcile([0, 1], rv=rv, now=10.0)
    log.append(_transcript("reconcile 0,1 releases", ",".join(report.released)))

    # Undo at t=20 inside the window: same volume identity comes back.
    restored = model.undo(2, rv=rv + 1, now=20.0)
    log.append(("undo ordinal 2 restores", restored))
    binding = model.binding_for(2)
    log.append(_transcript("binding after undo", f"{binding.state.value}@{binding.epoch_rv}"))

    # Readiness is not resurrected by the undo; a fresh mount is required.
    log.append(("is_ready after undo", model.is_ready(2)))

    # A receipt issued before the scale-down, replayed now, names the right
    # volume but predates the new binding epoch.
    old = model.record_receipt(2, "vol-2", rv=rv - 1)
    log.append(_transcript("late pre-scale-down receipt", old.outcome))
    assert not model.is_ready(2)

    # A genuinely fresh mount marks it ready.
    model.observe(rv + 2)
    fresh = model.record_receipt(2, "vol-2", rv=rv + 2)
    log.append(_transcript("fresh receipt", fresh.outcome))
    assert model.is_ready(2)
    assert model.volume_state("vol-2") is BindingState.ACTIVE
    return model, log


def scenario_undo_before_deletion(grace: float = 30.0):
    """Park just before deletion: the volume is with the reclaimer."""
    model = PlacementModel(grace=grace)
    log: Transcript = []

    rv = _mount(model, [0, 1, 2], start_rv=1, now=0.0)
    model.reconcile([0, 1], rv=rv, now=10.0)
    log.append(_transcript("vol-2 after scale-down", model.volume_state("vol-2")))

    # Sweep at t=45, past the t=40 deadline, but no deletion has been confirmed.
    handed = model.advance(now=45.0)
    log.append(("advance hands off", ",".join(handed)))
    log.append(_transcript("vol-2 after sweep", model.volume_state("vol-2")))

    # Undo is refused even though the volume still exists: the handoff is the
    # point of no return, not the deletion.
    try:
        model.undo(2, rv=rv + 1, now=45.0)
    except ModelError as exc:
        log.append(("undo just before deletion", f"refused: {exc}"))
    else:  # pragma: no cover
        raise AssertionError("undo succeeded after the volume was handed off")
    assert model.volume_state("vol-2") is BindingState.RECLAIMING
    assert not model.members[2].present

    # Scale back up on a fresh volume; the handed-off uid must be refused.
    model.reconcile([0, 1, 2], rv=rv + 2, now=50.0)
    try:
        model.bind(2, "vol-2", rv=rv + 3)
    except VolumeAlreadyReclaimed as exc:
        log.append(("bind handed-off uid", f"refused: {exc.state.value}"))
    else:  # pragma: no cover
        raise AssertionError("handed-off volume was rebound")
    new = model.bind(2, "vol-9", rv=rv + 4)
    log.append(_transcript("bind fresh uid", new.state))

    # Late receipt for the old volume, arriving after the new member attached.
    stale = model.record_receipt(2, "vol-2", rv=rv + 5)
    log.append(_transcript("late receipt for vol-2", stale.outcome))
    assert not model.is_ready(2), "old volume receipt marked the new member ready"
    return model, log


def scenario_undo_after_deletion(grace: float = 30.0):
    """Park just after deletion: the identity is permanently dead."""
    model = PlacementModel(grace=grace)
    log: Transcript = []

    rv = _mount(model, [0, 1, 2], start_rv=1, now=0.0)
    model.reconcile([0, 1], rv=rv, now=10.0)
    model.advance(now=45.0)
    model.confirm_deleted("vol-2", rv=rv + 1)
    log.append(_transcript("vol-2 after deletion", model.volume_state("vol-2")))

    try:
        model.undo(2, rv=rv + 2, now=46.0)
    except ModelError as exc:
        log.append(("undo just after deletion", f"refused: {exc}"))
    else:  # pragma: no cover
        raise AssertionError("undo succeeded after the volume was deleted")

    # Scale back up: the ordinal returns, but the identity must not.
    model.reconcile([0, 1, 2], rv=rv + 3, now=50.0)
    member = model.snapshot().members[2]
    log.append(("ordinal 2 back", f"present, incarnation={member.incarnation}"))

    try:
        model.bind(2, "vol-2", rv=rv + 4)
    except VolumeAlreadyReclaimed as exc:
        log.append(("bind deleted uid", f"refused: {exc.state.value}"))
    else:  # pragma: no cover
        raise AssertionError("deleted volume was rebound")

    new = model.bind(2, "vol-3", rv=rv + 5)
    log.append(_transcript("bind fresh uid", new.state))

    # The old mount receipt arrives late.  Even though the ordinal matches, the
    # volume does not, so the new member must not be reported ready.
    stale = model.record_receipt(2, "vol-2", rv=rv + 6)
    log.append(_transcript("late receipt for vol-2", stale.outcome))
    assert stale.binding_uid == "vol-3"
    assert not model.is_ready(2), "old volume receipt marked the new member ready"

    model.observe(rv + 7)
    fresh = model.record_receipt(2, "vol-3", rv=rv + 7)
    log.append(_transcript("fresh receipt for vol-3", fresh.outcome))
    assert model.is_ready(2)
    return model, log


def scenario_reuse_during_grace(grace: float = 30.0):
    """Scale ordinal 2 back up while its old volume is still undoable."""
    model = PlacementModel(grace=grace)
    log: Transcript = []

    rv = _mount(model, [0, 1, 2], start_rv=1, now=0.0)
    model.reconcile([0, 1], rv=rv, now=10.0)
    log.append(_transcript("released vol-2", model.volume_state("vol-2")))

    # Member returns at t=15, still inside grace; the old uid stays refused.
    model.reconcile([0, 1, 2], rv=rv + 1, now=15.0)
    log.append(("ordinal 2 back", "present"))
    try:
        model.bind(2, "vol-2", rv=rv + 2)
    except VolumeIdentityReused as exc:
        log.append(("bind old identity", f"refused: {exc.state.value}"))
    else:  # pragma: no cover
        raise AssertionError("in-grace identity was rebound")

    model.bind(2, "vol-3", rv=rv + 3)
    log.append(("bind vol-3", "active"))

    # The undo path is closed too: the ordinal is present again.
    try:
        model.undo(2, rv=rv + 4, now=16.0)
    except ModelError as exc:
        log.append(("undo ordinal 2", f"refused: {type(exc).__name__}"))
    else:  # pragma: no cover
        raise AssertionError("undo replaced a freshly bound volume")

    assert model.binding_for(2).uid == "vol-3"
    assert model.volume_state("vol-2") is BindingState.GRACE
    assert not model.is_ready(2)
    return model, log


def run_all() -> int:
    checks = [
        ("undo within grace", scenario_undo_within_grace),
        ("undo before deletion", scenario_undo_before_deletion),
        ("undo after deletion", scenario_undo_after_deletion),
        ("reuse during grace", scenario_reuse_during_grace),
    ]
    for title, fn in checks:
        model, log = fn()
        print(f"\n== {title} ==")
        for step, result in log:
            print(f"  {step:<30} {result}")
        ready = sorted(o for o, m in model.members.items() if model.is_ready(o))
        print(f"  -- observed_rv={model.observed_rv}, ready={ready}")
    print("\nall scenarios passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
