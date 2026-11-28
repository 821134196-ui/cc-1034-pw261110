"""Regression tests for the local stateful-scaling model.

Run with ``python3 -m unittest discover -s tests -t .``
"""

from __future__ import annotations

import unittest

from statefulscale.model import (
    BindingState,
    GraceExpired,
    MemberAbsent,
    MemberPresent,
    PlacementModel,
    ReceiptOutcome,
    StaleObservation,
    VolumeAlreadyReclaimed,
    VolumeIdentityReused,
    UndoRefused,
    UnknownVolume,
)
from statefulscale.scenarios import (
    scenario_reuse_during_grace,
    scenario_undo_after_deletion,
    scenario_undo_before_deletion,
    scenario_undo_within_grace,
)


def seed(grace: float = 30.0, ordinals=(0, 1, 2), start_rv: int = 1):
    """Build a model with ordinals, volumes vol-<o>, all mounted and ready."""
    model = PlacementModel(grace=grace)
    model.reconcile(list(ordinals), rv=start_rv, now=0.0)
    rv = start_rv + 1
    for ordinal in ordinals:
        model.bind(ordinal, f"vol-{ordinal}", rv=rv)
        rv += 1
    model.observe(rv)
    for ordinal in ordinals:
        model.record_receipt(ordinal, f"vol-{ordinal}", rv=rv)
    return model, rv + 1


class MemberTableTests(unittest.TestCase):
    def test_reconcile_adds_and_removes(self):
        model, rv = seed()
        report = model.reconcile([0, 1], rv=rv, now=10.0)
        self.assertEqual(report.removed, (2,))
        self.assertEqual(report.released, ("vol-2",))
        self.assertFalse(model.members[2].present)
        self.assertEqual(model.volume_state("vol-2"), BindingState.GRACE)

    def test_scale_up_adds_with_new_incarnation(self):
        model, rv = seed()
        first = model.members[2].incarnation
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.reconcile([0, 1, 2], rv=rv + 1, now=20.0)
        self.assertTrue(model.members[2].present)
        self.assertGreater(model.members[2].incarnation, first)
        # Incarnations are unique across ordinals too, so a reused ordinal can
        # never be confused with an older generation of a neighbour.
        incarnations = [m.incarnation for m in model.members.values() if m.present]
        self.assertEqual(len(incarnations), len(set(incarnations)))

    def test_stale_observation_rejected(self):
        model, rv = seed()
        with self.assertRaises(StaleObservation):
            model.reconcile([0, 1], rv=rv - 5, now=10.0)
        self.assertEqual(model.observed_rv, rv - 1)


class VolumeIdentityTests(unittest.TestCase):
    def test_ordinal_is_reusable_but_identity_is_not(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.reconcile([0, 1, 2], rv=rv + 1, now=20.0)
        with self.assertRaises(VolumeIdentityReused):
            model.bind(2, "vol-2", rv=rv + 2)
        model.bind(2, "vol-3", rv=rv + 2)
        self.assertEqual(model.binding_for(2).uid, "vol-3")

    def test_handed_off_identity_never_returns(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.advance(now=45.0)
        model.reconcile([0, 1, 2], rv=rv + 1, now=50.0)
        with self.assertRaises(VolumeAlreadyReclaimed):
            model.bind(2, "vol-2", rv=rv + 2)

    def test_identity_remains_dead_after_deletion(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.advance(now=45.0)
        model.confirm_deleted("vol-2", rv=rv + 1)
        model.reconcile([0, 1, 2], rv=rv + 2, now=50.0)
        with self.assertRaises(VolumeAlreadyReclaimed) as ctx:
            model.bind(2, "vol-2", rv=rv + 3)
        self.assertEqual(ctx.exception.state, BindingState.DELETED)

    def test_unknown_volume_query(self):
        model, _ = seed()
        with self.assertRaises(UnknownVolume):
            model.volume_state("vol-9")


class UndoWindowTests(unittest.TestCase):
    def test_undo_inside_grace_restores_identity(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        self.assertEqual(model.undo(2, rv=rv + 1, now=20.0), "vol-2")
        self.assertTrue(model.members[2].present)
        self.assertEqual(model.binding_for(2).uid, "vol-2")
        self.assertEqual(model.volume_state("vol-2"), BindingState.ACTIVE)

    def test_undo_outside_grace_is_refused(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        with self.assertRaises(GraceExpired):
            model.undo(2, rv=rv + 1, now=41.0)
        self.assertEqual(model.volume_state("vol-2"), BindingState.RECLAIMING)

    def test_undo_between_handoff_and_deletion_refused(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.advance(now=45.0)
        with self.assertRaises(GraceExpired):
            model.undo(2, rv=rv + 1, now=46.0)

    def test_undo_without_release_is_refused(self):
        model = PlacementModel(grace=30.0)
        model.reconcile([0, 1, 2], rv=1, now=0.0)
        model.reconcile([0, 1], rv=2, now=10.0)  # ordinal 2 never had a volume
        with self.assertRaises(UndoRefused):
            model.undo(2, rv=3, now=11.0)

    def test_undo_does_not_replace_present_member(self):
        model, rv = seed()
        with self.assertRaises(MemberPresent):
            model.undo(2, rv=rv, now=1.0)

    def test_undo_does_not_restore_readiness(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        self.assertTrue(model.is_ready(2) is False)
        model.undo(2, rv=rv + 1, now=20.0)
        self.assertFalse(model.is_ready(2))

    def test_undo_after_rebind_to_new_volume_is_refused(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.reconcile([0, 1, 2], rv=rv + 1, now=15.0)
        model.bind(2, "vol-3", rv=rv + 2)
        # Ordinal is present again, so undo cannot fire at all.
        with self.assertRaises(MemberPresent):
            model.undo(2, rv=rv + 3, now=16.0)


class ReceiptTests(unittest.TestCase):
    def test_receipt_marks_ready(self):
        model, rv = seed()
        result = model.record_receipt(2, "vol-2", rv=rv - 1)
        self.assertEqual(result.outcome, ReceiptOutcome.ACCEPTED)
        self.assertTrue(model.is_ready(2))

    def test_old_volume_receipt_does_not_mark_new_member_ready(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.advance(now=45.0)
        model.confirm_deleted("vol-2", rv=rv + 1)
        model.reconcile([0, 1, 2], rv=rv + 2, now=50.0)
        model.bind(2, "vol-3", rv=rv + 3)
        result = model.record_receipt(2, "vol-2", rv=rv + 4)
        self.assertEqual(result.outcome, ReceiptOutcome.WRONG_VOLUME)
        self.assertEqual(result.binding_uid, "vol-3")
        self.assertFalse(model.is_ready(2))

    def test_pre_undo_receipt_is_stale_after_undo(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        undo_rv = rv + 1
        model.undo(2, rv=undo_rv, now=20.0)
        # The receipt was issued before the undo revision.
        result = model.record_receipt(2, "vol-2", rv=undo_rv - 1)
        self.assertEqual(result.outcome, ReceiptOutcome.STALE_REVISION)
        self.assertFalse(model.is_ready(2))
        # A receipt at the undo revision or later is accepted.
        self.assertTrue(model.record_receipt(2, "vol-2", rv=undo_rv).accepted)

    def test_receipt_for_absent_member(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        self.assertEqual(
            model.record_receipt(2, "vol-2", rv=rv + 1).outcome,
            ReceiptOutcome.MEMBER_ABSENT,
        )

    def test_receipt_without_binding(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.reconcile([0, 1, 2], rv=rv + 1, now=15.0)
        self.assertEqual(
            model.record_receipt(2, "vol-2", rv=rv + 2).outcome,
            ReceiptOutcome.NO_BINDING,
        )

    def test_future_revision_receipt_is_not_trusted(self):
        model, rv = seed()
        model.reconcile([0, 1], rv=rv, now=10.0)
        model.reconcile([0, 1, 2], rv=rv + 1, now=15.0)
        model.bind(2, "vol-3", rv=rv + 2)
        result = model.record_receipt(2, "vol-3", rv=rv + 10)
        self.assertEqual(result.outcome, ReceiptOutcome.FUTURE_REVISION)
        self.assertFalse(model.is_ready(2))
        model.observe(rv + 10)
        self.assertTrue(model.record_receipt(2, "vol-3", rv=rv + 10).accepted)

    def test_detach_clears_readiness_and_stale_receipt_cannot_restore(self):
        model, rv = seed()
        model.detach(1, rv=rv, now=5.0)
        self.assertFalse(model.is_ready(1))
        self.assertEqual(model.volume_state("vol-1"), BindingState.GRACE)
        # While detached the ordinal has no active binding, so even a receipt
        # naming the right volume is rejected.
        model.observe(rv + 1)
        result = model.record_receipt(1, "vol-1", rv=rv - 1)
        self.assertEqual(result.outcome, ReceiptOutcome.NO_BINDING)
        self.assertFalse(model.is_ready(1))


class ScenarioTests(unittest.TestCase):
    def test_undo_within_grace(self):
        model, log = scenario_undo_within_grace()
        self.assertTrue(model.is_ready(2))
        self.assertEqual(model.binding_for(2).uid, "vol-2")
        self.assertIn(("late pre-scale-down receipt", "stale-revision"), log)

    def test_undo_before_deletion(self):
        model, log = scenario_undo_before_deletion()
        steps = dict(log)
        self.assertEqual(steps["vol-2 after sweep"], "reclaiming")
        self.assertIn("refused", steps["undo just before deletion"])
        self.assertEqual(steps["bind handed-off uid"], "refused: reclaiming")
        self.assertEqual(steps["late receipt for vol-2"], "wrong-volume")
        self.assertFalse(model.is_ready(2))
        self.assertEqual(model.binding_for(2).uid, "vol-9")

    def test_undo_after_deletion(self):
        model, log = scenario_undo_after_deletion()
        steps = dict(log)
        self.assertEqual(steps["vol-2 after deletion"], "deleted")
        self.assertIn("refused", steps["undo just after deletion"])
        self.assertEqual(steps["bind deleted uid"], "refused: deleted")
        self.assertEqual(steps["late receipt for vol-2"], "wrong-volume")
        self.assertTrue(model.is_ready(2))
        self.assertEqual(model.binding_for(2).uid, "vol-3")

    def test_reuse_during_grace(self):
        model, log = scenario_reuse_during_grace()
        self.assertEqual(model.binding_for(2).uid, "vol-3")
        self.assertFalse(model.is_ready(2))
        self.assertEqual(model.volume_state("vol-2"), BindingState.GRACE)

    def test_boundary_scenarios_share_the_scale_down(self):
        """Both deletion-boundary runs release the same uid, in the same way.

        They should only differ in what happens after the handoff: one parks
        while the volume is reclaiming, the other after it is deleted.
        """
        before, _ = scenario_undo_before_deletion()
        after, _ = scenario_undo_after_deletion()
        self.assertEqual(
            before.volume_state("vol-2") is BindingState.RECLAIMING,
            after.volume_state("vol-2") is BindingState.DELETED,
        )
        self.assertEqual(before.members[2].present, after.members[2].present)
        self.assertNotEqual(before.binding_for(2).uid, "vol-2")
        self.assertNotEqual(after.binding_for(2).uid, "vol-2")


class SnapshotTests(unittest.TestCase):
    def test_snapshot_is_detached_from_model(self):
        model, rv = seed()
        snap = model.snapshot()
        then_state = snap.bindings["vol-2"].state
        model.reconcile([0, 1], rv=rv, now=10.0)
        self.assertEqual(snap.bindings["vol-2"].state, then_state)
        self.assertEqual(then_state, BindingState.ACTIVE)
        self.assertEqual(snap.observed_rv, rv - 1)


if __name__ == "__main__":
    unittest.main()
