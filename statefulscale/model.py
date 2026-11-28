"""Local model of ordinal-based stateful scaling.

Three things live in the model, per the controller contract:

* the member table            -- which ordinals currently exist;
* the volume bindings         -- which volume *identity* (uid) is attached
                                 to which ordinal, and in which lifecycle
                                 state that binding currently is;
* the controller object revision observed last -- every controller event
                                 carries the revision it was produced at,
                                 and an event older than the observed one is
                                 rejected rather than applied.

The rules this module encodes:

1. Ordinals are reusable.  A scaled-down ordinal may come back and receive a
   brand-new volume.  Old and new bindings for that ordinal coexist while the
   old one sits in its grace window, which is why downstream checks must key
   off the volume uid and not the ordinal alone.
2. Volume identities are never reusable.  A uid that has ever been bound is
   refused forever, whether the old binding is still undoable or has already
   been handed to the reclaimer.
3. A scale-down is undoable for ``grace`` seconds after it happens.  Once the
   grace window closes the binding is handed to the reclaimer
   (``RECLAIMING``), the volume may be deleted, and ``undo`` is refused.  The
   refusal does not depend on the deletion having completed -- the boundary is
   the expiry, so a controller that races the reclaimer cannot resurrect a
   volume behind its back.
4. Scale-up must not attach a volume that was already handed off.  Binding any
   previously seen uid is refused, and the error distinguishes "still reclaimable
   but identity is dead" from "already in the reclaimer".
5. Mount receipts are accepted only when they refer to the *currently active*
   binding of the ordinal and were issued at a revision the model has already
   observed.  A receipt for the previous volume of a reused ordinal is dropped,
   so the new member is not marked ready by a stale mount.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Set, Tuple


# --------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------


class ModelError(Exception):
    """Base class for refused controller events."""


class StaleObservation(ModelError):
    """The event revision is older than the revision already observed."""

    def __init__(self, rv: int, observed_rv: int) -> None:
        super().__init__(
            f"event revision {rv} is stale, model already observed {observed_rv}"
        )
        self.rv = rv
        self.observed_rv = observed_rv


class MemberAbsent(ModelError):
    def __init__(self, ordinal: int) -> None:
        super().__init__(f"ordinal {ordinal} is not present in the member table")
        self.ordinal = ordinal


class MemberPresent(ModelError):
    def __init__(self, ordinal: int) -> None:
        super().__init__(f"ordinal {ordinal} is still present in the member table")
        self.ordinal = ordinal


class OrdinalAlreadyBound(ModelError):
    def __init__(self, ordinal: int, uid: str) -> None:
        super().__init__(f"ordinal {ordinal} already has active volume {uid}")
        self.ordinal = ordinal
        self.uid = uid


class BindRefused(ModelError):
    """A volume uid was refused for a new member."""

    def __init__(self, uid: str, state: "BindingState") -> None:
        super().__init__(f"volume {uid} cannot be bound again (state={state.value})")
        self.uid = uid
        self.state = state


class VolumeIdentityReused(BindRefused):
    """The uid has been bound before; volume identities are never reused."""


class VolumeAlreadyReclaimed(VolumeIdentityReused):
    """The uid is already with the reclaimer; do not mount it back."""


class UndoRefused(ModelError):
    def __init__(self, ordinal: int, uid: str, reason: str) -> None:
        super().__init__(f"cannot undo scale-down of ordinal {ordinal} (volume {uid}): {reason}")
        self.ordinal = ordinal
        self.uid = uid
        self.reason = reason


class GraceExpired(UndoRefused):
    pass


class NothingToUndo(UndoRefused):
    pass


class UnknownVolume(ModelError):
    def __init__(self, uid: str) -> None:
        super().__init__(f"unknown volume {uid}")
        self.uid = uid


class NotReclaiming(ModelError):
    def __init__(self, uid: str, state: "BindingState") -> None:
        super().__init__(
            f"volume {uid} is {state.value}, only a reclaiming volume can be confirmed deleted"
        )
        self.uid = uid
        self.state = state


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------


class BindingState(enum.Enum):
    ACTIVE = "active"          # attached to a present member
    GRACE = "grace"            # member gone, undo still allowed until deadline
    RECLAIMING = "reclaiming"  # handed to the reclaimer; undo and rebind refused
    DELETED = "deleted"        # storage confirmed gone; identity permanently dead


TERMINAL_STATES = frozenset({BindingState.RECLAIMING, BindingState.DELETED})


@dataclass
class Member:
    ordinal: int
    incarnation: int
    present: bool
    ready: bool = False
    ready_uid: Optional[str] = None


@dataclass
class VolumeBinding:
    uid: str
    ordinal: int
    member_incarnation: int
    created_rv: int
    # Revision at which this binding last became active.  Bumped on undo so a
    # receipt issued before the scale-down cannot make the restored member
    # ready without a fresh mount.
    epoch_rv: int = 0
    state: BindingState = BindingState.ACTIVE
    released_at: Optional[float] = None
    deadline: Optional[float] = None
    last_receipt_rv: Optional[int] = None


class ReceiptOutcome(enum.Enum):
    ACCEPTED = "accepted"
    MEMBER_ABSENT = "member-absent"
    NO_BINDING = "no-active-binding"
    WRONG_VOLUME = "wrong-volume"
    STALE_REVISION = "stale-revision"
    FUTURE_REVISION = "future-revision"


@dataclass(frozen=True)
class ReceiptResult:
    outcome: ReceiptOutcome
    ordinal: int
    uid: str
    binding_uid: Optional[str] = None

    @property
    def accepted(self) -> bool:
        return self.outcome is ReceiptOutcome.ACCEPTED


@dataclass(frozen=True)
class ReconcileReport:
    added: Tuple[int, ...]
    removed: Tuple[int, ...]
    released: Tuple[str, ...]
    rv: int


@dataclass
class Snapshot:
    """Plain read-only copy of the local model, for inspection and tests."""

    observed_rv: int
    members: Dict[int, Member]
    bindings: Dict[str, VolumeBinding]
    active_bindings: Dict[int, str]
    seen_uids: Set[str]


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------


class PlacementModel:
    """Member table + volume bindings + observed controller revision."""

    def __init__(self, grace: float = 30.0) -> None:
        if grace <= 0:
            raise ValueError("grace must be positive")
        self.grace = float(grace)
        self.observed_rv: int = -1
        self.members: Dict[int, Member] = {}
        self.bindings: Dict[str, VolumeBinding] = {}
        self.active_bindings: Dict[int, str] = {}
        self.last_release: Dict[int, str] = {}
        self.seen_uids: Set[str] = set()
        self._next_incarnation: int = 0

    # -- internal ------------------------------------------------------

    def _allocate_incarnation(self) -> int:
        """Hand out the next member generation; incarnations never go back."""
        incarnation = self._next_incarnation
        self._next_incarnation += 1
        return incarnation

    def _accept_rv(self, rv: int) -> None:
        if rv < self.observed_rv:
            raise StaleObservation(rv, self.observed_rv)
        self.observed_rv = rv

    def _member(self, ordinal: int) -> Member:
        member = self.members.get(ordinal)
        if member is None or not member.present:
            raise MemberAbsent(ordinal)
        return member

    # -- controller events ---------------------------------------------

    def reconcile(self, ordinals: Iterable[int], rv: int, now: float) -> ReconcileReport:
        """Apply a new member table.

        Ordinals that disappeared enter their grace window: their binding
        leaves ``ACTIVE`` and becomes ``GRACE`` with a deadline.  Volume
        identities are kept; only the active-assignment map is cleared.
        """
        self._accept_rv(rv)
        wanted = {int(o) for o in ordinals}
        added: List[int] = []
        removed: List[int] = []
        released: List[str] = []

        for ordinal in sorted(wanted):
            member = self.members.get(ordinal)
            if member is None or not member.present:
                incarnation = self._allocate_incarnation()
                self.members[ordinal] = Member(ordinal, incarnation, present=True)
                added.append(ordinal)

        for ordinal in sorted(self.members):
            member = self.members[ordinal]
            if not member.present or ordinal in wanted:
                continue
            member.present = False
            member.ready = False
            member.ready_uid = None
            removed.append(ordinal)
            uid = self.active_bindings.pop(ordinal, None)
            if uid is None:
                continue
            binding = self.bindings[uid]
            binding.state = BindingState.GRACE
            binding.released_at = now
            binding.deadline = now + self.grace
            binding.last_receipt_rv = None
            self.last_release[ordinal] = uid
            released.append(uid)

        return ReconcileReport(tuple(added), tuple(removed), tuple(released), rv)

    def bind(self, ordinal: int, uid: str, rv: int) -> VolumeBinding:
        """Attach a fresh volume identity to a present, unbound ordinal.

        Refused when the uid has ever been seen.  A uid handed to the reclaimer
        raises :class:`VolumeAlreadyReclaimed`; any other prior use raises
        :class:`VolumeIdentityReused`.
        """
        self._accept_rv(rv)
        self._member(ordinal)

        if uid in self.seen_uids:
            binding = self.bindings[uid]
            if binding.state in TERMINAL_STATES:
                raise VolumeAlreadyReclaimed(uid, binding.state)
            raise VolumeIdentityReused(uid, binding.state)

        current = self.active_bindings.get(ordinal)
        if current is not None:
            raise OrdinalAlreadyBound(ordinal, current)

        member = self.members[ordinal]
        binding = VolumeBinding(
            uid=uid,
            ordinal=ordinal,
            member_incarnation=member.incarnation,
            created_rv=rv,
            epoch_rv=rv,
        )
        self.bindings[uid] = binding
        self.seen_uids.add(uid)
        self.active_bindings[ordinal] = uid
        return binding

    def record_receipt(self, ordinal: int, uid: str, rv: int) -> ReceiptResult:
        """Record a mount receipt; mark the member ready only if it matches.

        The receipt is judged against the *active* binding of the ordinal:
        a late receipt for the volume of a previous incarnation of the same
        ordinal carries the wrong uid and is dropped.  A receipt issued before
        the active binding was created is stale; one from the future cannot be
        trusted yet.
        """
        member = self.members.get(ordinal)
        if member is None or not member.present:
            return ReceiptResult(ReceiptOutcome.MEMBER_ABSENT, ordinal, uid)

        binding_uid = self.active_bindings.get(ordinal)
        if binding_uid is None:
            return ReceiptResult(ReceiptOutcome.NO_BINDING, ordinal, uid)

        binding = self.bindings[binding_uid]
        if uid != binding.uid:
            return ReceiptResult(
                ReceiptOutcome.WRONG_VOLUME, ordinal, uid, binding_uid=binding.uid
            )
        if rv < binding.epoch_rv:
            return ReceiptResult(
                ReceiptOutcome.STALE_REVISION, ordinal, uid, binding_uid=binding.uid
            )
        if rv > self.observed_rv:
            return ReceiptResult(
                ReceiptOutcome.FUTURE_REVISION, ordinal, uid, binding_uid=binding.uid
            )

        binding.last_receipt_rv = rv
        member.ready = True
        member.ready_uid = uid
        return ReceiptResult(ReceiptOutcome.ACCEPTED, ordinal, uid, binding_uid=binding.uid)

    def observe(self, rv: int) -> None:
        """Record that the controller produced a newer revision.

        Receipts are only trusted at or below the newest observed revision, so
        the controller calls this when it receives the corresponding update.
        """
        self._accept_rv(rv)

    def detach(self, ordinal: int, rv: int, now: float) -> str:
        """Take a member out of rotation without removing its ordinal.

        The binding enters the same grace window as a scale-down.  Readiness
        is cleared, so a late mount receipt must not re-mark it ready.
        """
        self._accept_rv(rv)
        member = self._member(ordinal)
        uid = self.active_bindings.pop(ordinal, None)
        if uid is None:
            raise UndoRefused(ordinal, "<none>", "ordinal has no active volume")
        binding = self.bindings[uid]
        binding.state = BindingState.GRACE
        binding.released_at = now
        binding.deadline = now + self.grace
        binding.last_receipt_rv = None
        self.last_release[ordinal] = uid
        member.ready = False
        member.ready_uid = None
        return uid

    def undo(self, ordinal: int, rv: int, now: float) -> str:
        """Undo a scale-down while still inside the volume's grace window.

        Returns the volume uid that was restored.  If the deadline has passed
        the binding is moved to the reclaimer first (so no later path can
        resurface it), then :class:`GraceExpired` is raised.

        Readiness is deliberately *not* restored: the member comes back with
        the same identity and the same volume, but a fresh mount receipt is
        required before it is reported ready again.
        """
        self._accept_rv(rv)
        member = self.members.get(ordinal)
        if member is not None and member.present:
            raise MemberPresent(ordinal)

        uid = self.last_release.get(ordinal)
        if uid is None:
            raise NothingToUndo(ordinal, "<none>", "no released volume for this ordinal")
        binding = self.bindings[uid]
        if binding.state is BindingState.GRACE and binding.deadline is not None:
            if now >= binding.deadline:
                self.advance(now)
        if binding.state in TERMINAL_STATES:
            raise GraceExpired(ordinal, uid, f"volume is {binding.state.value}")
        if binding.state is not BindingState.GRACE:
            raise NothingToUndo(ordinal, uid, f"volume is {binding.state.value}")

        current = self.active_bindings.get(ordinal)
        if current is not None and current != uid:
            raise UndoRefused(
                ordinal, uid, f"ordinal was already rebound to volume {current}"
            )

        self.members[ordinal] = Member(
            ordinal=ordinal,
            incarnation=self._allocate_incarnation(),
            present=True,
        )
        binding.state = BindingState.ACTIVE
        binding.epoch_rv = rv
        binding.released_at = None
        binding.deadline = None
        binding.last_receipt_rv = None
        self.active_bindings[ordinal] = uid
        del self.last_release[ordinal]
        return uid

    def advance(self, now: float) -> List[str]:
        """Hand grace-expired volumes to the reclaimer.

        Idempotent; returns the uids whose state changed on this call.
        """
        handed: List[str] = []
        for binding in self.bindings.values():
            if (
                binding.state is BindingState.GRACE
                and binding.deadline is not None
                and now >= binding.deadline
            ):
                binding.state = BindingState.RECLAIMING
                handed.append(binding.uid)
        return handed

    def confirm_deleted(self, uid: str, rv: int) -> None:
        """Mark a reclaiming volume as physically deleted."""
        self._accept_rv(rv)
        binding = self.bindings.get(uid)
        if binding is None:
            raise UnknownVolume(uid)
        if binding.state is not BindingState.RECLAIMING:
            raise NotReclaiming(uid, binding.state)
        binding.state = BindingState.DELETED

    # -- queries -------------------------------------------------------

    def is_ready(self, ordinal: int) -> bool:
        member = self.members.get(ordinal)
        return bool(member and member.present and member.ready)

    def volume_state(self, uid: str) -> BindingState:
        try:
            return self.bindings[uid].state
        except KeyError:
            raise UnknownVolume(uid) from None

    def binding_for(self, ordinal: int) -> Optional[VolumeBinding]:
        uid = self.active_bindings.get(ordinal)
        return None if uid is None else self.bindings[uid]

    def snapshot(self) -> Snapshot:
        return Snapshot(
            observed_rv=self.observed_rv,
            members={o: Member(m.ordinal, m.incarnation, m.present, m.ready, m.ready_uid)
                     for o, m in self.members.items()},
            bindings={u: replace(b) for u, b in self.bindings.items()},
            active_bindings=dict(self.active_bindings),
            seen_uids=set(self.seen_uids),
        )
