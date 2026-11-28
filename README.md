# statefulscale

A local, dependency-free model of ordinal-based scaling for a stateful service.
It exists to make the tricky parts of the contract executable and testable
before any of it is wired to a real controller.

## What is modelled

`statefulscale/model.py` (`PlacementModel`) holds three pieces of state:

| State | Field | Purpose |
|---|---|---|
| member table | `members`, `active_bindings` | which ordinals exist, and which (if any) volume is currently attached to each |
| volume bindings | `bindings`, `seen_uids` | volume identity (uid) → lifecycle state, and the set of uids ever bound |
| observed revision | `observed_rv` | the newest controller revision the model has applied |

Every controller event carries the revision it was produced at.  An event older
than `observed_rv` is rejected with `StaleObservation` instead of applied.

## Rules

- **Ordinals are reusable; volume identities are not.**  `bind()` refuses any
  uid in `seen_uids`, permanently.
- **Scale-down is undoable for a grace window.**  Removing an ordinal moves its
  binding `ACTIVE → GRACE` with a deadline of `now + grace`.
- **After the deadline the volume is handed off.**  `advance()` moves expired
  bindings to `RECLAIMING`; from then on `undo()` is refused with `GraceExpired`
  and the uid cannot be re-bound.  The cut-off is the expiry, *not* the actual
  deletion, so a controller cannot resurrect a volume the reclaimer may already
  be acting on.
- **Scale-up must not re-attach a handed-off volume.**  `bind()` raises
  `VolumeAlreadyReclaimed` for a `RECLAIMING`/`DELETED` uid and
  `VolumeIdentityReused` for a uid still in grace.
- **Mount receipts are epoch-checked.**  A receipt marks a member ready only
  when it names the ordinal's *current* volume and its revision is within
  `[binding.epoch_rv, observed_rv]`.  A receipt for a previous volume of a
  reused ordinal is `wrong-volume`; one issued before the current binding
  became active is `stale-revision`.  `undo()` bumps `epoch_rv`, so undoing a
  scale-down restores the member but **not** readiness.
- **`detach()`** takes a member out of rotation without removing the ordinal
  and applies the same grace window plus readiness reset.

## Scenarios

`statefulscale/scenarios.py` contains four worked scenarios, each returning an
assert-stamped transcript:

1. `scenario_undo_within_grace` — scale `0,1,2 → 0,1`, undo ordinal `2` at
   `t=20` inside the window.  The same uid returns, readiness does not, a
   replayed pre-scale-down receipt is `stale-revision`, a fresh one succeeds.
2. `scenario_undo_before_deletion` — parked between handoff and deletion
   (`t=45`, deadline `t=40`).  Undo is refused while the volume is merely
   `RECLAIMING`; the handed-off uid cannot be rebound; a late receipt for the
   old volume is `wrong-volume` and leaves the new member **not ready**.
3. `scenario_undo_after_deletion` — same sequence with the deletion confirmed.
   Undo is refused, the uid is dead forever, the ordinal returns on a fresh
   volume, and the old volume's receipt still fails to mark it ready.
4. `scenario_reuse_during_grace` — ordinal returns inside the window, old uid
   still cannot be bound, a new uid is bound, and undo can no longer displace it.

Scenarios 2 and 3 run the identical scale-down and differ only in where they
stop relative to the deletion, so their results can be compared directly.

```sh
python3 -m statefulscale.scenarios   # prints transcripts, exits non-zero on failure
python3 -m unittest discover -s tests -t .   # regression suite
```

No third-party dependencies; Python 3.8+.
