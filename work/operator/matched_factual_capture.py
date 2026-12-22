"""Capture/limit the actual chosen task at the ordinary cold acquisition call.

Host callbacks do not authorize a normal action. They route bounded local proof
to the protected supervisor; they must never receive blind reference material.
Select/activate this embedding hook only for the owner-declared disposable run.
"""
import asyncio
from contextlib import closing
from hashlib import sha256
import json
import sqlite3
from time import monotonic_ns

from eva.app import EVA
from eva.cognition.parent_result import _uuid
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_commit_corroboration import _ClosedReadStore, _MAX_DB
from eva.learning.typed_method_inheritance import METHOD, SLOT
from matched_cold_control import DOMAIN, _pre_attempt_state, _task_copy, configured_aperture


def _backup_before(app, task, attempt, scope, expected):
    # Never serialize an uncommitted or partial state across the control seam.
    origin = app.store.db
    if origin.in_transaction or (
            origin.execute("PRAGMA page_count").fetchone()[0]
            * origin.execute("PRAGMA page_size").fetchone()[0] > _MAX_DB):
        raise PermissionError("matched_actual_unsealed_or_large_entry")
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as clone:
        origin.backup(clone)
        if _pre_attempt_state(app.store,task,attempt,scope) != expected:
            raise PermissionError("matched_actual_entry_changed_in_copy")
        clone.row_factory = sqlite3.Row
        clone.execute("PRAGMA query_only=ON")
        clone.execute("PRAGMA trusted_schema=OFF")
        if _pre_attempt_state(_ClosedReadStore(clone),task,attempt,scope) != expected:
            raise PermissionError("matched_actual_backup_entry_mismatch")
        data = clone.serialize()
        if not 1 <= len(data) <= _MAX_DB:
            raise PermissionError("matched_actual_snapshot_unbounded")
        return data


async def run_matched_actual(app, task, attempt, *, task_scope, wall_s,
                             source_check, publish_before, publish_after):
    """Call instead of direct improve only at the already selected task seam.

    publish_before(header, raw_sqlite) and publish_after(record) are trusted
    protected launcher sinks, not generic filename sockets or model tools.
    The launcher pins those commits outside the profile after confirming they
    came from the fixed supervised embedding handler. It rechecks the native
    outcome, not the mere existence/shape of callbacks. This helper does not
    read blind data, change the task, write a grant or decide evaluation.
    """
    t = _task_copy(task)
    if (type(app) is not EVA or app.closed or getattr(app.evolution,"_trusted_typed_nomination",None) is None
            or not _hex(task_scope) or type(wall_s) is not int or not 1 <= wall_s <= 90
            or not all(map(callable,(source_check,publish_before,publish_after)))):
        raise PermissionError("matched_actual_hook_unadmitted")
    source_check()
    attempt_hash = digest(attempt)
    original = _pre_attempt_state(app.store,t,attempt,task_scope)
    fixed = configured_aperture(app)
    genome = app.store.genome()
    owner = app.store.identity()["id"]
    gov = genome["genome_id"]
    epoch = app.store.genome_pointer_epoch(owner,gov)
    slot = genome.get(SLOT,{})
    mid = slot.get("method_id")
    method = app.store.get("operational",METHOD+mid,{}) if _hex(mid) else {}
    if (not _hex(mid) or not method or slot.get("method_sha256") != digest(method)
            or type(epoch) is not int or epoch < 0):
        raise PermissionError("matched_actual_missing_installed_method")
    image = _backup_before(app,t,attempt,task_scope,original)
    header = {"format":DOMAIN+"-capture", "owner":owner, "parent":gov, "pointer_epoch":epoch,
              "method":mid, "plan":digest(method["plan"]), "scope":task_scope, "task":t.key,
              "state_sha256":original, "resource_policy_sha256":fixed, "attempt_sha256":attempt_hash,
              "snapshot_sha256":sha256(image).hexdigest(), "wall_s":wall_s}
    source_check()
    if publish_before(json.loads(canonical(header)),image) is not True:
        raise PermissionError("matched_actual_missing_snapshot_custody")
    del image
    # Monitor the exact same effective budget at the ordinary source-check
    # points. The configured timeout applies to both branches; we do not
    # claim that incidental processor scheduling/load was matched.
    def current():
        source_check()
        if configured_aperture(app) != fixed or digest(attempt) != attempt_hash:
            raise PermissionError("matched_actual_resource_or_attempt_drift")
    started = monotonic_ns()
    current()
    async with asyncio.timeout(wall_s):
        result = await app.evolution.improve(t,source_check=current,
                    cognition_origin=attempt["parent"],experience_attempt=attempt,_typed_scope_ref=task_scope)
    elapsed = monotonic_ns()-started
    current()
    if elapsed >= wall_s*10**9:
        raise PermissionError("matched_actual_runtime_bound")
    # Exact parent, event and applied acquisition still await native external
    # corroboration. Consume no oracle, issue no authority in the cold process.
    output = {"format":DOMAIN+"-completion", "header_sha256":digest(header), "wall_ns":elapsed,
              "status":result.get("status"), "typed_method_use":result.get("typed_method_use")}
    if publish_after(output) is not True:
        raise PermissionError("matched_actual_missing_completion_custody")
    return result


def factual_record_sha256(header, completion):
    return digest([DOMAIN,"fixed-actual-capture/1",header,completion])


def corroborate_factual_record(header, completion, *, match, snapshot_sha256, typed_use_ref, task_key):
    """Check an already descriptor-pinned witness; never vouches for custody.

    This is structural corroboration only. A protected caller must separately
    verify stop/ownership, actual bytes, fixed hook authority, and the native
    cold adoption linked to typed_use_ref, then retain a live-check callback.
    """
    from matched_cold_control import Match
    prefix = "typed-method-acquisition:"
    if (type(match) is not Match or not _hex(snapshot_sha256)
            or type(typed_use_ref) is not str or not typed_use_ref.startswith(prefix)
            or not _uuid(typed_use_ref[len(prefix):])
            or type(task_key) is not str or not task_key.startswith("experience:")):
        return False
    p = match.base
    header_required = {"format":DOMAIN+"-capture", "owner":p.owner, "parent":p.origin_genome,
        "pointer_epoch":p.origin_pointer_epoch, "method":p.method_id, "plan":p.plan_hash,
        "scope":p.task_scope, "state_sha256":match.state_sha256,
        "resource_policy_sha256":match.resource_policy_sha256, "attempt_sha256":match.attempt_sha256,
        "snapshot_sha256":snapshot_sha256, "wall_s":p.wall_s}
    return (type(header) is dict and header == {**header_required,"task":task_key}
            and type(completion) is dict and set(completion)=={"format","header_sha256","wall_ns","status","typed_method_use"}
            and completion["format"]==DOMAIN+"-completion"
            and completion["header_sha256"]==digest(header)
            and type(completion["wall_ns"]) is int and 0 <= completion["wall_ns"] < p.wall_s*10**9
            and completion["status"]=="adopted"
            and completion["typed_method_use"]==typed_use_ref
            and factual_record_sha256(header,completion)==match.capture_sha256)
