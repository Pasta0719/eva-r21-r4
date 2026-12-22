"""Private, bounded one-time inputs for a protected prospective assay.

Records consumption before scoring. A cancelled qualification is not a
certificate; its inputs are still spent. This is neither evaluator authority
nor an applicability or acceptance test.
"""
import hmac
import json
import re
import secrets

from eva.dsl import typecheck
from eva.kernel import canonical, digest
from eva.laboratory.guarded_input import TransactionalInput
from . import Task, input_signature
from .method_outcomes import Study

KEY = "typed-method-evaluation-exposure:private/1"
MAX_GROUPS = 8
MAX_INPUTS = 1024
MAX_STORED = 8192
_SHA = re.compile(r"[a-f0-9]{64}\Z")


class ExposureError(ValueError):
    pass


def reserve(store, study, replay, *, source_check):
    """Reserve the already approved partitions at the evaluator boundary.

    replay is the scope-validated reader's tuple of (inputs, reference).
    No oracle labels, source identifiers, or input values are persisted here.
    The caller may not place this call inside a larger abortable transaction.
    """
    if (type(study) is not Study or type(source_check) is not TransactionalInput
            or store.db.in_transaction):
        raise ExposureError("private_exposure_requires_top_level_guard")
    snapshot = json.loads(study.snapshot)
    if digest(snapshot) != study.protocol_id:
        raise ExposureError("private_exposure_scope_changed")
    designs = snapshot["designs"]
    if (not 2 <= len(designs) <= MAX_GROUPS or type(replay) is not tuple
            or len(replay) != len(designs)):
        raise ExposureError("private_exposure_incomplete_group")
    # Input equality is deliberately independent of the label, source ID and
    # submission order. Keep the existing numeric normalization contract.
    batch = []
    for saved, (inputs, _) in zip(designs, replay):
        task = Task(**saved["task"])
        if not task.training or not task.holdout or not inputs:
            raise ExposureError("private_exposure_incomplete_group")
        for value in [*(row[0] for row in task.training), *(row[0] for row in task.holdout), *inputs]:
            if not typecheck(value, task.input_type) or len(batch) >= MAX_INPUTS:
                raise ExposureError("private_exposure_invalid_input")
            batch.append(canonical(input_signature(value)).encode("utf-8"))
    with store.transaction(), store.local_experience():
        source_check()
        current = store.get("operational", KEY)
        if current is None:
            secret, spent = secrets.token_hex(32), []
        else:
            if (type(current) is not dict or set(current) != {"key", "spent", "_local_experience"}
                    or current["_local_experience"] is not True
                    or type(current["key"]) is not str or not _SHA.fullmatch(current["key"])
                    or type(current["spent"]) is not list or len(current["spent"]) > MAX_STORED
                    or any(type(v) is not str or not _SHA.fullmatch(v) for v in current["spent"])
                    or len(set(current["spent"])) != len(current["spent"])):
                raise ExposureError("private_exposure_ledger_damaged")
            secret, spent = current["key"], current["spent"]
        incoming = {hmac.digest(bytes.fromhex(secret), value, "sha256").hex() for value in batch}
        if len(incoming) != len(batch) or incoming.intersection(spent):
            raise ExposureError("private_exposure_input_already_used")
        if len(spent) + len(incoming) > MAX_STORED:
            raise ExposureError("private_exposure_scope_capacity")
        source_check()
        store.put("operational", KEY, {"key": secret, "spent": sorted(set(spent) | incoming),
                                      "_local_experience": True})
    # No deletion/undo on later timeout, stop or negative score.
