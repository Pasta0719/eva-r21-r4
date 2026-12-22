"""Evaluator-only adapter. Does not issue a reservation or a decision."""
from daily_evaluation_supply import reviewed_material
from daily_training_supply import screened
from eva.cognition.daily_training_nomination import decode
from eva.learning import Task
from eva.kernel import canonical,digest
from pathlib import Path
import time


def bound_task(row, nomination, reviewed_dir, reviewer, issuer, ledger, exposure, *, now=None):
    # All access paths and pins originate at the independent host, not at the learner.
    if reviewer.public_bytes_raw()==issuer.public_bytes_raw():
        raise ValueError("separate_keys_required")
    if row.get("resume_when")!="protected_assessment" or row["id"]!=digest(
            [row["session"],row["task"],row["sources"],"protected_training/1"]):
        raise ValueError("unbound_request")
    issued=ledger.execute("SELECT scope,material,body FROM delivery WHERE id=?",(row["id"],)).fetchone()
    if not issued or issued[0]!=digest(row):
        raise ValueError("unknown_delivery")
    approved=reviewed_material(Path(reviewed_dir).resolve(strict=True),reviewer,row)
    if not screened(row,exposure,approved) or approved[0]!=issued[1]:
        raise ValueError("review_or_exposure_changed")
    visible=decode(issued[2].encode(),issuer,row,int(time.time()) if now is None else now)
    if (canonical(visible.training)!=canonical(approved[1]["material"]["training"]["rows"])
        or canonical(visible.training)!=canonical(nomination.training)
        or (visible.key,visible.description,visible.input_type,visible.output_type)!=
            (nomination.task,nomination.description,nomination.input_type,nomination.output_type)):
        raise ValueError("training_binding_changed")
    task=Task(visible.key,visible.description,visible.input_type,visible.output_type,
        visible.training,approved[1]["material"]["holdout"]["rows"])
    # Revalidate the exact private split against both published training and reuse inputs.
    from eva.learning import input_signature
    task.validate()
    signatures=[input_signature(pair[0]) for split in ("training","holdout","replay")
                for pair in approved[1]["material"][split]["rows"]]
    if len(set(signatures))!=len(signatures):
        raise ValueError("bound_task_overlap")
    return task
