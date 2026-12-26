"""Editable draft for prepare_learning.

The mechanism fills only form: field duplication, default types, and the
standing collection wording, plus an acceptance preview computed by the
existing gate.  It never invents the task itself -- the intent text is
EVA's own words (its stated missing/goal, or a partial task it wrote),
and the draft is shown to EVA to confirm or edit before anything is
submitted.  Acceptance criteria are not relaxed here; the preview uses
the same criterion_acceptance the executor records after submission.
"""
from __future__ import annotations

LIMITS = dict(dataset=64, operation=160, criterion=160,
              collection=1000, method=4000, single_reason=600,
              prevention_action=600)
COLLECTION_DEFAULT = "独立評価側の供給を待つ"


def _clean(value, limit):
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())[:limit]


def draft_learning_task(intent="", partial=None):
    """(draft, filled_fields) or (None, []) when there is no intent.

    ``partial`` is whatever EVA already wrote; explicit values are kept
    verbatim (only whitespace-normalised and length-capped to the same
    limits the guide states).  Missing fields are derived from EVA's
    own intent wording, never from a catalogue of conclusions.
    """
    task = dict(partial) if isinstance(partial, dict) else {}
    filled = []
    intent = _clean(intent, LIMITS["criterion"])
    for field, limit in LIMITS.items():
        value = task.get(field)
        cleaned = _clean(value, limit) if field != "method" else (
            value.strip()[:limit] if isinstance(value, str) else "")
        if cleaned:
            task[field] = cleaned
        else:
            task[field] = ""
    if not task["criterion"] and task["operation"]:
        task["criterion"] = task["operation"]
        filled.append("criterion")
    if not task["criterion"] and intent:
        task["criterion"] = intent
        filled.append("criterion")
    if not task["criterion"]:
        return None, []
    if not task["operation"]:
        task["operation"] = task["criterion"]
        filled.append("operation")
    if not task["dataset"]:
        task["dataset"] = task["criterion"][:LIMITS["dataset"]]
        filled.append("dataset")
    if not task["collection"]:
        task["collection"] = COLLECTION_DEFAULT
        filled.append("collection")
    # Optional declared candidate link: keep only a short list of
    # id-shaped strings; presented-id validation happens in the
    # executor (signal_adapter.validate_candidate_ids).
    declared = task.get("candidate_ids")
    if isinstance(declared, list):
        cleaned = []
        for value in declared:
            if isinstance(value, str) and value.strip() \
                    and len(value.strip()) <= 96 \
                    and value.strip() not in cleaned:
                cleaned.append(value.strip())
        if cleaned:
            task["candidate_ids"] = cleaned[:3]
        else:
            task.pop("candidate_ids", None)
    else:
        task.pop("candidate_ids", None)
    for field in ("input_type", "output_type"):
        value = task.get(field)
        if not (isinstance(value, str) and value.strip()):
            task[field] = "texts"
            filled.append(field)
        else:
            task[field] = value.strip()
    return task, filled


def draft_packet(intent="", partial=None):
    """Packet projection: the draft plus what EVA still decides.

    Returns None when there is no intent to draft from, so the packet
    stays unchanged rather than carrying an empty promise.
    """
    task, filled = draft_learning_task(intent, partial)
    if task is None:
        return None
    from .session_prompt import criterion_acceptance
    acceptance = criterion_acceptance(task)
    return {
        "learning_task": task,
        "prefilled_fields": filled,
        "acceptance_preview": {
            "status": acceptance.get("status"),
            **({"canonical_criterion": acceptance["canonical_criterion"]}
               if acceptance.get("canonical_criterion") else {}),
            **({"reason": acceptance["reason"]}
               if acceptance.get("reason") else {}),
        },
        "note": ("下書き。prepare_learningを選ぶならこのlearning_taskを"
                 "そのまま使っても、直して送ってもよい。課題の中身は"
                 "EVAの判断で、受理可否は独立評価側が決める。"),
    }
