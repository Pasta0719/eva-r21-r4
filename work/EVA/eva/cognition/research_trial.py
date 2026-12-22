"""Paired exploratory calculation on admitted operands, never an adoption gate."""
from ..kernel import digest

SCOPE = "matched_local_exploration"
MAX_CASES = 6


def compile_pair(compile_cases, compiler, request, values, aliases, inherited,
                 batches, sent, refs):
    candidate = {k: request[k] for k in ("steps", "batch") if k in request}
    baseline = {**candidate, "steps": request["baseline_steps"]}
    if candidate.get("batch") and candidate["batch"]["last"] - candidate["batch"]["first"] + 1 > MAX_CASES:
        raise ValueError("research_pair_batch_limit")
    cand, ck = compile_cases(compiler, candidate, values, aliases, inherited, batches, sent, refs)
    base, bk = compile_cases(compiler, baseline, values, aliases, inherited, batches, sent, refs)
    if len(cand) != len(base) or len(cand) > MAX_CASES:
        raise ValueError("research_pair_case_count_mismatch")
    for c, b in zip(cand, base):
        if c[0] != b[0] or set(c[2]) != set(b[2]) or c[1]["output_type"] != b[1]["output_type"]:
            raise ValueError("research_pair_unmatched_scope")
    if ck == bk:
        raise ValueError("research_pair_identical_programs")
    # Swapping the arm labels is not a new measurement.
    key = digest([SCOPE, sorted([ck, bk])])
    return cand, base, ck, bk, key


def summarize(first, second, count):
    def arm(row):
        return (row["outputs"][0], row["steps"][0])

    if len(first) != 2 * count or first != second or any(
            r.get("error") or len(r.get("outputs", ())) != 1 or len(r.get("steps", ())) != 1
            or type(r["steps"][0]) is not int for r in first):
        raise ValueError("research_pair_not_reproducible")
    candidates = [arm(r) for r in first[:count]]
    controls = [arm(r) for r in first[count:]]
    agreements = sum(type(c[0]) is type(b[0]) and c[0] == b[0]
                     for c, b in zip(candidates, controls))
    return {"scope":SCOPE, "cases":count, "equal_outputs":agreements,
            "candidate_steps":sum(r[1] for r in candidates),
            "baseline_steps":sum(r[1] for r in controls),
            "criterion":"same_inputs_repeatable_outputs_and_dsl_steps",
            "correctness":"not_independently_evaluated", "adoption":"not_attempted"}


def eligible_sources(store, sources):
    """Reuse the ordinary experience boundary before recording a reference."""
    from . import inquiry_admission
    from .inquiry_threads import InquiryThreads
    from ..perception.documents import evaluation_refs

    if not sources or evaluation_refs(store, sources):
        return False
    extract = InquiryThreads(store, None).extract
    return all(type(source) is dict and source.get("origin", "observed_document") == "observed_document"
               and source.get("chunk_id") and extract(source) == source
               and inquiry_admission.unscoped(store, source) for source in sources)


def experience_projection(store, row, sources):
    """Bounded verified local summary, not authority and not evaluation data."""
    from . import stall_evidence
    summary=row.get("paired_research")
    if (not isinstance(summary,dict) or row.get("kind")!="measured_result" or
            row.get("status")!="reproduced" or not eligible_sources(store,sources)):
        return None
    receipt=store.get("operational",row.get("isolated_outcome_receipt",""),{})
    if (receipt.get("kind")!=stall_evidence.KIND or receipt.get("category")!="isolated_outcome"
            or receipt.get("status")!="reproduced" or receipt.get("session_id")!=row.get("session_id")
            or receipt.get("paired_research_hash")!=digest(summary)
            or receipt.get("execution_hash")!=row.get("execution_key")
            or receipt.get("evidence_locations")!=[stall_evidence.source(s) for s in sources]):
        return None
    declared={"scope":SCOPE,"criterion":"same_inputs_repeatable_outputs_and_dsl_steps",
              "correctness":"not_independently_evaluated","adoption":"not_attempted"}
    counts=("cases","equal_outputs","candidate_steps","baseline_steps")
    if (set(summary)!=set(declared).union(counts) or
            any(summary[k]!=v for k,v in declared.items()) or
            any(type(summary[k]) is not int or not 0<=summary[k]<=65536 for k in counts) or
            not 0<=summary["equal_outputs"]<=summary["cases"]<=MAX_CASES or summary["cases"]==0):
        return None
    return dict(summary)
