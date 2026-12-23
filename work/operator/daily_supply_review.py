"""Review and sign one generated evaluation draft with the reviewer key.

Repository version of the deployment proposal script.  The reviewer is a
separate role from the issuer: this module re-checks the draft (binding,
splits, disjoint inputs, independently recomputed answers) and signs only
after a human types the confirmation phrase.  It never signs automatically
and has no --yes bypass; listing drafts is read-only.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from eva.kernel import canonical
from eva.cognition.daily_wire_exposure import CHECK
from daily_material_author import reference, reference_triple

HEX = re.compile(r"[0-9a-f]{64}")
SPLITS = ("training", "holdout", "replay")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def check_draft(envelope, request):
    """Problems with a generated draft envelope ([] = signable).

    The checks mirror what supply will enforce on the signed envelope, so
    a draft that passes here is not silently ignored later: candidate hash
    binding, exact triple per split, 8 rows per split, replay rows without
    answers, answers recomputed by the independent oracle, inputs disjoint
    across splits, three distinct provenances, exposure check present, and
    non-exposure not pre-attested by the issuer.
    """
    problems = []
    if not isinstance(envelope, dict):
        return ["envelope_not_object"]
    if envelope.get("format") != "eva-daily-generated-draft/1":
        problems.append("format")
    if envelope.get("request") != request or not HEX.fullmatch(request or ""):
        problems.append("request_binding")
    if not isinstance(envelope.get("identity"), str) or not envelope["identity"]:
        problems.append("identity")
    ref = envelope.get("reference")
    if reference_triple(ref) is None:
        problems.append("reference")
        return problems
    paraphrase = envelope.get("paraphrase")
    if paraphrase is not None:
        # The reviewer sees and re-derives the wording->meaning mapping;
        # a draft whose original wording does not map to the reference
        # criterion is not signable.
        from daily_material_author import REFERENCES
        from eva.cognition.criterion_paraphrase import canonicalize_criterion
        triple = reference_triple(ref)
        wording = ((paraphrase or {}).get("operation")
                   if isinstance(paraphrase, dict)
                   and paraphrase.get("mapped_from") == "operation"
                   else (paraphrase or {}).get("original_criterion"))
        mapped, _status = canonicalize_criterion(
            wording, triple[1], triple[2], tuple(REFERENCES.values())) \
            if isinstance(paraphrase, dict) else (None, "unmapped")
        if mapped != triple[0] and isinstance(paraphrase, dict):
            # Older envelopes may not carry mapped_from; try the operation
            # wording too, exactly as supply re-derives it.
            mapped, _status = canonicalize_criterion(
                paraphrase.get("operation"), triple[1], triple[2],
                tuple(REFERENCES.values()))
        if (not isinstance(paraphrase, dict)
                or mapped != triple[0]
                or paraphrase.get("canonical_criterion") != triple[0]
                or paraphrase.get("mapper") != "deterministic-synonym/1"):
            problems.append("paraphrase_mapping")
    spec = envelope.get("spec")
    if spec is not None:
        # The reviewer sees the authored expression and the original
        # wording, and re-derives the spec from that wording; a spec
        # the extraction does not reproduce is not signable.  Answers
        # below are recomputed by the dual oracle either way.
        from eva.cognition.criterion_spec import spec_from_wording
        triple = reference_triple(ref)
        derived = None
        if isinstance(spec, dict) and triple is not None:
            for wording in (spec.get("original_criterion"),
                            spec.get("operation")):
                derived, _status = spec_from_wording(
                    wording, triple[1], triple[2])
                if derived == ref:
                    break
        if (not isinstance(spec, dict) or derived != ref
                or spec.get("canonical_criterion") != ref
                or spec.get("grammar") != "spec/1"):
            problems.append("spec_mapping")
    elif isinstance(ref, str) and ref.startswith("spec/1:"):
        problems.append("spec_mapping")
    research = envelope.get("research")
    if research is not None:
        # The reviewer sees the original research wording and re-derives
        # the extraction/comparison kind; a kind the wording does not
        # reproduce is not signable.  Answers are recomputed below.
        from eva.cognition.criterion_research import research_from_wording
        triple = reference_triple(ref)
        derived = None
        if isinstance(research, dict) and triple is not None:
            derived, _status = research_from_wording(
                research.get("original_criterion"),
                research.get("operation"), triple[1], triple[2])
        if (not isinstance(research, dict) or derived != ref
                or research.get("canonical_criterion") != ref
                or research.get("grammar") != "research/1"):
            problems.append("research_mapping")
    elif isinstance(ref, str) and ref.startswith("research/1:"):
        problems.append("research_mapping")
    general = envelope.get("general")
    if general is not None:
        # The reviewer sees the original wording and re-derives the
        # general family; a family the wording does not reproduce is
        # not signable.  Answers are recomputed below.
        from eva.cognition.criterion_general import general_from_wording
        triple = reference_triple(ref)
        derived = None
        if isinstance(general, dict) and triple is not None:
            derived, _status = general_from_wording(
                general.get("original_criterion"),
                general.get("operation"), triple[1], triple[2])
        if (not isinstance(general, dict) or derived != ref
                or general.get("canonical_criterion") != ref
                or general.get("grammar") != "general/1"):
            problems.append("general_mapping")
    elif isinstance(ref, str) and ref.startswith("general/1:"):
        problems.append("general_mapping")
    draft = envelope.get("draft") or {}
    if not isinstance(draft, dict):
        return problems + ["draft_not_object"]
    candidate = hashlib.sha256(canonical(draft).encode()).hexdigest()
    if envelope.get("candidate_sha256") != candidate:
        problems.append("candidate_sha256")
    if (envelope.get("receipt") or {}).get("candidate_sha256") != candidate:
        problems.append("receipt_candidate_sha256")
    if draft.get("non_exposure_attested") is not False:
        problems.append("non_exposure_attested_must_be_false_before_review")
    if draft.get("exposure_check") != CHECK:
        problems.append("exposure_check")
    anchors = draft.get("research_anchors")
    signal_anchor = envelope.get("signal_anchor") or draft.get("signal_anchor")
    signal_bound = (isinstance(signal_anchor, str)
                    and HEX.fullmatch(signal_anchor)
                    and draft.get("signal_anchor") == signal_anchor)
    if (not isinstance(anchors, list)
            or (not anchors and not signal_bound)
            or any(not isinstance(item, str) or not HEX.fullmatch(item)
                   for item in anchors)):
        problems.append("research_anchors")
    provenance = draft.get("provenance") or {}
    origins = [str(provenance.get(split, "")).strip().casefold()
               for split in SPLITS]
    if len(set(origins)) != 3 or any(len(origin) < 8 for origin in origins):
        problems.append("provenance_not_three_distinct_origins")
    material = draft.get("material") or {}
    seen_inputs = []
    for split in SPLITS:
        table = material.get(split) or {}
        schema = table.get("schema") or {}
        triple = (schema.get("criterion"), schema.get("input_type"),
                  schema.get("output_type"))
        if table.get("split") != split or triple != reference_triple(ref):
            problems.append(f"{split}_schema_or_split")
            continue
        rows = table.get("rows") or []
        if not isinstance(rows, list) or len(rows) != 8:
            problems.append(
                f"{split}_row_count_{len(rows) if isinstance(rows, list) else 'invalid'}")
            if not isinstance(rows, list):
                continue
        for row in rows:
            if not isinstance(row, list) or not row:
                problems.append(f"{split}_row_shape")
                continue
            seen_inputs.append(canonical(row[0]))
            if split == "replay":
                if len(row) != 1:
                    problems.append("replay_row_must_have_no_answer")
            elif len(row) != 2:
                problems.append(f"{split}_row_shape")
            else:
                try:
                    answer = reference(row[0], ref)
                except (ValueError, TypeError, KeyError):
                    problems.append(f"{split}_answer_uncomputable")
                else:
                    if answer != row[1]:
                        problems.append(f"{split}_answer_mismatch")
    if len(set(seen_inputs)) != len(seen_inputs):
        problems.append("inputs_overlap_across_splits")
    return problems


def list_drafts(root):
    """(request, state, reference, problems) per draft; read-only."""
    root = Path(root).resolve()
    drafts = root / "reviewer" / "drafts"
    reviewed = root / "reviewer" / "reviewed"
    rows = []
    for path in sorted(drafts.glob("*.draft.json")):
        request = path.name.removesuffix(".draft.json")
        state = ("signed" if (reviewed / (request + ".review.json")).exists()
                 else "pending")
        try:
            envelope = load(path)
            rows.append((request, state, envelope.get("reference"),
                         check_draft(envelope, request)))
        except (OSError, ValueError) as exc:
            rows.append((request, state, None,
                         ["unreadable:" + type(exc).__name__]))
    return rows


def sign_draft(root, request, *, input_fn=input, out=print):
    """Review one draft and sign it after the human confirmation phrase.

    Returns the signed envelope path.  Raises SystemExit without signing
    when the draft has problems, the keys are not separated, a different
    review already exists, or the phrase is not typed exactly.
    """
    root = Path(root).resolve()
    request = str(request).strip().lower()
    if not HEX.fullmatch(request):
        raise SystemExit("request must be a 64-hex request id")
    draft_path = root / "reviewer" / "drafts" / (request + ".draft.json")
    if draft_path.is_symlink() or not draft_path.is_file():
        raise SystemExit(f"draft not found: {draft_path}")
    envelope = load(draft_path)
    problems = check_draft(envelope, request)
    draft = envelope.get("draft") or {}
    material = draft.get("material") or {}
    out(json.dumps({
        "request": request,
        "identity": envelope.get("identity"),
        "reference": envelope.get("reference"),
        "criterion_triple": reference_triple(envelope.get("reference")),
        "paraphrase": envelope.get("paraphrase"),
        "spec": envelope.get("spec"),
        "research_anchors": draft.get("research_anchors"),
        "provenance": draft.get("provenance"),
        "rows": {split: len((material.get(split) or {}).get("rows") or [])
                 for split in SPLITS},
        "candidate_sha256": envelope.get("candidate_sha256"),
        "problems": problems,
    }, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit("refusing to sign: " + ", ".join(problems))
    key_path = root / "reviewer" / "reviewer.pem"
    if key_path.is_symlink():
        raise SystemExit("refusing symlinked reviewer key")
    key = load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SystemExit("reviewer key is not Ed25519")
    issuer_pub = (root / "public" / "issuer.pub.hex").read_text(
        encoding="utf8").strip()
    if key.public_key().public_bytes_raw().hex() == issuer_pub:
        raise SystemExit("reviewer key equals issuer key; refusing")
    phrase = f"APPROVE {request[:8]}"
    typed = input_fn(
        f"Type '{phrase}' to sign this draft as the reviewer: ").strip()
    if typed != phrase:
        raise SystemExit("not signed")
    approval = {"format": "eva-daily-reviewed-material/1", "request": request,
                "identity": envelope["identity"],
                "candidate_sha256": envelope["candidate_sha256"],
                "decision": "approve_independent_material"}
    signed = {"approval": approval, "draft": draft,
              "signature": key.sign(canonical(approval).encode()).hex()}
    reviewed = root / "reviewer" / "reviewed"
    reviewed.mkdir(parents=True, exist_ok=True)
    target = reviewed / (request + ".review.json")
    if target.exists():
        if load(target) == signed:
            out(f"already signed identically: {target}")
            return target
        raise SystemExit(
            f"a different review already exists; inspect manually: {target}")
    temporary = target.with_suffix(".pending")
    temporary.write_bytes(canonical(signed).encode())
    temporary.replace(target)
    out(f"signed: {target}")
    return target


def main(argv=None, *, input_fn=input, out=print):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="evaluator root, e.g. C:\\EVA-Eval")
    parser.add_argument("--request",
                        help="request id (64 hex); omit to list pending drafts")
    args = parser.parse_args(argv)
    if not args.request:
        for request, state, ref, problems in list_drafts(args.root):
            out(f"{request} {state} {ref} "
                "problems=" + ",".join(problems or ["none"]))
        return 0
    sign_draft(args.root, args.request, input_fn=input_fn, out=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
