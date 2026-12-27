"""Review and sign one generated evaluation draft with the reviewer key.

The reviewer is a separate role from the issuer: this module re-checks
the draft (binding, splits, disjoint inputs, independently recomputed
answers) before any signature.  Manual signing still requires a human
confirmation phrase and has no --yes bypass.  Automatic signing is a
separate resident entry point (daily_supply_auto_review.py) that may
sign only under an explicit standing authorization and only when the
full mechanical check -- including request/policy/exposure binding and
answer-diversity checks -- passes.  Listing drafts is read-only.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from eva.kernel import canonical
from eva.cognition.daily_wire_exposure import CHECK
from daily_material_author import reference, reference_triple

HEX = re.compile(r"[0-9a-f]{64}")
SPLITS = ("training", "holdout", "replay")
AUTO_REVIEW_FORMAT = "eva-auto-review-standing/1"
AUTO_REVIEW_SCOPE = "mechanical-independent-review/1"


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
    comparison = draft.get("comparison")
    if comparison is not None:
        # The blind comparison split is signed material too: its
        # origin must be a fourth distinct provenance, its table a
        # holdout-labelled table of the same triple, answers
        # recomputed, inputs disjoint from every other split.
        origin = str((comparison or {}).get("provenance", "")
                     ).strip().casefold() \
            if isinstance(comparison, dict) else ""
        if len(origin) < 8 or origin in origins:
            problems.append("comparison_provenance_not_distinct")
        table = (comparison or {}).get("data") or {} \
            if isinstance(comparison, dict) else {}
        schema = table.get("schema") or {}
        triple = (schema.get("criterion"), schema.get("input_type"),
                  schema.get("output_type"))
        if table.get("split") != "holdout" \
                or triple != reference_triple(ref):
            problems.append("comparison_schema_or_split")
        rows = table.get("rows") or []
        if not isinstance(rows, list) or len(rows) != 8:
            problems.append(
                f"comparison_row_count_{len(rows) if isinstance(rows, list) else 'invalid'}")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, list) or len(row) != 2:
                    problems.append("comparison_row_shape")
                    continue
                seen_inputs.append(canonical(row[0]))
                try:
                    answer = reference(row[0], ref)
                except (ValueError, TypeError, KeyError):
                    problems.append("comparison_answer_uncomputable")
                else:
                    if answer != row[1]:
                        problems.append("comparison_answer_mismatch")
    if len(set(seen_inputs)) != len(seen_inputs):
        problems.append("inputs_overlap_across_splits")
    return problems


def auto_review_problems(root, envelope, request, profile=None):
    """Problems that must block automatic signing ([] = auto-signable).

    Everything check_draft() enforces, plus the bindings a human
    reviewer was implicitly trusted to notice: an explicit standing
    authorization for mechanical review, pinned and distinct
    issuer/reviewer keys, the draft still bound to a pending request
    and to the deployed standing policy, the protected inputs actually
    clear of the learner's exposure inventory, and answers diverse
    enough that a constant guess cannot pass.  The learner's declared
    answer is never used; answers are recomputed by check_draft().
    """
    root = Path(root).resolve()
    problems = check_draft(envelope, request)
    if not isinstance(envelope, dict):
        return problems
    draft = envelope.get("draft") or {}
    material = draft.get("material") or {}
    # Receipt binding: the unsigned receipt must name this request and
    # the same row counts the draft carries.
    receipt = envelope.get("receipt") or {}
    rows = {split: len((material.get(split) or {}).get("rows") or [])
            for split in SPLITS}
    comparison = draft.get("comparison")
    if isinstance(comparison, dict):
        rows["comparison"] = len(
            ((comparison.get("data") or {}).get("rows")) or [])
    if receipt.get("request") != request \
            or receipt.get("state") != "unsigned" \
            or receipt.get("rows") != rows:
        problems.append("receipt_binding")
    # Answer diversity and split atom separation: a test whose answers
    # are (nearly) constant, or whose protected inputs reuse the
    # training atoms, is a convenient test even if every answer is
    # individually correct.
    triple = reference_triple(envelope.get("reference"))
    from eva.cognition.daily_wire_exposure import typed_atoms
    atoms = {}
    review_splits = (*SPLITS, "comparison") \
        if isinstance(comparison, dict) else SPLITS
    for split in review_splits:
        split_rows = (((comparison.get("data") or {}).get("rows"))
                      if split == "comparison"
                      else (material.get(split) or {}).get("rows")) or []
        try:
            atoms[split] = set().union(
                *(typed_atoms(row[0]) for row in split_rows
                  if isinstance(row, list) and row)) if split_rows else set()
        except (ValueError, TypeError):
            problems.append(f"{split}_atoms_out_of_scope")
            atoms[split] = set()
        if split == "replay":
            continue
        answers = [canonical(row[1]) for row in split_rows
                   if isinstance(row, list) and len(row) == 2]
        # The same diversity predicate supply generation repairs
        # against, including intrinsically small answer spaces
        # (bool, sign selection) judged by their space and
        # document chains the rich shape probe measures as
        # two-valued, judged by both values appearing with the
        # minority in at least two of eight rows.
        from daily_material_author import answers_diverse
        if not answers_diverse(envelope.get("reference"), answers):
            if triple is not None and triple[2] == "bool":
                problems.append(f"{split}_answers_not_both_outcomes")
            else:
                problems.append(f"{split}_answers_not_diverse")
    if atoms.get("training") & (atoms.get("holdout", set())
                                 | atoms.get("replay", set())
                                 | atoms.get("comparison", set())):
        problems.append("protected_atoms_overlap_training")
    if atoms.get("holdout") & atoms.get("replay", set()):
        problems.append("protected_atoms_overlap_splits")
    if atoms.get("comparison", set()) & (atoms.get("holdout", set())
                                         | atoms.get("replay", set())):
        problems.append("protected_atoms_overlap_splits")
    # Standing authorization and pinned, distinct keys.  Automatic
    # signing without the operator's explicit standing grant is
    # refused; the grant names the exact reviewer key it covers.
    try:
        standing = load(root / "reviewer" / "auto-review-standing.json")
        reviewer_pub = (root / "public" / "reviewer.pub.hex") \
            .read_text(encoding="utf8").strip()
        issuer_pub = (root / "public" / "issuer.pub.hex") \
            .read_text(encoding="utf8").strip()
    except (OSError, ValueError):
        problems.append("auto_review_not_authorized")
        reviewer_pub = issuer_pub = None
        standing = None
    if standing is not None and (
            not isinstance(standing, dict)
            or standing.get("format") != AUTO_REVIEW_FORMAT
            or standing.get("scope") != AUTO_REVIEW_SCOPE
            or standing.get("reviewer_public_key") != reviewer_pub
            or not HEX.fullmatch(reviewer_pub or "")
            or reviewer_pub == issuer_pub):
        problems.append("auto_review_not_authorized")
    # Request, policy, and exposure binding.  The auto reviewer signs
    # only a draft that is still the pending request it claims to be,
    # under the deployed policy, with protected inputs the learner has
    # not been exposed to.
    if profile is None:
        problems.append("auto_review_profile_required")
        return problems
    profile = Path(profile).resolve()
    try:
        from daily_evaluation_supply import (
            _draft_exposure_clear, bounded_json, matching_reference,
            validate_standing_policy)
        catalogue, _ = bounded_json(
            profile / "evaluation-requests.json", 650_000)
        row = next((item for item in catalogue.get("requests") or []
                    if isinstance(item, dict)
                    and item.get("id") == request), None)
        policy, _ = bounded_json(
            root / "issuer" / "policy-standing.json", 32_000)
        exposure, _ = bounded_json(
            profile / "evaluation-exposure.json", 650_000)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        problems.append("auto_review_binding_unreadable")
        return problems
    if row is None or row.get("status") != "pending_independent_material" \
            or row.get("identity") != envelope.get("identity"):
        problems.append("request_not_pending_or_identity_mismatch")
        row = None
    if validate_standing_policy(policy, root / "issuer" / "records"):
        problems.append("standing_policy_invalid")
    elif row is not None and matching_reference(policy, row) \
            != envelope.get("reference"):
        problems.append("reference_not_authorized_for_request")
    if row is not None:
        anchors = draft.get("research_anchors")
        if not isinstance(anchors, list) \
                or sorted(set(anchors)) != sorted(set(row.get("sources")
                                                        or [])):
            problems.append("anchors_mismatch_request")
        if row.get("signal_anchor") \
                and draft.get("signal_anchor") != row["signal_anchor"]:
            problems.append("signal_anchor_mismatch_request")
        schema = (material.get("training") or {}).get("schema") or {}
        if schema.get("dataset") != (row.get("task") or {}).get("dataset"):
            problems.append("dataset_mismatch_request")
    from eva.cognition.daily_wire_exposure import FORMAT
    if exposure.get("status") == "incomplete" \
            or exposure.get("format") != FORMAT \
            or exposure.get("identity") != envelope.get("identity") \
            or request not in (exposure.get("requests") or []) \
            or type(exposure.get("calls")) is not int \
            or exposure.get("calls", 0) < 1 \
            or not _draft_exposure_clear(draft, exposure):
        problems.append("exposure_not_clear")
    return problems


def _signed_state(root, request, envelope):
    """signed only when the review binds this draft's candidate hash.

    A review file left over from an earlier candidate (e.g. before an
    expired-bundle reissue regenerated the draft) is ``signed_stale``,
    not signed: the current candidate still needs the reviewer's phrase.
    """
    reviewed = root / "reviewer" / "reviewed" / (request + ".review.json")
    if not reviewed.exists():
        return "pending"
    try:
        signed_envelope = load(reviewed) or {}
        approval = signed_envelope.get("approval") or {}
        reviewed_candidate = hashlib.sha256(
            canonical(signed_envelope["draft"]).encode()).hexdigest()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "signed_stale"
    candidate = envelope.get("candidate_sha256") \
        if isinstance(envelope, dict) else None
    try:
        draft_candidate = hashlib.sha256(
            canonical(envelope["draft"]).encode()).hexdigest()
    except (KeyError, TypeError, AttributeError):
        draft_candidate = None
    if approval.get("request") == request and candidate \
            and approval.get("candidate_sha256") == candidate \
            and reviewed_candidate == candidate \
            and draft_candidate == candidate:
        try:
            reviewer_pub = (root / "public" / "reviewer.pub.hex") \
                .read_text(encoding="utf8").strip()
            Ed25519PublicKey.from_public_bytes(
                bytes.fromhex(reviewer_pub)).verify(
                bytes.fromhex(signed_envelope["signature"]),
                canonical(approval).encode())
        except Exception:
            return "signed_stale"
        return "signed"
    return "signed_stale"


def list_drafts(root):
    """(request, state, reference, problems) per draft; read-only."""
    root = Path(root).resolve()
    drafts = root / "reviewer" / "drafts"
    rows = []
    for path in sorted(drafts.glob("*.draft.json")):
        request = path.name.removesuffix(".draft.json")
        try:
            envelope = load(path)
            rows.append((request, _signed_state(root, request, envelope),
                         envelope.get("reference"),
                         check_draft(envelope, request)))
        except (OSError, ValueError) as exc:
            rows.append((request, _signed_state(root, request, None), None,
                         ["unreadable:" + type(exc).__name__]))
    return rows


def _training_sample(material, limit=2):
    rows = ((material.get("training") or {}).get("rows") or [])[:limit]
    sample = []
    for row in rows:
        if isinstance(row, list) and len(row) == 2:
            sample.append({
                "input": json.dumps(row[0], ensure_ascii=False)[:300],
                "answer": json.dumps(row[1], ensure_ascii=False)[:300]})
    return sample


def _load_reviewer_key(root):
    """Reviewer private key, refusing symlinks and issuer-key reuse."""
    key_path = root / "reviewer" / "reviewer.pem"
    if key_path.is_symlink():
        raise SystemExit("refusing symlinked reviewer key")
    key = load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SystemExit("reviewer key is not Ed25519")
    issuer_pub = (root / "public" / "issuer.pub.hex").read_text(
        encoding="utf8").strip()
    reviewer_pub = (root / "public" / "reviewer.pub.hex").read_text(
        encoding="utf8").strip()
    public = key.public_key().public_bytes_raw().hex()
    if public == issuer_pub:
        raise SystemExit("reviewer key equals issuer key; refusing")
    if public != reviewer_pub:
        raise SystemExit("reviewer key does not match pinned public key")
    return key


def _write_signed(root, request, envelope, key):
    """Atomically write the signed envelope; True if newly signed."""
    draft = envelope.get("draft") or {}
    approval = {"format": "eva-daily-reviewed-material/1",
                "request": request,
                "identity": envelope["identity"],
                "candidate_sha256": envelope["candidate_sha256"],
                "decision": "approve_independent_material"}
    reviewed = root / "reviewer" / "reviewed"
    target = reviewed / (request + ".review.json")
    if target.exists() and not target.is_symlink():
        try:
            existing = load(target)
            if isinstance(existing, dict) \
                    and existing.get("approval") == approval \
                    and existing.get("draft") == draft:
                key.public_key().verify(
                    bytes.fromhex(existing["signature"]),
                    canonical(approval).encode())
                return target, False
        except Exception:
            pass
    signed = {"approval": approval, "draft": draft,
              "signature": key.sign(canonical(approval).encode()).hex()}
    reviewed.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".pending")
    temporary.write_bytes(canonical(signed).encode())
    temporary.replace(target)
    return target, True


def sign_draft(root, request, *, input_fn=input, out=print):
    """Review one draft and sign it after the human confirmation phrase.

    Returns the signed envelope path.  Raises SystemExit without signing
    when the draft has problems, the keys are not separated, or the
    phrase is not typed exactly (three attempts, then it stops).  An
    existing review for a different candidate -- the reissue path after
    an expired bundle -- is announced before the phrase and replaced
    only by that phrase; it never blocks re-signing forever.  Manual
    signing has no --yes bypass; automatic signing is the separate
    standing-authorized resident entry point.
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
    schema = (material.get("training") or {}).get("schema") or {}
    wording = (envelope.get("research") or envelope.get("general")
               or envelope.get("spec") or envelope.get("paraphrase") or {})
    out(json.dumps({
        "request": request,
        "identity": envelope.get("identity"),
        "reference": envelope.get("reference"),
        "criterion_triple": reference_triple(envelope.get("reference")),
        "dataset": envelope.get("dataset", schema.get("dataset")),
        "original_criterion": wording.get("original_criterion"),
        "operation": envelope.get("operation", wording.get("operation")),
        "paraphrase": envelope.get("paraphrase"),
        "spec": envelope.get("spec"),
        "research": envelope.get("research"),
        "general": envelope.get("general"),
        "research_anchors": draft.get("research_anchors"),
        "provenance": draft.get("provenance"),
        "rows": {split: len((material.get(split) or {}).get("rows") or [])
                 for split in SPLITS},
        "training_sample": _training_sample(material),
        "candidate_sha256": envelope.get("candidate_sha256"),
        "problems": problems,
    }, ensure_ascii=False, indent=2))
    if problems:
        raise SystemExit("refusing to sign: " + ", ".join(problems))
    key = _load_reviewer_key(root)
    reviewed = root / "reviewer" / "reviewed"
    target = reviewed / (request + ".review.json")
    if target.exists():
        try:
            existing = load(target)
        except (OSError, ValueError):
            existing = None
        existing_candidate = ((existing or {}).get("approval") or {}).get(
            "candidate_sha256")
        expected_approval = {
            "format": "eva-daily-reviewed-material/1", "request": request,
            "identity": envelope["identity"],
            "candidate_sha256": envelope["candidate_sha256"],
            "decision": "approve_independent_material"}
        signature_valid = False
        if isinstance(existing, dict) \
                and existing.get("approval") == expected_approval \
                and existing.get("draft") == draft:
            try:
                key.public_key().verify(
                    bytes.fromhex(existing["signature"]),
                    canonical(expected_approval).encode())
                signature_valid = True
            except Exception:
                signature_valid = False
        if signature_valid:
            out(f"already signed for this candidate: {target}")
            _report_remaining(root, out)
            return target
        out("a previous review exists for candidate "
            f"{existing_candidate}; signing this draft will replace it: "
            f"{target}")
    phrase = f"APPROVE {request[:8]}"
    for _attempt in range(3):
        try:
            typed = input_fn(
                f"Type '{phrase}' to sign this draft as the reviewer: "
            ).strip()
        except EOFError:
            raise SystemExit("not signed") from None
        if typed == phrase:
            break
        out("phrase did not match; nothing signed yet")
    else:
        raise SystemExit("not signed")
    target, _newly = _write_signed(root, request, envelope, key)
    out(f"signed: {target}")
    _report_remaining(root, out)
    return target


def auto_sign_draft(root, request, profile):
    """Sign one draft mechanically; (state, problems).

    state is "signed", "already_signed", or "refused".  Refusal never
    writes anything and names every blocking problem, so a draft that
    cannot be auto-signed stays visible instead of waiting silently.
    """
    root = Path(root).resolve()
    request = str(request).strip().lower()
    if not HEX.fullmatch(request):
        return "refused", ["request_id_invalid"]
    draft_path = root / "reviewer" / "drafts" / (request + ".draft.json")
    if draft_path.is_symlink() or not draft_path.is_file():
        return "refused", ["draft_not_found"]
    try:
        envelope = load(draft_path)
    except (OSError, ValueError) as exc:
        return "refused", ["draft_unreadable:" + type(exc).__name__]
    problems = auto_review_problems(root, envelope, request, profile)
    if problems:
        return "refused", problems
    try:
        key = _load_reviewer_key(root)
    except SystemExit as exc:
        return "refused", ["reviewer_key:" + str(exc)]
    except (OSError, ValueError) as exc:
        return "refused", ["reviewer_key_unreadable:" + type(exc).__name__]
    # Re-read and re-check immediately before signing: the candidate
    # signed must be the candidate checked, even if supply replaced
    # the draft in between.
    try:
        current = load(draft_path)
    except (OSError, ValueError):
        return "refused", ["draft_changed_during_review"]
    if current != envelope:
        return "refused", ["draft_changed_during_review"]
    _target, newly = _write_signed(root, request, envelope, key)
    return ("signed" if newly else "already_signed"), []


# Refusals that are about configuration, timing, or binding state, not
# draft content: fixing the configuration (or the request page rotating
# back, or the exposure snapshot refreshing) must let the same draft
# sign, so these are never quarantined and never accumulate toward the
# refusal cap.  A draft is quarantined only when at least one problem
# is about its content.  exposure_not_clear stays a content refusal:
# the draft's own inputs overlap the exposure inventory.
AUTO_REVIEW_CONFIG_PROBLEMS = frozenset({
    "auto_review_not_authorized", "auto_review_profile_required",
    "auto_review_binding_unreadable",
    "request_not_pending_or_identity_mismatch",
    "standing_policy_invalid", "reference_not_authorized_for_request",
    "anchors_mismatch_request", "signal_anchor_mismatch_request",
    "dataset_mismatch_request",
    "draft_not_found", "draft_changed_during_review",
    "request_id_invalid"})


def _is_transient_problem(problem):
    return problem in AUTO_REVIEW_CONFIG_PROBLEMS or problem.startswith(
        ("reviewer_key", "draft_unreadable", "auto_review_error"))


def _quarantine_refused(root, request, problems):
    """Move a content-refused draft aside and record why.

    Without this, supply keeps the same draft awaiting review and the
    reviewer refuses it every poll forever -- a silent stall.  The
    quarantined draft and the refusal ledger under reviewer/refused/
    let supply author a fresh, seed-varied candidate; after
    MAX_AUTO_REVIEW_REFUSALS, supply stops and names the reason.
    Returns True when the draft was quarantined.
    """
    if all(_is_transient_problem(problem) for problem in problems):
        return False
    from daily_evaluation_supply import (
        AUTO_REVIEW_REFUSAL_FORMAT, auto_review_refusal)
    drafts = root / "reviewer" / "drafts"
    draft_path = drafts / (request + ".draft.json")
    try:
        payload = draft_path.read_bytes()
        envelope = json.loads(payload)
    except (OSError, ValueError):
        return False
    candidate = envelope.get("candidate_sha256") \
        if isinstance(envelope, dict) else None
    if not isinstance(candidate, str) or not HEX.fullmatch(candidate):
        candidate = hashlib.sha256(payload).hexdigest()
    refused_dir = root / "reviewer" / "refused"
    refused_dir.mkdir(parents=True, exist_ok=True)
    ledger = auto_review_refusal(drafts, request) or {}
    # The same candidate refused again for the same content problems is
    # one refusal, not a new one: counting it repeatedly sealed supply
    # after a transient outage regenerated the identical draft.
    if ledger.get("last_candidate") == candidate \
            and ledger.get("last_problems") == list(problems):
        count = ledger.get("count", 1)
    else:
        count = ledger.get("count", 0) + 1
    record = {"format": AUTO_REVIEW_REFUSAL_FORMAT, "request": request,
              "count": count, "last_candidate": candidate,
              "last_problems": list(problems),
              "at": datetime.now(timezone.utc).isoformat()}
    # Ledger first, then move the draft: if the move fails, supply
    # still sees the refusal and replaces the refused candidate.
    tmp = refused_dir / (request + ".json.tmp")
    tmp.write_text(canonical(record), encoding="utf8")
    os.replace(tmp, refused_dir / (request + ".json"))
    os.replace(draft_path,
               refused_dir / (request + "." + candidate[:16]
                              + ".draft.json"))
    return True


def auto_review_once(root, profile):
    """One auto-review pass over every draft; summary dict.

    Per-draft isolation: one refused or unreadable draft never stops
    the others, and every refusal carries its reason codes.  A
    content-refused draft is quarantined so supply authors a fresh
    candidate instead of the same draft being refused forever.
    """
    root = Path(root).resolve()
    signed = already = 0
    refused = {}
    drafts = root / "reviewer" / "drafts"
    for path in sorted(drafts.glob("*.draft.json")) \
            if drafts.is_dir() else []:
        request = path.name.removesuffix(".draft.json")
        try:
            state, problems = auto_sign_draft(root, request, profile)
        except Exception as exc:  # keep reviewing the rest
            state, problems = "refused", [
                "auto_review_error:" + type(exc).__name__]
        if state == "signed":
            signed += 1
        elif state == "already_signed":
            already += 1
        else:
            refused[request] = problems
            try:
                _quarantine_refused(root, request, problems)
            except OSError:
                pass  # refusal still named; next poll retries
    return {"auto_review_signed": signed,
            "auto_review_already_signed": already,
            "auto_review_refused": refused}


def _report_remaining(root, out):
    remaining = [(request, state, ref)
                 for request, state, ref, _problems in list_drafts(root)
                 if state != "signed"]
    if remaining:
        out("remaining drafts awaiting review:")
        for request, state, ref in remaining:
            out(f"  {request} {state} {ref}")
    else:
        out("no drafts remaining awaiting review")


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
