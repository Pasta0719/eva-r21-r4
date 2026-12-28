"""Optional evaluator-owned supply from an already approved independent pool.

Deployment helpers (provision / review / check) share the standing-policy
validation in this module so the criteria enforced at provision time, at
check time, and at supply time cannot drift apart.  The criteria themselves
are unchanged: exact (criterion, input_type, output_type) triple against a
pre-approved semantic kind, dual-implementation oracle, exposure screening,
single use via the ledger, and a separate reviewer signature for generated
drafts.  This process never signs a review (it holds only the issuer key)
and never widens an approval scope; signing is the separate auto-reviewer
resident under its standing grant, or manual phrase signing.  The only
scope change is an explicit operator-run provision grant.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

from cryptography.hazmat.primitives.serialization import load_pem_private_key
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from eva.cognition.independent_material import SPLITS
from eva.cognition.daily_wire_exposure import CHECK, FORMAT, literal, typed_atoms
from eva.kernel import canonical, digest
from eva.learning import Task, input_signature
from eva.perception.example_manifest import parse_table, unique
from eva.research.public_lane import publish


def bounded_json(path, limit):
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("approved_item_too_large")
    return json.loads(payload, object_pairs_hook=unique), hashlib.sha256(payload).hexdigest()


STANDING_SCOPE = "standing-domain/1"
# Automatic-review refusals: the reviewer quarantines a draft whose
# content fails the mechanical re-check and records why under
# reviewer/refused/.  Supply then authors a fresh candidate (varied by
# the refused candidate, like an expired bundle) instead of leaving
# the same refused draft awaiting review forever.  After this many
# refusals for one request, supply stops regenerating and names the
# reason in the queue, so the stall is visible instead of silent.
MAX_AUTO_REVIEW_REFUSALS = 5
AUTO_REVIEW_REFUSAL_FORMAT = "eva-auto-review-refusal/1"


def auto_review_refusal(draft_dir, request):
    """Refusal ledger for one request, or None when never refused."""
    path = Path(draft_dir).parent / "refused" / (str(request) + ".json")
    try:
        ledger, _ = bounded_json(path, 32_000)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not isinstance(ledger, dict) \
            or ledger.get("format") != AUTO_REVIEW_REFUSAL_FORMAT \
            or ledger.get("request") != request \
            or type(ledger.get("count")) is not int \
            or ledger["count"] < 1:
        return None
    return ledger


# Problems that are about configuration, timing, or binding state rather
# than draft content.  A refusal ledger recording only these (written
# before the reviewer learned to distinguish them) must not seal supply
# after the configuration is fixed.
TRANSIENT_REVIEW_PROBLEMS = frozenset({
    "auto_review_not_authorized", "auto_review_profile_required",
    "auto_review_binding_unreadable",
    "request_not_pending_or_identity_mismatch",
    "standing_policy_invalid", "reference_not_authorized_for_request",
    "anchors_mismatch_request", "signal_anchor_mismatch_request",
    "dataset_mismatch_request", "draft_not_found",
    "draft_changed_during_review", "request_id_invalid"})


def _transient_refusal(ledger):
    problems = ledger.get("last_problems") or []
    return bool(problems) and all(
        problem in TRANSIENT_REVIEW_PROBLEMS
        or str(problem).startswith(("reviewer_key", "draft_unreadable",
                                    "auto_review_error"))
        for problem in problems)


LEGACY_SCOPE = "typed-total-function/1"
# Full composition authorization: chains of up to 4 type-matching base
# kinds plus parameterized numeric steps (see daily_material_author).
# A policy without this field authorizes enumerated kinds only; widening
# to composition is the operator's explicit provision --sync-references.
FULL_COMPOSITION = {"max_steps": 4, "parameterized": True}


def policy_composition(policy):
    """(max_steps, parameterized) a policy authorizes, or None."""
    composition = policy.get("composition") if isinstance(policy, dict) else None
    if not isinstance(composition, dict):
        return None
    max_steps = composition.get("max_steps")
    if type(max_steps) is not int or not 2 <= max_steps <= 4:
        return None
    if type(composition.get("parameterized")) is not bool:
        return None
    return max_steps, composition["parameterized"]


def composition_drift(policy):
    """True when implemented composition breadth is not yet authorized."""
    return policy_composition(policy) != (4, True)


# Paraphrase authorization: free wording may be mapped onto a canonical
# kind by the deterministic synonym mapper, but only when the standing
# policy explicitly authorizes that mapper version.  Widening is the
# operator's explicit provision --authorize-paraphrase; without it,
# paraphrased requests are held exactly as before.
FULL_PARAPHRASE = {"mapper": "deterministic-synonym/1", "version": 1}


def policy_paraphrase(policy):
    """True when the policy authorizes the implemented paraphrase mapper."""
    value = policy.get("paraphrase") if isinstance(policy, dict) else None
    return value == FULL_PARAPHRASE


def paraphrase_drift(policy):
    """True when paraphrase mapping is implemented but not authorized."""
    return not policy_paraphrase(policy)


# Authored-kind authorization: a task outside the enumerated kinds may
# be stated as a bounded typed expression (criterion_spec) or extracted
# from plain wording for common new meanings, but only when the standing
# policy explicitly authorizes that grammar version.  Widening is the
# operator's explicit provision --authorize-spec; without it, authored
# requests are held exactly as before.  The reviewer signature on the
# generated draft remains required either way.
FULL_SPEC = {"grammar": "spec/1", "version": 1}


def policy_spec(policy):
    """True when the policy authorizes authored spec kinds."""
    value = policy.get("spec_authoring") if isinstance(policy, dict) else None
    return value == FULL_SPEC


def spec_drift(policy):
    """True when authored kinds are implemented but not authorized."""
    return not policy_spec(policy)


# Research extraction/comparison authorization: document tasks (extract
# conditions from several documents, list agreement/divergence) are
# evaluable on unseen synthetic documents with planted fields.  Only
# sensibility/preference wording stays outside.  Widening is the
# operator's explicit provision --authorize-research; the reviewer
# signature on the generated draft remains required either way.
FULL_RESEARCH = {"grammar": "research/1", "version": 1}


def policy_research(policy):
    """True when the policy authorizes research extraction/comparison."""
    value = policy.get("research_authoring") if isinstance(policy, dict) else None
    return value == FULL_RESEARCH


def research_drift(policy):
    """True when research kinds are implemented but not authorized."""
    return not policy_research(policy)


# General evaluation authorization: every task not decided by
# sensibility/preference is evaluable on an unseen prose world (summary,
# inference, explanation, verification, planning, procedure, prediction,
# selection, decision, translation, contradiction/missing detection, and
# the cited-claims decomposition fallback for anything else).  Widening
# is the operator's explicit provision --authorize-general; reviewer
# signing on the generated draft remains required either way (auto reviewer or manual).
FULL_GENERAL = {"grammar": "general/1", "version": 1}


def policy_general(policy):
    """True when the policy authorizes general non-taste evaluation."""
    value = policy.get("general_authoring") if isinstance(policy, dict) else None
    return value == FULL_GENERAL


def general_drift(policy):
    """True when general evaluation is implemented but not authorized."""
    return not policy_general(policy)


def _derive_canonical(criterion, operation, source, target):
    """Wording -> canonical kind, in the learner acceptance order.

    This is the supply-side mirror of criterion_acceptance() in
    session_prompt.py, step for step, so a task the learner side accepts
    is derived to the same kind here (and vice versa): exact triple,
    paraphrase (criterion wording, then operation wording; only when the
    mapped triple is itself authorized, otherwise fall through), authored
    spec (criterion, then operation), then declared general
    (plan/1:<family>, exact canonical name or reference id) over
    research cues.  A stated calculation composition that the
    acceptance side holds as degenerate is held here too, in the
    same position, instead of falling through to paraphrase, spec,
    research or general as a neighbouring kind.  Returns (canonical,
    paraphrased); paraphrased is True whenever the kind was re-derived
    from free wording rather than stated as an exact canonical triple.
    """
    from daily_material_author import (
        REFERENCES, composition_steps_raw, parse_triple)
    from eva.cognition.criterion_paraphrase import canonicalize_criterion
    from eva.cognition.criterion_research import research_from_wording
    from eva.cognition.criterion_spec import spec_from_wording
    from eva.cognition.criterion_general import (
        chain_from_wording, chain_reference_id)
    for wording in (criterion, operation):
        acts, chain_error = chain_from_wording(wording)
        if acts:
            return chain_reference_id(acts), True
        if chain_error:
            return None, False
    # Degenerate calculation composition gate, mirroring
    # criterion_acceptance(): every part names a calculation step but
    # the composition is adjacent-identical, type-mismatched,
    # statically degenerate, or constant on probes.  Held, never
    # silently supplied as claims or any other neighbouring kind.
    for wording in (criterion, operation):
        if isinstance(wording, str) and "→" in wording \
                and composition_steps_raw(wording) is not None \
                and parse_triple(wording, source, target) is None:
            return None, False
    triples = tuple(REFERENCES.values())
    if (criterion, source, target) in triples \
            or parse_triple(criterion, source, target) is not None:
        return criterion, False
    canonical, _mapping = canonicalize_criterion(
        criterion, source, target, triples)
    if canonical is None and operation:
        canonical, _mapping = canonicalize_criterion(
            operation, source, target, triples)
    if canonical is not None and "→" in canonical \
            and composition_steps_raw(canonical) is not None \
            and parse_triple(canonical, source, target) is None:
        # Paraphrase landed on a degenerate composition: same gate,
        # same held result as the acceptance side.
        return None, False
    if canonical is not None and (
            (canonical, source, target) in triples
            or parse_triple(canonical, source, target) is not None):
        return canonical, True
    spec, _spec_status = spec_from_wording(criterion, source, target)
    if spec is None and operation:
        spec, _spec_status = spec_from_wording(operation, source, target)
    if spec is not None:
        return spec, True
    from eva.cognition.criterion_general import general_from_wording
    general, _general_status = general_from_wording(
        criterion, operation, source, target)
    if general is not None:
        # Declared general evaluation wins over research cues: the
        # proposer stated how the task is checked.
        return general, True
    research, _research_status = research_from_wording(
        criterion, operation, source, target)
    if research is not None:
        return research, True
    return None, False


def row_canonical_criterion(row):
    """Canonical criterion for a request row, re-derived operator-side.

    Returns (canonical, paraphrased).  The learner's canonical string is
    never trusted: when the original wording is carried, the derivation
    is recomputed from that wording (with the operation wording, exactly
    as acceptance derived it) and must reproduce the stated criterion;
    a legacy row whose criterion is itself free wording is derived
    directly.  (None, True) when an original is carried but does not
    reproduce the stated criterion, (None, False) when nothing maps.
    """
    task = row.get("task") or {}
    source, target = task.get("input_type"), task.get("output_type")
    original = task.get("criterion_original")
    if original:
        derived, paraphrased = _derive_canonical(
            original, task.get("operation"), source, target)
        if derived is not None and derived == task.get("criterion"):
            return derived, paraphrased
        return None, True
    return _derive_canonical(
        task.get("criterion"), task.get("operation"), source, target)


def domain_references(policy):
    """Semantic kinds a generated-domain policy authorizes, in policy order.

    A standing-domain/1 policy names meaning kinds (``references``, or a
    single ``reference``); it never enumerates research source IDs or the
    learner's free-text operation wording, so an unknown source or a new
    phrasing of the same meaning still matches.  Legacy policies keep their
    single reference plus the enumerated checks in matching_reference().
    """
    refs = policy.get("references")
    if refs is None:
        refs = [policy.get("reference")]
    if (not isinstance(refs, list) or not refs or len(refs) > 64
            or any(not isinstance(ref, str) for ref in refs)):
        return []
    return list(dict.fromkeys(refs))


def validate_standing_policy(policy, records_root=None, *, allow_legacy=False):
    """Problems with a generated-domain policy, as stable codes ([] = valid).

    This is the single validation shared by provision, check, the supply
    startup preflight, policy reload, and generate_domain(), so a policy
    accepted in one place is accepted everywhere.  It checks the approval
    scope shape only; it never widens it.  With ``records_root`` the pinned
    banks are also loaded and checked for separation (distinct nonzero
    32-byte seeds, distinct origins, split binding), exactly as generation
    requires.  Legacy enumerated policies are only accepted when the caller
    explicitly allows them (the supply path); provision/check deal in
    standing-domain/1 only.
    """
    from daily_material_author import REFERENCES, HEX, exact
    problems = []
    if not isinstance(policy, dict):
        return ["policy_not_object"]
    if policy.get("format") != "eva-generated-domain/1":
        problems.append("policy_format")
    scope = policy.get("scope")
    if scope != STANDING_SCOPE and not (allow_legacy and scope == LEGACY_SCOPE):
        problems.append("policy_scope")
    refs = policy.get("references")
    if refs is None and allow_legacy:
        refs = [policy.get("reference")]
    if (not isinstance(refs, list) or not refs or len(refs) > 64
            or any(not isinstance(ref, str) for ref in refs)):
        problems.append("policy_references")
        refs = []
    else:
        if len(set(refs)) != len(refs):
            problems.append("policy_references_duplicate")
        if any(ref not in REFERENCES for ref in refs):
            problems.append("policy_references_unknown")
    if scope == STANDING_SCOPE and "composition" in policy and (
            policy_composition(policy) is None
            or set(policy["composition"]) != {"max_steps", "parameterized"}):
        problems.append("policy_composition")
    if scope == STANDING_SCOPE and "paraphrase" in policy and \
            not policy_paraphrase(policy):
        problems.append("policy_paraphrase")
    if scope == STANDING_SCOPE and "spec_authoring" in policy and \
            not policy_spec(policy):
        problems.append("policy_spec_authoring")
    if scope == STANDING_SCOPE and "research_authoring" in policy and \
            not policy_research(policy):
        problems.append("policy_research_authoring")
    if scope == STANDING_SCOPE and "general_authoring" in policy and \
            not policy_general(policy):
        problems.append("policy_general_authoring")
    if scope == LEGACY_SCOPE:
        operations = policy.get("operations")
        if (not isinstance(operations, list) or not operations
                or any(not isinstance(item, str) or not item.strip()
                       for item in operations)):
            problems.append("policy_operations")
        sources = policy.get("approved_sources")
        if (not isinstance(sources, list) or not sources
                or any(not isinstance(item, str) or not HEX.fullmatch(item)
                       for item in sources)):
            problems.append("policy_approved_sources")
    if not isinstance(policy.get("context"), str) or not policy["context"].strip():
        problems.append("policy_context")
    if policy.get("metric") != "existing-protected-lab/1":
        problems.append("policy_metric")
    if policy.get("generation") != "bounded-disjoint/1":
        problems.append("policy_generation")
    if policy.get("exposure_inventory") != "stopped-wire/1":
        problems.append("policy_exposure_inventory")
    if not isinstance(policy.get("basis"), str) or not policy["basis"].strip():
        problems.append("policy_basis")
    banks = policy.get("banks")
    if not isinstance(banks, dict):
        problems.append("policy_banks")
        return problems
    splits = set(banks)
    if not set(SPLITS) <= splits or not splits <= {*SPLITS, "comparison"}:
        problems.append("policy_banks_splits")
    for split in sorted(splits & {*SPLITS, "comparison"}):
        spec = banks.get(split)
        if (not isinstance(spec, dict)
                or not isinstance(spec.get("file"), str)
                or not isinstance(spec.get("sha256"), str)
                or not HEX.fullmatch(spec["sha256"])):
            problems.append(f"policy_bank_spec_{split}")
    if records_root is not None and not problems:
        seeds, origins = set(), set()
        for split in sorted(splits):
            try:
                bank, _ = exact(Path(records_root), banks[split])
                seed = bytes.fromhex(bank["seed"])
                origin = bank["origin"].strip().casefold()
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                problems.append(f"policy_bank_unreadable_{split}")
                continue
            if bank.get("split") != split:
                problems.append(f"policy_bank_split_{split}")
            if len(seed) != 32 or seed == bytes(32) or seed in seeds:
                problems.append(f"policy_bank_seed_{split}")
            if not 8 <= len(origin) <= 170 or origin in origins:
                problems.append(f"policy_bank_origin_{split}")
            seeds.add(seed)
            origins.add(origin)
    return problems


def reference_drift(policy):
    """Implemented semantic kinds this policy does not authorize (sorted).

    Drift is reported, never silently repaired: expanding the approval
    scope is an explicit operator decision (provision --sync-references).
    """
    from daily_material_author import REFERENCES
    return sorted(set(REFERENCES) - set(domain_references(policy)))


def paths_overlap(left, right):
    """True when either resolved path contains (or equals) the other."""
    left, right = Path(left).resolve(), Path(right).resolve()
    return left == right or left.is_relative_to(right) or right.is_relative_to(left)


def matching_reference(policy, row):
    """The one authorized semantic kind this request falls under, or None.

    Acceptance stays exact: the (criterion, input_type, output_type) triple
    must equal a pre-approved reference triple, and every cited source must
    be a well-formed source ID (existence in the learner's store is checked
    learner-side before the request is made and again before material is
    accepted).  The operation wording is not a form gate of its own:
    acceptance does not require it, so an empty operation still matches
    when the kind re-derives from the original wording carried on the row
    (or from free-wording criterion text).  An exact canonical criterion
    with no operation and no original wording is not trusted on its own.
    Only the legacy scope additionally requires the operation wording and
    source IDs to have been enumerated in advance.
    """
    from daily_material_author import REFERENCES, HEX, parse_triple
    try:
        task = row["task"]
        sources = row["sources"]
        anchor = row.get("signal_anchor")
        operation = task.get("operation")
        if (operation is not None and not isinstance(operation, str)
                or not isinstance(sources, list)
                or any(not isinstance(h, str) or not HEX.fullmatch(h) for h in sources)
                or bool(sources) == bool(anchor)
                or (anchor and not HEX.fullmatch(str(anchor)))):
            return None
        if anchor and policy.get("scope") != STANDING_SCOPE:
            return None
        if policy.get("scope") == LEGACY_SCOPE:
            if (operation not in policy.get("operations", [])
                    or not set(sources) <= set(policy.get("approved_sources", []))):
                return None
        elif policy.get("scope") != STANDING_SCOPE:
            return None
        canonical, paraphrased = row_canonical_criterion(row)
        if canonical is None:
            return None
        if not (isinstance(operation, str) and operation.strip()) \
                and not paraphrased:
            return None
        from eva.cognition.criterion_research import is_research
        if is_research(canonical):
            if policy.get("scope") != STANDING_SCOPE \
                    or not policy_research(policy):
                return None
            return canonical
        from eva.cognition.criterion_general import (
            chain_acts, chain_nondegenerate, is_general)
        acts = chain_acts(canonical)
        if acts:
            # Multi-step document material under the existing general
            # grant, plus the research grant when a stage is a
            # research act.  A degenerate chain is never supplied as
            # a composite; no new provision is introduced.
            if policy.get("scope") != STANDING_SCOPE \
                    or not policy_general(policy) \
                    or not chain_nondegenerate(acts) \
                    or (any(act in ("compare", "extract")
                            for act in acts)
                        and not policy_research(policy)):
                return None
            return canonical
        if is_general(canonical):
            if policy.get("scope") != STANDING_SCOPE \
                    or not policy_general(policy):
                return None
            return canonical
        from eva.cognition.criterion_spec import is_spec, spec_nondegenerate
        if is_spec(canonical):
            # Authored kind: explicit policy authorization plus the
            # degeneracy probe; the draft still needs reviewer signing.
            if policy.get("scope") != STANDING_SCOPE \
                    or not policy_spec(policy) \
                    or not spec_nondegenerate(canonical):
                return None
            return canonical
        if paraphrased and not policy_paraphrase(policy):
            return None
        triple = (canonical, task["input_type"], task["output_type"])
        matches = [ref for ref in domain_references(policy)
                   if REFERENCES.get(ref) == triple]
        if len(matches) == 1:
            return matches[0]
        if matches:
            return None
        # Composition: the criterion itself must parse under the grammar
        # (type-chained base kinds / parameterized steps, non-degenerate),
        # every base step must be an authorized reference, and the policy
        # must explicitly authorize composition to this depth.
        ref = parse_triple(*triple)
        if ref is None or ref in REFERENCES:
            return None
        return ref if _composition_authorized(policy, ref) else None
    except (KeyError, TypeError, AttributeError):
        return None


def _composition_authorized(policy, ref):
    from daily_material_author import COMPOSE_PREFIX, REFERENCES
    if policy.get("scope") != STANDING_SCOPE:
        return False
    composition = policy_composition(policy)
    if composition is None or not ref.startswith(COMPOSE_PREFIX):
        return False
    max_steps, parameterized = composition
    steps = ref[len(COMPOSE_PREFIX):].split("+")
    if len(steps) > max_steps:
        return False
    authorized = set(domain_references(policy))
    for step in steps:
        if step in REFERENCES:
            if step not in authorized:
                return False
        elif not parameterized:
            return False
    return True


# --- Witness construction for document chains -------------------------
# Random shape draws plus the diversity repair loop generate material
# for almost every accepted chain, but "almost" is the defect: a
# chain accepted at proposal time could still die here as
# input_generation_exhausted when the draws never reached a diverse
# split, and for 5-7 stage chains that was only sample-verified
# (12 chains per length), never guaranteed.  The constructive route
# below closes it by structure instead of by enumeration: acceptance
# (chain_nondegenerate) and the two-valued measurement both run over
# the rich shape space, so witness worlds for at least two answers
# -- three unless the chain is measured two-valued -- exist in that
# space by construction (chain_witness_worlds).  Renaming a
# witness's planted tokens (and five-digit numeric atoms) from this
# split's bank stream, preserving token equality and order, gives a
# fresh row of the same shape; every constructed row is verified
# exactly like a drawn row (dual-implementation reference answer,
# 1024-byte labelled-entry bound, exposure atoms disjoint from every
# other row and split) and the split must still meet the same
# answers_diverse standard.  No witness token, answer or row reaches
# the learner, and no criterion is relaxed: this only removes the
# form failure where an accepted chain was unsupplyable because the
# generator's draws missed shapes the acceptance probe already knew.
_WITNESS_TOKEN = re.compile(r"Z[a-z]+[0-9]*")
_WITNESS_NUMBER = re.compile(r"(?<!\d)\d{5}(?!\d)")
_WITNESS_PART = re.compile(r"Z[a-z]+[0-9]*|(?<!\d)\d{5}(?!\d)")


def _renamed_witness(world, fresh_token, fresh_number):
    """One witness world with bank-fresh planted tokens/numbers."""
    docs = world if isinstance(world, list) else [world]
    joined = " ".join(docs)
    tokens = sorted(set(_WITNESS_TOKEN.findall(joined)))
    numbers = sorted(set(_WITNESS_NUMBER.findall(joined)))
    fresh_tokens = []
    while len(fresh_tokens) < len(tokens):
        token = fresh_token()
        # A fresh token carrying a five-digit run would itself be
        # read as a numeric exposure atom; redraw from the stream.
        if token not in fresh_tokens and not _WITNESS_NUMBER.search(token):
            fresh_tokens.append(token)
    fresh_numbers = []
    while len(fresh_numbers) < len(numbers):
        number = str(fresh_number())
        if number not in fresh_numbers:
            fresh_numbers.append(number)
    # Order-preserving assignment: sorted answer lines and
    # tie-breaking read token/number order, so the renamed row
    # keeps the witness's shape instead of a shuffled one.
    mapping = dict(zip(tokens, sorted(fresh_tokens)))
    mapping.update(zip(numbers, sorted(fresh_numbers)))
    renamed = [_WITNESS_PART.sub(
        lambda match: mapping[match.group(0)], doc) for doc in docs]
    return renamed if isinstance(world, list) else renamed[0]


def witness_rows(ref, acts, atoms_before, fresh_token, fresh_number,
                 rows=8):
    """Construct a diverse split from witness worlds, or None.

    ``atoms_before`` are the exposure atoms already used by earlier
    splits; constructed rows stay disjoint from them and each other.
    Returns (values, answers, atoms) meeting answers_diverse, with
    every row verified against the reference oracle and the
    labelled-entry bound.
    """
    from daily_material_author import answers_diverse, reference
    from eva.cognition.criterion_general import (
        chain_two_valued, chain_witness_worlds)
    classes = chain_witness_worlds(acts)
    if len(classes) < 2:
        return None
    two_valued = len(classes) == 2 and chain_two_valued(acts)
    if len(classes) == 2 and not two_valued:
        return None
    cap = 4 if two_valued else 3
    values, answers, counts = [], [], {}
    atoms = set(atoms_before)
    used = [0] * len(classes)
    attempts = 0
    while len(values) < rows and attempts < 1024:
        index = attempts % len(classes)
        attempts += 1
        worlds = classes[index][1]
        world = worlds[used[index] % len(worlds)]
        used[index] += 1
        candidate = _renamed_witness(world, fresh_token, fresh_number)
        try:
            seen = typed_atoms(candidate)
            expected = reference(candidate, ref)
        except (ValueError, TypeError, KeyError, ArithmeticError):
            continue
        answer = repr(expected)
        if atoms & seen or counts.get(answer, 0) >= cap:
            continue
        if len(canonical([candidate, expected]).encode()) > 1024:
            continue
        values.append(candidate)
        answers.append(answer)
        counts[answer] = counts.get(answer, 0) + 1
        atoms |= seen
    if len(values) == rows and answers_diverse(ref, answers):
        return values, answers, atoms
    return None


def generate_domain(policy,row,root,tmp,epoch=None):
    """A standing domain is a signed scope for semantics, never an individual dataset."""
    from daily_material_author import HEX,exact,reference_triple
    from eva.cognition.daily_wire_exposure import typed_atoms
    import hmac
    task=row["task"]
    ref=matching_reference(policy,row)
    if ref is None:
        return None
    criterion,source,target=reference_triple(ref)
    if validate_standing_policy(policy, allow_legacy=True):
        raise PermissionError("unsupported_method_authority")
    # Three separately enrolled entropy sources. No learner answer, program, model
    # or material file participates in computing labels.
    salts=set()
    origins=set()
    records={}
    atoms=set()
    splits=(*SPLITS,"comparison") if "comparison" in policy["banks"] else SPLITS
    for split in splits:
        atoms_before_split=set(atoms)
        bank,_=exact(root,policy["banks"][split])
        key=bytes.fromhex(bank["seed"])
        origin=bank["origin"].strip().casefold()
        if (bank["split"]!=split or len(key)!=32 or key in salts or key==bytes(32)
            or not 8<=len(origin)<=170 or origin in origins):raise ValueError("bank_separation")
        salts.add(key)
        origins.add(origin)
        def stream():
            # Lazy HMAC stream; the cap must exceed worst-case repair
            # consumption (512 attempts of list/prose candidates), or a
            # kind that cannot reach diversity crashes with
            # StopIteration instead of drafting for manual review.
            for i in range(1048576):
                yield int.from_bytes(hmac.digest(key,canonical(["bounded-disjoint/1",ref,row["id"],split,i,epoch]).encode(),"sha256"),"big")
        numbers=stream()
        def token(n):
            return ("Z" if n%2 else "z")+format(next(numbers),"x")[:6+n%17]
        def number(i):
            # Sign from the bank stream, not from position: alternating
            # signs made every generated list contain a negative, so
            # any-negative/all-nonnegative answers were constant and
            # could never pass the both-outcomes diversity check.
            return (10000+next(numbers)%90000)*(-1 if next(numbers)%2 else 1)
        def draw(n):
            return next(numbers) % n
        def chance(pct):
            return draw(100) < pct
        def shuffled(items):
            items = list(items)
            for k in range(len(items) - 1, 0, -1):
                j = draw(k + 1)
                items[k], items[j] = items[j], items[k]
            return items
        def sample(items, count):
            return shuffled(items)[:count]
        def make_research(i):
            # Unseen synthetic documents with planted labelled fields.
            # The structural shape (field count, document count, which
            # fields each document carries, which labels agree) is
            # drawn from this split's bank stream, not rotated through
            # a few fixed shapes: a following stage that crushes the
            # planted tokens (compare verdicts, counts, missing
            # patterns) can only answer diversely if the shape itself
            # varies, however the tokens vary.
            labels = ["場強", "温度", "散乱", "対象者", "評価尺度", "用量",
                      "期間", "所在地", "所属", "結論", "条件", "定義"]
            start = draw(len(labels))
            fields = [labels[(start + j) % len(labels)]
                      for j in range(3 + draw(3))]
            mode = draw(10)
            shared = {}
            for label in fields:
                shared[label] = mode == 0 or (mode != 1 and chance(40))
            base = {label: token(j) for j, label in enumerate(fields)}
            docs = []
            for d in range(2 + draw(3)):
                present = [label for label in fields if chance(75)]
                if not present:
                    present = [fields[draw(len(fields))]]
                parts = []
                for label in shuffled(present):
                    if shared[label]:
                        value = base[label]
                    elif chance(20):
                        value = str(10 + draw(80))
                    else:
                        value = token(10 + d)
                    parts.append(f"{label}={value}")
                docs.append(" ".join(parts))
            return docs if source == "texts" else " | ".join(docs)
        def make_general(i, family=None):
            # Unseen prose world with planted structure.  Values and
            # the structural shape both come from this split's bank
            # stream: entity/attribute counts, presence and conflict
            # patterns, shared versus distinct values, graph shape,
            # reachability and vote distribution are drawn per row.
            # A fixed shape repeated with fresh tokens answers
            # constantly once a later chain stage crushes the tokens
            # into verdicts/counts, so shape variation is what keeps
            # three distinct answers reachable; the diversity
            # standard itself is unchanged.
            family = family or ref.rsplit(":", 1)[1]
            def stok(n):
                return ("Z" if n % 2 else "z") + format(
                    next(numbers), "x")[:6]
            labels = ["温度", "圧力", "所属", "状態", "種類", "期間",
                      "所在地", "評価尺度"]
            start = draw(len(labels))
            attrs = [labels[(start + j) % len(labels)]
                     for j in range(len(labels))]

            def sentence(entity, attr, value):
                variant = draw(3)
                if variant == 0:
                    return f"{entity}の{attr}は{value}である。"
                if variant == 1:
                    return f"{attr}について、{entity}では{value}と報告されている。"
                return f"記録では{entity}の{attr}が{value}となっている。"

            def matrix(entities, used, present_pct, shared_pct):
                """{(entity, attr): value} with shared/numeric values."""
                shared_val = {attr: stok(30 + j)
                              for j, attr in enumerate(used)}
                numeric_attr = used[draw(len(used))] if chance(60) \
                    else None
                values = {}
                for entity in entities:
                    for attr in used:
                        if not chance(present_pct):
                            continue
                        if attr == numeric_attr and chance(75):
                            value = str(sample(
                                (20, 30, 40, 50, 60), 1)[0])
                        elif chance(shared_pct):
                            value = shared_val[attr]
                        else:
                            value = stok(10)
                        values[(entity, attr)] = value
                for entity in entities:
                    if not any(e == entity for e, _a in values):
                        attr = used[draw(len(used))]
                        values[(entity, attr)] = stok(11)
                return values

            def fact_docs(entities, used, values, head="",
                          conflict_count=0, doc_count=None):
                """Render a fact matrix as 2-3 documents.

                Later documents repeat a subset, carry rival values
                for some cells (conflicts) and occasionally add a
                cell the first document lacks, so claims/missing/
                contradict/compare downstream each see a different
                presence/agreement pattern per row.
                """
                if doc_count is None:
                    doc_count = 2 + draw(2)
                docs = [head + "".join(
                    sentence(e, a, values[(e, a)])
                    for e in entities for a in used
                    if (e, a) in values)]
                cells = sorted(values)
                conflicts = sample(cells, min(conflict_count,
                                               len(cells))) \
                    if conflict_count else []
                for d in range(1, doc_count):
                    parts = []
                    for e, a in cells:
                        if (e, a) in conflicts and d == 1:
                            old = values[(e, a)]
                            rival = str(int(old) + 5) \
                                if old.isdigit() else stok(40)
                            parts.append(sentence(e, a, rival))
                        elif chance(35):
                            parts.append(sentence(e, a, values[(e, a)]))
                    if chance(30):
                        e = entities[draw(len(entities))]
                        a = used[draw(len(used))]
                        if (e, a) not in values:
                            parts.append(sentence(e, a, stok(41)))
                    if not parts:
                        e, a = cells[draw(len(cells))]
                        parts.append(sentence(e, a, values[(e, a)]))
                    if chance(50):
                        parts.append(
                            f"{entities[0]}については別の記録もある。")
                    docs.append("".join(parts))
                return docs

            if family in ("claims", "summarize", "contradict",
                          "missing", "select"):
                if chance(5):
                    return [f"{stok(70)}は沈黙である。"]
                entity_count = 2 + draw(3)
                attr_count = 2 + draw(3)
                while entity_count * attr_count > 12:
                    attr_count -= 1
                entities = [stok(j) for j in range(entity_count)]
                used = attrs[:attr_count]
                if family == "select":
                    entities = [stok(j) for j in range(3 + draw(3))]
                    wanted = stok(20)
                    head = (f"条件は{used[0]}が{wanted}であること。"
                            f"並び順は{used[1]}の小さい順。")
                    parts = [head]
                    for entity in entities:
                        if chance(85):
                            parts.append(sentence(
                                entity, used[0],
                                wanted if chance(50) else stok(21)))
                        parts.append(sentence(
                            entity, used[1],
                            str(sample((10, 20, 30, 40, 50, 60, 70),
                                       1)[0] + draw(9))))
                        for attr in used[2:]:
                            if chance(50):
                                parts.append(sentence(
                                    entity, attr, stok(22)))
                    docs = ["".join(parts)]
                    if chance(50):
                        extra = [sentence(e, used[1], str(15 + draw(60)))
                                 for e in sample(entities,
                                                 1 + draw(2))]
                        docs.append("".join(extra))
                    return docs
                present_pct = {"claims": 80, "summarize": 80,
                               "contradict": 75,
                               "missing": 45 + draw(40)}[family]
                if family == "missing" and chance(12):
                    present_pct = 100
                values = matrix(entities, used, present_pct,
                                shared_pct=35)
                head = ""
                if family == "missing":
                    head = f"必要な項目は{'、'.join(used)}である。"
                if family == "contradict":
                    conflicts = 0 if chance(15) else 1 + draw(3)
                else:
                    conflicts = draw(3)
                return fact_docs(entities, used, values, head=head,
                                 conflict_count=conflicts)
            if family == "infer":
                nodes = [stok(j) for j in range(2 + draw(5))]
                pairs = [(a, b) for a in range(len(nodes))
                         for b in range(a + 1, len(nodes))]
                rules = sample(pairs, min(len(pairs), 2 + draw(4)))
                if chance(15):
                    known = [len(nodes) - 1]
                else:
                    known = sample(range(len(nodes)), 1 + draw(3))
                parts = [f"{nodes[j]}である。" for j in sorted(known)]
                parts += [f"{nodes[a]}ならば{nodes[b]}である。"
                          for a, b in shuffled(rules)]
                return ["".join(parts)]
            if family == "explain":
                nodes = [stok(j) for j in range(2 + draw(5))]
                goal = draw(len(nodes))
                pairs = [(a, b) for a in range(len(nodes))
                         for b in range(a + 1, len(nodes))]
                edges = set(sample(pairs, min(len(pairs),
                                               2 + draw(4))))
                if goal and chance(60):
                    edges.update((j, j + 1) for j in range(goal))
                parts = [f"{nodes[a]}が起きると{nodes[b]}が起きる。"
                         for a, b in shuffled(sorted(edges))]
                parts.append(f"質問は{nodes[goal]}の原因である。")
                return "".join(parts)
            if family == "verify":
                entities = [stok(j) for j in range(1 + draw(3))]
                used = attrs[:1 + draw(2)]
                values = matrix(entities, used, 85, shared_pct=20)
                parts = [sentence(e, a, values[(e, a)])
                         for e in entities for a in used
                         if (e, a) in values]
                entity, attr = sample(sorted(values), 1)[0]
                mode = draw(5)
                if mode == 0:
                    claim = (entity, attr, values[(entity, attr)])
                elif mode == 1:
                    claim = (entity, attr, stok(3))
                elif mode == 2:
                    claim = (stok(5), attr, values[(entity, attr)])
                elif mode == 3:
                    other = [a for a in attrs if a not in used][0]
                    claim = (entity, other, values[(entity, attr)])
                else:
                    claim = (entity, attr, stok(4))
                parts.append(f"主張は{claim[0]}の{claim[1]}が"
                             f"{claim[2]}であること。")
                return "".join(parts)
            if family == "plan":
                states = [stok(j) for j in range(2 + draw(5))]
                actions = [stok(10 + j) for j in range(6)]
                goal = 1 + draw(len(states) - 1)
                if chance(10):
                    goal = 0
                moves = []
                if goal and chance(65):
                    path = [0] + sorted(sample(
                        range(1, len(states)),
                        min(goal, 1 + draw(3)))) 
                    if path[-1] != goal:
                        path.append(goal)
                    moves += [(path[j], path[j + 1])
                              for j in range(len(path) - 1)]
                pairs = [(a, b) for a in range(len(states))
                         for b in range(len(states)) if a != b]
                moves += sample(pairs, draw(4))
                moves = list(dict.fromkeys(moves))[:6]
                if not moves:
                    moves = [(0, 1)]
                parts = [f"現在は{states[0]}である。",
                         f"目標は{states[goal]}である。"]
                for j, (pre, eff) in enumerate(shuffled(moves)):
                    parts.append(f"行動{actions[j]}は{states[pre]}のときに"
                                 f"{states[eff]}にする。")
                return "".join(parts)
            if family == "procedure":
                # Step count from one, and sometimes a cyclic
                # order constraint (the undecidable shape): a
                # following stage that crushes the step list into
                # counts/verdicts saturates at three or more steps
                # (compare agrees, extract+claims outgrows the
                # labelled-entry bound), so one-step, two-step and
                # undecidable worlds are the shapes that keep
                # distinct answers reachable within the bound.
                steps = [stok(j) for j in range(1 + draw(5))]
                order = shuffled(steps)
                parts = [f"手順は{'、'.join(order)}である。"]
                for j in range(len(steps) - 1):
                    if chance(75):
                        parts.append(
                            f"{steps[j]}は{steps[j + 1]}より前に行う。")
                for a in range(len(steps)):
                    for b in range(a + 2, len(steps)):
                        if chance(25):
                            parts.append(
                                f"{steps[a]}は{steps[b]}より前に行う。")
                if len(steps) > 1 and chance(12):
                    parts.append(
                        f"{steps[0]}は{steps[-1]}より前に行う。")
                    parts.append(
                        f"{steps[-1]}は{steps[0]}より前に行う。")
                return "".join(parts)
            if family == "predict":
                base = 10000 + draw(9000)
                length = 1 + draw(4)
                if chance(50):
                    factor = 2 + draw(2)
                    history = [base * factor ** j
                               for j in range(length)]
                    rule = f"規則は前の値を{factor}倍することである。"
                else:
                    step = 1111 + draw(8000)
                    history = [base + j * step for j in range(length)]
                    rule = f"規則は前の値に{step}を加えることである。"
                if chance(10):
                    # No-rule shape: the act reports 規則が無い,
                    # a distinct answer a crushing stage can reach
                    # instead of only numeric predictions.
                    rule = ""
                return (rule + "履歴は"
                        + "、".join(str(v) for v in history) + "である。")
            if family == "choose":
                limit = 15 + draw(75)
                parts = []
                for j in range(1 + draw(5)):
                    cost = 5 + draw(90)
                    effect = 5 + draw(95)
                    parts.append(f"案{stok(j)}の費用は{cost}、"
                                 f"効果は{effect}である。")
                parts.append(f"制約は費用が{limit}以下であること。")
                return "".join(parts)
            if family == "translate":
                count = 1 + draw(4)
                words = [stok(j) for j in range(count)]
                mapped = [stok(10 + j) for j in range(count)]
                pairs = "、".join(f"{a}が{b}"
                                   for a, b in zip(words, mapped))
                sentence_words = [words[draw(count)]
                                  for _ in range(2 + draw(3))]
                if chance(25):
                    sentence_words.append(stok(30))
                return (f"用語対応は{pairs}である。"
                        f"文は{' '.join(sentence_words)}である。")
            # Open-learning families: same shape-draw principle --
            # counts, agreement and vote patterns vary per row so a
            # following verdict/count stage still has distinct
            # answers to reach.
            if family == "table":
                if chance(10):
                    return [f"{stok(70)}は沈黙である。"]
                cats = [stok(20 + j) for j in range(1 + draw(4))]
                parts = ["集計は分類ごとの件数と数量の合計である。"]
                for j in range(1 + draw(6)):
                    row = stok(j)
                    parts.append(
                        f"{row}の分類は{cats[draw(len(cats))]}である。")
                    if chance(80):
                        qty = sample((1, 2, 3, 5, 6, 7, 9, 10, 12,
                                      18, 20), 1)[0] + draw(4)
                        parts.append(f"{row}の数量は{qty}である。")
                return ["".join(parts)]
            if family == "state_action":
                states = [stok(j) for j in range(2 + draw(4))]
                actions = [stok(10 + j) for j in range(5)]
                current = draw(len(states))
                goal = draw(len(states))
                moves = []
                if chance(55) and goal != current:
                    moves.append((current, goal, 1 + draw(9)))
                for _ in range(draw(5)):
                    pre = draw(len(states))
                    eff = draw(len(states))
                    if eff != pre:
                        moves.append((pre, eff, 1 + draw(9)))
                if chance(18):
                    moves = [m for m in moves if m[0] != current]
                moves = list(dict.fromkeys(moves))[:5]
                parts = [f"現在は{states[current]}である。",
                         f"目標は{states[goal]}である。"]
                # Cost shape varies too: all-equal costs make a
                # following compare agree on 費用, and an omitted
                # cost (不明) removes the numeric 合計 a following
                # table stage would otherwise always emit.
                equal_cost = 1 + draw(9) if chance(25) else None
                for j, (pre, eff, cost) in enumerate(shuffled(moves)):
                    parts.append(
                        f"行動{actions[j]}は{states[pre]}のときに"
                        f"{states[eff]}にする。")
                    if not chance(25):
                        parts.append(
                            f"{actions[j]}の費用は"
                            f"{equal_cost or cost}である。")
                return ["".join(parts)]
            if family == "dialogue":
                if chance(10):
                    return [f"{stok(70)}は沈黙である。"]
                utterances = [stok(j) for j in range(1 + draw(4))]
                cues = [stok(10 + j) for j in range(3 + draw(4))]
                intents = [stok(20 + j) for j in range(2 + draw(2))]
                parts = []
                for utterance in utterances:
                    heard = sample(cues, 1 + draw(min(3, len(cues))))
                    if chance(15):
                        heard.append(stok(40))
                    for cue in heard:
                        parts.append(
                            f"{utterance}の手がかりは{cue}である。")
                single_intent = chance(20)
                for cue in cues:
                    if chance(82):
                        intent = intents[0] if single_intent else \
                            intents[draw(len(intents))]
                        parts.append(f"{cue}の意図は{intent}である。")
                return ["".join(parts)]
            if family == "procedure_record":
                if chance(10):
                    return [f"{stok(70)}は沈黙である。"]
                steps = [stok(j) for j in range(1 + draw(5))]
                if chance(20):
                    stamps = [10] * len(steps)
                elif chance(45):
                    stamps = shuffled([10 * (j + 1)
                                       for j in range(len(steps))])
                else:
                    stamps = [10 * (j + 1) for j in range(len(steps))]
                # All-completed / none-completed shapes: a following
                # compare/table stage agrees or drops the 時刻 label
                # only in those shapes.
                completion = draw(10)
                parts = [f"手順は{'、'.join(steps)}である。"]
                for j, step in enumerate(steps):
                    if completion < 2 or (completion >= 4
                                          and chance(62)):
                        parts.append(f"{step}の記録は完了である。")
                        parts.append(
                            f"{step}の時刻は{stamps[j]}である。")
                return ["".join(parts)]
            if family == "record":
                if chance(10):
                    return [f"{stok(70)}は沈黙である。"]
                entities = [stok(j) for j in range(1 + draw(3))]
                used = attrs[:1 + draw(3)]
                pool = [stok(10 + j) for j in range(5)]
                if chance(20):
                    # Value shared across attributes per entity
                    # (numeric by entity): every attribute then
                    # carries the same set of values across
                    # entities, so a following extract+contradict
                    # stage reports the same conflict string for
                    # each attribute and a compare after it can
                    # agree.  Fresh or pool values per cell made
                    # that agreement practically unreachable.
                    parts = ["記録順は1である。"]
                    for index, entity in enumerate(entities):
                        for attr in used:
                            parts.append(
                                f"{entity}の{attr}は"
                                f"{20 + 10 * index}である。")
                    return ["".join(parts)]
                if chance(25):
                    # Complete matrix: every attribute carries the
                    # same count, so a following table+compare can
                    # agree instead of always diverging.
                    parts = ["記録順は1である。"]
                    for entity in entities:
                        for attr in used:
                            parts.append(
                                f"{entity}の{attr}は{stok(20)}である。")
                    return ["".join(parts)]
                docs = []
                for _d in range(1 + draw(4)):
                    parts = [f"記録順は{1 + draw(4)}である。"]
                    for _f in range(1 + draw(3)):
                        entity = entities[draw(len(entities))]
                        attr = used[draw(len(used))]
                        value = pool[draw(len(pool))] \
                            if chance(55) else stok(20)
                        parts.append(
                            f"{entity}の{attr}は{value}である。")
                    docs.append("".join(parts))
                return docs
            raise ValueError("unsupported_generated_input")
        def make_chain(i, acts):
            """Input world for a multi-step document task.

            The first act's answer lines are the second act's only
            input, so the world plants what both stages need, with
            the structural shape drawn from the bank stream (entity
            and attribute counts, presence/conflict/agreement
            patterns, document count): later stages crush planted
            tokens into verdicts and counts, and only shape
            variation keeps three distinct final answers reachable
            for every accepted chain.  Other first stages use their
            native (likewise shape-drawn) world.
            """
            def stok(n):
                return ("Z" if n % 2 else "z") + format(
                    next(numbers), "x")[:6]
            labels = ["温度", "圧力", "所属", "状態", "種類", "期間",
                      "所在地", "評価尺度"]
            start = draw(len(labels))
            attrs = [labels[(start + j) % len(labels)]
                     for j in range(len(labels))]
            if acts[0] in ("compare", "extract"):
                if chance(8):
                    # Report-nothing shape, as in the fact branch
                    # below: extract answers 抽出なし and compare
                    # 判定なし, the sentinel answer a following
                    # crushing stage needs as its third distinct
                    # value.  Without it every document carried a
                    # field and that answer was unreachable.
                    return [f"{stok(70)}は沈黙である。"]
                fields = attrs[:1 + draw(5)]
                mode = draw(10)
                shared = {label: mode == 0
                          or (mode != 1 and chance(40))
                          for label in fields}
                base = {label: stok(50 + j)
                        for j, label in enumerate(fields)}
                docs = []
                for _d in range(1 if chance(10) else 2 + draw(3)):
                    present = [label for label in fields
                               if chance(75)]
                    if not present:
                        present = [fields[draw(len(fields))]]
                    parts = []
                    for label in shuffled(present):
                        if shared[label]:
                            value = base[label]
                        elif chance(20):
                            value = str(10 + draw(80))
                        else:
                            value = stok(10)
                        parts.append(f"{label}={value}")
                    docs.append(" ".join(parts))
                return docs
            if acts[0] in ("claims", "summarize", "contradict",
                           "missing", "select"):
                if chance(5):
                    return [f"{stok(70)}は沈黙である。"]
                # Counts from one entity / one attribute: the
                # small shapes are where a crushing later stage
                # answers differently (one entity: nothing
                # missing; two: a single missing line; three or
                # more: agreement), and they are the shapes whose
                # labelled entry still fits the size bound when a
                # later extract+claims stage expands every label.
                entity_count = 1 + draw(4)
                attr_count = 1 + draw(4)
                while entity_count * attr_count > 12:
                    attr_count -= 1
                entities = [stok(j) for j in range(entity_count)]
                used = attrs[:attr_count]
                shared_val = {attr: stok(30 + j)
                              for j, attr in enumerate(used)}
                numeric_attr = used[draw(len(used))] \
                    if chance(60) else None
                present_pct = 45 + draw(40)
                values = {}
                for entity in entities:
                    for attr in used:
                        if not chance(present_pct):
                            continue
                        if attr == numeric_attr and chance(75):
                            value = str(sample(
                                (20, 30, 40, 50, 60), 1)[0])
                        elif chance(35):
                            value = shared_val[attr]
                        else:
                            value = stok(10)
                        values[(entity, attr)] = value
                for entity in entities:
                    if not any(e == entity for e, _a in values):
                        values[(entity, used[draw(len(used))])] = \
                            stok(11)

                def sentence(entity, attr, value):
                    variant = draw(3)
                    if variant == 0:
                        return f"{entity}の{attr}は{value}である。"
                    if variant == 1:
                        return (f"{attr}について、{entity}では{value}"
                                "と報告されている。")
                    return (f"記録では{entity}の{attr}が{value}"
                            "となっている。")

                cond_attr = used[draw(len(used))]
                # Plant how many entities meet the condition,
                # drawn uniformly from none to all: sampling the
                # condition value from a present cell almost
                # always selected exactly one entity (a fresh
                # token value is unique), so a following stage
                # that counts the selected entities could rarely
                # or never reach its two- and three-entity
                # answers.  The planted count is the shape a
                # select stage judges, so it is drawn as a shape.
                cond_value = stok(60)
                chosen = sample(entities, draw(entity_count + 1))
                for entity in entities:
                    if entity in chosen:
                        values[(entity, cond_attr)] = cond_value
                    elif values.get((entity, cond_attr)) == cond_value:
                        values[(entity, cond_attr)] = stok(61)
                order_attr = used[draw(len(used))]
                head = (f"必要な項目は{'、'.join(used)}である。"
                        f"条件は{cond_attr}が{cond_value}"
                        "であること。並び順は"
                        f"{order_attr}の小さい順。")
                docs = [head + "".join(
                    sentence(e, a, values[(e, a)])
                    for e in entities for a in used
                    if (e, a) in values)]
                cells = sorted(values)
                # A rival value for a condition cell would
                # silently un-select that entity in a select-first
                # chain, undoing the planted count above; native
                # select material rivals only the order attribute.
                conflict_cells = [cell for cell in cells
                                  if acts[0] != "select"
                                  or cell[1] != cond_attr]
                conflicts = sample(
                    conflict_cells,
                    min(draw(4), len(conflict_cells)))
                # One-document shape a quarter of the time: it is
                # the small world whose entry fits the bound when
                # later stages expand the table, and the shape
                # where compare cannot agree across documents.
                doc_total = 1 if chance(25) else 2 + draw(2)
                for d in range(1, doc_total):
                    parts = []
                    for e, a in cells:
                        if (e, a) in conflicts and d == 1:
                            old = values[(e, a)]
                            rival = str(int(old) + 5) \
                                if old.isdigit() else stok(40)
                            parts.append(sentence(e, a, rival))
                        elif chance(35):
                            parts.append(sentence(e, a, values[(e, a)]))
                    if chance(30):
                        e = entities[draw(len(entities))]
                        a = used[draw(len(used))]
                        if (e, a) not in values:
                            parts.append(sentence(e, a, stok(41)))
                    if not parts:
                        e, a = cells[draw(len(cells))]
                        parts.append(sentence(e, a, values[(e, a)]))
                    if chance(50):
                        parts.append(
                            f"{entities[0]}については別の記録もある。")
                    docs.append("".join(parts))
                return docs
            return make_general(i, acts[0])
        def make(i):
            from eva.cognition.criterion_general import chain_acts
            acts = chain_acts(ref) if isinstance(ref, str) else None
            if acts or (isinstance(ref, str) and ref.startswith(
                    ("general/1:", "research/1:"))):
                # Shape draws vary in size; a labelled entry --
                # input and expected answer together -- is bounded
                # to 1024 canonical bytes by the manifest parser,
                # so redraw the shape (stream advances, still
                # deterministic) until the whole entry fits instead
                # of drafting material that dies as schema-invalid.
                # Bounding the input alone is not enough: claims
                # and summarize answer with most of the world, so
                # a 1000-byte input drafts a ~2000-byte entry.
                from daily_material_author import reference as _ref
                for _ in range(256):
                    if acts:
                        value = make_chain(i, acts)
                    elif ref.startswith("general/1:"):
                        value = make_general(i)
                    else:
                        value = make_research(i)
                    try:
                        entry = [value, _ref(value, ref)]
                    except (ValueError, TypeError, KeyError,
                            ArithmeticError):
                        continue
                    if len(canonical(entry).encode()) <= 1024:
                        return value
                raise ValueError("input_generation_exhausted")
            n=2+i%6
            if source=="num":return number(i)
            if source=="nums":return [number(i+j) for j in range(n)]
            if source=="texts":return [token(i+j) for j in range(n)]
            if source=="graph":return {"root":[token(i+j) for j in range(n)]}
            if source=="text":
                v=token(i)
                first_step=str(ref).removeprefix(
                    "compose/1:").split("+")[0]
                if first_step!="ascii-identifier-length/1":
                    v=" "*(i%3)+v+" "*((i+1)%3)
                return v
            raise ValueError("unsupported_generated_input")
        values=[]
        try:
            for i in range(8):
                for _ in range(128):
                    v=make(i)
                    seen=typed_atoms(v)
                    if not atoms&seen:
                        atoms.update(seen)
                        values.append(v)
                        break
                else:raise ValueError("input_generation_exhausted")
        except ValueError:
            # Same constructive route as the diversity failure
            # below: an accepted document chain whose drawn shapes
            # never fit the entry bound / atom disjointness is
            # built from renamed witness worlds instead of dying
            # here.  Other kinds keep the original failure.
            from eva.cognition.criterion_general import chain_acts
            chain = chain_acts(ref) if isinstance(ref,str) else None
            constructed = witness_rows(
                ref, chain, atoms_before_split,
                lambda: "Z" + format(next(numbers), "x")[:6],
                lambda: 10000 + next(numbers) % 90000) \
                if chain else None
            if constructed is None:
                raise
            values, _answers, atoms = constructed
        if True:
            # Every kind: each split must actually exercise the task
            # (both outcomes for a boolean, at least three distinct
            # answers otherwise), or a constant guess could pass the
            # unseen split.  Rejection-sample replacements from the same
            # bank stream; exposure atoms stay disjoint throughout.
            # The diversity standard itself is unchanged.
            from daily_material_author import reference as _reference
            def outputs(rows):
                return [repr(_reference(v,ref)) for v in rows]
            def fraction():
                # Bounded fraction in the exposure atom scope (see
                # daily_wire_exposure): mantissa atom, sign from the
                # bank stream.  Saturating kinds (clip01 and chains
                # through it) only reach three distinct answers from
                # interior values, which integer magnitudes cannot
                # produce; the initial distribution is unchanged and
                # fractions enter only as diversity-repair candidates.
                mantissa=10000+next(numbers)%90000
                if mantissa%10==0:
                    mantissa+=1
                # Scale varies so amplification before a saturating
                # step (e.g. 12x then clip01) still lands inside the
                # interior at some scale.
                exponent=next(numbers)%4
                return mantissa/10**(5+exponent)\
                    *(-1 if next(numbers)%2 else 1)
            def make_candidate(i):
                if i%2==0:
                    if source=="num":
                        return fraction()
                    if source=="nums":
                        return [fraction() for _ in range(2+i%6)]
                return make(i)
            # Cache row answers across attempts: the oracle is
            # deterministic, and impossible kinds run all 512 attempts.
            current=outputs(values)
            from daily_material_author import answers_diverse
            def diverse_now():
                # Same predicate auto-review acceptance applies,
                # including the intrinsically small answer spaces
                # (bool, sign selection) where both values appearing
                # is the whole standard, and document chains the
                # rich shape probe measures as two-valued, where
                # both values with the minority in at least two of
                # eight rows is the whole standard.  The repair loop
                # below already moves a 7/1 or 8/0 split toward that
                # minority by replacing majority rows.
                return answers_diverse(ref,current)
            attempts=0
            while not diverse_now() and attempts<512:
                attempts+=1
                candidate=make_candidate(8+attempts)
                seen=typed_atoms(candidate)
                try:
                    answer=repr(_reference(candidate,ref))
                except (ValueError,TypeError,KeyError,ArithmeticError):
                    continue
                # A candidate whose answer is already present still
                # helps when one answer holds more than six rows:
                # replacing a majority row with a minority answer
                # moves toward the same diversity standard (three
                # distinct, at most six of eight) instead of being
                # discarded.  Candidates are fresh shape draws from
                # the bank stream, so resampling explores new shapes
                # rather than re-rolling tokens on one fixed shape.
                majority=max(current,key=current.count)
                if answer in current and not (
                        current.count(majority)>6
                        and answer!=majority):
                    continue
                # Replace a majority row when one answer dominates,
                # else a row whose answer is duplicated, freeing its
                # atoms only when no kept row shares them.
                slot=next((i for i,out in enumerate(current)
                           if out==majority),None) \
                    if current.count(majority)>6 else \
                    next((i for i,out in enumerate(current)
                          if current.count(out)>1),None)
                if slot is None:
                    break
                # Earlier splits' atoms stay reserved: recomputing
                # from this split's rows alone let a repair
                # candidate reuse a previous split's planted token,
                # breaking cross-split disjointness.
                kept_atoms=set(atoms_before_split)
                for i,v in enumerate(values):
                    if i!=slot:kept_atoms.update(typed_atoms(v))
                if kept_atoms&seen:
                    continue
                values[slot]=candidate
                current[slot]=answer
                atoms=kept_atoms|seen
            if not diverse_now():
                # Constructive route for document chains: witness
                # worlds for the reachable answers exist in the
                # acceptance shape space by construction, so a
                # diverse split is built from renamed witnesses
                # (verified row by row, same diversity standard)
                # instead of dying as input_generation_exhausted
                # because the shape draws missed.  See witness_rows.
                from eva.cognition.criterion_general import chain_acts
                chain = chain_acts(ref) if isinstance(ref,str) else None
                constructed = witness_rows(
                    ref, chain, atoms_before_split,
                    lambda: "Z" + format(next(numbers), "x")[:6],
                    lambda: 10000 + next(numbers) % 90000) \
                    if chain else None
                if constructed is not None:
                    values, current, atoms = constructed
                elif target=="bool" or (isinstance(ref,str) and ref.startswith(
                        ("spec/1:", "general/1:"))):
                    raise ValueError("input_generation_exhausted")
                # A kind that still cannot reach the shared diversity
                # standard (answers_diverse, the same predicate
                # auto-review applies) drafts for manual review; its
                # refusal there names the reason.  Intrinsically
                # small answer spaces are judged by their space in
                # that predicate, so they are not stuck here.
        record=dict(format="eva-daily-evaluator-records/1",origin=origin,inputs=values,split=split)
        path=tmp/("generated-"+split+".json")
        with path.open("xb") as f:f.write(canonical(record).encode())
        records[split]=dict(file=path.name,sha256=digest(record))
    return dict(format="eva-daily-material-author-policy/1",reference=ref,criterion=criterion,
                input_type=source,output_type=target,dataset=task["dataset"],context=policy["context"],
                research_sources=row["sources"],
                **({"signal_anchor":row["signal_anchor"]} if row.get("signal_anchor") else {}),records=records,exposure_inventory="stopped-wire/1")


def collection(root):
    catalogue, _ = bounded_json(root / "catalogue.json", 200_000)
    for name, expected in sorted(catalogue["approved_files"].items()):
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*[.]dataset[.]json", name):
            raise ValueError("invalid_catalogue_filename")
        path = root / name
        if path.resolve().parent != root:
            raise ValueError("catalogue_file_outside_root")
        candidate, actual = bounded_json(path, 120_000)
        if actual != expected or candidate.get("non_exposure_attested") is not True:
            raise ValueError("approved_item_hash_or_attestation")
        spec, seen = validate_material(candidate, actual)
        yield actual, candidate, spec, seen


def validate_material(candidate, actual):
    material = candidate["material"]
    parsed = {key: parse_table(canonical(material[key])) for key in SPLITS}
    if any(not rows or rows[1] != key for key, rows in parsed.items()):
        raise ValueError("invalid_approved_split")
    spec = parsed["training"][0]
    if any(row[0] != spec for row in parsed.values()):
        raise ValueError("approved_schema_mismatch")
    Task(actual, spec["criterion"], spec["input_type"], spec["output_type"],
         parsed["training"][2], parsed["holdout"][2]).validate()
    seen = [digest(input_signature(row[0])) for content in parsed.values() for row in content[2]]
    if comparison := candidate.get("comparison"):
        separate = parse_table(canonical(comparison["data"]))
        if not separate or separate[:2] != (spec, "holdout") or len(separate[2]) < 4:
            raise ValueError("comparison_material_invalid")
        seen.extend(digest(input_signature(row[0])) for row in separate[2])
    if len(set(seen)) != len(seen):
        raise ValueError("approved_splits_overlap")
    return spec, seen


def reviewed_material_status(root, reviewer, row):
    """(material_or_None, reason_or_None) for one reviewer attestation.

    A missing envelope is (None, None): no review has happened yet, which
    is the ordinary awaiting-review state.  A present but unusable
    envelope is (None, "reviewed_invalid:<code>") so the queue and the
    deployment check name the actual gate instead of the request waiting
    silently as if no review existed.  The acceptance criteria are
    unchanged; only the silence is removed.
    """
    path = root / (row["id"] + ".review.json")
    if not path.exists() and not path.is_symlink():
        return None, None
    try:
        if path.is_symlink() or path.resolve().parent != root:
            return None, "reviewed_invalid:symlink_or_outside_root"
        # 135_000, not the learner inbox's 120_000: the reviewed
        # envelope wraps the draft with approval + signature, and
        # envelopes issued before the read limit was shrunk to 120_000
        # must stay readable.  This does not relax the receiver side --
        # the bundle built from the draft is still refused above
        # 120_000 bytes before it is issued (see emit), and the
        # signature/approval/material checks below are unchanged.
        envelope, _ = bounded_json(path, 135_000)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, "reviewed_invalid:unreadable"
    try:
        if not isinstance(envelope, dict) \
                or set(envelope) != {"approval", "signature", "draft"}:
            return None, "reviewed_invalid:envelope_shape"
        approval, draft = envelope["approval"], envelope["draft"]
        if not isinstance(draft, dict) or not isinstance(approval, dict):
            return None, "reviewed_invalid:envelope_shape"
        actual = hashlib.sha256(canonical(draft).encode()).hexdigest()
        expected = {
            "format": "eva-daily-reviewed-material/1",
            "request": row["id"],
            "identity": row["identity"],
            "candidate_sha256": actual,
            "decision": "approve_independent_material",
        }
        if approval != expected:
            if approval.get("candidate_sha256") != actual:
                return None, "reviewed_invalid:candidate_sha256_mismatch"
            return None, "reviewed_invalid:approval_mismatch"
        if draft.get("non_exposure_attested") is not False:
            return None, "reviewed_invalid:pre_attested"
        if draft.get("exposure_check") != CHECK:
            return None, "reviewed_invalid:exposure_check"
        signal_bound = bool(row.get("signal_anchor")) and not row["sources"]
        anchors = draft.get("research_anchors")
        if not isinstance(anchors, list) \
                or sorted(set(anchors)) != sorted(set(row["sources"])):
            return None, "reviewed_invalid:anchors_mismatch"
        if signal_bound and draft.get("signal_anchor") != row["signal_anchor"]:
            return None, "reviewed_invalid:signal_anchor_mismatch"
        if not isinstance(envelope["signature"], str) \
                or not re.fullmatch(r"[0-9a-f]{128}", envelope["signature"]):
            return None, "reviewed_invalid:signature_shape"
        try:
            reviewer.verify(bytes.fromhex(envelope["signature"]),
                            canonical(approval).encode())
        except InvalidSignature:
            return None, "reviewed_invalid:signature_invalid"
        item = {**draft, "non_exposure_attested": True}
        try:
            spec, seen = validate_material(item, actual)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            code = str(exc) if type(exc) is ValueError else ""
            if not re.fullmatch(r"[a-z0-9_:/-]{1,80}", code or ""):
                code = type(exc).__name__
            return None, "reviewed_invalid:material_" + code
        return (actual, item, spec, seen), None
    except (KeyError, TypeError, AttributeError):
        return None, "reviewed_invalid:envelope_shape"


def reviewed_material(root, reviewer, row):
    """Read one request-bound attestation from the independent reviewer."""
    material, _reason = reviewed_material_status(root, reviewer, row)
    return material


OUTSIDE_TRIPLE = "criterion_triple_outside_approved_references"
SUPPLY_NOTICE_FORMAT = "eva-independent-supply-notice/1"


def supply_reason(row, compatible=False, unavailable_exposure=False, policies=()):
    """Why this request cannot be supplied right now, as a stable code.

    A triple outside the pre-approved references is a definitive
    non-acceptance for generated supply, not a transient shortage; the
    learner is told so (signed notice) and holds the request instead of
    waiting indefinitely.  Material arriving later can still revive it.

    "Pre-approved" means the deployed standing policy, not merely the
    implemented catalogue: when policies are configured and none of them
    authorizes this triple's semantic kind (e.g. a policy provisioned
    before new kinds were implemented, not yet synced), generated supply
    can never accept it either, so it is held the same way instead of
    waiting forever as ``no_approved_match``.  An approved-pool path
    (compatible material, or exposure not yet complete) still takes
    precedence, because that path does not depend on the policy.
    """
    from daily_material_author import REFERENCES, parse_triple
    task = row.get("task") or {}
    triple = (task.get("criterion"), task.get("input_type"), task.get("output_type"))
    canonical, paraphrased = row_canonical_criterion(row)
    if canonical is not None:
        triple = (canonical, triple[1], triple[2])
    implemented = [ref for ref, value in REFERENCES.items() if value == triple]
    composite = parse_triple(*triple)
    if composite is not None and composite not in REFERENCES:
        implemented.append(composite)
    from eva.cognition.criterion_general import chain_acts, is_general
    from eva.cognition.criterion_research import is_research
    from eva.cognition.criterion_spec import is_spec
    authored = canonical is not None and is_spec(canonical)
    research = canonical is not None and is_research(canonical)
    acts = chain_acts(canonical) if canonical else None
    general = canonical is not None \
        and (is_general(canonical) or bool(acts))
    if authored or research or general:
        implemented.append(canonical)
    if not implemented:
        return OUTSIDE_TRIPLE
    if unavailable_exposure:
        return "evaluation_wire_unavailable_or_overlap"
    if compatible:
        return "approved_material_consumed"
    if policies and not any(
            (ref in domain_references(policy)
             or _composition_authorized(policy, ref)
             or (authored and ref == canonical and policy_spec(policy))
             or (research and ref == canonical and policy_research(policy))
             or (general and ref == canonical and policy_general(policy)
                 and (not acts
                      or not any(act in ("compare", "extract")
                                 for act in acts)
                      or policy_research(policy))))
            and (authored or research or general or not paraphrased
                 or policy_paraphrase(policy))
            for policy in policies for ref in implemented):
        # Implemented but not yet authorized by the deployed policy is a
        # deployment gap, not a task rejection: name the missing grant so
        # the operator can provision it instead of EVA waiting silently.
        kind = ("spec" if authored else "research" if research
                else "general" if general else "paraphrase" if paraphrased
                else "references")
        return "supply_authorization_missing_" + kind
    return "no_approved_match"


def _draft_exposure_clear(item, exposure):
    """True when no protected draft input is in the exposure inventory."""
    fields = set(exposure.get("literal_fields") or [])
    seen = set(exposure.get("seen") or [])
    material = item.get("material") or {}
    protected = []
    for split in ("holdout", "replay"):
        protected.extend((material.get(split) or {}).get("rows") or [])
    if "comparison" in item:
        protected.extend(item["comparison"]["data"]["rows"])
    for pair in protected:
        value = pair[0]
        if digest(input_signature(value)) in seen:
            return False
        if isinstance(value, str):
            if literal(value) in fields:
                return False
        elif exposure.get("typed_capture") != "bounded-atoms/1" \
                or typed_atoms(value) & fields:
            return False
    return True


def _existing_draft(draft_dir, row, ref, exposure, reserved_check):
    """(keep, why, candidate) for the draft already on disk.

    A valid existing draft is kept byte for byte: regenerating it every
    cycle replaced the file under the reviewer and could change the
    candidate a signature was about to bind.  ``why`` names the reason a
    replacement is needed so the queue can say why the candidate changed.
    """
    path = draft_dir / (row["id"] + ".draft.json")
    if not path.exists():
        return False, None, None
    try:
        envelope, _ = bounded_json(path, 400_000)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False, "draft_unreadable", None
    candidate = envelope.get("candidate_sha256") \
        if isinstance(envelope, dict) else None
    try:
        if envelope.get("format") != "eva-daily-generated-draft/1" \
                or envelope.get("request") != row["id"] \
                or envelope.get("identity") != row["identity"]:
            return False, "draft_binding_mismatch", candidate
        if envelope.get("reference") != ref:
            return False, "draft_reference_changed", candidate
        item = envelope["draft"]
        actual = hashlib.sha256(canonical(item).encode()).hexdigest()
        if candidate != actual:
            return False, "draft_candidate_mismatch", candidate
        from daily_material_author import reference, reference_triple
        triple = reference_triple(ref)
        schema = item["material"]["training"]["schema"]
        if (schema.get("criterion"), schema.get("input_type"),
                schema.get("output_type")) != triple \
                or schema.get("dataset") != row["task"].get("dataset"):
            return False, "draft_schema_mismatch", candidate
        anchors = item.get("research_anchors")
        if not isinstance(anchors, list) \
                or sorted(set(anchors)) != sorted(set(row["sources"])) \
                or (row.get("signal_anchor")
                    and item.get("signal_anchor") != row["signal_anchor"]) \
                or item.get("non_exposure_attested") is not False \
                or item.get("exposure_check") != CHECK:
            return False, "draft_binding_mismatch", candidate
        _spec, fingerprints = validate_material(item, actual)
        for split in SPLITS:
            rows = item["material"][split]["rows"]
            if len(rows) != 8:
                return False, "draft_material_invalid", candidate
            for entry in rows:
                if split == "replay":
                    if len(entry) != 1:
                        return False, "draft_material_invalid", candidate
                elif len(entry) != 2 or reference(entry[0], ref) != entry[1]:
                    return False, "draft_answers_invalid", candidate
        if "comparison" in item:
            rows = item["comparison"]["data"]["rows"]
            if len(rows) != 8 or any(
                    len(entry) != 2 or reference(entry[0], ref) != entry[1]
                    for entry in rows):
                return False, "draft_answers_invalid", candidate
        if not _draft_exposure_clear(item, exposure):
            return False, "draft_exposure_stale", candidate
        if reserved_check is not None and reserved_check(fingerprints):
            # Single use: these inputs were already issued once (e.g. the
            # bundle expired).  A fresh candidate with new inputs is
            # required; the reservation itself is never released.
            return False, "draft_candidate_consumed", candidate
        return True, None, candidate
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False, "draft_material_invalid", candidate


def generated_draft(row, domains, exposure_path, draft_dir, *,
                    reissue_nonce=None, reserved_check=None):
    """Author one unsigned generated-domain draft for the separate reviewer.

    The issuer never attests its own generated material: the draft goes to a
    reviewer-owned directory and only a reviewer-signed envelope in
    reviewed_dir can turn it into issued material on a later emit() pass.
    A valid draft already on disk is kept as-is.  Returns a reason code,
    or None when no domain covers this request.
    """
    import tempfile
    seen_refs = set()
    failures = []
    for policy, records_root in domains:
        ref = matching_reference(policy, row)
        if ref is None or ref in seen_refs:
            continue
        seen_refs.add(ref)
        try:
            exposure, _ = bounded_json(exposure_path, 650_000)
            if exposure.get("status") == "incomplete":
                return ("evaluation_wire_unavailable:"
                        + str(exposure.get("reason") or "incomplete"))
            if (exposure.get("format") != FORMAT or exposure["identity"] != row["identity"]
                    or row["id"] not in exposure["requests"]
                    or type(exposure["calls"]) is not int or exposure["calls"] < 1):
                return "evaluation_wire_unavailable_or_overlap"
            epoch = exposure.get("epoch")
            if epoch is not None and (type(epoch) is not int or epoch < 1
                    or not isinstance(exposure.get("epoch_started_at"), str)):
                return "evaluation_wire_unavailable:bad_epoch"
            keep, why, old_candidate = _existing_draft(
                draft_dir, row, ref, exposure, reserved_check)
            refusal = auto_review_refusal(draft_dir, row["id"])
            if keep and refusal is not None \
                    and old_candidate == refusal.get("last_candidate"):
                # The exact candidate the reviewer already refused is
                # back on disk; keeping it would wait forever.
                keep, why = False, "draft_auto_review_refused"
            if keep:
                return "generated_draft_awaiting_review"
            if refusal is not None \
                    and refusal["count"] >= MAX_AUTO_REVIEW_REFUSALS \
                    and not _transient_refusal(refusal):
                problems = refusal.get("last_problems") or []
                first = str(problems[0]) if problems else "refused"
                if not re.fullmatch(r"[a-z0-9_:/-]{1,80}", first):
                    first = "refused"
                return "auto_review_refused:" + first
            nonce = reissue_nonce
            if nonce is None and why == "draft_candidate_consumed" \
                    and old_candidate:
                nonce = "consumed:" + old_candidate[:16]
            if nonce is None and refusal is not None:
                # The refused candidate is quarantined; vary the seed
                # by it so the fresh candidate is not the refused one
                # regenerated byte for byte.
                last = str(refusal.get("last_candidate") or "")
                nonce = "refused:" + (last[:16] or str(refusal["count"]))
            generation_epoch = epoch if nonce is None else [
                epoch, "reissue", str(nonce)]
            # Condition alignment, not a criteria change: a research or
            # general family's evaluated form fixes its input/output
            # types, and cited sources are a set.  A legacy row carrying
            # proposal types or duplicate sources is normalized to the
            # family form acceptance already bound it to, instead of
            # failing prepare() on form alone.
            from daily_material_author import reference_triple
            triple = reference_triple(ref)
            task = dict(row["task"])
            if triple is not None:
                task["input_type"], task["output_type"] = triple[1], triple[2]
            supply_row = {**row, "task": task,
                          "sources": sorted(set(row["sources"]))}
            # A deterministic generation failure (exhausted sampling,
            # overlap with the exposure inventory, schema bound) is
            # retried with a varied seed instead of regenerating the
            # identical failing candidate every cycle.
            item = receipt = None
            for attempt in range(3):
                epoch_try = generation_epoch if attempt == 0 else [
                    generation_epoch, "retry", attempt]
                try:
                    with tempfile.TemporaryDirectory() as scratch:
                        tmp = Path(scratch)
                        resolved = generate_domain(
                            policy, supply_row, records_root, tmp,
                            epoch=epoch_try)
                        if resolved is None:
                            break
                        (tmp / "snapshot.json").write_text(
                            canonical(exposure), encoding="utf8")
                        resolved["exposure_inventory"] = dict(
                            file="snapshot.json",
                            sha256=digest(exposure), kind=FORMAT)
                        path = tmp / "resolved.json"
                        path.write_text(canonical(resolved),
                                        encoding="utf8")
                        from daily_training_supply import propose
                        item, receipt = propose(
                            supply_row, tmp, path, digest(resolved))
                    break
                except (ValueError, KeyError, TypeError,
                        AttributeError) as exc:
                    code = str(exc) if type(exc) is ValueError else ""
                    if attempt == 2 or code not in {
                            "input_generation_exhausted",
                            "input_overlap_or_exposure",
                            "material_schema_invalid",
                            "out_of_reference_scope",
                            "unsupported_generated_input"}:
                        raise
            if item is None:
                continue
            draft_dir.mkdir(parents=True, exist_ok=True)
            canonical_criterion, paraphrased = row_canonical_criterion(row)
            publish(draft_dir / (row["id"] + ".draft.json"), {
                "format": "eva-daily-generated-draft/1", "request": row["id"],
                "identity": row["identity"], "reference": ref,
                "dataset": row["task"].get("dataset"),
                "operation": row["task"].get("operation"),
                **({"paraphrase": {
                    "original_criterion": row["task"].get(
                        "criterion_original", row["task"].get("criterion")),
                    "operation": row["task"].get("operation"),
                    "mapped_from": row["task"].get("paraphrase_mapped_from"),
                    "canonical_criterion": canonical_criterion,
                    "mapper": FULL_PARAPHRASE["mapper"]}}
                   if paraphrased and not str(canonical_criterion).startswith(
                       ("spec/1:", "research/1:", "general/1:"))
                   else {}),
                **({"research": {
                    "original_criterion": row["task"].get(
                        "criterion_original", row["task"].get("criterion")),
                    "operation": row["task"].get("operation"),
                    "canonical_criterion": canonical_criterion,
                    "grammar": FULL_RESEARCH["grammar"]}}
                   if str(canonical_criterion).startswith("research/1:")
                   else {}),
                **({"general": {
                    "original_criterion": row["task"].get(
                        "criterion_original", row["task"].get("criterion")),
                    "operation": row["task"].get("operation"),
                    "canonical_criterion": canonical_criterion,
                    "grammar": FULL_GENERAL["grammar"]}}
                   if str(canonical_criterion).startswith("general/1:")
                   else {}),
                **({"spec": {
                    "original_criterion": row["task"].get(
                        "criterion_original", row["task"].get("criterion")),
                    "operation": row["task"].get("operation"),
                    "canonical_criterion": canonical_criterion,
                    "grammar": FULL_SPEC["grammar"]}}
                   if str(canonical_criterion).startswith("spec/1:") else {}),
                **({"signal_anchor": row["signal_anchor"]}
                   if row.get("signal_anchor") else {}),
                "candidate_sha256": receipt["candidate_sha256"],
                "draft": item, "receipt": receipt})
            if why or (old_candidate
                       and receipt["candidate_sha256"] != old_candidate):
                return ("generated_draft_replaced:"
                        + (why or "candidate_changed") + "_awaiting_review")
            return "generated_draft_awaiting_review"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Keep the specific reason code visible in the review queue;
            # collapsing everything to one code hid the actual gate.
            # One domain's failure does not stop the others: every
            # configured domain is tried, and all reasons are named.
            failures.append(stable_failure_code(exc))
            continue
    if failures:
        return "|".join(dict.fromkeys(failures))[:200]
    # No domain matched this request (operation/sources/anchor shape or
    # canonical re-derivation).  Name it instead of leaving the generic
    # no_approved_match, which hid this gate entirely.
    return "matching_reference_unavailable" if domains else None


# ---------------------------------------------------------------------
# Deterministic generation failure vs transient shortage.
#
# A failure that the same code, policy, and request shape will
# reproduce on every supply cycle (no op for the declared form, the
# two oracle implementations disagreeing, sampling exhausted after
# the in-cycle seed retries, no configured domain matching, review
# refusing the same content past the cap) must not wait in silence:
# the learner is told the stable reason code in a signed notice in
# the same cycle and holds the request, so its session is released.
# Holding is not rejection -- the request stays pending and issued
# material revives it -- so this never relaxes independence.
# Transient states (wire/exposure not ready, IO errors, a draft
# awaiting review, pool material still to arrive) are not held:
# they resolve without the learner changing anything.
DETERMINISTIC_GENERATION_CODES = frozenset({
    "unsupported_reference", "unsupported_reference_form",
    "inconsistent_reference_calculation", "reference_program_type_mismatch",
    "method_input_type", "material_schema_invalid",
    "unsupported_generated_input", "input_generation_exhausted",
    "input_overlap_or_exposure", "out_of_reference_scope",
    "bank_separation", "matching_reference_unavailable",
    "auto_review_refused", "generated_domain_unavailable",
    "screening_failed"})
# Exception types whose failure is about the environment, not the
# request shape; everything else raised while generating the same
# shape reproduces deterministically.
_TRANSIENT_FAILURE_TYPES = frozenset({
    "OSError", "PermissionError", "TimeoutError", "ConnectionError",
    "FileNotFoundError", "IsADirectoryError", "NotADirectoryError"})


def stable_failure_code(exc):
    """One stable reason code for a generation failure.

    A ValueError carrying an already-stable code keeps it; a DSL
    type-check failure (whose message is prose) becomes the named
    code instead of collapsing into generated_domain_unavailable;
    anything else is named by exception type so the deterministic /
    transient split above can still tell IO failures apart.
    """
    code = str(exc) if type(exc) is ValueError else ""
    if re.fullmatch(r"[a-z0-9_:/>-]{1,80}", code or ""):
        return code
    if type(exc) is ValueError and "型不一致" in code:
        return "reference_program_type_mismatch"
    return "generated_domain_unavailable:" + type(exc).__name__


def deterministic_generation_notice(drafted):
    """Notice reason for a drafted outcome, or None if transient.

    ``drafted`` is generated_draft's return: a success/waiting code,
    one failure code, or several joined with "|".  Only a failure
    every configured domain reproduced deterministically is held;
    if any part is transient the request keeps waiting.
    """
    if not drafted or not isinstance(drafted, str):
        return None
    reasons = []
    for part in drafted.split("|"):
        base, _sep, suffix = part.partition(":")
        if base == "generated_domain_unavailable" \
                and suffix in _TRANSIENT_FAILURE_TYPES:
            return None
        if base not in DETERMINISTIC_GENERATION_CODES:
            return None
        reasons.append(base)
    return reasons[0] if reasons else None


def generation_notice_detail(row, drafted):
    """(detail, accepted_forms) telling the learner what would pass.

    Form guidance only: the failed shape, the stable code, and the
    forms supply can generate.  No material, inputs, or answers.
    """
    canonical_criterion, _paraphrased = row_canonical_criterion(row)
    task = row.get("task") or {}
    form = canonical_criterion or (
        f"{task.get('input_type')}>{task.get('output_type')}")
    accepted = []
    if isinstance(canonical_criterion, str) \
            and canonical_criterion.startswith("research/1:"):
        from eva.cognition.criterion_research import research_forms
        accepted = research_forms()
    detail = (
        f"独立評価材料の生成が決定的に失敗した（{str(drafted)[:80]}）。"
        f"要求の形: {form}。同じ形のままでは供給できない。"
        + ("供給できる形は accepted_forms の通り（compare/extract × "
           "text/texts 入出力）。" if accepted else
           "同じ行為を別の入出力型で提案し直すか、供給側の修正・配備を待つ。")
        + "要求自体は保持され、材料が届けば再開する。")
    return detail[:300], accepted


def publish_supply_notice(inbox, private, row, reason, detail=None,
                          accepted_forms=None):
    """Signed non-acceptance notice; carries no material and no answers."""
    accepted_forms = accepted_forms or None
    path = inbox / (row["id"] + ".supply.json")
    try:
        existing, _ = bounded_json(path, 32_000)
        notice = existing.get("notice") or {}
        if (notice.get("request") == row["id"] and notice.get("reason") == reason
                and notice.get("identity") == row["identity"]
                and notice.get("detail") == detail
                and notice.get("accepted_forms") == accepted_forms
                and not (row.get("held_retry_at")
                         and str(notice.get("at") or "")
                         <= str(row["held_retry_at"]))):
            # After a held retry, the same failure must publish a
            # fresh notice: the learner only re-holds on a notice
            # newer than the recorded rejection, so deduping here
            # left the retried request waiting in silence.
            return
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    notice = {"format": SUPPLY_NOTICE_FORMAT, "request": row["id"],
              "identity": row["identity"], "state": "held", "reason": reason,
              **({"detail": detail} if detail else {}),
              **({"accepted_forms": accepted_forms} if accepted_forms else {}),
              "at": datetime.now(timezone.utc).isoformat()}
    publish(path, {"notice": notice,
                   "signature": private.sign(canonical(notice).encode()).hex()})


def _error_code(exc):
    code = str(exc) if type(exc) is ValueError else ""
    return code if re.fullmatch(r"[a-z0-9_:/-]{1,80}", code or "") \
        else type(exc).__name__


def _queue_entry(row, reason, extra=None):
    """Review-queue entry for one unresolved request (metadata only)."""
    task = row.get("task") or {}
    entry = {"request": row.get("id"), "identity": row.get("identity"),
             "research_sources": row.get("sources"),
             **({"signal_anchor": row["signal_anchor"]}
                if row.get("signal_anchor") else {}),
             "task": {key: task.get(key) for key in
                      ("dataset", "criterion", "input_type", "output_type")},
             **({"operation": task["operation"]}
                if task.get("operation") else {}),
             **({"criterion_original": task["criterion_original"]}
                if task.get("criterion_original") else {}),
             "state": "requires_independent_review",
             "reason": reason}
    if extra:
        entry.update(extra)
    return entry


def emit(requests, pool, inbox, ledger, private, *, review_queue=None, reviewed_dir=None, reviewer=None,
         generated_domains=(), draft_dir=None):
    ready, _ = bounded_json(requests, 650_000)
    if ready.get("format") != "eva-evaluation-requests/1" \
            or not isinstance(ready.get("requests"), list):
        raise ValueError("unknown_request_catalogue")
    # A damaged pool must not stop supply for every request: usable pool
    # items still supply, reviewed/generated material does not depend on
    # the pool at all, and the pool failure is named in the queue.
    candidates = []
    pool_error = None
    try:
        for candidate in collection(pool):
            candidates.append(candidate)
    except Exception as exc:
        pool_error = _error_code(exc)
    ledger.executescript(
        "CREATE TABLE IF NOT EXISTS issuance(request TEXT PRIMARY KEY,"
        "item TEXT UNIQUE,payload TEXT);"
        "CREATE TABLE IF NOT EXISTS reserved(input TEXT PRIMARY KEY);"
        "CREATE TABLE IF NOT EXISTS issuance_round(request TEXT PRIMARY KEY,"
        "round INTEGER);")
    ledger.commit()

    def permits_wire(item, row):
        if "exposure_check" not in item:
            return True  # Existing independently attested, externally supplied material.
        if item["exposure_check"] != CHECK:
            return False
        try:
            actual, _ = bounded_json(requests.parent / "evaluation-exposure.json", 650_000)
            if (actual.get("format") != FORMAT or actual["identity"] != row["identity"] or
                    row["id"] not in actual["requests"] or actual["calls"] < 1
                    or not isinstance(actual["literal_fields"], list)
                    or not isinstance(actual["seen"], list)):
                return False
            return _draft_exposure_clear(item, actual)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def reserved_check(fingerprints):
        return any(
            ledger.execute("SELECT 1 FROM reserved WHERE input=?",
                           (fingerprint,)).fetchone()
            for fingerprint in fingerprints)

    def emit_row(row):
        """(new, waiting, queue_entry) for one pending request."""
        ident = row["id"]
        bundle = None
        new = 0
        with ledger:
            saved = ledger.execute("SELECT payload FROM issuance WHERE request=?", (ident,)).fetchone()
            if saved:
                try:
                    bundle = json.loads(saved[0])
                    expires = datetime.fromisoformat(
                        bundle["manifest"]["expires"])
                    if bundle["manifest"].get("request") != ident \
                            or not isinstance(bundle.get("signature"), str):
                        raise ValueError("issuance_record_invalid")
                except (KeyError, TypeError, ValueError, AttributeError):
                    # A damaged issuance record must not seal the
                    # request forever: drop it like an expired bundle
                    # (input reservations stay, single use is not
                    # relaxed) and fall through to fresh supply.
                    ledger.execute("DELETE FROM issuance WHERE request=?",
                                   (ident,))
                    ledger.execute(
                        "INSERT INTO issuance_round VALUES(?,1) "
                        "ON CONFLICT(request) DO UPDATE SET round=round+1",
                        (ident,))
                    saved = None
                    bundle = None
                    expires = None
                if bundle is not None and expires is not None \
                    and expires <= datetime.now(timezone.utc):
                    # An expired bundle can never be accepted; re-presenting
                    # it forever sealed the request.  Drop the issuance
                    # (reservations stay: single use is not relaxed),
                    # advance the issuance round so regenerated inputs
                    # differ from the consumed ones, and fall through to
                    # fresh supply.
                    ledger.execute("DELETE FROM issuance WHERE request=?",
                                   (ident,))
                    ledger.execute(
                        "INSERT INTO issuance_round VALUES(?,1) "
                        "ON CONFLICT(request) DO UPDATE SET round=round+1",
                        (ident,))
                    saved = None
                    bundle = None
            if bundle is None:
                round_row = ledger.execute(
                    "SELECT round FROM issuance_round WHERE request=?",
                    (ident,)).fetchone()
                issuance_round = round_row[0] if round_row else 0
                compatible = False
                unavailable_exposure = False
                approved = None
                reviewed_reason = None
                if reviewed_dir is not None:
                    approved, reviewed_reason = reviewed_material_status(
                        reviewed_dir, reviewer, row)
                available = [approved, *candidates] \
                    if approved is not None else candidates
                canonical_criterion, _paraphrased = \
                    row_canonical_criterion(row)
                from daily_material_author import reference_triple
                accepted = {row["task"]["criterion"], canonical_criterion}
                triple = reference_triple(canonical_criterion) \
                    if isinstance(canonical_criterion, str) else None
                if triple is not None:
                    accepted.add(triple[0])
                # A research/general family's evaluated form fixes its
                # types; a legacy row's declared proposal types do not
                # make otherwise-bound material incompatible.
                expected_types = (triple[1], triple[2]) if triple else (
                    row["task"].get("input_type"),
                    row["task"].get("output_type"))
                approved_compatible = False
                consumed_candidate = None
                for position, (allowed, item, spec, fingerprints) \
                        in enumerate(available):
                    bound = bool(set(row["sources"]).intersection(item["research_anchors"])) or (
                        bool(row.get("signal_anchor"))
                        and item.get("signal_anchor") == row["signal_anchor"])
                    if (not bound or
                            spec.get("dataset") != row["task"].get("dataset")
                            or (spec.get("input_type"),
                                spec.get("output_type")) != expected_types
                            or spec["criterion"] not in accepted):
                        continue
                    compatible = True
                    if approved is not None and position == 0:
                        approved_compatible = True
                    if not permits_wire(item, row):
                        unavailable_exposure = True
                        continue
                    if ledger.execute("SELECT 1 FROM issuance WHERE item=?", (allowed,)).fetchone() or reserved_check(fingerprints):
                        if approved is not None and position == 0:
                            # The signed candidate was already issued
                            # once (its bundle expired): single use
                            # stands, so a fresh draft with new inputs
                            # must be authored and signed instead of
                            # waiting on consumed material forever.
                            consumed_candidate = allowed
                        continue
                    manifest = {"format": "eva-independent-daily/1", "request": ident, "identity": row["identity"],
                        "research_sources": sorted(set(row["sources"])),
                        **({"signal_anchor": row["signal_anchor"]} if row.get("signal_anchor") else {}), "expires": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
                        **{key: item[key] for key in ("non_exposure_attested", "provenance", "material")},
                        **({"comparison": item["comparison"]} if "comparison" in item else {}),
                        **({"exposure_check": item["exposure_check"]} if "exposure_check" in item else {})}
                    bundle = {"manifest": manifest, "signature": private.sign(canonical(manifest).encode()).hex()}
                    if len(canonical(bundle).encode()) > 120_000:
                        # The learner inbox accepts at most 120000
                        # bytes; issuing a larger bundle would seal the
                        # request behind an unreadable file.
                        bundle = None
                        unavailable_exposure = True
                        continue
                    ledger.execute("INSERT INTO issuance VALUES(?,?,?)", (ident, allowed, canonical(bundle)))
                    ledger.executemany("INSERT INTO reserved VALUES(?)", ((f,) for f in fingerprints))
                    new = 1
                    break
                if bundle is None:
                    if approved is not None and not approved_compatible:
                        reviewed_reason = \
                            "reviewed_invalid:material_unbound"
                    reason = supply_reason(
                        row, compatible, unavailable_exposure,
                        policies=[policy for policy, _ in generated_domains])
                    definitive = reason == OUTSIDE_TRIPLE or reason.startswith(
                        "supply_authorization_missing_")
                    drafted = None
                    if not definitive and draft_dir is not None \
                            and generated_domains:
                        nonce = ("consumed:" + consumed_candidate[:16]
                                 if consumed_candidate else
                                 f"round{issuance_round}"
                                 if issuance_round else
                                 f"held-retry{row['held_retry_count']}"
                                 if row.get("held_retry_count")
                                 else None)
                        drafted = generated_draft(
                            row, generated_domains,
                            requests.parent / "evaluation-exposure.json",
                            draft_dir, reissue_nonce=nonce,
                            reserved_check=reserved_check)
                    # Definitive non-acceptance -- and a deterministic
                    # generation failure, which the same shape would
                    # reproduce every cycle -- is recorded back to the
                    # learner, signed, in this same cycle, so it holds
                    # with the reason (and the forms that would pass)
                    # instead of waiting in silence.  A transient
                    # shortage publishes nothing and withdraws any
                    # stale held notice so the learner is not re-held
                    # on every restart.
                    notice_reason = reason if definitive else \
                        deterministic_generation_notice(drafted)
                    if notice_reason:
                        detail, accepted = (None, None) if definitive \
                            else generation_notice_detail(row, drafted)
                        publish_supply_notice(
                            inbox, private, row, notice_reason,
                            detail=detail, accepted_forms=accepted)
                    else:
                        try:
                            (inbox / (ident + ".supply.json")).unlink()
                        except OSError:
                            pass
                    extra = {}
                    if notice_reason and not definitive:
                        extra["supply_notice"] = notice_reason
                    if reviewed_reason:
                        extra["reviewed_invalid"] = reviewed_reason
                    if drafted and drafted != reviewed_reason:
                        extra["draft_reason"] = drafted
                    if pool_error:
                        extra["pool_error"] = pool_error
                    if consumed_candidate:
                        extra["consumed_candidate_sha256"] = \
                            consumed_candidate
                    queue_reason = reviewed_reason or drafted or (
                        "pool_unavailable:" + pool_error
                        if pool_error and reason == "no_approved_match"
                        else reason)
                    return 0, 1, _queue_entry(row, queue_reason, extra)
        path = inbox / (ident + ".evidence.json")
        if path.exists():
            try:
                existing, _ = bounded_json(path, 120_000)
            except (OSError, ValueError, KeyError, TypeError,
                    AttributeError):
                # A corrupt evidence file is restored from the ledger's
                # own issuance record; the signed bundle is unchanged.
                publish(path, bundle)
                return new, 0, None
            if existing != bundle:
                manifest = existing.get("manifest") \
                    if isinstance(existing, dict) else None
                try:
                    existing_expires = datetime.fromisoformat(
                        manifest["expires"])
                except (KeyError, TypeError, ValueError):
                    existing_expires = None
                if (isinstance(manifest, dict)
                        and manifest.get("request") == ident
                        and manifest.get("identity") == row["identity"]
                        and existing_expires is not None
                        and existing_expires
                        <= datetime.now(timezone.utc)):
                    # The previous bundle expired in the inbox; replacing
                    # it with the fresh issuance is the reissue path, not
                    # tampering.
                    publish(path, bundle)
                else:
                    # A different, unexpired bundle sits in the inbox.
                    # Never overwrite it silently; name it in the queue
                    # and keep supplying the other requests.
                    return new, 1, _queue_entry(
                        row, "issued_bundle_replaced")
        else:
            publish(path, bundle)
        # Material is issued: any earlier held notice for this
        # request is stale and must not re-hold the revived session.
        try:
            (inbox / (ident + ".supply.json")).unlink()
        except OSError:
            pass
        return new, 0, None

    new = waiting = 0
    unresolved = {}
    for row in ready["requests"]:
        if not isinstance(row, dict):
            continue
        ident = row.get("id")
        if not isinstance(ident, str) or len(ident) != 64 or any(ch not in "0123456789abcdef" for ch in ident):
            continue
        if row.get("status") != "pending_independent_material" or row.get("resume_when") == "protected_assessment":
            continue
        try:
            row_new, row_waiting, entry = emit_row(row)
        except Exception as exc:
            # One request's anomaly (damaged row, replaced evidence,
            # ledger hiccup) must not stop supply for the rest; the
            # reason stays in the queue for the operator.
            try:
                ledger.rollback()
            except Exception:
                pass
            row_new, row_waiting = 0, 1
            entry = _queue_entry(row, "supply_error:" + _error_code(exc))
        new += row_new
        waiting += row_waiting
        if entry is not None:
            unresolved[ident] = entry
    if review_queue is not None:
        publish(review_queue, {"format": "eva-independent-daily-review-queue/1",
                               "requests": list(unresolved.values())})
    return {"new_issuance": new, "waiting_for_qualified_material": waiting}


class InstanceLock:
    """Single-instance lock beside the ledger (flock / msvcrt, non-blocking).

    Two supply processes on one ledger would race the single-use
    reservation, so a second instance refuses to start instead of
    corrupting issuance.  The lock is held for the process lifetime and
    released by the OS on exit, including crashes.
    """

    def __init__(self, path, stamp=None):
        self.path = Path(path)
        self.stamp = stamp
        self._stream = None
        self._started_at = None

    def _publish_holder(self):
        now = datetime.now(timezone.utc).isoformat()
        if self._started_at is None:
            self._started_at = now
        publish(holder_path(self.path), {
            "pid": os.getpid(), "stamp": self.stamp,
            "started_at": self._started_at,
            "heartbeat_at": now})

    def heartbeat(self):
        """Refresh holder freshness; a wedged resident stops doing so.

        Holder existence alone proved only that the process once
        started: a hung resident passed every status check while
        the queue sat still.  Checks compare heartbeat_at (and log
        freshness) instead.
        """
        if self._stream is None:
            return
        try:
            self._publish_holder()
        except OSError:
            pass

    def acquire(self):
        stream = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close()
            raise RuntimeError("supply_already_running") from None
        stream.seek(0)
        stream.truncate()
        stream.write(f"{os.getpid()}\n{self.stamp or ''}\n".encode())
        stream.flush()
        self._stream = stream
        # Holder identity beside the lock: on Windows the locked byte
        # range cannot be read back, so waiters and operator scripts
        # read this file instead of the lock itself.
        try:
            self._publish_holder()
        except OSError:
            pass
        return self

    def release(self):
        if self._stream is None:
            return
        stream, self._stream = self._stream, None
        holder = read_holder(holder_path(self.path))
        if holder and holder.get("pid") == os.getpid():
            try:
                holder_path(self.path).unlink()
            except OSError:
                pass
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        stream.close()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()
        return False


def holder_path(lock_path):
    return Path(lock_path).with_suffix(".holder.json")


def takeover_path(lock_path):
    return Path(lock_path).with_suffix(".takeover.json")


def code_stamp(paths=None):
    """Content stamp of the supply-side code this process is running.

    A resident supply process keeps the code it started with.  When the
    operator deploys newer code and starts a new instance, the stamp is
    how the old resident knows the newcomer is a replacement rather
    than a duplicate, and how the newcomer knows the resident is
    already current.
    """
    if paths is None:
        here = Path(__file__).resolve().parent
        paths = sorted(here.glob("daily_*.py"))
        try:
            import eva.cognition as cognition
            package = Path(cognition.__file__).resolve().parent
            # Every learner-side module supply acceptance depends on,
            # including the session prompt guide and learning search:
            # a deploy touching only those must still replace the
            # resident instead of looking like the same code.
            paths += sorted(package.glob("*.py"))
            paths += sorted((package.parent / "learning").glob("*.py"))
            paths += [package.parent / "dsl.py"]
        except Exception:
            pass
    hasher = hashlib.sha256()
    for path in paths:
        hasher.update(str(Path(path).parent.name + "/"
                          + Path(path).name).encode())
        try:
            hasher.update(Path(path).read_bytes())
        except OSError:
            hasher.update(b"<unreadable>")
    return hasher.hexdigest()


def read_holder(path):
    try:
        value, _ = bounded_json(Path(path), 4_000)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return value if isinstance(value, dict) else None


def write_takeover(path, pid, stamp):
    publish(Path(path), {"pid": pid, "stamp": stamp, "at": time.time()})


def read_takeover(path):
    return read_holder(path)


def should_yield(request, own_pid, own_stamp, *, now=None, fresh=180.0):
    """True when a waiting replacement instance should take over.

    Only a fresh request from another process running different code
    counts: a same-code duplicate must not displace the resident, and
    a stale request from a requester that already died must not stop
    supply.  The requester refreshes its request while it waits.
    """
    if not isinstance(request, dict):
        return False
    if request.get("pid") == own_pid or not request.get("stamp"):
        return False
    if request["stamp"] == own_stamp:
        return False
    at = request.get("at")
    if type(at) not in (int, float):
        return False
    return (time.time() if now is None else now) - at <= fresh


def acquire_or_takeover(lock, *, watch, stamp, timeout=100.0, poll=2.0,
                        sleep=time.sleep, now=time.time):
    """Acquire the ledger lock, replacing a stale-code resident.

    Returns "acquired", "already_current" (a resident running the same
    code already holds the lock), or "timeout" (the holder never
    yielded -- e.g. it predates the takeover protocol).  Only watch
    mode requests takeover; a one-shot check must never displace the
    resident.  Raises the lock error when not watching.
    """
    try:
        lock.acquire()
        return "acquired"
    except (RuntimeError, OSError):
        if not watch:
            raise
    holder_file = holder_path(lock.path)
    request_file = takeover_path(lock.path)
    deadline = now() + timeout
    while True:
        holder = read_holder(holder_file)
        if holder and holder.get("stamp") == stamp:
            return "already_current"
        if now() >= deadline:
            return "timeout"
        try:
            write_takeover(request_file, os.getpid(), stamp)
        except OSError:
            pass
        sleep(poll)
        try:
            lock.acquire()
        except (RuntimeError, OSError):
            continue
        request = read_takeover(request_file)
        if request and request.get("pid") == os.getpid():
            try:
                request_file.unlink()
            except OSError:
                pass
        return "acquired"


class ChangeLogger:
    """Log suppression for the watch loop: emit on change, plus a heartbeat.

    A resident supply process polling every 30 seconds would otherwise
    write the same result line (or the same error) forever and bury the
    transitions that matter.  Identical payloads are emitted once, then
    again every ``heartbeat`` cycles so a silent log still proves life.
    """

    def __init__(self, emit=None, heartbeat=20):
        self._emit = emit or (lambda line: print(line, flush=True))
        self._heartbeat = max(1, heartbeat)
        self._last = None
        self._cycles = 0

    def log(self, payload):
        self._cycles += 1
        key = canonical(payload)
        if key != self._last or self._cycles % self._heartbeat == 0:
            self._emit(json.dumps(payload, ensure_ascii=False))
            self._last = key
            return True
        return False


def load_domains(policy_paths, records):
    """Load and fully validate generated-domain policies (banks included)."""
    loaded = []
    for policy_path in policy_paths:
        policy, _ = bounded_json(Path(policy_path).resolve(strict=True), 32_000)
        problems = validate_standing_policy(policy, records, allow_legacy=True)
        if problems:
            raise ValueError(
                "generated_domain_policy_invalid:" + ",".join(problems))
        loaded.append((policy, records))
    return tuple(loaded)


class PolicyWatcher:
    """Reload standing policies when their files change (watch mode).

    An operator reference sync (provision --sync-references) then takes
    effect without restarting the resident supply process.  An invalid
    replacement never replaces the working policy: the previous domains
    keep serving and the error is reported once per change.
    """

    def __init__(self, policy_paths, records):
        self._paths = [Path(path).resolve() for path in policy_paths]
        self._records = records
        self.domains = load_domains(self._paths, records) if self._paths else ()
        self._stamps = self._stamp()

    def _stamp(self):
        stamps = []
        for path in self._paths:
            try:
                stat = path.stat()
                stamps.append((stat.st_mtime_ns, stat.st_size))
            except OSError:
                stamps.append(None)
        return tuple(stamps)

    def poll(self):
        """(domains, error) -- error is a code string when a reload failed."""
        stamps = self._stamp()
        if stamps == self._stamps:
            return self.domains, None
        try:
            self.domains = load_domains(self._paths, self._records)
            self._stamps = stamps
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return self.domains, (
                str(exc) if type(exc) is ValueError
                else "generated_domain_policy_unreadable")
        return self.domains, None


def preflight(*, requests, pool, inbox, ledger_path, key, queue,
              reviewed, draft_dir, records, domains):
    """Startup checks that fail fast instead of crash-looping under a task
    scheduler.  Returns warning payloads for conditions watch mode can
    wait out (the profile's request file not existing yet)."""
    problems = []
    if not pool.is_dir():
        problems.append("pool_missing")
    else:
        try:
            list(collection(pool))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            problems.append("pool_catalogue_invalid:" + (
                str(exc) if type(exc) is ValueError else type(exc).__name__))
    if not ledger_path.parent.is_dir():
        problems.append("ledger_directory_missing")
    if not key.is_file():
        problems.append("issuer_key_missing")
    for label, folder in (("reviewed", reviewed), ("draft", draft_dir),
                          ("records", records)):
        if folder is not None and not folder.is_dir():
            problems.append(label + "_directory_missing")
    if reviewed is not None and draft_dir is not None and paths_overlap(
            reviewed, draft_dir):
        problems.append("reviewed_and_draft_directories_overlap")
    for policy, policy_records in domains:
        problems.extend(
            "policy:" + problem for problem in validate_standing_policy(
                policy, policy_records, allow_legacy=True))
    if problems:
        raise SystemExit("supply preflight failed: " + ", ".join(problems))
    inbox.mkdir(parents=True, exist_ok=True)
    warnings = []
    if not requests.is_file():
        warnings.append({"waiting_for_requests": str(requests)})
    drift = sorted({ref for policy, _ in domains
                    for ref in reference_drift(policy)})
    if domains and drift:
        # Display only: widening the scope is the operator's explicit
        # provision --sync-references decision, never automatic here.
        warnings.append({"policy_reference_drift": drift})
    return warnings


def watch_stamp(paths=(), directories=()):
    """Change stamp for watch loops: file identities, not contents.

    The learner republishes its request page on a short rotation; a
    resident polling on a longer fixed interval can systematically
    miss a page.  Watching for changes and running on change (with the
    interval as a heartbeat) keeps every page visible to supply.
    """
    stamp = []
    for path in paths:
        try:
            stat = Path(path).stat()
            stamp.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            stamp.append((str(path), None, None))
    for directory in directories:
        try:
            entries = sorted(Path(directory).glob("*.json"))[:512]
        except OSError:
            entries = []
        for path in entries:
            try:
                stat = path.stat()
                stamp.append((str(path), stat.st_mtime_ns, stat.st_size))
            except OSError:
                stamp.append((str(path), None, None))
    return tuple(stamp)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "pool", "inbox", "ledger", "private-key"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=30.0,
                        help="watch polling interval in seconds (default 30)")
    parser.add_argument("--review-queue", type=Path,
                        help="Evaluator-only JSON file for currently unmatched requests")
    parser.add_argument("--reviewed-dir", type=Path, help="Reviewer-owned directory with signed draft approvals")
    parser.add_argument("--reviewer-public-key", help="Pinned separate reviewer Ed25519 public key, as hex")
    parser.add_argument("--generated-domain", type=Path, action="append", default=[],
                        help="Standing generated-domain policy JSON (repeatable); "
                             "its banks are read from --domain-records")
    parser.add_argument("--domain-records", type=Path,
                        help="Evaluator-only directory holding generated-domain bank records")
    parser.add_argument("--draft-dir", type=Path,
                        help="Reviewer-owned directory receiving unsigned generated drafts")
    args = parser.parse_args(argv)
    if (args.reviewed_dir is None) != (args.reviewer_public_key is None):
        parser.error("--reviewed-dir and --reviewer-public-key must be specified together")
    if bool(args.generated_domain) != (args.domain_records is not None and args.draft_dir is not None):
        parser.error("--generated-domain requires --domain-records and --draft-dir together")
    if not 0 < args.interval <= 3600:
        parser.error("--interval must be within (0, 3600] seconds")
    key, inbox, requests, pool, ledger_path = (item.resolve() for item in
        (args.private_key, args.inbox, args.requests, args.pool, args.ledger))
    if any(item.is_relative_to(inbox) for item in (key, ledger_path, pool)):
        raise SystemExit("Keep evaluator credentials, ledger and pool outside the learner's inbox.")
    queue = args.review_queue.resolve() if args.review_queue else None
    if queue is not None and (
        queue.suffix != ".json" or queue.parent != ledger_path.parent
        or queue.is_relative_to(inbox) or queue.is_relative_to(requests.parent)
        or queue in {key, ledger_path, requests, (pool / "catalogue.json").resolve()}
        or queue.name.endswith(".dataset.json")
    ):
        raise SystemExit("Keep the review queue beside the evaluator ledger and outside learner directories.")
    try:
        private = load_pem_private_key(key.read_bytes(), password=None)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            "Issuer key unreadable: " + type(exc).__name__) from None
    if not isinstance(private, Ed25519PrivateKey):
        raise SystemExit("An externally provisioned evaluator Ed25519 key is required.")
    reviewed = reviewer = None
    if args.reviewed_dir is not None:
        try:
            reviewed = args.reviewed_dir.resolve(strict=True)
        except OSError:
            parser.error("Reviewed directory does not exist")
        if (not reviewed.is_dir() or reviewed.is_relative_to(requests.parent)
                or reviewed.is_relative_to(inbox) or inbox.is_relative_to(reviewed)
                or requests.parent.is_relative_to(reviewed)):
            parser.error("Keep signed drafts in a separate reviewer-only directory")
        if not re.fullmatch(r"[0-9a-f]{64}", args.reviewer_public_key):
            parser.error("Reviewer key must be 64 lower-case hex digits")
        public_raw = bytes.fromhex(args.reviewer_public_key)
        if public_raw == private.public_key().public_bytes_raw():
            parser.error("Reviewer and issuer keys must be different")
        reviewer = Ed25519PublicKey.from_public_bytes(public_raw)
    records = draft_dir = None
    watcher = None
    domains = ()
    if args.generated_domain:
        try:
            records = args.domain_records.resolve(strict=True)
        except OSError:
            parser.error("Domain records directory does not exist")
        draft_dir = args.draft_dir.resolve()
        if (not records.is_dir() or records.is_relative_to(inbox)
                or records.is_relative_to(requests.parent)
                or draft_dir.is_relative_to(inbox)
                or draft_dir.is_relative_to(requests.parent)
                or draft_dir == records):
            parser.error("Keep domain banks and generated drafts outside learner directories")
        draft_dir.mkdir(parents=True, exist_ok=True)
        try:
            watcher = PolicyWatcher(args.generated_domain, records)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from None
        domains = watcher.domains
    warnings = preflight(
        requests=requests, pool=pool, inbox=inbox, ledger_path=ledger_path,
        key=key, queue=queue, reviewed=reviewed, draft_dir=draft_dir,
        records=records, domains=domains)
    logger = ChangeLogger(
        emit=None if args.watch else
        (lambda line: print(line, file=sys.stderr, flush=True)))
    for warning in warnings:
        logger.log(warning)
    stamp = code_stamp()
    lock = InstanceLock(ledger_path.with_suffix(".lock"), stamp=stamp)
    try:
        outcome = acquire_or_takeover(lock, watch=args.watch, stamp=stamp)
    except (RuntimeError, OSError):
        outcome = "refused"
    if outcome == "already_current":
        # Not a failure: the resident already runs this code.  Exit 0 so
        # a restart-on-failure scheduler does not relaunch this duplicate
        # in a loop.
        print("A supply instance running the current code already holds "
              "the ledger lock; not starting a duplicate.", flush=True)
        return
    if outcome != "acquired":
        holder = read_holder(holder_path(lock.path)) or {}
        raise SystemExit(
            "Another supply instance holds the ledger lock and did not "
            "yield to this newer instance; refusing to run two supply "
            "processes on one ledger. The holder may predate the "
            "takeover protocol: stop it (Stop-Supply.ps1, or the pid "
            f"in {holder_path(lock.path)}: {holder.get('pid')}) and "
            "start again.")
    try:
        with sqlite3.connect(ledger_path) as ledger:
            ledger.executescript("CREATE TABLE IF NOT EXISTS issuance(request TEXT PRIMARY KEY,item TEXT UNIQUE,payload TEXT);"
                                 "CREATE TABLE IF NOT EXISTS reserved(input TEXT PRIMARY KEY);")
            last_stamp = None
            last_run = 0.0
            while True:
                if args.watch and should_yield(
                        read_takeover(takeover_path(lock.path)),
                        os.getpid(), stamp):
                    # A replacement instance running different (newly
                    # deployed) code is waiting for the lock.  Yield
                    # instead of sealing supply on stale code forever;
                    # the scheduler or the waiter starts current code.
                    logger.log({"supply_yielding_to_replacement": True})
                    try:
                        takeover_path(lock.path).unlink()
                    except OSError:
                        pass
                    # Nonzero so a restart-on-failure scheduler also
                    # relaunches current code if the waiter died.
                    raise SystemExit(3)
                if watcher is not None:
                    domains, reload_error = watcher.poll()
                    if reload_error:
                        logger.log({"policy_reload_error": reload_error})
                stamp_now = watch_stamp(
                    [requests, requests.parent / "evaluation-exposure.json"],
                    [path for path in (reviewed, draft_dir)
                     if path is not None])
                due = (not args.watch or stamp_now != last_stamp
                       or time.time() - last_run >= args.interval)
                if not due:
                    time.sleep(min(2.0, args.interval))
                    continue
                last_stamp = stamp_now
                last_run = time.time()
                if args.watch:
                    lock.heartbeat()
                if requests.is_file():
                    try:
                        result = emit(
                            requests, pool, inbox, ledger, private,
                            review_queue=queue, reviewed_dir=reviewed,
                            reviewer=reviewer, generated_domains=domains,
                            draft_dir=draft_dir)
                    except Exception as exc:
                        if not args.watch:
                            raise
                        # Watch mode survives a transiently unreadable
                        # request file, catalogue, or ledger hiccup; the
                        # next cycle retries.  The error is logged once
                        # per change, not once per cycle.
                        try:
                            ledger.rollback()
                        except sqlite3.Error:
                            pass
                        logger.log({"supply_error": type(exc).__name__,
                                    "detail": str(exc)[:200]})
                    else:
                        if args.watch:
                            logger.log(result)
                        else:
                            print(json.dumps(result), flush=True)
                elif not args.watch:
                    print(json.dumps({
                        "new_issuance": 0,
                        "waiting_for_qualified_material": 0,
                        "requests_missing": True}), flush=True)
                else:
                    # Watching the wrong profile must not look like healthy
                    # idleness: say so, once per change.
                    logger.log({"requests_missing": True,
                                "requests": str(requests)})
                if not args.watch:
                    return
                # Short tick: takeover requests and request-page
                # rotation are noticed promptly whatever the
                # configured interval is.
                time.sleep(min(2.0, args.interval))
    finally:
        lock.release()


if __name__ == "__main__":
    main()
