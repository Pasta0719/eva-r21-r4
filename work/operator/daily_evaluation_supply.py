"""Optional evaluator-owned supply from an already approved independent pool.

Deployment helpers (provision / review / check) share the standing-policy
validation in this module so the criteria enforced at provision time, at
check time, and at supply time cannot drift apart.  The criteria themselves
are unchanged: exact (criterion, input_type, output_type) triple against a
pre-approved semantic kind, dual-implementation oracle, exposure screening,
single use via the ledger, and a separate reviewer signature for generated
drafts.  Nothing here auto-signs a review or widens an approval scope; the
only scope change is an explicit operator-run reference sync in
daily_supply_provision.py.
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
# signing on the generated draft remains required either way.
FULL_GENERAL = {"grammar": "general/1", "version": 1}


def policy_general(policy):
    """True when the policy authorizes general non-taste evaluation."""
    value = policy.get("general_authoring") if isinstance(policy, dict) else None
    return value == FULL_GENERAL


def general_drift(policy):
    """True when general evaluation is implemented but not authorized."""
    return not policy_general(policy)


def row_canonical_criterion(row):
    """Canonical criterion for a request row, re-derived operator-side.

    Returns (canonical, paraphrased).  The learner's canonical string is
    never trusted: when the original wording is carried, the mapping is
    recomputed here and must reproduce it; a legacy row whose criterion
    is itself free wording is mapped directly.  (None, False) when the
    wording does not map unambiguously.
    """
    from daily_material_author import REFERENCES
    from eva.cognition.criterion_paraphrase import canonicalize_criterion
    from eva.cognition.criterion_research import research_from_wording
    from eva.cognition.criterion_spec import spec_from_wording
    task = row.get("task") or {}
    triples = tuple(REFERENCES.values())
    source, target = task.get("input_type"), task.get("output_type")
    original = task.get("criterion_original")
    if original:
        wording = task.get("operation") \
            if task.get("paraphrase_mapped_from") == "operation" else original
        canonical, _status = canonicalize_criterion(
            wording, source, target, triples)
        if canonical is not None and canonical == task.get("criterion"):
            return canonical, True
        # Authored kind: re-derive the spec from the original wording
        # (or the operation wording); never trust the learner's string.
        for candidate in (wording, original, task.get("operation")):
            spec, _spec_status = spec_from_wording(candidate, source, target)
            if spec is not None and spec == task.get("criterion"):
                return spec, True
        research, _research_status = research_from_wording(
            original, task.get("operation"), source, target)
        if research is not None and research == task.get("criterion"):
            return research, True
        from eva.cognition.criterion_general import general_from_wording
        general, _general_status = general_from_wording(
            original, task.get("operation"), source, target)
        if general is not None and general == task.get("criterion"):
            return general, True
        return None, True
    canonical, status = canonicalize_criterion(
        task.get("criterion"), source, target, triples)
    if canonical is None:
        # Operation wording may carry the spec when the criterion does not.
        canonical, status = canonicalize_criterion(
            task.get("operation"), source, target, triples)
        if canonical is not None:
            return canonical, True
        # Authored kind stated in the criterion or the operation.
        for candidate in (task.get("criterion"), task.get("operation")):
            spec, _spec_status = spec_from_wording(candidate, source, target)
            if spec is not None:
                return spec, True
        # Research extraction/comparison and general non-taste tasks
        # stated in the wording (legacy held requests included;
        # acceptance widening re-judges them).  A specific general act
        # wins over broader research cues; taste-only wording does not
        # map and stays held.
        research, _research_status = research_from_wording(
            task.get("criterion"), task.get("operation"), source, target)
        from eva.cognition.criterion_general import general_from_wording
        general, general_status = general_from_wording(
            task.get("criterion"), task.get("operation"), source, target)
        if general is not None and (research is None
                                    or general_status not in ("summarize",
                                                              "claims")):
            return general, True
        if research is not None:
            return research, True
        if general is not None:
            return general, True
        return None, False
    return canonical, status == "mapped"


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
    must equal a pre-approved reference triple, the operation must be stated,
    and every cited source must be a well-formed source ID (existence in the
    learner's store is checked learner-side before the request is made and
    again before material is accepted).  Only the legacy scope additionally
    requires the operation wording and source IDs to have been enumerated in
    advance.
    """
    from daily_material_author import REFERENCES, HEX, parse_triple
    try:
        task = row["task"]
        sources = row["sources"]
        anchor = row.get("signal_anchor")
        if (not isinstance(task.get("operation"), str) or not task["operation"].strip()
                or len(task["operation"]) > 500
                or not isinstance(sources, list)
                or any(not isinstance(h, str) or not HEX.fullmatch(h) for h in sources)
                or bool(sources) == bool(anchor)
                or (anchor and not HEX.fullmatch(str(anchor)))):
            return None
        if anchor and policy.get("scope") != STANDING_SCOPE:
            return None
        if policy.get("scope") == LEGACY_SCOPE:
            if (task["operation"] not in policy.get("operations", [])
                    or not set(sources) <= set(policy.get("approved_sources", []))):
                return None
        elif policy.get("scope") != STANDING_SCOPE:
            return None
        canonical, paraphrased = row_canonical_criterion(row)
        if canonical is None:
            return None
        from eva.cognition.criterion_research import is_research
        if is_research(canonical):
            if policy.get("scope") != STANDING_SCOPE \
                    or not policy_research(policy):
                return None
            return canonical
        from eva.cognition.criterion_general import is_general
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
        bank,_=exact(root,policy["banks"][split])
        key=bytes.fromhex(bank["seed"])
        origin=bank["origin"].strip().casefold()
        if (bank["split"]!=split or len(key)!=32 or key in salts or key==bytes(32)
            or not 8<=len(origin)<=170 or origin in origins):raise ValueError("bank_separation")
        salts.add(key)
        origins.add(origin)
        def stream():
            for i in range(4096):
                yield int.from_bytes(hmac.digest(key,canonical(["bounded-disjoint/1",ref,row["id"],split,i,epoch]).encode(),"sha256"),"big")
        numbers=stream()
        def token(n):
            return ("Z" if n%2 else "z")+format(next(numbers),"x")[:6+n%17]
        def number(i):
            return (10000+next(numbers)%90000)*(-1 if i%2 else 1)
        def make_research(i):
            # Unseen synthetic documents with planted labelled fields.
            # Values come from this split's bank stream only; agreement
            # and divergence both occur so a constant answer cannot pass.
            labels = ["場強", "温度", "散乱", "対象者", "評価尺度", "用量",
                      "期間", "所在地", "所属", "結論", "条件", "定義"]
            start = next(numbers) % len(labels)
            fields = [labels[(start + j) % len(labels)]
                      for j in range(3 + i % 2)]
            base = {label: token(j) for j, label in enumerate(fields)}
            docs = []
            for d in range(2 + i % 2):
                order = fields[d % len(fields):] + fields[:d % len(fields)]
                parts = []
                for label in order:
                    value = base[label]
                    if d and (fields.index(label) + i) % 2 == 0:
                        value = token(10 + d)
                    parts.append(f"{label}={value}")
                docs.append(" ".join(parts))
            return docs if source == "texts" else " | ".join(docs)
        def make_general(i):
            # Unseen prose world with planted structure.  Values come
            # from this split's bank stream only; outcomes vary across
            # rows so a constant answer cannot pass the unseen split.
            family = ref.rsplit(":", 1)[1]
            labels = ["温度", "圧力", "所属", "状態", "種類", "期間",
                      "所在地", "評価尺度"]
            start = next(numbers) % len(labels)
            attrs = [labels[(start + j) % len(labels)] for j in range(4)]

            def sentence(entity, attr, value, variant):
                if variant % 3 == 0:
                    return f"{entity}の{attr}は{value}である。"
                if variant % 3 == 1:
                    return f"{attr}について、{entity}では{value}と報告されている。"
                return f"記録では{entity}の{attr}が{value}となっている。"

            def fact_docs(entities, fields, conflict=False):
                docs = []
                for d in range(2):
                    parts = []
                    for e_index, entity in enumerate(entities):
                        for a_index, attr in enumerate(fields):
                            if conflict and d and e_index == 0 and a_index == 0:
                                value = token(40 + d)
                            else:
                                value = fields[attr][entity]
                            parts.append(sentence(
                                entity, attr, value, i + d + e_index + a_index))
                    parts.append(f"{entities[0]}については別の記録もある。")
                    docs.append("".join(parts))
                return docs

            if family in ("claims", "summarize", "contradict"):
                entities = [token(j) for j in range(3)]
                fields = {attr: {entity: token(10 + j)
                                 for j, entity in enumerate(entities)}
                          for attr in attrs[:2]}
                return fact_docs(entities, fields,
                                 conflict=(family == "contradict"
                                           and i % 2 == 0))
            if family == "missing":
                entities = [token(j) for j in range(3)]
                required = attrs[:3]
                fields = {}
                for a_index, attr in enumerate(required):
                    fields[attr] = {
                        entity: token(10 + j)
                        for j, entity in enumerate(entities)
                        if not (i % 2 == 0 and j == a_index % 3)}
                docs = [f"必要な項目は{'、'.join(required)}である。"]
                parts = []
                for attr in required:
                    for entity, value in fields[attr].items():
                        parts.append(sentence(entity, attr, value, i))
                docs.append("".join(parts))
                return docs
            if family == "select":
                entities = [token(j) for j in range(4)]
                wanted = token(20)
                parts = [f"条件は{attrs[0]}が{wanted}であること。"
                         f"並び順は{attrs[1]}の小さい順。"]
                for j, entity in enumerate(entities):
                    parts.append(sentence(
                        entity, attrs[0],
                        wanted if j % 2 == 0 else token(21 + j), i + j))
                    parts.append(sentence(
                        entity, attrs[1], str(30 + (j * 7 + i) % 50),
                        i + j + 1))
                return ["".join(parts)]
            if family == "infer":
                nodes = [token(j) for j in range(5)]
                parts = [f"{nodes[0]}である。", f"{nodes[3]}である。"]
                parts += [f"{nodes[j]}ならば{nodes[j + 1]}である。"
                          for j in range(3)]
                parts.append(f"{nodes[3]}ならば{nodes[4]}である。")
                return ["".join(parts)]
            if family == "explain":
                nodes = [token(j) for j in range(5)]
                parts = [f"{nodes[j]}が起きると{nodes[j + 1]}が起きる。"
                         for j in range(3)]
                parts.append(f"{nodes[4]}が起きると{nodes[2]}が起きる。")
                parts.append(f"質問は{nodes[3]}の原因である。")
                return "".join(parts)
            if family == "verify":
                entity, other = token(0), token(1)
                value, rival = token(2), token(3)
                claim_value = (value if i % 3 == 0 else
                               rival if i % 3 == 1 else token(4))
                claim_entity = entity if i % 3 != 2 else token(5)
                return (sentence(entity, attrs[0], value, i)
                        + sentence(other, attrs[0], rival, i + 1)
                        + f"主張は{claim_entity}の{attrs[0]}が"
                          f"{claim_value}であること。")
            if family == "plan":
                states = [token(j) for j in range(5)]
                actions = [token(10 + j) for j in range(4)]
                parts = [f"現在は{states[0]}である。",
                         f"目標は{states[3]}である。"]
                for j in range(3):
                    parts.append(f"行動{actions[j]}は{states[j]}のときに"
                                 f"{states[j + 1]}にする。")
                parts.append(f"行動{actions[3]}は{states[0]}のときに"
                             f"{states[4]}にする。")
                if i % 4 == 3:
                    parts[1] = f"目標は{token(30)}である。"
                return "".join(parts)
            if family == "procedure":
                steps = [token(j) for j in range(4)]
                order = steps[::] if i % 2 else steps[::-1]
                parts = [f"手順は{'、'.join(order)}である。"]
                parts += [f"{steps[j]}は{steps[j + 1]}より前に行う。"
                          for j in range(3)]
                return "".join(parts)
            if family == "predict":
                base = 10000 + next(numbers) % 9000
                if i % 2:
                    factor = 2
                    history = [base, base * factor, base * factor * factor]
                    rule = f"規則は前の値を{factor}倍することである。"
                else:
                    step = 1111 + next(numbers) % 8000
                    history = [base, base + step, base + 2 * step]
                    rule = f"規則は前の値に{step}を加えることである。"
                return (rule + "履歴は"
                        + "、".join(str(v) for v in history) + "である。")
            if family == "choose":
                limit = 40 + next(numbers) % 30
                parts = []
                for j in range(4):
                    cost = 10 + next(numbers) % 70
                    effect = 10 + next(numbers) % 90
                    parts.append(f"案{token(j)}の費用は{cost}、"
                                 f"効果は{effect}である。")
                parts.append(f"制約は費用が{limit}以下であること。")
                return "".join(parts)
            if family == "translate":
                words = [token(j) for j in range(3)]
                mapped = [token(10 + j) for j in range(3)]
                pairs = "、".join(f"{a}が{b}" for a, b in zip(words, mapped))
                return (f"用語対応は{pairs}である。"
                        f"文は{' '.join(words[::-1])}である。")
            raise ValueError("unsupported_generated_input")
        def make(i):
            if isinstance(ref, str) and ref.startswith("general/1:"):
                return make_general(i)
            if isinstance(ref, str) and ref.startswith("research/1:"):
                return make_research(i)
            n=2+i%6
            if source=="num":return number(i)
            if source=="nums":return [number(i+j) for j in range(n)]
            if source=="texts":return [token(i+j) for j in range(n)]
            if source=="graph":return {"root":[token(i+j) for j in range(n)]}
            if source=="text":
                v=token(i)
                if ref!="ascii-identifier-length/1":v=" "*(i%3)+v+" "*((i+1)%3)
                return v
            raise ValueError("unsupported_generated_input")
        values=[]
        for i in range(8):
            for _ in range(128):
                v=make(i)
                seen=typed_atoms(v)
                if not atoms&seen:
                    atoms.update(seen)
                    values.append(v)
                    break
            else:raise ValueError("input_generation_exhausted")
        if isinstance(ref,str) and ref.startswith(("spec/1:", "general/1:")):
            # Authored kind: each split must actually exercise the task
            # (both outcomes for a boolean, at least three distinct
            # answers otherwise), or a constant guess could pass the
            # unseen split.  Rejection-sample replacements from the same
            # bank stream; exposure atoms stay disjoint throughout.
            from daily_material_author import reference as _reference
            def outputs(rows):
                return [repr(_reference(v,ref)) for v in rows]
            def diverse(rows):
                found=set(outputs(rows))
                return found=={"True","False"} if target=="bool" \
                    else len(found)>=3
            attempts=0
            while not diverse(values) and attempts<512:
                attempts+=1
                candidate=make(8+attempts)
                seen=typed_atoms(candidate)
                current=outputs(values)
                try:
                    answer=repr(_reference(candidate,ref))
                except (ValueError,TypeError,KeyError,ArithmeticError):
                    continue
                if answer in current:
                    continue
                # Replace a row whose answer is duplicated, freeing its
                # atoms only when no kept row shares them.
                slot=next((i for i,out in enumerate(current)
                           if current.count(out)>1),None)
                if slot is None:
                    break
                kept_atoms=set()
                for i,v in enumerate(values):
                    if i!=slot:kept_atoms.update(typed_atoms(v))
                if kept_atoms&seen:
                    continue
                values[slot]=candidate
                atoms=kept_atoms|seen
            if not diverse(values):
                raise ValueError("input_generation_exhausted")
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
    for name, expected in sorted(catalogue["approved_files"].items())[:256]:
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


def reviewed_material(root, reviewer, row):
    """Read one request-bound attestation from the independent reviewer."""
    path = root / (row["id"] + ".review.json")
    try:
        if path.is_symlink() or path.resolve().parent != root:
            return None
        envelope, _ = bounded_json(path, 135_000)
        if set(envelope) != {"approval", "signature", "draft"}:
            return None
        approval, draft = envelope["approval"], envelope["draft"]
        actual = hashlib.sha256(canonical(draft).encode()).hexdigest()
        if approval != {
            "format": "eva-daily-reviewed-material/1",
            "request": row["id"],
            "identity": row["identity"],
            "candidate_sha256": actual,
            "decision": "approve_independent_material",
        } or draft.get("non_exposure_attested") is not False or draft.get("exposure_check") != CHECK:
            return None
        signal_bound = bool(row.get("signal_anchor")) and not row["sources"]
        if (draft["research_anchors"] != row["sources"]
                or (signal_bound and draft.get("signal_anchor") != row["signal_anchor"])
                or not re.fullmatch(r"[0-9a-f]{128}", envelope["signature"])):
            return None
        reviewer.verify(bytes.fromhex(envelope["signature"]), canonical(approval).encode())
        item = {**draft, "non_exposure_attested": True}
        spec, seen = validate_material(item, actual)
        return actual, item, spec, seen
    except (OSError, ValueError, KeyError, TypeError, AttributeError, InvalidSignature):
        return None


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
    from eva.cognition.criterion_general import is_general
    from eva.cognition.criterion_research import is_research
    from eva.cognition.criterion_spec import is_spec
    authored = canonical is not None and is_spec(canonical)
    research = canonical is not None and is_research(canonical)
    general = canonical is not None and is_general(canonical)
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
             or (general and ref == canonical and policy_general(policy)))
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


def generated_draft(row, domains, exposure_path, draft_dir):
    """Author one unsigned generated-domain draft for the separate reviewer.

    The issuer never attests its own generated material: the draft goes to a
    reviewer-owned directory and only a reviewer-signed envelope in
    reviewed_dir can turn it into issued material on a later emit() pass.
    Returns a reason code, or None when no domain covers this request.
    """
    import tempfile
    seen_refs = set()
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
            with tempfile.TemporaryDirectory() as scratch:
                tmp = Path(scratch)
                resolved = generate_domain(policy, row, records_root, tmp, epoch=epoch)
                if resolved is None:
                    continue
                (tmp / "snapshot.json").write_text(canonical(exposure), encoding="utf8")
                resolved["exposure_inventory"] = dict(
                    file="snapshot.json", sha256=digest(exposure), kind=FORMAT)
                path = tmp / "resolved.json"
                path.write_text(canonical(resolved), encoding="utf8")
                from daily_training_supply import propose
                item, receipt = propose(row, tmp, path, digest(resolved))
            draft_dir.mkdir(parents=True, exist_ok=True)
            canonical_criterion, paraphrased = row_canonical_criterion(row)
            publish(draft_dir / (row["id"] + ".draft.json"), {
                "format": "eva-daily-generated-draft/1", "request": row["id"],
                "identity": row["identity"], "reference": ref,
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
            return "generated_draft_awaiting_review"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            # Keep the specific reason code visible in the review queue;
            # collapsing everything to one code hid the actual gate.
            code = str(exc) if type(exc) is ValueError else ""
            return code if re.fullmatch(r"[a-z0-9_:/-]{1,80}", code or "") \
                else "generated_domain_unavailable:" + type(exc).__name__
    # No domain matched this request (operation/sources/anchor shape or
    # canonical re-derivation).  Name it instead of leaving the generic
    # no_approved_match, which hid this gate entirely.
    return "matching_reference_unavailable" if domains else None


def publish_supply_notice(inbox, private, row, reason):
    """Signed non-acceptance notice; carries no material and no answers."""
    path = inbox / (row["id"] + ".supply.json")
    try:
        existing, _ = bounded_json(path, 32_000)
        notice = existing.get("notice") or {}
        if (notice.get("request") == row["id"] and notice.get("reason") == reason
                and notice.get("identity") == row["identity"]):
            return
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    notice = {"format": SUPPLY_NOTICE_FORMAT, "request": row["id"],
              "identity": row["identity"], "state": "held", "reason": reason,
              "at": datetime.now(timezone.utc).isoformat()}
    publish(path, {"notice": notice,
                   "signature": private.sign(canonical(notice).encode()).hex()})


def emit(requests, pool, inbox, ledger, private, *, review_queue=None, reviewed_dir=None, reviewer=None,
         generated_domains=(), draft_dir=None):
    ready, _ = bounded_json(requests, 650_000)
    if ready.get("format") != "eva-evaluation-requests/1":
        raise ValueError("unknown_request_catalogue")
    candidates = list(collection(pool))
    def permits_wire(item, row):
        if "exposure_check" not in item:
            return True  # Existing independently attested, externally supplied material.
        if item["exposure_check"] != CHECK:
            return False
        try:
            actual, _ = bounded_json(requests.parent / "evaluation-exposure.json", 650_000)
            if (actual.get("format") != FORMAT or actual["identity"] != row["identity"] or
                    row["id"] not in actual["requests"] or actual["calls"] < 1):
                return False
            fields = set(actual["literal_fields"])
            seen = set(actual["seen"])
            material = item["material"]
            protected = [*material["holdout"]["rows"], *material["replay"]["rows"]]
            if "comparison" in item:
                protected.extend(item["comparison"]["data"]["rows"])
            for pair in protected:
                value = pair[0]
                if digest(input_signature(value)) in seen:
                    return False
                if isinstance(value, str):
                    if literal(value) in fields:
                        return False
                elif (actual.get("typed_capture") != "bounded-atoms/1"
                        or typed_atoms(value) & fields):
                    # Non-text inputs need the typed-atom capture; without it
                    # exposure cannot be ruled out and supply must not issue.
                    return False
            return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    new = waiting = 0
    unresolved = {}
    for row in ready["requests"]:
        ident = row["id"]
        if not isinstance(ident, str) or len(ident) != 64 or any(ch not in "0123456789abcdef" for ch in ident):
            continue
        if row.get("status") != "pending_independent_material" or row.get("resume_when") == "protected_assessment":
            continue
        with ledger:
            saved = ledger.execute("SELECT payload FROM issuance WHERE request=?", (ident,)).fetchone()
            if saved:
                bundle = json.loads(saved[0])
                try:
                    expires = datetime.fromisoformat(
                        bundle["manifest"]["expires"])
                except (KeyError, TypeError, ValueError):
                    expires = None
                if expires is not None and expires <= datetime.now(timezone.utc):
                    # An expired bundle can never be accepted; re-presenting
                    # it forever sealed the request.  Drop the issuance
                    # (reservations stay: single use is not relaxed) and
                    # fall through to fresh supply.
                    ledger.execute("DELETE FROM issuance WHERE request=?",
                                   (ident,))
                    saved = None
                    bundle = None
            else:
                bundle = None
            if bundle is None:
                compatible = False
                unavailable_exposure = False
                approved = reviewed_material(reviewed_dir, reviewer, row) if reviewed_dir is not None else None
                available = [approved, *candidates] if approved is not None else candidates
                for allowed, item, spec, fingerprints in available:
                    canonical_criterion, _paraphrased = row_canonical_criterion(row)
                    from daily_material_author import reference_triple
                    accepted = {row["task"]["criterion"], canonical_criterion}
                    if isinstance(canonical_criterion, str):
                        triple = reference_triple(canonical_criterion)
                        if triple is not None:
                            accepted.add(triple[0])
                    bound = bool(set(row["sources"]).intersection(item["research_anchors"])) or (
                        bool(row.get("signal_anchor"))
                        and item.get("signal_anchor") == row["signal_anchor"])
                    if (not bound or
                            any(row["task"][key] != spec[key] for key in ("dataset", "input_type", "output_type"))
                            or spec["criterion"] not in accepted):
                        continue
                    compatible = True
                    if not permits_wire(item, row):
                        unavailable_exposure = True
                        continue
                    if ledger.execute("SELECT 1 FROM issuance WHERE item=?", (allowed,)).fetchone() or any(
                            ledger.execute("SELECT 1 FROM reserved WHERE input=?", (f,)).fetchone() for f in fingerprints):
                        continue
                    manifest = {"format": "eva-independent-daily/1", "request": ident, "identity": row["identity"],
                        "research_sources": row["sources"],
                        **({"signal_anchor": row["signal_anchor"]} if row.get("signal_anchor") else {}), "expires": (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(),
                        **{key: item[key] for key in ("non_exposure_attested", "provenance", "material")},
                        **({"comparison": item["comparison"]} if "comparison" in item else {}),
                        **({"exposure_check": item["exposure_check"]} if "exposure_check" in item else {})}
                    bundle = {"manifest": manifest, "signature": private.sign(canonical(manifest).encode()).hex()}
                    ledger.execute("INSERT INTO issuance VALUES(?,?,?)", (ident, allowed, canonical(bundle)))
                    ledger.executemany("INSERT INTO reserved VALUES(?)", ((f,) for f in fingerprints))
                    new += 1
                    break
                if bundle is None:
                    waiting += 1
                    reason = supply_reason(
                        row, compatible, unavailable_exposure,
                        policies=[policy for policy, _ in generated_domains])
                    if reason == OUTSIDE_TRIPLE or reason.startswith(
                            "supply_authorization_missing_"):
                        # Definitive non-acceptance is recorded back to the
                        # learner, signed, so it holds instead of waiting.
                        publish_supply_notice(inbox, private, row, reason)
                    else:
                        # Supplyable now (draft, waiting material, or wire
                        # state): withdraw any stale held notice so the
                        # learner is not re-held on every restart.
                        try:
                            (inbox / (ident + ".supply.json")).unlink()
                        except OSError:
                            pass
                    if not (reason == OUTSIDE_TRIPLE or reason.startswith(
                            "supply_authorization_missing_")) \
                            and draft_dir is not None and generated_domains:
                        drafted = generated_draft(
                            row, generated_domains,
                            requests.parent / "evaluation-exposure.json", draft_dir)
                        if drafted:
                            reason = drafted
                    if review_queue is not None:
                        # Only proposal metadata; this file conveys no approval or evaluation answers.
                        unresolved[ident] = {"request": ident, "identity": row["identity"],
                            "research_sources": row["sources"],
                            **({"signal_anchor": row["signal_anchor"]} if row.get("signal_anchor") else {}),
                            "task": {key: row["task"][key] for key in ("dataset", "criterion", "input_type", "output_type")},
                            **({"operation": row["task"]["operation"]}
                               if row["task"].get("operation") else {}),
                            **({"criterion_original": row["task"]["criterion_original"]}
                               if row["task"].get("criterion_original") else {}),
                            "state": "requires_independent_review",
                            "reason": reason}
                    continue
        path = inbox / (ident + ".evidence.json")
        if path.exists():
            if bounded_json(path, 120_000)[0] != bundle:
                raise ValueError("issued_bundle_replaced")
        else:
            publish(path, bundle)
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
            publish(holder_path(self.path), {
                "pid": os.getpid(), "stamp": self.stamp,
                "started_at": datetime.now(timezone.utc).isoformat()})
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
        paths = [Path(__file__).resolve(),
                 here / "daily_material_author.py",
                 here / "daily_training_supply.py"]
        try:
            import eva.cognition as cognition
            package = Path(cognition.__file__).resolve().parent
            paths += sorted(package.glob("criterion_*.py"))
            paths += [package / "daily_wire_exposure.py",
                      package / "independent_material.py"]
        except Exception:
            pass
    hasher = hashlib.sha256()
    for path in paths:
        hasher.update(str(Path(path).name).encode())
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
        raise SystemExit(
            "A supply instance running the current code already holds "
            "the ledger lock; not starting a duplicate.")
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
                time.sleep(args.interval)
    finally:
        lock.release()


if __name__ == "__main__":
    main()
