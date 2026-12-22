"""Pure custody-side B material assembly. Caller authenticates APP provenance and scope.

No file opens, authority, signatures, or model calls. Output remains protected.
"""
from hashlib import sha256

from automatic_synthetic_material import _target
from eva.dsl import execute
from eva.kernel import canonical, digest
from post_cold_attribution import blind_commitment
from prospective_blind_corpus import FORMAT, MAX_BYTES, leaf_binding, open_frozen_corpus
from prospective_comparison_host import _SOURCE_MAX
from prospective_scope_index import MAX_ENTRIES, ScopeLeaf, _commitment
from research_formal_material import _independent_label
from research_matched_task import FORMAT as SOURCE_FORMAT, reconstruct
from research_numeric_exposure import case_identity

_FAMILIES = ("absolute_total", "absolute_median")
_FIELDS = {"header", "training", "files", "family", "inputs", "reservation", "nonce"}


def assemble(reservations, *, allowed_families, excluded_inputs=()):
    """Encode independently assigned reservations; do not certify their freshness.

    Each entry carries APP-observed header {task, scope}, training commitment
    and exact descriptor file records, plus independently assigned family,
    reservation, nonce and private inputs. The returned files are custody-only.
    """
    try:
        if (type(reservations) not in (list, tuple) or not 1 <= len(reservations) <= MAX_ENTRIES
                or type(allowed_families) is not frozenset or not allowed_families
                or not allowed_families <= set(_FAMILIES)
                or type(excluded_inputs) not in (list, tuple) or len(excluded_inputs) > 512):
            raise ValueError()
        seen_inputs = set()
        seen_private = set()
        scopes, reservations_seen, nonce_seen, blinds = set(), set(), set(), set()
        output = {}

        def identity(row):
            if type(row) not in (tuple, list) or not 2 <= len(row) <= 64:
                raise ValueError()
            if any(type(x) is not int for x in row):
                raise ValueError()
            key = case_identity(list(row))
            if key is None:
                raise ValueError()
            return key

        for row in excluded_inputs:
            seen_private.add(identity(row))

        for item in reservations:
            if type(item) is not dict or item.keys() != _FIELDS:
                raise ValueError()
            header, training, family, reservation, nonce = (
                item[k] for k in ("header", "training", "family", "reservation", "nonce"))
            if (type(header) is not dict or header.keys() != {"task", "scope"}
                    or type(header["task"]) is not str or len(header["task"]) > 80
                    or not all(map(_commitment, (header["scope"], training, reservation, nonce)))
                    or header["scope"] in scopes or reservation in reservations_seen
                    or nonce in nonce_seen or family not in allowed_families):
                raise ValueError()
            files, hidden = item["files"], item["inputs"]
            if (type(files) is not list or not 3 <= len(files) <= 12
                    or type(hidden) is not list or not 2 <= len(hidden) <= 4
                    or any(type(row) is not list for row in hidden)):
                raise ValueError()
            for row in hidden:
                identity(row)  # Bound before canonical hashing.
            reference, _ = _target("trial", _FAMILIES.index(family))
            descriptor = {"format": SOURCE_FORMAT, "reservation": reservation, "files": files}
            blind = blind_commitment(hidden, reference, nonce=nonce)
            if blind in blinds:
                raise ValueError()
            leaf = ScopeLeaf(header["scope"], training, blind, reservation)
            task, replay = reconstruct(descriptor, header=header, leaf=leaf)
            if (task.input_type, task.output_type) != ("nums", "num"):
                raise ValueError()
            # Validate observed labels and keep concealed inputs disjoint from
            # all visible data, including other reservations and A.
            local_seen = set()
            for row, label in (*task.training, *task.holdout, *((x, None) for x in replay)):
                key = identity(row)
                if key in local_seen or key in seen_private:
                    raise ValueError()
                local_seen.add(key)
                independent = _independent_label(family, row)
                if execute(reference, row, {}, checked=True)[0] != independent:
                    raise ValueError()
                if label is not None and label != independent:
                    raise ValueError()
            seen_inputs.update(local_seen)
            for row in hidden:
                key = identity(row)
                if key in seen_inputs or key in seen_private:
                    raise ValueError()
                seen_private.add(key)
                if execute(reference, row, {}, checked=True)[0] != _independent_label(family, row):
                    raise ValueError()
            raw_source = canonical(descriptor).encode()
            if len(raw_source) > _SOURCE_MAX:
                raise ValueError()
            raw_capsule = canonical({"format": FORMAT, "task_scope": leaf.task_scope,
                "training": leaf.training, "reservation": reservation,
                "inputs": hidden, "reference": reference, "nonce": nonce}).encode()
            if len(raw_capsule) > MAX_BYTES:
                raise ValueError()
            # Shape roundtrip only. This transient pin is never an authority
            # or persisted scope index.
            check_pin = digest(["local-blind-capsule-shape", sha256(raw_source).hexdigest()])
            opened = open_frozen_corpus(raw_capsule, index_sha256=check_pin, leaf=leaf,
                expected_leaf_sha256=leaf_binding(check_pin,leaf), input_type="nums", output_type="num")
            if opened != (hidden, reference, nonce):
                raise ValueError()
            scopes.add(header["scope"])
            reservations_seen.add(reservation)
            nonce_seen.add(nonce)
            blinds.add(blind)
            output[reservation + ".json"] = raw_capsule
            output[reservation + ".sources.json"] = raw_source
        return output
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, UnicodeError,
            RecursionError, PermissionError):
        raise PermissionError("preview_formal_b_invalid_assembly") from None



def _public_b(owner, *, reviewed_a, still_independent, read_existing=None):
    """Freeze both eligible public task descriptors without choosing a B task."""
    from base64 import b64encode
    from secrets import SystemRandom, token_hex
    from eva.cognition.experience_learning import ExperienceLearning, task_key
    from eva.perception.example_manifest import parse_selected_table
    from public_founder_material import public_founder_material
    from research_formal_a_author import draw_rows

    if not callable(still_independent) or still_independent() is not True:
        raise PermissionError("preview_formal_b_role_unproved")
    sources=public_founder_material(owner)
    families=dict(zip(("absolute_sum","absolute_median"),_FAMILIES))
    reserved={case_identity(list(x)) for x in reviewed_a}
    if None in reserved or len(reserved)!=len(reviewed_a):
        raise PermissionError("preview_formal_b_a_projection_unproved")
    original=[]
    for label,family in families.items():
        group={}
        files=[]
        for split in ("training","holdout","replay"):
            name=f"{label}_{split}.json"
            raw=sources[name]
            sha=sha256(raw).hexdigest()
            ident=digest(["eva-preview-founder-observation/1",owner,name,sha])
            spec,parsed,rows=parse_selected_table(raw.decode("utf-8"),".json")
            if parsed!=split or group.get("spec",spec)!=spec:
                raise PermissionError("preview_formal_b_public_source_changed")
            group["spec"]=spec
            group[split]=[(ident,sha,rows)]
            for row in rows:
                key=case_identity(row[0])
                if key is None or key in reserved:
                    raise PermissionError("preview_formal_b_public_overlap")
                reserved.add(key)
            files.append({"name":name,"document_id":ident,"bytes_b64":b64encode(raw).decode("ascii")})
        examples,provenance=ExperienceLearning._examples(None,group)
        task=task_key(group,examples)
        scope=digest(["typed-observed-task/1",task,provenance])
        original.append((family,files,{"task":task,"scope":scope},digest(examples["training"])))
    items=[]
    rng=SystemRandom() if read_existing is None else None
    prior=read_existing() if read_existing is not None else {}
    for family,files,header,training in original:
        if still_independent() is not True:
            raise PermissionError("preview_formal_b_role_changed")
        if read_existing is None:
            reservation,nonce,inputs=token_hex(32),token_hex(32),list(draw_rows(4,reserved,rng))
        else:
            from deployment_material import _data_json
            from research_formal_a_author import conforms_to_policy
            matches=[_data_json(raw) for name,raw in prior.items() if not name.endswith(".sources.json")
                     and _data_json(raw).get("task_scope")==header["scope"]]
            if len(matches)!=1 or not conforms_to_policy(matches[0].get("inputs"),4):
                raise PermissionError("preview_formal_b_review_policy_mismatch")
            reservation,nonce,inputs=(matches[0].get(k) for k in ("reservation","nonce","inputs"))
        items.append({"family":family,"files":files,"header":header,"training":training,
                      "reservation":reservation,"nonce":nonce,"inputs":inputs})
    result=assemble(items,allowed_families=frozenset(_FAMILIES),excluded_inputs=reviewed_a)
    if still_independent() is not True:
        raise PermissionError("preview_formal_b_role_changed")
    if read_existing is not None and (result!=prior or read_existing()!=prior):
        raise PermissionError("preview_formal_b_review_files_changed")
    return result


def assemble_public_b(owner, *, reviewed_a, still_independent):
    return _public_b(owner,reviewed_a=reviewed_a,still_independent=still_independent)


def review_public_b(owner, *, reviewed_a, read_existing, still_independent):
    """Reconstruct the fixed descriptors; do not resample or accept claimed labels."""
    return _public_b(owner,reviewed_a=reviewed_a,read_existing=read_existing,
                     still_independent=still_independent)
