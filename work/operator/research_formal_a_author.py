"""Candidate-independent A source generation for an independently pinned policy.

Produces source bytes for the existing packer, never approvals, signing pins,
or candidate-facing material. Inputs from this module remain in custody.
"""
from hashlib import sha256
from secrets import SystemRandom

from automatic_synthetic_material import _target
from deployment_material import _data_json
from eva.kernel import canonical
from research_numeric_exposure import case_identity

_SPLITS=("training","holdout","replay")
_COUNTS=(8,8,4)
# The public oracle calibration enumerated every ordered row over this
# alphabet. Excluding the product also excludes every equivalent permutation.
_PUBLIC_CALIBRATION_ALPHABET=(-3,-1,0,2,4)
_PUBLIC_CALIBRATION_MAX_LENGTH=5
_SHAPES=(
    ((1,128),(-128,-1),(0,0),(-128,-1)),
    ((610,740),(-740,-610),(1,80),(-80,-1),(0,0)),
    ((1,128),(-128,-1),(0,0),(1,128),(-128,-1),(1,128)),
    ((10,90),None,(-128,-1),(0,0)),
)
_POLICY=canonical({
    "format":"eva-preview-formal-a-policy/2",
    "families":["absolute_total","absolute_median"],
    "counts":dict(zip(_SPLITS,_COUNTS)),
    "shape_cycle":[[list(p) if p else "negative_first" for p in row] for row in _SHAPES],
    "first_shape_for_each_partition":0,
    "public_calibration_exclusion":{"alphabet":list(_PUBLIC_CALIBRATION_ALPHABET),
                                    "max_length":_PUBLIC_CALIBRATION_MAX_LENGTH},
    "b":{"eligible_public_families":["absolute_sum","absolute_median"],"blind_count_each":4},
    "expires_after_seconds":7200,
}).encode()


def _approved(policy,expected):
    # Approval is the exact independently held policy pin, not a digest
    # computed from policy by the caller that generates the material.
    if type(policy) is not bytes or policy!=_POLICY or sha256(policy).hexdigest()!=expected:
        raise PermissionError("preview_formal_a_generation_policy_unapproved")


def _known_calibration(row):
    return (len(row)<=_PUBLIC_CALIBRATION_MAX_LENGTH
            and all(x in _PUBLIC_CALIBRATION_ALPHABET for x in row))


def conforms_to_policy(inputs,count):
    """Check membership of each row in its declared unordered shape."""
    from itertools import permutations

    def ordered_match(values,shape):
        return all((value==-values[0] if bounds is None else bounds[0]<=value<=bounds[1])
                   for value,bounds in zip(values,shape))

    if type(inputs) not in (list,tuple) or len(inputs)!=count:
        return False
    for n,row in enumerate(inputs):
        shape=_SHAPES[n % len(_SHAPES)]
        if (type(row) not in (tuple,list) or len(row)!=len(shape)
                or any(type(x) is not int for x in row)
                or _known_calibration(row)
                or not any(ordered_match(values,shape) for values in permutations(row))):
            return False
    return True


def draw_rows(count, reserved, random):
    if type(count) is not int or not 1<=count<=24:
        raise ValueError("preview_formal_a_row_count")
    for n in range(count):
        shape=_SHAPES[n%len(_SHAPES)]
        for _ in range(128):
            values=[]
            for bounds in shape:
                values.append(-values[0] if bounds is None else random.randint(*bounds))
            if _known_calibration(values):
                continue
            random.shuffle(values)
            ident=case_identity(values)
            if ident is not None and ident not in reserved:
                reserved.add(ident)
                yield values
                break
        else:
            raise PermissionError("preview_formal_a_unique_domain_exhausted")


def assemble(*, policy, approved_policy_sha256, excluded_inputs, still_independent):
    """Return existing pack-input source files, never a custody approval."""
    _approved(policy,approved_policy_sha256)
    if not callable(still_independent) or still_independent() is not True:
        raise PermissionError("preview_formal_a_generation_role_unproved")
    if type(excluded_inputs) is not tuple or len(excluded_inputs)>8192:
        raise PermissionError("preview_formal_a_exclusions_unproved")
    reserved={case_identity(x) for x in excluded_inputs}
    if None in reserved:
        raise PermissionError("preview_formal_a_exclusions_unproved")
    rng=SystemRandom()
    groups=[]
    files={}
    for i,family in enumerate(_data_json(policy)["families"]):
        reference,answer=_target("trial",i)
        schema={"dataset":"custody_formal_a_"+family,"input_type":"nums",
                "output_type":"num","criterion":"Exact numeric equality",
                "context":"Independent signed-integer aggregation assessment"}
        refs={}
        for split,count in zip(_SPLITS,_COUNTS):
            if still_independent() is not True:
                raise PermissionError("preview_formal_a_generation_role_changed")
            xs=list(draw_rows(count,reserved,rng))
            rows=[[x] if split=="replay" else [x,answer(x)] for x in xs]
            body=canonical({"format":"eva-observed-examples/1","split":split,
                            "schema":schema,"rows":rows}).encode()
            name=f"{family}-{split}.json"
            files[name]=body
            refs[split]={"name":name,"sha256":sha256(body).hexdigest()}
        groups.append({"reference":reference,"files":refs})
    files["sources.json"]=canonical({"format":"eva-preview-cohort-inputs/1","groups":groups}).encode()
    if still_independent() is not True:
        raise PermissionError("preview_formal_a_generation_role_changed")
    return files
