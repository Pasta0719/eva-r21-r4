"""Independent A material intake; call only in the protected custody role.

Read candidate-independent source files approved by an external pin, verify
the labels using a second arithmetic implementation, and keep the parsed
input projection inside custody. The existing cohort packer remains the only
writer of the actual cohort database. No approval, key, or owner operations.
"""
from fractions import Fraction
from hashlib import sha256
import os
import re
import stat
from pathlib import Path

from automatic_synthetic_material import _target
from cohort_pack import _read_inputs
from deployment_material import _file_bytes
from eva.dsl import execute
from eva.kernel import canonical
from eva.perception.example_manifest import parse_selected_table
from research_numeric_exposure import case_identity

_FAMILIES={canonical(_target("trial",i)[0]):mode
           for i,mode in enumerate(("absolute_total","absolute_median"))}


def _independent_label(family,row):
    magnitudes=[-x if x<0 else x for x in row]
    if family=="absolute_total":
        return sum(x for x in row if x>=0)-sum(x for x in row if x<0)
    if family!="absolute_median":
        raise PermissionError("preview_formal_a_unknown_reference")
    counts={}
    for m in magnitudes:
        counts[m]=counts.get(m,0)+1
    def rank(index):
        for m,n in sorted(counts.items()):
            if index<n:
                return m
            index-=n
        raise ValueError("rank outside evaluated rows")
    count=len(row)
    return Fraction(rank((count-1)//2)+rank(count//2),2)


def inspect_a(root,*,approved_source_sha256,allowed_families,still_independent,owner=None):
    """Return exact inputs and aggregate counts, never labels or signing proof.

    The pin and approved reference families must come from independent custody.
    The scope/partition provenance and packed cohort source witness are separate
    gates; passing this function is not a claim of unused evaluation material.
    """
    def guard():
        if not callable(still_independent) or still_independent() is not True:
            raise PermissionError("preview_formal_a_role_not_confirmed")
    uid=os.geteuid() if owner is None else owner
    def manifest():
        return _file_bytes(root/"sources.json",uid=uid,limit=65536,private=True)
    guard()
    pin=manifest()
    if (sha256(pin).hexdigest()!=approved_source_sha256
            or type(allowed_families) is not frozenset
            or not allowed_families or not allowed_families<=set(_FAMILIES.values())):
        raise PermissionError("preview_formal_a_source_unapproved")
    counts={"training":0,"holdout":0,"replay":0}
    families=set()
    seen=set()
    inputs=[]
    material=_read_inputs(root,owner=uid)
    for files,reference in material:
        family=_FAMILIES.get(canonical(reference))
        if family not in allowed_families or family in families:
            raise PermissionError("preview_formal_a_unknown_reference")
        families.add(family)
        for split,name,_,body in files:
            guard()
            _,_,rows=parse_selected_table(body.decode("utf-8-sig","strict"),Path(name).suffix)
            for row in rows:
                values=row[0]
                key=case_identity(values)
                if key is None or key in seen or any(type(x) is not int for x in values):
                    raise PermissionError("preview_formal_a_input_not_unique")
                label=_independent_label(family,values)
                checked,_=execute(reference,values,{},checked=True)
                if checked!=label or (split!="replay" and row[1]!=label):
                    raise PermissionError("preview_formal_a_reference_disagrees")
                seen.add(key)
                inputs.append(tuple(values))
                counts[split]+=1
    if families!=allowed_families or _read_inputs(root,owner=uid)!=material or manifest()!=pin:
        raise PermissionError("preview_formal_a_source_changed")
    guard()
    return tuple(inputs),counts

_B_NAME = re.compile(r"([0-9a-f]{64})\.(json|sources\.json)")


def pinned_files(cfg, seal):
    """Verify that the pre-start pins refer to bytes physically in custody.

    The inventory authenticates bytes and unused reservations, not the
    sufficiency of the independent source/exposure review that picked them.
    No row, key or manifest digest derived here is a new trusted approval.
    """
    from eva.learning.preview_operator_host import _private_path
    from prospective_blind_corpus import MAX_BYTES
    from prospective_comparison_host import _SOURCE_MAX, _file_stamp, _require_unused, _root_id, _stamp
    from prospective_scope_index import MAX_ENTRIES
    from wsl_preview import _trusted_path

    uid=cfg["evaluator_uid"]
    a=cfg["private"]/"trial"
    apin=_private_path(a,evaluator=uid,owner=uid)
    if set(os.listdir(a))!={"cohort.sqlite"}:
        raise PermissionError("preview_formal_a_cohort_not_closed")
    cohort=a/"cohort.sqlite"
    info=cohort.lstat()
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode)!=0o400 or info.st_nlink!=1:
        raise PermissionError("preview_formal_a_cohort_not_closed")
    astamp=_stamp(info)
    a_raw=_file_bytes(cohort,uid=uid,limit=32*1024*1024,private=True)
    if sha256(a_raw).hexdigest()!=seal.get("cohort_sha256"):
        raise PermissionError("preview_formal_a_cohort_changed")

    b=cfg["state"]/"v3-registration"/"preseal"/"research-blind"
    _trusted_path(b,directory=True,private=True)
    bpin=_root_id(b.lstat())
    filenames=set(os.listdir(b))
    if not 2<=len(filenames)<=2*MAX_ENTRIES:
        raise PermissionError("preview_formal_b_unsealed_inventory")
    pairs={}
    for name in filenames:
        parsed=_B_NAME.fullmatch(name)
        if parsed is None:
            raise PermissionError("preview_formal_b_unsealed_inventory")
        key,suffix=parsed.groups()
        pairs.setdefault(key,set()).add(suffix)
    if any(suffixes!={"json","sources.json"} for suffixes in pairs.values()):
        raise PermissionError("preview_formal_b_unsealed_inventory")
    inventory=[]
    for key in sorted(pairs):
        _require_unused(b,key)
        stamps=[]
        hashes=[]
        for suffix,limit in ((".sources.json",_SOURCE_MAX),(".json",MAX_BYTES)):
            path=b/(key+suffix)
            before=_file_stamp(path,limit)
            data=_file_bytes(path,uid=0,limit=limit,private=True)
            if before!=_file_stamp(path,limit):
                raise PermissionError("preview_formal_b_pool_changed")
            hashes.append(sha256(data).hexdigest())
            stamps.append(before)
        inventory.append((key,tuple(hashes),tuple(stamps)))
    commit=canonical([[key,*hashes] for key,hashes,_ in inventory]).encode()
    if (_root_id(b.lstat())!=bpin or set(os.listdir(b))!=filenames
            or sha256(commit).hexdigest()!=seal.get("blind_pool_sha256")
            or _private_path(a,evaluator=uid,owner=uid)!=apin
            or set(os.listdir(a))!={"cohort.sqlite"} or _stamp(cohort.lstat())!=astamp):
        raise PermissionError("preview_formal_preseal_material_changed")
    return (apin,astamp),bpin,tuple(inventory)
