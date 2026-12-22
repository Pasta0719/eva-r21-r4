"""Fixed manual typed observation packer. No model, recipe, evaluator or signer."""
import os
from hashlib import sha256
from pathlib import Path
import re
import stat
import tempfile

from deployment_material import _data_json, _file_bytes
from eva.dsl import validate
from eva.kernel import canonical,digest
from eva.learning import input_signature
from eva.learning.method_lifecycle import _hex
from eva.perception.example_manifest import parse_selected_table

_INPUT = Path("/pack-input")
_OUTPUT = Path("/pack-output")
_DRAFTS = Path("/drafts")
_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\.(?:json|csv)")
_SPLITS = ("training","holdout","replay")


def _read_inputs(root, *, owner=None):
    uid=os.geteuid() if owner is None else owner
    raw = _file_bytes(root/"sources.json",uid=uid,limit=65536,private=True)
    row = _data_json(raw)
    if (set(row)!={"format","groups"} or row["format"]!="eva-preview-cohort-inputs/1"
            or type(row["groups"]) is not list or not 2<=len(row["groups"])<=8):
        raise PermissionError("preview_invalid_cohort_manifest")
    output = []
    filenames, digests, seen = set(),set(),set()
    for group in row["groups"]:
        if (type(group) is not dict or set(group)!={"files","reference"}
                or type(group["files"]) is not dict or set(group["files"])!=set(_SPLITS)):
            raise PermissionError("preview_invalid_cohort_group")
        prepared = []
        specs = set()
        for split in _SPLITS:
            file = group["files"][split]
            if type(file) is not dict or set(file)!={"name","sha256"}:
                raise PermissionError("preview_invalid_cohort_file")
            name, wanted = file["name"], file["sha256"]
            if (type(name) is not str or not _NAME.fullmatch(name) or name=="sources.json"
                    or not _hex(wanted) or name in filenames or wanted in digests):
                raise PermissionError("preview_duplicate_cohort_file")
            filenames.add(name)
            digests.add(wanted)
            body = _file_bytes(root/name,uid=uid,limit=32000,private=True)
            if sha256(body).hexdigest()!=wanted:
                raise PermissionError("preview_cohort_source_digest_changed")
            parsed = parse_selected_table(body.decode("utf-8-sig","strict"),Path(name).suffix)
            if not parsed or parsed[1]!=split:
                raise PermissionError("preview_cohort_source_split")
            spec,_,rows=parsed
            specs.add(canonical(spec))
            signatures={(spec["input_type"],input_signature(row[0])) for row in rows}
            if len(signatures)!=len(rows) or signatures & seen:
                raise PermissionError("preview_overlapping_cohort_examples")
            seen.update(signatures)
            prepared.append((split,name,wanted,body))
        reference = group["reference"]
        if (len(specs)!=1 or type(reference) is not dict or
                set(reference)!={"ast","input_type","output_type"} or
                (reference["input_type"],reference["output_type"])!=(spec["input_type"],spec["output_type"])):
            raise PermissionError("preview_cohort_reference_scope")
        validate(reference,{})
        output.append((prepared,reference))
    if {path.name for path in root.iterdir()}!={"sources.json",*filenames}:
        raise PermissionError("preview_unlisted_cohort_inputs")
    return output


def _directory(root):
    fd = os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    info=os.fstat(fd)
    if os.getuid()<=0 or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o700:
        os.close(fd)
        raise PermissionError("preview_cohort_private_directory")
    return fd


def _write(fd,name,data,mode):
    out=os.open(name,os.O_WRONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_CREAT|os.O_EXCL,mode,dir_fd=fd)
    with os.fdopen(out,"wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.fsync(fd)


def _generate_checked_inputs(kind, *, round_number=None):
    from automatic_synthetic_material import synthetic_cohort
    manifest, files = synthetic_cohort(kind,round_number=round_number)
    with tempfile.TemporaryDirectory(prefix="eva-synthetic-inputs-") as scratch:
        root = Path(scratch)
        fd = _directory(root)
        try:
            _write(fd, "sources.json", canonical(manifest).encode("utf-8"), 0o600)
            for name, data in files.items():
                if not _NAME.fullmatch(name) or name == "sources.json":
                    raise PermissionError("preview_invalid_automatic_material_name")
                _write(fd, name, data, 0o600)
            return _read_inputs(root)
        finally:
            os.close(fd)


def _formal_source_witness(root, cohort_hash, groups, *, scratch=None):
    """Apply the ordinary source witness construction in the isolated pack role."""
    from types import SimpleNamespace
    from eva.cognition.experience_learning import ExperienceLearning
    from eva.learning.independent_source_custody import source_manifest_sha256
    from eva.learning.shadow_admission import (SelectedPlan,Source,_bind_operator_cohort,
                                                _cohort_transaction,_prepare_examples_locked)
    from eva.memory import Store
    from deployment_material import _cohort

    empty=Store((root if scratch is None else scratch)/"preseal-source-check.sqlite")
    try:
        view=SimpleNamespace(store=empty,experience_learning=SimpleNamespace(
                             _examples=lambda group:ExperienceLearning._examples(None,group)))
        selection=tuple(SelectedPlan(*(Source(*pair) for pair in item["sources"]),item["reference"])
                        for item in groups)
        with _cohort(root,cohort_hash) as cohort, _bind_operator_cohort(view,cohort), _cohort_transaction(view):
            _,_,witnesses,scope=_prepare_examples_locked(view,selection)
            return source_manifest_sha256(scope,witnesses)
    finally:
        empty.db.close()


def _formal_expected_groups(material):
    return [{"sources":[[digest(["eva-preview-cohort-import/1","trial",i,split,wanted]),wanted]
                        for split,_,wanted,_ in files],"reference":reference}
            for i,(files,reference) in enumerate(material)]


def _review_formal_pack():
    """Read-only isolated verification of native A pack; no key or model mount."""
    from research_cohort_stage import _checked_manifest
    uid=os.geteuid()
    witness_raw=_file_bytes(_DRAFTS/"formal-founder-a.witness.json",uid=uid,limit=2048,private=True)
    witness=_data_json(witness_raw)
    names=("cohort_sha256","pack_sha256","sources_sha256")
    if (set(witness)!={"format",*names} or witness["format"]!="eva-preview-formal-founder-a-witness/1"
            or not all(_hex(witness[n]) for n in names) or canonical(witness).encode()!=witness_raw):
        raise PermissionError("preview_formal_review_witness_invalid")
    pack=_checked_manifest(_file_bytes(_DRAFTS/"trial.pack.json",uid=uid,limit=65536,private=True),
                           witness["pack_sha256"],witness["cohort_sha256"])
    groups=_formal_expected_groups(_read_inputs(_INPUT))
    if pack["groups"]!=groups or set(os.listdir(_OUTPUT))!={"cohort.sqlite"}:
        raise PermissionError("preview_formal_review_pack_scope_changed")
    with tempfile.TemporaryDirectory(prefix="eva-formal-review-") as base:
        if _formal_source_witness(_OUTPUT,witness["cohort_sha256"],groups,
                                  scratch=Path(base))!=witness["sources_sha256"]:
            raise PermissionError("preview_formal_review_a_witness_mismatch")


async def _pack_cohort(mode, *, round_number=None, sealed_slot=False):
    """Only invoked after GO, with no signer/candidate/authority mount."""
    if (mode not in {"pack-initial","pack-trial","pack-formal-founder-a","pack-automatic-initial","pack-automatic-trial",
                     "pack-automatic-followup-trial"}
            or (round_number is not None and mode!="pack-automatic-followup-trial")
            or type(sealed_slot) is not bool or sealed_slot and (
                mode!="pack-automatic-followup-trial" or type(round_number) is not int
                or not 2<=round_number<=64)):
        raise PermissionError("preview_cohort_pack_mode")
    automatic = mode.startswith("pack-automatic-")
    formal=mode=="pack-formal-founder-a"
    kind="trial" if formal else mode.removeprefix("pack-").removeprefix("automatic-")
    filename={"initial":"initial-cohort.sqlite", "trial":"cohort.sqlite",
              "followup-trial":"followup-cohort.sqlite"}[kind]
    if sealed_slot:
        # The distinct round was already reserved by the host. Reuse the
        # ordinary evaluator's exact filename and do not overwrite an old slot.
        filename="cohort.sqlite"
    out=_directory(_OUTPUT)
    try:
        draft=_directory(_DRAFTS)
        try:
            if formal:
                from research_formal_a_pack_recovery import PACK,PACK_LIMIT,body as pack_body,finish
                from research_formal_a_recovery import publish
                source_file=_INPUT/"sources.json"
                uid,gid=os.geteuid(),os.getegid()
                source_raw=_file_bytes(source_file,uid=uid,limit=65536,private=True)
                source_sha=sha256(source_raw).hexdigest()
                material=_read_inputs(_INPUT)
                expected=_formal_expected_groups(material)
                def live():
                    return (_file_bytes(source_file,uid=uid,limit=65536,private=True)==source_raw
                            and _read_inputs(_INPUT)==material)
                capsule=_DRAFTS/PACK
                def publish_retained(raw):
                    def retained():
                        return live() and _file_bytes(capsule,uid=uid,limit=PACK_LIMIT,private=True)==raw
                    finish(out,draft,raw,source_sha,expected,retained)
                    _review_formal_pack()
                if os.path.lexists(capsule):
                    publish_retained(_file_bytes(capsule,uid=uid,limit=PACK_LIMIT,private=True))
                    return
            if (os.listdir(out) or os.path.lexists(str(_DRAFTS/(kind+".pack.json")))
                    or formal and os.path.lexists(_DRAFTS/"formal-founder-a.witness.json")):
                raise PermissionError("preview_cohort_pack_requires_empty_destination")
            if not formal:
                material=(_generate_checked_inputs(kind,round_number=round_number)
                          if automatic else _read_inputs(_INPUT))
            from eva.app import EVA

            groups=[]
            with tempfile.TemporaryDirectory(prefix="eva-cohort-ingress-") as base:
                root=Path(base)
                db=root/"cohort.sqlite"
                app=EVA(db,root/"lab")
                try:
                    # No start/tick/cognition, no model. Stage exact declared
                    # bytes on approved native tmpfs, not aliased bwrap paths.
                    for i,(files,reference) in enumerate(material):
                        sources=[]
                        for split,name,wanted,body in files:
                            path=root/name
                            fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_WRONLY|os.O_CLOEXEC,0o600)
                            with os.fdopen(fd,"wb") as stream:
                                stream.write(body)
                            ident=digest(["eva-preview-cohort-import/1",kind,i,split,wanted])
                            await app.observe_file(path,job_id=ident,expected_sha256=wanted)
                            event=app.store.get("events",ident)
                            await app._understand_document(ident,event,legacy=False)
                            observed=app.store.get("observed_documents",ident,{})
                            if (observed.get("sha256")!=wanted or observed.get("status")!="complete"
                                    or observed.get("manual_selection") is not True
                                    or app.store.get("events",ident,{}).get("status")!="processed"):
                                raise PermissionError("preview_cohort_observation_incomplete")
                            sources.append([ident,wanted])
                        groups.append({"sources":sources,"reference":reference})
                finally:
                    await app.close()
                if any(os.path.lexists(str(db)+s) for s in ("-wal","-shm","-journal",".recovery-required")):
                    raise PermissionError("preview_cohort_snapshot_not_closed")
                db.chmod(0o400)
                body=_file_bytes(db,uid=os.geteuid(),limit=32*1024*1024,private=True)
                manifest=canonical({"format":"eva-preview-cohort-created/1","cohort_sha256":sha256(body).hexdigest(),
                                    "groups":groups}).encode("utf-8")
                if len(manifest)>65536:
                    raise PermissionError("preview_cohort_coordinates_too_large")
                if formal:
                    pin=_formal_source_witness(root,sha256(body).hexdigest(),groups)
                    witness=canonical({"format":"eva-preview-formal-founder-a-witness/1",
                                       "cohort_sha256":sha256(body).hexdigest(),
                                       "pack_sha256":sha256(manifest).hexdigest(),
                                       "sources_sha256":pin}).encode()
                    raw=pack_body(source_sha,body,manifest,witness)
                    if len(raw)>PACK_LIMIT or groups!=expected:
                        raise PermissionError("preview_formal_a_pack_checkpoint_bound")
                    publish(draft,PACK,raw,uid,gid,0o600,live)
                    publish_retained(raw)
                    return
                _write(out,filename,body,0o400)
                _write(draft,kind+".pack.json",manifest,0o600)
        finally:
            os.close(draft)
    finally:
        os.close(out)
