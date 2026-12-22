"""Unsigned staging only. No model, cryptographic keys, grants or live-root writes."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import os
import stat
import time

from cold_later_sources import _MAX_BYTES, _NAME, _study_scope
from deployment_material import _coordinates, _data_json, _file_bytes
from eva.cognition.experience_learning import ExperienceLearning
from eva.kernel import canonical, digest
from eva.learning import Task, input_signature
from eva.learning.method_assessment_policy import envelope
from eva.learning.method_lifecycle import _hex
from eva.learning.typed_method_dispatch import Applicability
from eva.learning.typed_method_inheritance import SCOPE
from eva.perception.example_manifest import parse_selected_table

_COORD_FIELDS = {"owner", "evaluated_parent", "parent_pointer_epoch", "study_protocol_id",
                 "protocol_precommit", "intent_hash", "plan_hash", "applicability_sha256",
                 "comparison_evidence_manifest_sha256"}


def _coordinates_from_trial(draft):
    if (type(draft) is not dict or set(draft) != {"format", "kind", "draft", "signable_utf8"}
            or draft["format"] != "eva-preview-unsigned-enrollment/1" or draft["kind"] != "trial"):
        raise ValueError("preview_later_trial_draft_required")
    data = draft["draft"]
    if type(data) is not dict or set(data) != {"incoming_template", "later_coordinates", "commitment_statement"}:
        raise ValueError("preview_later_trial_payload_invalid")
    incoming, row = data["incoming_template"], data["later_coordinates"]
    request, coords = _coordinates(incoming)
    s = request.scope
    if (type(row) is not dict or set(row)!=_COORD_FIELDS
            or not all(_hex(x) for k,x in row.items() if k not in {"owner","parent_pointer_epoch"})
            or type(row["owner"]) is not str or not 1 <= len(row["owner"]) <= 128
            or type(row["parent_pointer_epoch"]) is not int or not 0 <= row["parent_pointer_epoch"] < 2**63
            or (row["owner"],row["evaluated_parent"],row["parent_pointer_epoch"],row["study_protocol_id"],
                row["plan_hash"],row["applicability_sha256"],row["comparison_evidence_manifest_sha256"])
            != (s.owner,s.evaluated_parent,s.pointer_epoch,s.study_protocol_id,s.plan_sha256,
                s.applicability_sha256,coords[2])
            or row["protocol_precommit"]!=s.protocol_precommit
            or envelope(protocol_id=s.study_protocol_id,intent_hash=row["intent_hash"],
                        plan_hash=s.plan_sha256,applicability_hash=s.applicability_sha256,
                        wall_s=60)!=s.protocol_precommit
            or data["commitment_statement"]!=["eva-prospective-comparison-manifest/1",coords[1],coords[2]]
            or draft["signable_utf8"]!=canonical(data["commitment_statement"])):
        raise PermissionError("preview_later_trial_coordinate_mismatch")
    return SimpleNamespace(**row)


def _later_material_for_scope(study, method_id, applicability_sha256, plan_sha256, source_bytes):
    if not all(_hex(x) for x in (study,method_id,applicability_sha256,plan_sha256)):
        raise ValueError("preview_later_scope_required")
    if (type(source_bytes) is not dict or len(source_bytes)!=3
            or not all(type(k) is str and _NAME.fullmatch(k) and k!="sources.json"
                       and type(v) is bytes and 1<=len(v)<=_MAX_BYTES for k,v in source_bytes.items())):
        raise ValueError("preview_later_inputs_required")
    group = {}
    files = {}
    for name, raw in sorted(source_bytes.items()):
        parsed = parse_selected_table(raw.decode("utf-8-sig","strict"),Path(name).suffix)
        if not parsed:
            raise ValueError("preview_later_source_untyped")
        spec, split, rows = parsed
        if split in group or spec!=group.get("spec",spec):
            raise ValueError("preview_later_source_split_or_schema_mismatch")
        group["spec"] = spec
        files[name] = sha256(raw).hexdigest()
        obs = digest(["eva-preview-cold-observation/1",study,name,files[name]])
        group[split] = [(obs,files[name],rows)]
    if set(group)!={"spec","training","holdout","replay"} or len(set(files.values()))!=3:
        raise ValueError("preview_later_source_split_or_schema_mismatch")
    entries, sources = ExperienceLearning._examples(None,group)
    in_type, out_type = group["spec"]["input_type"],group["spec"]["output_type"]
    key = "experience:" + digest([in_type,out_type,
        [sorted(canonical([input_signature(x),input_signature(y)]) for x,y in entries[p])
         for p in ("training","holdout")]])
    Task(key,"",in_type,out_type,entries["training"],entries["holdout"]).validate()
    scope = digest(["typed-observed-task/1",key,sources])
    return study, files, {"method_id":method_id,"plan_sha256":plan_sha256,
        "method_applicability_sha256":applicability_sha256,"task_scope_sha256":scope,
        "training_sha256":digest(entries["training"])}


def _trial_scope(draft):
    expected = _coordinates_from_trial(draft)
    return (_study_scope(expected), digest([SCOPE,expected.plan_hash,expected.applicability_sha256]),
            expected.applicability_sha256,expected.plan_hash)


def _later_material(draft, source_bytes):
    return _later_material_for_scope(*_trial_scope(draft),source_bytes)


def later_documents(study_scope, method_id, applicability_sha256, plan_sha256,
                    expires_at, witness_sha256, files):
    """Rebuild exact cold data; this checks shape only, not witness custody."""
    if type(expires_at) is not int or not time.time()<expires_at<2**63 or not _hex(witness_sha256):
        raise ValueError("preview_later_independent_witness_required")
    study, hashes, expected = _later_material_for_scope(
        study_scope,method_id,applicability_sha256,plan_sha256,files)
    proof = Applicability(**expected,applicability_witness_sha256=witness_sha256)
    return ({"format":"eva-preview-later-sources/1","study_scope":study,"method_id":proof.method_id,
            "expires_at":expires_at,"files":hashes},
            {"format":"eva-preview-later-task/1","proof":asdict(proof),"expires_at":expires_at})


def _unsigned_later(draft, source_bytes, witness, expiry):
    if (type(witness) is not dict or set(witness)!=set(Applicability.__dataclass_fields__)
            or not all(_hex(x) for x in witness.values())):
        raise ValueError("preview_later_independent_witness_required")
    manifests = later_documents(*_trial_scope(draft),expiry,witness["applicability_witness_sha256"],source_bytes)
    if witness!=manifests[1]["proof"]:
        raise PermissionError("preview_later_witness_coordinate_mismatch")
    return manifests


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    for mode in ("coordinates","prepare"):
        command=modes.add_parser(mode)
        command.add_argument("trial_draft",type=Path)
        if mode=="prepare":
            command.add_argument("witness",type=Path)
            command.add_argument("expires",type=int)
            command.add_argument("output",type=Path,help="new caller-owned staging dir only, must not exist")
        command.add_argument("sources",type=Path,nargs=3)
    args = parser.parse_args(argv)
    uid = os.geteuid()
    if uid<=0 or uid!=os.getuid():
        raise PermissionError("preview_later_draft_requires_unprivileged_operator")
    read = lambda f,b: _file_bytes(f,uid=uid,limit=b,private=True)
    if len({f.name for f in args.sources})!=3:
        raise ValueError("preview_later_unique_file_names_required")
    source_bytes={x.name:read(x,_MAX_BYTES) for x in args.sources}
    draft=_data_json(read(args.trial_draft,131072))
    if args.mode=="coordinates":
        print(canonical(_later_material(draft,source_bytes)[2]))
        return
    witness=_data_json(read(args.witness,4096))
    pair=_unsigned_later(draft,source_bytes,witness,args.expires)
    # Do not publish files into a live trust root; separate native custody
    # verifies and installs the canonical staging pair after this process.
    parent=args.output.parent
    parent_stat=parent.stat()
    if (parent_stat.st_uid!=uid or not stat.S_ISDIR(parent_stat.st_mode)
            or parent_stat.st_mode & 0o077 or parent.is_symlink()):
        raise PermissionError("preview_later_draft_parent_not_private")
    args.output.mkdir(mode=0o700)
    for name,data in zip(("sources.json","later-task.json"), pair):
        fd=os.open(args.output/name,os.O_WRONLY|os.O_EXCL|os.O_CREAT|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        with os.fdopen(fd,"wb") as stream:
            stream.write(canonical(data).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())


if __name__=="__main__":
    _main()
