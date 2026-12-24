"""Reconstruct a freely selected B from independently enrolled public bytes.

This does not look up a path supplied by EVA, parse a profile as root, authorize
a scope, deliver blind cases, or substitute the evaluator's private reference.
The trusted caller supplies exactly one descriptor selected by its approved
reservation and a factual header read from the pinned stopped capture.
"""
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from pathlib import PurePosixPath
import re

from eva.cognition.experience_learning import ExperienceLearning, task_key
from eva.cognition.parent_result import _uuid
from eva.kernel import digest
from eva.learning import Task, task_description
from eva.learning.method_lifecycle import _hex
from eva.perception.documents import decode_text
from eva.perception.example_manifest import parse_selected_table
from post_cold_attribution import ordinary_task_hash
from prospective_scope_index import ScopeLeaf

FORMAT = "eva-preview-ordinary-scope-descriptor/1"
_MAX_FILE_BYTES = 32000
_NAME = re.compile(r"[A-Za-z0-9_-]{1,95}\.(?:json|csv)",re.ASCII)


def reconstruct(descriptor, *, header, leaf):
    if (type(leaf) is not ScopeLeaf or type(header) is not dict or
            leaf.task_scope != header.get("scope") or
            type(descriptor) is not dict or set(descriptor) != {"format","reservation","files"}
            or descriptor["format"] != FORMAT or descriptor["reservation"] != leaf.reservation
            or type(descriptor["files"]) is not list or not 3 <= len(descriptor["files"]) <= 12):
        raise PermissionError("preview_matched_research_descriptor_unbound")
    group = {k:[] for k in ("training","holdout","replay")}
    seen_ids, seen_hashes = set(), set()
    for rec in descriptor["files"]:
        if (type(rec) is not dict or set(rec) != {"name","document_id","bytes_b64"}
                or type(rec["name"]) is not str or not _NAME.fullmatch(rec["name"])
                or not (_uuid(rec["document_id"]) or _hex(rec["document_id"]))
                or rec["document_id"] in seen_ids or type(rec["bytes_b64"]) is not str
                or not 4 <= len(rec["bytes_b64"]) <= ((_MAX_FILE_BYTES+2)//3)*4):
            raise PermissionError("preview_matched_research_source_invalid")
        path = PurePosixPath(rec["name"])
        try:
            raw = b64decode(rec["bytes_b64"],validate=True)
            if not 1 <= len(raw) <= _MAX_FILE_BYTES or b64encode(raw).decode() != rec["bytes_b64"]:
                raise ValueError("noncanonical source bytes")
            text, metadata = decode_text(path,raw)
            parsed = parse_selected_table(text,path.suffix)
            if parsed is None:
                raise ValueError("unrecognized source")
            spec, split, rows = parsed
        except (Base64Error,UnicodeError,ValueError,TypeError,RecursionError) as exc:
            raise PermissionError("preview_matched_research_source_invalid") from exc
        content_hash = metadata["sha256"]
        if content_hash in seen_hashes or group.get("spec",spec) != spec:
            raise PermissionError("preview_matched_research_source_mixed")
        group["spec"] = spec
        group[split].append((rec["document_id"],content_hash,rows))
        seen_ids.add(rec["document_id"])
        seen_hashes.add(content_hash)
    examples, sources = ExperienceLearning._examples(None,group)
    name = task_key(group,examples)
    if (name != header.get("task") or digest(["typed-observed-task/1",name,sources]) != leaf.task_scope
            or digest(examples["training"]) != leaf.training):
        raise PermissionError("preview_matched_research_observed_scope_changed")
    spec = group["spec"]
    task = Task(name,task_description(spec),spec["input_type"],spec["output_type"],
                examples["training"],examples["holdout"])
    replay = [x for x, in examples["replay"]]
    ordinary_task_hash(task,replay) # Applies the existing bounded replay and Task contract.
    return task,replay
