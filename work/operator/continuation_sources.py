"""Optional owner-supplied, training-only/local reading material for warm cognition."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from eva.kernel import digest
from eva.perception.documents import evaluation_split
from eva.perception.file_access import policy
from deployment_material import _file_bytes

MAX_BYTES = 64 * 1024
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,75}\.(?:txt|md|json|csv)")


def check(name, raw):
    if not isinstance(name,str) or not NAME.fullmatch(name) or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("preview_continuation_source_name_or_size")
    text=raw.decode("utf-8-sig","strict")
    if not text.strip() or "\x00" in text or evaluation_split(text) in {"holdout","replay"}:
        raise PermissionError("preview_continuation_source_not_for_cognition")
    if Path(name).suffix in {".json",".csv"}:
        from eva.perception.example_manifest import parse_selected_table
        assay=parse_selected_table(text,Path(name).suffix)
        if not assay or assay[1]!="training":
            raise PermissionError("preview_continuation_requires_training_only_manifest")
    return sha256(raw).hexdigest()


@contextmanager
def stage(parent, name, stream, *, uid, gid):
    if name is None:
        yield None
        return
    # Read the caller's already-open stdin, not a privileged path. Publish a
    # single immutable copy with separate digest; never mount the input folder.
    raw=stream.read(MAX_BYTES+1)
    checksum=check(name,raw)
    with TemporaryDirectory(prefix=".continuation-source-",dir=parent) as tmp:
        root=Path(tmp)
        (root/"origin").write_text(json.dumps({"name":name,"sha256":checksum}),encoding="ascii")
        (root/name).write_bytes(raw)
        for entry in (root/"origin",root/name):
            os.chown(entry,uid,gid)
            entry.chmod(0o400)
        os.chown(root,uid,gid)
        root.chmod(0o500)
        try:
            yield root
        finally:
            root.chmod(0o700)


async def admit(app, root):
    if not root.exists():
        return None
    manifest=json.loads(_file_bytes(root/"origin",uid=os.geteuid(),limit=512,private=False))
    if (type(manifest) is not dict or set(manifest)!={"name","sha256"}
            or type(manifest["name"]) is not str or not NAME.fullmatch(manifest["name"])):
        raise PermissionError("preview_continuation_source_manifest")
    path=policy(app.store).local(root/manifest["name"],scope="manual")
    raw=_file_bytes(path,uid=os.geteuid(),limit=MAX_BYTES,private=False)
    if check(manifest["name"],raw)!=manifest["sha256"]:
        raise PermissionError("preview_continuation_source_changed")
    key=digest(["preview-continuation-source/1",app.store.identity()["id"],manifest["name"],manifest["sha256"]])
    previous=app.store.get("observed_documents",key,{})
    if previous.get("status") in {"read","complete"}:
        from founder_runtime import _resume_observation
        if not _resume_observation(app.store,key,previous,manifest["sha256"]):
            raise PermissionError("preview_continuation_source_record_changed")
        return key
    await app.observe_file(path,job_id=key,expected_sha256=manifest["sha256"])
    stored=app.store.get("observed_documents",key,{})
    if stored.get("status") not in {"read","complete"} or stored.get("sha256")!=manifest["sha256"]:
        raise PermissionError("preview_continuation_source_not_indexed")
    return key
