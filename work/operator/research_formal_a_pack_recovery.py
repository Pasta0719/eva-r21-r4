"""Protected formal A pack bundle; call only from existing isolated pack role."""
from base64 import b64decode,b64encode
from hashlib import sha256
import os

from deployment_material import _data_json
from eva.kernel import canonical
from research_formal_a_recovery import publish

PACK = "formal-founder-a.pack-checkpoint.json"
PACK_LIMIT = 45*1024**2
_NAMES={"cohort":"cohort.sqlite","manifest":"trial.pack.json","witness":"formal-founder-a.witness.json"}


def body(source_sha,cohort,manifest,witness):
    return canonical({"format":"eva-preview-formal-a-pack-checkpoint/1","source":source_sha,
        "cohort":b64encode(cohort).decode(),"manifest":manifest.decode("ascii"),
        "witness":witness.decode("ascii")}).encode()


def read(raw, source_sha, groups):
    from research_cohort_stage import _checked_manifest
    try:
        row=_data_json(raw)
        if (row.keys()!={"format","source","cohort","manifest","witness"}
                or row["format"]!="eva-preview-formal-a-pack-checkpoint/1"
                or row["source"]!=source_sha or canonical(row).encode()!=raw):
            raise ValueError()
        db=b64decode(row["cohort"],validate=True)
        manifest,witness=row["manifest"].encode("ascii"),row["witness"].encode("ascii")
        if (not 1<=len(db)<=32*1024**2 or not 1<=len(witness)<=2048
                or b64encode(db).decode()!=row["cohort"]):
            raise ValueError()
        rec=_data_json(witness)
        if (rec.keys()!={"format","cohort_sha256","pack_sha256","sources_sha256"}
                or rec["format"]!="eva-preview-formal-founder-a-witness/1"
                or rec["cohort_sha256"]!=sha256(db).hexdigest()
                or rec["pack_sha256"]!=sha256(manifest).hexdigest()
                or _checked_manifest(manifest,rec["pack_sha256"],rec["cohort_sha256"])["groups"]!=groups):
            raise ValueError()
        return db,manifest,witness
    except (ValueError,TypeError,KeyError,ArithmeticError,UnicodeError):
        raise PermissionError("preview_formal_a_pack_checkpoint_changed") from None


def finish(out,draft,raw,source_sha,groups,guard):
    from research_formal_a_recovery import exact
    uid,gid=os.geteuid(),os.getegid()
    db,manifest,witness=read(raw,source_sha,groups)
    items=((out,_NAMES["cohort"],db,0o400),
           (draft,_NAMES["manifest"],manifest,0o600),
           (draft,_NAMES["witness"],witness,0o600))
    if set(os.listdir(out))-{"cohort.sqlite"}:
        raise PermissionError("preview_formal_a_pack_unexpected_output")
    for fd,name,data,mode in items:
        exact(fd,name,data,uid,gid,mode)
    for fd,name,data,mode in items:
        publish(fd,name,data,uid,gid,mode,guard)
