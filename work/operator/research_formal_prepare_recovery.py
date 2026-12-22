"""Resume only exact, fully staged preseal material left by this native host."""
from hashlib import sha256
import os
from time import time

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from local_custody_bootstrap import _DIR
from research_formal_material import _B_NAME

CHECKPOINT = "research-founder-material-checkpoint.json"
PENDING = ".prepared-b-vault"
VAULT = "research-blind"
FORMAT = "eva-preview-formal-prepare-checkpoint/1"
LIMIT = 512 * 1024


def _files(path, expected):
    from wsl_preview import _trusted_path
    _trusted_path(path, private=True, directory=True)
    before = path.lstat()
    fd = os.open(path, _DIR)
    try:
        if not os.path.samestat(before, os.fstat(fd)) or set(os.listdir(fd)) != expected.keys():
            raise PermissionError("preview_formal_prepare_inventory_changed")
        for name, pin in expected.items():
            from pathlib import Path
            leaf = Path(f"/proc/self/fd/{fd}/{name}")
            info = leaf.lstat()
            if ((info.st_mode & 0o7777) != 0o600
                    or sha256(_file_bytes(leaf,uid=0,limit=524288,private=True)).hexdigest() != pin):
                raise PermissionError("preview_formal_prepare_inventory_changed")
        if not os.path.samestat(before,path.lstat()) or set(os.listdir(fd)) != expected.keys():
            raise PermissionError("preview_formal_prepare_inventory_changed")
        return (before.st_dev,before.st_ino)
    finally:
        os.close(fd)


def snapshot(birth, witness_raw, policy_raw, *, seal, projection, blobs, counts, b_count, vault_pin):
    return {"format":FORMAT, "birth_sha256":digest(birth),
            "witness_sha256":sha256(witness_raw).hexdigest(),
            "policy_sha256":sha256(policy_raw).hexdigest(), "seal":seal,
            "projection":projection.decode("ascii"), "counts":counts,"blind":b_count,
            "files":{name:sha256(data).hexdigest() for name,data in blobs.items()},
            "vault_pin":list(vault_pin)}


def validated(raw, birth, witness_raw, policy_raw):
    from eva.learning.method_lifecycle import _hex
    from research_exposure_issuer import PROJECTION_PIN, reviewed_preseal
    from research_founder_projection import _checked

    try:
        row = _data_json(raw)
        if (type(row) is not dict or row.keys() != {"format","birth_sha256","witness_sha256",
                  "policy_sha256","seal","projection","counts","blind","files","vault_pin"}
                or row["format"] != FORMAT or raw != canonical(row).encode()
                or row["birth_sha256"] != digest(birth)
                or row["witness_sha256"] != sha256(witness_raw).hexdigest()
                or row["policy_sha256"] != sha256(policy_raw).hexdigest()):
            raise ValueError()
        seal = row["seal"]
        encoded = canonical(seal).encode()
        reviewed_preseal(encoded,sha256(encoded).hexdigest())
        if not 0 < seal["frozen_at"] <= time() < seal["expires_at"] or seal["expires_at"]-seal["frozen_at"] != 7200:
            raise ValueError()
        witness = _data_json(witness_raw)
        if any(seal[k] != witness[k] for k in ("cohort_sha256","sources_sha256")):
            raise ValueError()
        projection = row["projection"].encode("ascii")
        _checked(projection,seal)
        inputs = _data_json(projection)
        if (type(row["counts"]) is not dict or row["counts"].keys() != {"training","holdout","replay"}
                or any(type(n) is not int or n < 1 for n in row["counts"].values())
                or sum(row["counts"].values()) != len(inputs["a"])
                or type(row["blind"]) is not int or row["blind"] != len(inputs["b"])):
            raise ValueError()
        if (type(row["vault_pin"]) is not list or len(row["vault_pin"]) != 2
                or any(type(n) is not int or n < 0 for n in row["vault_pin"])):
            raise ValueError()
        files = row["files"]
        if (type(files) is not dict or not 2 <= len(files) <= 64
                or any(not _B_NAME.fullmatch(name) or not _hex(pin) for name,pin in files.items())):
            raise ValueError()
        keys = sorted(name[:-5] for name in files if not name.endswith(".sources.json"))
        if set(files) != {key+suffix for key in keys for suffix in (".sources.json",".json")}:
            raise ValueError()
        actual = canonical([[key,files[key+".sources.json"],files[key+".json"]] for key in keys]).encode()
        if sha256(actual).hexdigest() != seal["blind_pool_sha256"] or sha256(projection).hexdigest() != seal[PROJECTION_PIN]:
            raise ValueError()
        return row
    except (KeyError,TypeError,AttributeError,ValueError,OverflowError,RecursionError,PermissionError):
        raise PermissionError("preview_formal_prepare_checkpoint_unproved") from None


def finish_vault(parent, expected, pin, *, live):
    """Retain original directory and leaf inodes; a copy is not a substitute."""
    from wsl_preview import _trusted_path
    _trusted_path(parent,private=True,directory=True)
    pending, vault = parent/PENDING,parent/VAULT
    if live() is not True or os.path.lexists(pending) == os.path.lexists(vault):
        raise PermissionError("preview_formal_prepare_vault_ambiguous")
    if os.path.lexists(vault):
        if _files(vault,expected) != tuple(pin) or live() is not True:
            raise PermissionError("preview_formal_prepare_vault_changed")
        return tuple(pin)
    before = _files(pending,expected)
    if before != tuple(pin):
        raise PermissionError("preview_formal_prepare_vault_changed")
    fd=os.open(parent,_DIR)
    try:
        if (not os.path.samestat(os.fstat(fd),parent.lstat()) or live() is not True
                or _files(pending,expected) != before):
            raise PermissionError("preview_formal_prepare_vault_changed")
        _rename(fd)
        os.fsync(fd)
        if (_files(vault,expected) != before or os.path.lexists(pending) or live() is not True):
            raise PermissionError("preview_formal_prepare_vault_changed")
    finally:
        os.close(fd)
    return before


def _rename(fd):
    from research_finalize_stage import _rename_noreplace
    if _rename_noreplace()(fd,os.fsencode(PENDING),fd,os.fsencode(VAULT),1):
        raise PermissionError("preview_formal_prepare_vault_move_refused")


INTENT = "research-founder-material-intent.json"
INTENT_LIMIT = 2 * 1024 * 1024
_INTENT_FORMAT = "eva-preview-formal-prepare-intent/1"


def intent_bytes(base, blobs):
    from base64 import b64encode
    raw = canonical({"format":_INTENT_FORMAT,"base":base,
                     "blobs":{name:b64encode(body).decode("ascii") for name,body in blobs.items()}}).encode()
    if not 1 <= len(raw) <= INTENT_LIMIT:
        raise PermissionError("preview_formal_prepare_intent_bounds")
    return raw


def read_intent(raw,birth,witness_raw,policy_raw):
    """Read the complete root-owned journal; never infer missing random bytes."""
    from base64 import b64decode, b64encode
    try:
        if type(raw) is not bytes or not 1 <= len(raw) <= INTENT_LIMIT:
            raise ValueError()
        row=_data_json(raw)
        if (type(row) is not dict or row.keys()!={"format","base","blobs"}
                or row["format"]!=_INTENT_FORMAT or canonical(row).encode()!=raw):
            raise ValueError()
        base=validated(canonical(row["base"]).encode(),birth,witness_raw,policy_raw)
        if (base["vault_pin"] != [0,0] or type(row["blobs"]) is not dict
                or row["blobs"].keys()!=base["files"].keys()):
            raise ValueError()
        blobs={}
        for name,val in row["blobs"].items():
            if type(val) is not str:
                raise ValueError()
            body=b64decode(val,validate=True)
            if (not 1<=len(body)<=524288 or b64encode(body).decode("ascii")!=val
                    or sha256(body).hexdigest()!=base["files"][name]):
                raise ValueError()
            blobs[name]=body
        return base,blobs
    except (KeyError,TypeError,AttributeError,ValueError,OverflowError,RecursionError,PermissionError):
        raise PermissionError("preview_formal_prepare_intent_unproved") from None


def materialize_pending(parent, blobs, *, live):
    """Atomically add only missing leaves. Existing bytes must already match."""
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from local_custody_bootstrap import _publish
    from research_finalize_stage import _move
    from wsl_preview import _trusted_path

    _trusted_path(parent,private=True,directory=True)
    target=parent/PENDING
    if (not blobs or any(not _B_NAME.fullmatch(name) for name in blobs)
            or live() is not True or os.path.lexists(parent/VAULT)):
        raise PermissionError("preview_formal_prepare_intent_stage_unproved")
    if not os.path.lexists(target):
        target.mkdir(0o700)
    _trusted_path(target,private=True,directory=True)
    fd=os.open(target,_DIR)
    try:
        def report():
            if (not os.path.samestat(os.fstat(fd),target.lstat()) or live() is not True
                    or os.path.lexists(parent/VAULT)):
                raise PermissionError("preview_formal_prepare_intent_stage_changed")
            existing=set(os.listdir(fd))
            if not existing <= blobs.keys():
                raise PermissionError("preview_formal_prepare_intent_inventory_changed")
            for name in existing:
                leaf=Path(f"/proc/self/fd/{fd}/{name}")
                if ((leaf.lstat().st_mode & 0o7777)!=0o600
                        or _file_bytes(leaf,uid=0,limit=524288,private=True)!=blobs[name]):
                    raise PermissionError("preview_formal_prepare_intent_member_changed")
            return existing
        missing=blobs.keys()-report()
        if missing:
            # Incomplete scratch leaves never acquire final names. A killed
            # process may leave private scratch outside the candidate vault.
            with TemporaryDirectory(prefix=".formal-b-private-",dir=parent) as scratch:
                tmp=os.open(scratch,_DIR)
                try:
                    for name in sorted(missing):
                        if name in report():
                            raise PermissionError("preview_formal_prepare_intent_member_changed")
                        _publish(tmp,name,blobs[name],0o600)
                        if name in report():
                            raise PermissionError("preview_formal_prepare_intent_member_changed")
                        _move(tmp,fd,name)
                        os.fsync(fd)
                finally:
                    os.close(tmp)
        if report()!=blobs.keys():
            raise PermissionError("preview_formal_prepare_intent_inventory_changed")
        os.fsync(fd)
        return os.fstat(fd).st_dev,os.fstat(fd).st_ino
    finally:
        os.close(fd)
