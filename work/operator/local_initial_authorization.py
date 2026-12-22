"""Fixed protected supervisor workflow for one non-adopting initial observation."""
import os
from pathlib import Path
from hashlib import sha256
import stat
import time

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from eva.learning.initial_method_observation import DOMAIN
from eva.learning.method_lifecycle import _hex
from public_founder_material import admitted_public_family

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_WALL = 60
_SECONDS = 360
_TTL = 600


def _selection(report):
    """Only use validated coordinates returned by the stopped-profile inspector."""
    methods = report["adopted_recipe_method_ids"]
    if (type(methods) is not list or not 1 <= len(methods) <= 8
            or not all(_hex(v) for v in methods) or len(set(methods)) != len(methods)):
        raise PermissionError("preview_initial_no_applicable_recipe_inventory")
    # Select without using a score, protected cases or any measured outcome.
    # Do not choose a weaker plan merely to force a reconsideration.
    for item in report["items"]:
        if admitted_public_family(report["owner"], item.get("visible_training_sha256")) in {
                "absolute_sum", "absolute_median"}:
            return item
    raise PermissionError("preview_initial_unproved_public_applicability")


def _request(report, item, pack, *, expires, custodian_key_sha256):
    from automatic_synthetic_material import _target

    if (type(pack) is not dict or set(pack) != {"format", "cohort_sha256", "groups"}
            or pack["format"] != "eva-preview-cohort-created/1"
            or not _hex(pack["cohort_sha256"]) or type(pack["groups"]) is not list
            or len(pack["groups"]) != 2 or any(type(group) is not dict or
                set(group) != {"sources","reference"} or group["reference"] != _target("initial", n)[0]
                or type(group["sources"]) is not list or len(group["sources"]) != 3
                or any(type(pair) is not list or len(pair) != 2 or not all(map(_hex,pair))
                       for pair in group["sources"]) for n,group in enumerate(pack["groups"]))):
        raise PermissionError("preview_initial_unproved_generated_cohort")
    return {"format":"eva-preview-enrollment-draft/1", "owner":report["owner"], "intent_key":item["intent_key"],
            "plan_hash":item["plan_sha256"], "group_description":{
                "groups":pack["groups"],"methods":report["adopted_recipe_method_ids"]},
            "cohort_sha256":pack["cohort_sha256"],"expires":expires,"wall":_WALL,"seconds":_SECONDS,
            "custodian_key_sha256":custodian_key_sha256}


def _checked_draft(report, item, request, output):
    """Reconstruct exact signable data; reject even a valid different draft."""
    groups = request["group_description"]
    statement = {"type":DOMAIN,"owner":report["owner"],"parent":report["parent"],
        "epoch":report["epoch"],"trust":report["trust_revision"],"intent":item["intent_key"],
        "intent_sha256":item["intent_sha256"],"plan":item["plan_sha256"],
        "cohort_sha256":sha256(canonical(groups).encode()).hexdigest(),
        "sourcepack_sha256":request["cohort_sha256"],"expires":request["expires"],"wall":_WALL}
    wanted = {"format":"eva-preview-initial-observation/1", "statement":statement,
              "groups":groups,"seconds":_SECONDS}
    if (output != {"format":"eva-preview-unsigned-enrollment/1","kind":"initial",
                   "draft":wanted,"signable_utf8":canonical(statement)}
            or not time.time() < statement["expires"]):
        raise PermissionError("preview_initial_draft_not_exact_current_scope")
    return wanted


def _first_request(report, pack, *, expires, custodian_key_sha256):
    from eva.learning.first_method_observation_scope import DOMAIN
    base = _request(report,{"intent_key":report["seal"],"plan_sha256":report["plan_sha256"]},
                    pack,expires=expires,custodian_key_sha256=custodian_key_sha256)
    statement={"type":DOMAIN,"owner":report["owner"],"parent":report["parent"],
        "epoch":report["epoch"],"trust":report["trust_revision"],"recovery":report["recovery"],
        "seal":report["seal"],"choice":report["choice_sha256"],"catalog":report["catalog_sha256"],
        "family":report["family"],"intent":report["intent_sha256"],"plan":report["plan_sha256"],
        "groups_sha256":sha256(canonical(base["group_description"]).encode()).hexdigest(),
        "sourcepack_sha256":base["cohort_sha256"],"expires":expires,"wall":_WALL,"seconds":_SECONDS}
    return {"format":base["format"],"owner":base["owner"],"statement":statement,
            "group_description":base["group_description"],"cohort_sha256":base["cohort_sha256"],
            "custodian_key_sha256":custodian_key_sha256}


def _checked_first_draft(request, output):
    wanted={"format":"eva-preview-first-observation/2","statement":request["statement"],
            "groups":request["group_description"]}
    if (output!={"format":"eva-preview-unsigned-enrollment/1","kind":"initial-first",
                  "draft":wanted,"signable_utf8":canonical(request["statement"])}
            or not time.time()<request["statement"]["expires"]):
        raise PermissionError("preview_first_draft_not_exact_current_scope")
    return wanted


def _put(fd, name, body, uid, gid):
    handle=os.open(name, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,
                   0o600, dir_fd=fd)
    with os.fdopen(handle, "wb") as out:
        os.fchmod(out.fileno(),0o600)
        out.write(canonical(body).encode("utf-8"))
        out.flush()
        os.fchown(out.fileno(),uid,gid)
        os.fsync(out.fileno())
    os.fsync(fd)


def _private_leaf(root, name, uid):
    fd = os.open(name,_DIR,dir_fd=root)
    info = os.fstat(fd)
    if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700 or os.listdir(fd):
        os.close(fd)
        raise PermissionError("preview_initial_requires_fresh_private_scope")
    return fd


def authorize_local_initial(cfg, warm):
    """Run only under the existing locked keyless preflight in wsl_preview.

    No command-line payload and no arbitrary signing entry. The evaluator
    reads SQLite under its own UID and separately verifies the selected cohort.
    The root-held custody key stays outside all mounted roles.
    """
    if os.getuid()!=0 or os.geteuid()!=0 or cfg["warm_seconds"] < _SECONDS + 10:
        raise PermissionError("preview_initial_protected_supervisor_required")
    from cold_operator import _sealed_metadata
    from eva.learning.preview_operator_host import _private_path
    from supervise_phase import _supervise_phase
    from wsl_preview import _check_warm_pin, _draft_enrollment, _idle, _role_uids, _trusted_path

    uid, gid = cfg["evaluator_uid"], cfg["evaluator_gid"]
    uids = _role_uids(cfg)
    if not _idle(*uids):
        raise PermissionError("preview_role_already_active")
    # Verify protected directory and pin before mounting any evaluator inputs.
    _private_path(cfg["private"], evaluator=0, owner=uid)
    pin = _check_warm_pin(cfg)
    private = os.open(cfg["private"],_DIR)
    try:
        draftfd = _private_leaf(private, "drafts", uid)
        try:
            initialfd = _private_leaf(private, "initial", uid)
            try:
                warmfd = os.open(cfg["warm"],_DIR)
                try:
                    frozen = _sealed_metadata(warmfd,uid,tuple(pin["db"]))

                    def unchanged():
                        return (_idle(*uids) and _check_warm_pin(cfg)==pin and
                                _sealed_metadata(warmfd,uid,tuple(pin["db"]))==frozen)

                    def check():
                        if not unchanged():
                            raise PermissionError("preview_initial_artifact_changed_or_role_live")

                    def phase(mode, *, extra=(), report=False):
                        check()
                        launch = warm.role(mode=mode)
                        value = _supervise_phase(argv=(*launch.command,*extra), role_executable=launch.executable,
                            home=launch.home,uid=launch.uid,gid=launch.gid,isolated=True,
                            deadline=min(launch.deadline,60), pending_coordinates=report)
                        check()
                        return value

                    result = phase("pending",extra=(canonical(pin),),report=True)
                    live = _data_json(result.encode("utf-8"))
                    kind="initial"
                    if live["items"]:
                        item = _selection(live)
                    else:
                        # Explicitly different reader and schema; never fabricate
                        # a legacy record from the ordinary measured choice.
                        warm.preflight()
                        raw_first=phase("pending-first",extra=(canonical(pin),),report=True)
                        if raw_first=="null":
                            raise PermissionError("preview_initial_no_current_ordinary_choice")
                        live = _data_json(raw_first.encode("utf-8"))
                        kind="initial-first"
                    warm.preflight()
                    phase("pack-automatic-initial")
                    if (set(os.listdir(draftfd))!={"initial.pack.json"}
                            or set(os.listdir(initialfd))!={"initial-cohort.sqlite"}):
                        raise PermissionError("preview_initial_automatic_pack_inventory")
                    pack = _data_json(_file_bytes(
                        Path(f"/proc/self/fd/{draftfd}/initial.pack.json"),uid=uid,limit=65536,private=True))
                    pubpath = cfg["trust"]/"custodian.pub"
                    _trusted_path(pubpath)
                    public = _file_bytes(pubpath,uid=0,limit=32,private=False)
                    if len(public) != 32 or public == bytes(32):
                        raise PermissionError("preview_initial_machine_custody_no_public_key")
                    options={"expires":int(time.time())+_TTL,
                             "custodian_key_sha256":sha256(public).hexdigest()}
                    first=kind=="initial-first"
                    request=(_first_request(live,pack,**options) if first else _request(live,item,pack,**options))
                    _put(draftfd,kind+".request.json",request,uid,gid)
                    warm.preflight()
                    check()
                    _draft_enrollment(cfg,warm,"draft-"+kind)  # Existing stopped-profile lease, no key mount.
                    check()
                    draft = _data_json(_file_bytes(
                        Path(f"/proc/self/fd/{draftfd}/{kind}.draft.json"),uid=uid,limit=131072,private=True))
                    unsigned = _checked_first_draft(request,draft) if first else _checked_draft(live,item,request,draft)
                    # Only after all earlier validation and role shutdown, load machine custody.
                    key_home = cfg["state"]/"machine-custody"
                    _trusted_path(key_home,private=True,directory=True)
                    check()
                    if _file_bytes(pubpath,uid=0,limit=32,private=False) != public:
                        raise PermissionError("preview_initial_machine_custody_public_key_changed")
                    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
                    key = Ed25519PrivateKey.from_private_bytes(
                        _file_bytes(key_home/"custodian.ed25519",uid=0,limit=32,private=True))
                    if key.public_key().public_bytes_raw() != public:
                        raise PermissionError("preview_initial_machine_custody_key_mismatch")
                    check()
                    if time.time() >= options["expires"]:
                        raise PermissionError("preview_initial_machine_custody_expired")
                    signed = key.sign(canonical(unsigned["statement"]).encode())
                    check()
                    _put(initialfd,kind+".json",{**unsigned,"signature":signed.hex()},uid,gid)
                finally:
                    os.close(warmfd)
            finally:
                os.close(initialfd)
        finally:
            os.close(draftfd)
    finally:
        os.close(private)
