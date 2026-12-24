"""Stopped-profile, isolated matched comparison with independent scope."""
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from secrets import token_hex
import stat
import time

from cold_operator import _DIR, _DB, _copy_to_empty_evaluator_with_digest, _private_dir, _sealed_metadata
from deployment_material import _authority, _coordinates, _data_json, _expected_scope, _file_bytes
from eva.cognition.experience_learning import ExperienceLearning
from eva.kernel import canonical, digest
from eva.learning import Task, input_signature, task_description
from eva.learning.method_lifecycle import _hex
from later_blind_channel import BlindTicket, protected_broker
from matched_cold_control import DOMAIN, Match, Precommit, compare_matched_acquisition
from matched_research_projection import Anchor, WIRE, bind_protected_comparison, valid_result as _result
from matched_factual_capture import corroborate_factual_record, factual_record_sha256
from post_cold_attribution import ordinary_task_hash

_MODE = "compare-later"
_WALL = 60
_ROLE_SECONDS = 180
_CAPTURE = "matched-factual"
_CAPFILES = {_DB, "capture.json", "completion.json"}
_REQUEST = "request.json"
_FORMAT = "eva-preview-matched-later-request/1"
_RESULT = "comparison.json"


def _policy_task(files, manifest, applicability):
    """Use the same predeclared ordinary source bytes and constructor as EVA."""
    from eva.perception.example_manifest import parse_selected_table

    if ({name: sha256(raw).hexdigest() for name,raw in files.items()} != manifest["files"]
            or set(applicability) != {"format", "proof", "expires_at"}):
        raise PermissionError("preview_matched_task_sources_changed")
    group = {}
    for name,raw in sorted(files.items()):
        spec, split, rows = parse_selected_table(raw.decode("utf-8"),Path(name).suffix)
        if split in group or spec != group.get("spec",spec):
            raise PermissionError("preview_matched_mixed_task_sources")
        group["spec"] = spec
        oid = digest(["eva-preview-cold-observation/1",manifest["study_scope"],name,manifest["files"][name]])
        group[split] = [(oid,manifest["files"][name],rows)]
    entries, sources = ExperienceLearning._examples(None,group)
    ins, outs = group["spec"]["input_type"], group["spec"]["output_type"]
    key = "experience:"+digest([ins,outs,[
        sorted(canonical([input_signature(x),input_signature(y)]) for x,y in entries[p])
        for p in ("training","holdout")]])
    scope = digest(["typed-observed-task/1",key,sources])
    proof = applicability["proof"]
    if (scope != proof["task_scope_sha256"] or digest(entries["training"]) != proof["training_sha256"]
            or manifest["method_id"] != proof["method_id"]):
        raise PermissionError("preview_matched_scope_not_approved")
    task = Task(key,task_description(group["spec"]),ins,outs,entries["training"],entries["holdout"])
    return task, [x for x, in entries["replay"]], scope


def _match(header, completion, *, request, method, task, replay, scope, blind, expires, capture_sha):
    parent = header.get("parent")
    epoch = header.get("pointer_epoch")
    if (not _hex(parent) or type(epoch) is not int or epoch<0 or not time.time()<expires
            or not all(_hex(header.get(k)) for k in ("state_sha256","resource_policy_sha256","attempt_sha256"))
            or header.get("owner") != request.scope.owner or header.get("method") != method
            or header.get("plan") != request.scope.plan_sha256 or header.get("wall_s") != _WALL
            or header.get("scope") != scope or header.get("task") != task.key):
        raise PermissionError("preview_matched_factual_scope_changed")
    p = Precommit(request.scope.owner,parent,epoch,method,request.scope.plan_sha256,scope,
                  ordinary_task_hash(task,replay),blind,expires,_WALL)
    match = Match(p,header["state_sha256"],header["resource_policy_sha256"],
                  header["attempt_sha256"],factual_record_sha256(header,completion))
    if not corroborate_factual_record(header,completion,match=match,snapshot_sha256=capture_sha,
                                     typed_use_ref=completion.get("typed_method_use"),task_key=task.key):
        raise PermissionError("preview_matched_factual_capture_unproved")
    return match


def _put(dirfd,name,raw,*,uid,gid):
    fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=dirfd)
    with os.fdopen(fd,"wb") as f:
        f.write(raw)
        f.flush()
        os.fchown(f.fileno(),uid,gid)
        os.fsync(f.fileno())
    os.fsync(dirfd)


def _new_owned_dir(parent,name,uid,gid):
    os.mkdir(name,0o700,dir_fd=parent)
    fd=os.open(name,_DIR,dir_fd=parent)
    try:
        os.fchown(fd,uid,gid)
        os.fsync(parent)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _pair(phase_fd,source_fd,source_root,source_db,*,root,name,cfg,stopped):
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    new=_new_owned_dir(phase_fd,name,uid,gid)
    try:
        a,b,c=_copy_to_empty_evaluator_with_digest(source_fd=source_fd,source_uid=cfg["cold_uid"],
            source_root_id=source_root,source_db_id=source_db,evaluator_root=root/name,evaluator_fd=new,
            evaluator_uid=uid,evaluator_gid=gid,stopped_lease=stopped)
    finally:
        os.close(new)
    return {"root_id":list(a),"database_id":list(b),"database_sha256":c}


def _snapshot_pin(value,path):
    from post_cold_evidence import ReadOnlySnapshot
    if type(value) is not dict or set(value)!={"root_id","database_id","database_sha256"}:
        raise PermissionError("preview_matched_profile_pins_missing")
    return ReadOnlySnapshot(path,tuple(value["root_id"]),tuple(value["database_id"]),value["database_sha256"])


def _verify_closed_result(record, *, proof_sha, match, ticket, after_database_sha256):
    """Accept comparison bytes only after the caller verifies stopped-role provenance."""
    if (type(record) is not dict or set(record)!={"format","anchor","result"}
            or record["format"]!=WIRE or not _result(record["result"])
            or type(record["anchor"]) is not dict
            or set(record["anchor"])!=set(Anchor.__dataclass_fields__)):
        raise PermissionError("preview_matched_invalid_attested_result")
    anchor=Anchor(**record["anchor"])
    anchor.check()
    p=match.base
    if ((anchor.request_sha256,anchor.original_install_sha256,anchor.owner,anchor.before_genome,
         anchor.before_epoch,anchor.method,anchor.task_scope,anchor.after_database_sha256)
            !=(ticket.request_sha256,proof_sha,p.owner,p.origin_genome,p.origin_pointer_epoch,
               p.method_id,p.task_scope,after_database_sha256)):
        raise PermissionError("preview_matched_attested_result_scope_changed")
    return record["result"]["status"]


@dataclass(frozen=True)
class ClosedResearchComparison:
    """Supervisor-only binding from the exact stopped evaluator run."""
    anchor: Anchor
    authenticated_sha256: str
    status: str


def _closed_research_comparison(record, *, proof_sha, match, ticket, after_database_sha256):
    status = _verify_closed_result(record, proof_sha=proof_sha, match=match,
                                   ticket=ticket, after_database_sha256=after_database_sha256)
    # The caller reads this from the fresh evaluator-owned output while the
    # original epoch is live. Never derive this anchor from an archive reopen.
    return ClosedResearchComparison(Anchor(**record["anchor"]), digest(record), status)


def run_matched_after_cold(cfg,warm,*,cold_fd,pin,proof_fd,proof_sha,token=None,pending=None,
                           blind_stamp=None,continuation=None,research=None,lock_fd=None):
    """Root only, after the real cold role stops; cannot invent missing artifacts."""
    from machine_later_verification import verify_machine_later
    from later_precheck import _read_trial_spec
    from eva.learning.preview_retained_snapshot import _load_supervised_retained_file
    from supervise_phase import _supervise_phase
    from wsl_preview import _authority_lookup, _idle, _role_uids, _trusted_path

    if os.geteuid()!=0 or os.getuid()!=0 or type(proof_fd) is not int or proof_fd<=2:
        raise PermissionError("preview_matched_needs_real_cold_stop")
    uids=_role_uids(cfg)
    if not _idle(*uids):
        raise PermissionError("preview_matched_needs_real_cold_stop")
    cu,eu,eg=cfg["cold_uid"],cfg["evaluator_uid"],cfg["evaluator_gid"]
    spec=_read_trial_spec(cfg)
    from deployment_material import _trial_format
    version=_trial_format(spec)
    if research is None:
        if version==3 or lock_fd is not None:
            raise PermissionError("preview_matched_missing_prospective_config")
        vault=cfg["state"]/"machine-custody" if continuation is None else continuation.custody
        verify_machine_later(cfg,spec=spec,verified_pending=pending,expected=token,
                             **({"continuation":continuation} if continuation is not None else {}))
        live_research=lambda:True
    else:
        from first_alternate_sequence import _require_existing_lock
        from research_cold_handoff import _index
        _require_existing_lock(cfg,lock_fd)
        if (version!=3 or token is not None or pending is not None or blind_stamp is not None
                or continuation is not None or type(research) is not tuple or len(research)!=2
                or type(research[0]) is not bytes or not callable(research[1])):
            raise PermissionError("preview_matched_prospective_config_mismatch")
        raw_index, live_a = research
        vault=cfg["state"]/"research-blind"

        def live_research():
            _require_existing_lock(cfg,lock_fd)
            return live_a() is True and _index(cfg)==raw_index
    if not live_research():
        raise PermissionError("preview_matched_prospective_scope_changed")
    request,_=_coordinates(spec)
    entry=_load_supervised_retained_file(proof_fd,proof_sha,operator_uid=eu)
    from eva.learning.preview_retained_snapshot import _MAX_BYTES
    raw_proof=os.pread(proof_fd,_MAX_BYTES+1,0)
    if (sha256(raw_proof).hexdigest()!=proof_sha or entry.expected.owner!=pin.owner
            or _expected_scope(entry.expected)!=request.scope):
        raise PermissionError("preview_matched_original_retained_proof_changed")
    subject=None
    if research is None:
        expiry=min(json.loads(entry.raw)["expires_at"],spec["grant"]["expires_at"],
                   _data_json(_file_bytes(cfg["trust"]/"later-task.json",uid=0,limit=4096,private=False))["expires_at"])
        if type(expiry) is not int or not time.time()+_WALL<expiry or (vault/"prospective-blind.json").lstat()!=blind_stamp:
            raise PermissionError("preview_matched_comparison_expired")
        published=cfg["trust"]/"later-sources"
        mf=_data_json(_file_bytes(published/"sources.json",uid=0,limit=8192,private=False))
        from cold_later_sources import _NAME
        names=mf.get("files")
        if (type(names) is not dict or len(names)!=3 or "sources.json" in names
                or not all(type(name) is str and _NAME.fullmatch(name) for name in names)):
            raise PermissionError("preview_matched_later_inventory_invalid")
        material={name:_file_bytes(published/name,uid=0,limit=32000,private=False) for name in names}
        scope_proof=_data_json(_file_bytes(cfg["trust"]/"later-task.json",uid=0,limit=4096,private=False))
        task,replay,scope=_policy_task(material,mf,scope_proof)
        authority_paths=[vault/"prospective.json",vault/"prospective-blind.json",
                         cfg["trust"]/"later-task.json",published/"sources.json",
                         *(published/n for n in material)]
        if version==2:
            initial_path=cfg["private"]/"initial" if continuation is None else continuation.initial
            authority_paths.append(initial_path/"initial-first.json")
    else:
        from eva.learning.independent_method_outcome_receipt import _verify_signed_statement
        role=_authority_lookup(cfg)(request.scope)
        statement=json.loads(entry.raw)
        from research_trial_preparation import checked_outer_coordinates
        outer, _ = checked_outer_coordinates(spec, request)
        expiry=min(statement["expires_at"],outer["expires_at"])
        if (type(expiry) is not int or not statement["issued_at"]<=time.time()
                or not time.time()+_WALL<expiry or role is None
                or not _verify_signed_statement(entry.raw,entry.signature,entry.expected,role,
                                                 statement["issued_at"],statement["expires_at"])):
            raise PermissionError("preview_matched_prospective_authority_changed")
        authority_paths=[cfg["trust"]/"scope-index.json"]
    cold_root,after_db=pin.root_id,pin.db_id
    if _private_dir(cold_fd,cu)!=cold_root:
        raise PermissionError("preview_matched_cold_root_pin_changed")
    initial_after=_sealed_metadata(cold_fd,cu,after_db)
    with ExitStack() as stack:
        record_dir=os.open(_CAPTURE,_DIR,dir_fd=cold_fd) # Refuse missing factual capture.
        stack.callback(os.close,record_dir)
        record_root=_private_dir(record_dir,cu)
        if set(os.listdir(record_dir))!=_CAPFILES:
            raise PermissionError("preview_matched_factual_bundle_incomplete")
        original=os.stat(_DB,dir_fd=record_dir,follow_symlinks=False)
        before_db=(original.st_dev,original.st_ino)
        initial_before=_sealed_metadata(record_dir,cu,before_db)
        def fact(name):
            return _file_bytes(Path(f"/proc/self/fd/{record_dir}/{name}"),uid=cu,limit=8192,private=True)
        hraw,craw=fact("capture.json"),fact("completion.json")
        h,c=_data_json(hraw),_data_json(craw)

        def stable(*, transfer=False):
            return (_idle(*uids if transfer else (cu,cfg["founder_uid"]))
                    and _private_dir(cold_fd,cu)==cold_root
                    and _private_dir(record_dir,cu)==record_root
                    and _sealed_metadata(cold_fd,cu,after_db)==initial_after
                    and _sealed_metadata(record_dir,cu,before_db)==initial_before
                    and fact("capture.json")==hraw and fact("completion.json")==craw)

        if not stable(transfer=True) or not live_research():
            raise PermissionError("preview_matched_cold_stop_pins_changed")
        if research is not None:
            from prospective_comparison_host import configure
            subject=configure(vault,raw_index,scope=request.scope,header=h)
            task,replay,scope=subject.task,subject.replay,subject.leaf.task_scope
            authority_paths.extend(subject.paths())
        private=os.open(cfg["private"],_DIR)
        stack.callback(os.close,private)
        phase=_new_owned_dir(private,"matched-compare",eu,eg)
        stack.callback(os.close,phase)
        phase_root=cfg["private"]/"matched-compare"
        before=_pair(phase,record_dir,record_root,before_db,root=phase_root,name="before",cfg=cfg,stopped=lambda:stable(transfer=True))
        after=_pair(phase,cold_fd,cold_root,after_db,root=phase_root,name="after",cfg=cfg,stopped=lambda:stable(transfer=True))
        blind=token.blind_commitment if subject is None else subject.leaf.blind
        match=_match(h,c,request=request,method=entry.link.method_id,task=task,replay=replay,scope=scope,
                     blind=blind,expires=expiry,capture_sha=before["database_sha256"])
        blind_scope=token.later_scope_sha256 if subject is None else subject.leaf.task_scope
        ticket=BlindTicket(token_hex(32),digest([DOMAIN,asdict(match)]),blind_scope,blind)
        rootinfo=_private_dir(phase,eu)
        capture_pin={"format":"eva-preview-warm-stopped/1","profile_dev":rootinfo[0],"profile_ino":rootinfo[1],
                     "database_dev":after["database_id"][0],"database_ino":after["database_id"][1]}
        upload={"format":_FORMAT,"proof_sha":proof_sha,"before":before,"after":after,"capture":h,"completion":c,
                "task":asdict(task),"replay":replay,"match":asdict(match),"ticket":asdict(ticket),"lease":capture_pin}
        round_number=None if continuation is None else continuation.predecessor.round_number
        if round_number is not None:
            upload["round"]=round_number
        if subject is not None:
            upload["prospective"]={"index":subject.index,"leaf_sha256":subject.leaf_sha256}
        raw_upload=canonical(upload).encode()
        if len(raw_upload)>32768:
            raise PermissionError("preview_matched_operator_packet_too_large")
        _put(phase,_REQUEST,raw_upload,uid=eu,gid=eg)
        _put(phase,"retained.json",raw_proof,uid=eu,gid=eg)
        out=_new_owned_dir(phase,"out",eu,eg)
        stack.callback(os.close,out)
        resolve=_authority_lookup(cfg)
        authority=resolve(request.scope)
        if authority is None:
            raise PermissionError("preview_matched_evaluator_not_current")
        # Pin the entire exact public-scope inventory and protected envelope, not
        # recompute semantics against a potentially changed authorized document.
        paths=[*authority_paths,cfg["trust"]/"current-evaluator.json",phase_root/_REQUEST,
               phase_root/"retained.json",phase_root/"before"/_DB,phase_root/"after"/_DB]
        def stamp(path):
            fs=path.lstat()
            return (fs.st_dev,fs.st_ino,fs.st_size,fs.st_ctime_ns,fs.st_mtime_ns,
                    fs.st_mode,fs.st_uid,fs.st_gid,fs.st_nlink)
        stamps={path:stamp(path) for path in paths}

        def current():
            return (time.time()<expiry and stable() and live_research()
                    and (subject is None or subject.current())
                    and all(stamp(path)==fs for path,fs in stamps.items())
                    and resolve(request.scope)==authority and _read_trial_spec(cfg)==spec)
        if subject is None:
            broker=protected_broker(vault,ticket,deadline=expiry,current=lambda t:t==ticket and current(),
                                    round_number=round_number)
        else:
            from later_blind_channel import protected_prospective_broker
            broker=protected_prospective_broker(vault,ticket,index_sha256=subject.index_sha256,
                leaf=subject.leaf,expected_leaf_sha256=subject.leaf_sha256,
                input_type=task.input_type,output_type=task.output_type,
                deadline=expiry,current=lambda t:t==ticket and current())
        warm.preflight()
        launch=warm.role(mode=_MODE)
        if subject is not None:
            # Reserve the whole comparison, not just one later blind disclosure.
            # Diagnostic or inconclusive results do not reopen the reservation.
            subject.reserve(ticket,live=lambda: _idle(*uids) and current())
        _supervise_phase(argv=launch.command,role_executable=launch.executable,home=launch.home,
            uid=launch.uid,gid=launch.gid,isolated=True,deadline=min(_ROLE_SECONDS,launch.deadline),
            authority_lookup=lambda s:resolve(s) if s==request.scope and current() else None,
            stopped_lookup=lambda:capture_pin if current() else None,later_blind=broker)
        if not _idle(*uids) or not current():
            raise PermissionError("preview_matched_evaluator_did_not_stop")
        raw_result=_file_bytes(Path(f"/proc/self/fd/{out}/{_RESULT}"),uid=eu,limit=4096,private=True)
        result=_data_json(raw_result)
        closed=_closed_research_comparison(result,proof_sha=proof_sha,match=match,ticket=ticket,
                                           after_database_sha256=after["database_sha256"])
        from matched_research_retention import retain_stopped
        retain_stopped(cfg["state"], ticket.request_sha256, raw_result,
                       live=lambda: _idle(*uids) and current())
        return closed if research is not None else closed.status


async def evaluate_matched_later(authority):
    """Only the isolated READY/GO compare-later entry may call this fixed action."""
    from post_cold_evidence import open_stopped_snapshot,locate_unique_use
    from eva.laboratory.guarded_input import bound_source
    from eva.learning.preview_retained_snapshot import _load_supervised_retained_file
    from eva.learning.retained_install_proof import installed_verifier
    from eva.learning.typed_method_inheritance import evaluator_seam
    from evaluator_ledger import Ledger

    uid=os.geteuid()
    if uid<=0 or os.getuid()!=uid or os.getgid()!=os.getegid():
        raise PermissionError("preview_matched_isolated_evaluator_required")
    lease=authority.stopped()
    if lease is None:
        raise PermissionError("preview_matched_missing_cold_stop_lease")
    def stopped():
        return authority.stopped()==lease
    root=Path("/matched-input")
    row=_data_json(_file_bytes(root/_REQUEST,uid=uid,limit=32768,private=True))
    fields={"format","proof_sha","before","after","capture","completion","task","replay","match","ticket","lease"}
    round_number=row.get("round")
    if "round" in row:
        if type(round_number) is not int or not 2<=round_number<=64:
            raise PermissionError("preview_matched_invalid_continuation_round")
        fields.add("round")
    prospective = row.get("prospective")
    if "prospective" in row:
        if (round_number is not None or type(prospective) is not dict
                or set(prospective) != {"index","leaf_sha256"}):
            raise PermissionError("preview_matched_invalid_prospective_scope")
        fields.add("prospective")
    if (set(row)!=fields or row["format"]!=_FORMAT or row["lease"]!=lease
            or not stopped()):
        raise PermissionError("preview_matched_invalid_channel_request")
    raw=row["match"]
    p=Precommit(**raw["base"])
    match=Match(**{**raw,"base":p})
    ticket=BlindTicket(**row["ticket"])
    task=Task(**row["task"])
    if (ticket.request_sha256 != digest([DOMAIN,asdict(match)]) or ticket.commitment!=p.blind_commitment
            or ordinary_task_hash(task,row["replay"])!=p.ordinary_task_hash or p.wall_s!=_WALL):
        raise PermissionError("preview_matched_request_not_exact")
    key=os.open(root/"retained.json",os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        record=_load_supervised_retained_file(key,row["proof_sha"],operator_uid=uid)
    finally:
        os.close(key)
    scope=_expected_scope(record.expected)
    evaluator=authority.authority(scope)
    if (evaluator is None or p.owner!=record.expected.owner or p.method_id!=record.link.method_id
            or p.plan_hash!=record.expected.plan_hash or time.time()>=p.expires):
        raise PermissionError("preview_matched_authority_no_longer_current")
    current=lambda:stopped() and authority.authority(scope)==evaluator and time.time()<p.expires
    if prospective is None:
        def read_blind():
            return (authority.read_later_blind(ticket) if round_number is None else
                    authority.read_later_blind(ticket,round_number=round_number))
    else:
        from prospective_blind_corpus import leaf_binding
        from prospective_scope_index import resolve

        commitment=record.expected.applicability_sha256
        leaf=resolve(prospective["index"],expected_sha256=commitment,owner=p.owner,
                     plan=p.plan_hash,task_scope=p.task_scope,training=digest(task.training),
                     ordered_components=())
        if (leaf is None or ticket.scope_sha256!=p.task_scope or ticket.commitment!=leaf.blind
                or leaf_binding(commitment,leaf)!=prospective["leaf_sha256"]):
            raise PermissionError("preview_matched_invalid_prospective_scope")

        def read_blind():
            return authority.read_prospective_research_blind(ticket,index_sha256=commitment,
                    leaf=leaf,expected_leaf_sha256=prospective["leaf_sha256"],
                    input_type=task.input_type,output_type=task.output_type)
    verify=installed_verifier(protected_lookup=lambda ref:record if ref==record.link.seal.proof_ref else None,
                              current_evaluator=lambda e:authority.authority(scope) if record.expected==e else None)
    lineage=evaluator_seam(verify_pending=lambda *_:None,verify_installed=verify)
    beforepin=_snapshot_pin(row["before"],Path("/matched-before"))
    afterpin=_snapshot_pin(row["after"],Path("/matched-after"))
    out=Path("/matched-output")
    pinfo=out.lstat()
    if pinfo.st_uid!=uid or not stat.S_ISDIR(pinfo.st_mode) or stat.S_IMODE(pinfo.st_mode)!=0o700 or any(out.iterdir()):
        raise PermissionError("preview_matched_evaluator_output_not_fresh")
    with open_stopped_snapshot(beforepin,stop_lease=current) as before, open_stopped_snapshot(afterpin,stop_lease=current) as after:
        for view in (before,after):
            binding=lineage.bind_descendant(view)
            if (binding.method_id,binding.plan_hash)!=(p.method_id,p.plan_hash):
                raise PermissionError("preview_matched_original_install_binding")
        event,exp=locate_unique_use(before,after,task,p,stop_lease=current)
        actual=after.get("experience_learning",exp,{})
        attempt=actual.get("evaluation_attempt")
        proof=after.get("operational","learning-origin-commit:"+event,{})
        typed_ref="typed-method-acquisition:"+proof["candidate"]
        header,completion=row["capture"],row["completion"]
        def capture_ok(checked,event_id,experience_id):
            return (checked==match and event==event_id and exp==experience_id and current()
                    and corroborate_factual_record(header,completion,match=match,
                       snapshot_sha256=beforepin.database_sha256,typed_use_ref=typed_ref,task_key=task.key))
        if not capture_ok(match,event,exp):
            raise PermissionError("preview_matched_unbound_factual_run")
        coordinates=(ticket.nonce,ticket.request_sha256,ticket.commitment,sha256(evaluator.public_key).hexdigest())
        ledger=Ledger.provision(out/"one-shot.sqlite")
        if not ledger.register(*coordinates) or ledger.claim(*coordinates)!=coordinates:
            raise PermissionError("preview_matched_evaluator_scope_not_available")
        result=await compare_matched_acquisition(before=before,after=after,task=task,public_replay=row["replay"],
            match=match,attempt=attempt,event_id=event,experience_id=exp,
            read_blind=read_blind,checked_capture=capture_ok,
            source_check=bound_source(current,before.transaction),ledger=ledger,coordinates=coordinates)
        if not _result(result) or not capture_ok(match,event,exp):
            raise PermissionError("preview_matched_unpublishable_result")
        record=bind_protected_comparison(before,after,task,match,result,
                    original_install_sha256=row["proof_sha"],after_database_sha256=afterpin.database_sha256,
                    event=event,experience=exp,stop_lease=current)
    if not current():
        raise PermissionError("preview_matched_lease_lost_before_result")
    dest=os.open(out,_DIR)
    try:
        _put(dest,_RESULT,canonical(record).encode(),uid=uid,gid=os.getegid())
    finally:
        os.close(dest)
