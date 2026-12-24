"""One private WSL request, pinned scope, durable single-use admission and separate worker."""
import json,os,sys,time,sqlite3,subprocess,socket,secrets,tempfile,stat
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from contextlib import closing
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/"work/EVA"),str(BASE/"work/operator"),str(BASE/"evaluator")]
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey,Ed25519PublicKey
from eva.kernel import canonical,digest
from eva.perception.example_manifest import unique
from eva.cognition.daily_wire_exposure import FORMAT as WIRE
from eva.learning.daily_nomination_transfer import decode,match_approved,COORDS
from eva.learning.daily_protected_adoption import Nomination
from eva.evolution import Evolution
from eva.memory import Store
from daily_material_author import HEX,exact
from daily_evaluation_supply import bounded_json,reviewed_material
from daily_training_supply import supply,screened,propose,formal_triple
from daily_assessment_reservation import FORMAT,DOMAIN
from daily_protected_assessment import AssessmentBinding,retention_commitment
from daily_retention_vault import Vault,_guard
from bound_task import bound_task

HOME=Path("/var/lib/eva-station")
ANCHOR=Path("/etc/eva-station/authority.pub")
AUTH=b"eva:standing-independent-review/1\0"

def check(ok):
    if not ok:raise PermissionError("station_refused")

def encode(obj):return canonical(obj).encode()

def private(root):
    st=root.lstat()
    check(root.is_absolute() and root.resolve()==root and stat.S_ISDIR(st.st_mode)
          and os.getuid()==os.geteuid()==st.st_uid!=0 and not st.st_mode&0o077)

def secret(root,name):
    path=root/(name+".bin")
    _guard(path)
    return Ed25519PrivateKey.from_private_bytes(path.read_bytes())

def authority(root):
    envelope,_=bounded_json(root/"grant.json",32000)
    g=envelope["scope"]
    key=ANCHOR.read_bytes()
    check(key==(root/"authority.pub").read_bytes())
    Ed25519PublicKey.from_public_bytes(key).verify(bytes.fromhex(envelope["signature"]),AUTH+encode(g))
    pins=[bytes.fromhex(g[k]) for k in ("review","issuer","verdict")]
    check(len(set(pins+[key]))==4 and all(len(k)==32 for k in pins)
          and g["format"]=="eva-standing-review/1" and g["independent_nonexposure"] is True
          and g["allow_review_and_reservation"] is True and g["issued"]<=int(time.time())<g["expires"]
          and type(g["learner_uid"]) is int and g["learner_uid"]>0 and g["learner_uid"]!=os.getuid()
          and 1<=len(g["policies"])<=128 and HEX.fullmatch(g["parent"]))
    return g

def approved(root,g,row,exposure,tmp):
    # Each template and each separate record must already be pinned by the independent authority.
    # Dynamic capture requires explicit delegation; never replace a static inventory pin.
    # Uniqueness is per semantic kind (reference): several pinned policies may
    # authorize the same meaning, and the first one wins; two different
    # meanings matching one request remain ambiguous and are refused.
    results=[]
    seen_references=set()
    records=root/"records"
    private(records)
    # Bind by the formal triple re-derived independent-side from the
    # original wording, not by the proposal's exact wording/types: a
    # paraphrase, authored spec, or general/research task whose kind
    # re-derives is the same kind the material serves.  Policy
    # authorization (paraphrase/spec/research/general standing scope)
    # is still checked by matching_reference on the derivation row,
    # whose criterion is the re-derived reference and whose original
    # wording is preserved for that re-derivation.
    formal=formal_triple(row)
    if formal is None:raise ValueError("no_unique_authorized_method")
    triple,reference_id=formal
    task=row["task"]
    original=task.get("criterion_original") or task.get("criterion")
    derivation={**row,"task":{**task,"criterion":reference_id,
        "input_type":triple[1],"output_type":triple[2],
        **({"criterion_original":original}
           if original and original!=reference_id else {})}}
    if "criterion_original" not in derivation["task"]:
        derivation["task"].pop("criterion_original",None)
    for ref in g["policies"]:
        policy,pin=exact(records,ref)
        generated=policy["format"]=="eva-generated-domain/1"
        if generated:
            from daily_evaluation_supply import generate_domain,matching_reference
            reference=matching_reference(policy,derivation)
            if reference is None or reference in seen_references:continue
            policy=generate_domain(policy,derivation,records,tmp)
            if policy is None:continue
        if policy["dataset"]!=task["dataset"] or (
                policy["criterion"],policy["input_type"],
                policy["output_type"])!=triple:continue
        if sorted(set(policy["research_sources"]))!=row["sources"]:continue
        if policy.get("reference") is not None and policy["reference"] in seen_references:continue
        if results:raise ValueError("no_unique_authorized_method")
        path=records/ref["file"]
        if policy["exposure_inventory"]=="stopped-wire/1":
            check(g.get("allow_stopped_capture") is True)
            frozen=tmp/"capture.json"
            frozen.write_bytes(encode(exposure))
            policy["exposure_inventory"]={"file":frozen.name,"kind":WIRE,"sha256":sha256(frozen.read_bytes()).hexdigest()}
            # Capture is not a source of labels. Preserve the original bytes and digest for every split.
            for record in (() if generated else policy["records"].values()):
                exact(records,record)
                dest=tmp/record["file"]
                check(not dest.exists())
                dest.write_bytes((records/record["file"]).read_bytes())
            path=tmp/"resolved.json"
            check(not path.exists())
            path.write_bytes(encode(policy))
            pin=sha256(path.read_bytes()).hexdigest()
            item,receipt=propose(row,tmp,path,pin)
        else:
            item,receipt=propose(row,records,path,pin)
        if generated and "comparison" in policy["records"]:
            from daily_material_author import reference,exposed
            from eva.learning import input_signature
            values,_=exact(tmp,policy["records"]["comparison"])
            blind=[]
            for v in values["inputs"]:
                check(not exposed(v,set(exposure["literal_fields"]),exposure)
                      and digest(input_signature(v)) not in exposure["seen"])
                blind.append([v,reference(v,policy["reference"])])
            receipt["comparison"]=blind
        results.append((item,receipt,ref["sha256"]))
        if policy.get("reference") is not None:seen_references.add(policy["reference"])
    if len(results)!=1:raise ValueError("no_unique_authorized_method")
    return results[0]

def worker(root,folder,phase):
    from daily_assessment_channel import relay
    from launch_ready import _channels
    parent,child=_channels()
    with parent,child:
        cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),"worker",str(child.fileno()),str(root),str(folder)]
        with subprocess.Popen(cmd,pass_fds=(child.fileno(),),cwd=root,stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as proc:
            child.close()
            try:
                pidfd=os.pidfd_open(proc.pid)
                try:
                    result=relay(parent,phase,role=(proc.pid,os.getuid(),os.getgid()),
                                 pidfd=pidfd,until=time.monotonic()+140)
                    check(proc.wait(timeout=8)==0 and phase.live())
                    return json.loads(result)
                finally:os.close(pidfd)
            finally:
                if proc.poll() is None:proc.kill()

def handle(root,packet,live):
    private(root)
    g=authority(root)
    check(packet["authority"]==ANCHOR.read_bytes().hex()
          and packet["operator_sid"]==g["operator_sid"] and packet["learner_sid"]==g["learner_sid"]
          and g["operator_sid"]!=g["learner_sid"] and g["evaluator_uid"]==os.getuid()
          and packet["issuer"]==g["issuer"] and packet["verdict"]==g["verdict"])
    if packet.get("action")=="sync":
        from lineage import synchronize
        check(packet["owner"]==g["owner"] and HEX.fullmatch(packet["parent"]) and live())
        with closing(sqlite3.connect((root/"ledger.sqlite").as_uri()+"?mode=ro",uri=True)) as ledger:
            synchronize(root,g,packet,ledger,lambda:live() and authority(root)==g)
        check(live())
        return {"synced":packet["parent"]}
    row=packet["row"]
    ident=row["id"]
    exposure=packet["exposure"]
    check(live() and HEX.fullmatch(ident) and row["identity"]==g["owner"] and HEX.fullmatch(packet["parent"])
          and row["required"]==["training"] and row["resume_when"]=="protected_assessment"
          and row["status"]=="pending_independent_material"
          and ident==digest([row["session"],row["task"],row["sources"],"protected_training/1"]))
    reviewer=secret(root,"review")
    issuer=secret(root,"issuer")
    for name,key in (("review",reviewer),("issuer",issuer)):
        check(key.public_key().public_bytes_raw().hex()==g[name])
    def current():
        return live() and authority(root)==g
    with tempfile.TemporaryDirectory(dir=root) as scratch,closing(sqlite3.connect(root/"ledger.sqlite")) as ledger:
        tmp=Path(scratch)
        review=root/"reviews"
        private(review)
        from lineage import synchronize
        synchronize(root,g,packet,ledger,current)
        item,receipt,policy=approved(root,g,row,exposure,tmp)
        if not screened(row,exposure,(None,item,item["material"]["training"]["schema"],None)):
            raise ValueError("screening_failed")
        ledger.executescript("""
        CREATE TABLE IF NOT EXISTS contrasts(ref TEXT PRIMARY KEY,assignment TEXT,report TEXT);
        CREATE TABLE IF NOT EXISTS proof(id TEXT PRIMARY KEY,ref TEXT UNIQUE,nomination BLOB);
        CREATE TABLE IF NOT EXISTS returns(id TEXT PRIMARY KEY,scope TEXT,wire BLOB);
        CREATE TABLE IF NOT EXISTS reservation(id TEXT PRIMARY KEY,material TEXT UNIQUE,trial TEXT UNIQUE,
            approval BLOB,signature BLOB,grant_hash TEXT,exposure_hash TEXT);
        CREATE TABLE IF NOT EXISTS admission(id TEXT PRIMARY KEY,scope TEXT,policy TEXT,owner TEXT,receipt TEXT,
            grant_hash TEXT,exposure_hash TEXT);
        """)
        scope=(digest(row),policy,g["owner"])
        prior=ledger.execute("select scope,policy,owner from admission where id=?",(ident,)).fetchone()
        review_file=review/(ident+".review.json")
        if not packet["nomination"]:
            if not prior:
                check(not review_file.exists() and current())
                approval=dict(format="eva-daily-reviewed-material/1",request=ident,identity=row["identity"],
                              candidate_sha256=receipt["candidate_sha256"],decision="approve_independent_material")
                with ledger:
                    ledger.execute("insert into admission values(?,?,?,?,?,?,?)",
                        (ident,*scope,canonical(receipt),digest(g),digest(exposure)))
                    if "comparison" in receipt:
                        from eva.learning import input_signature
                        ledger.execute("CREATE TABLE IF NOT EXISTS used_input(hash TEXT PRIMARY KEY)")
                        ledger.executemany("INSERT INTO used_input VALUES(?)",
                            [(digest(input_signature(v)),) for v,_ in receipt["comparison"]])
                    with review_file.open("xb") as f:
                        f.write(encode(dict(draft=item,approval=approval,signature=reviewer.sign(encode(approval)).hex())))
            elif prior!=scope:raise ValueError("review_or_exposure_changed")
            reviewed=reviewed_material(review,reviewer.public_key(),row)
            if not (reviewed and reviewed[0]==digest(item)):raise ValueError("review_or_exposure_changed")
            check(current())
            requests=tmp/"requests.json"
            requests.write_bytes(encode(dict(format="eva-evaluation-requests/1",requests=[row])))
            (tmp/"evaluation-exposure.json").write_bytes(encode(exposure))
            inbox=tmp/"inbox"
            inbox.mkdir()
            result=supply(requests,review,inbox,ledger,issuer,reviewer.public_key())
            if result.get(ident)!="delivered":
                _code=result.get(ident)
                raise ValueError(_code if isinstance(_code,str) and _code.replace("_","").isalnum() else "insufficient_evidence")
            check(current())
            return json.loads((inbox/(ident+".training.json")).read_bytes())

        if prior!=scope:raise ValueError("unknown_delivery")
        check(current())
        raw=packet["nomination"].encode()
        claim=decode(raw)
        if not (claim["request"]==ident and claim["parent"]==packet["parent"] and claim["owner"]==g["owner"]):
            raise ValueError("training_binding_changed")
        reviewed=reviewed_material(review,reviewer.public_key(),row)
        if not (reviewed and reviewed[0]==digest(item)):raise ValueError("review_or_exposure_changed")
        recorded=json.loads(ledger.execute("SELECT receipt FROM admission WHERE id=?",(ident,)).fetchone()[0])
        check(recorded.get("comparison")==receipt.get("comparison"))
        task=bound_task(row,Nomination(**claim["nomination"]),review,reviewer.public_key(),
                        issuer.public_key(),ledger,exposure)
        state=root/"state"
        private(state)
        _guard(state/"judge.sqlite")
        vault=Vault(root/"vault")
        baseline=g["baseline"]
        with closing(Store(state/"judge.sqlite")) as store:
            evolution=Evolution(store,state/"scratch")
            genome=store.genome()
            skills=evolution.inherited()
            check(store.genome_pointer_epoch(g["owner"],packet["parent"])==claim["epoch"])
            if baseline is not None:check(baseline in skills.values())
            binding=AssessmentBinding(trial=secrets.token_hex(32),baseline=digest(baseline) if baseline is not None else None,
                retention=retention_commitment(store,genome,vault),**{k:claim[k] for k in COORDS})
            match_approved(raw,binding,task,skills)
        retry_scope=digest([scope,digest(g),sha256(raw).hexdigest(),digest(vars(task)),binding.retention])
        saved=ledger.execute("select scope,wire from returns where id=?",(ident,)).fetchone()
        if saved:
            from eva.learning.daily_protected_receipt import verify,COORDS as ALL
            check(saved[0]==retry_scope and current())
            record=ledger.execute("select trial from reservation where id=?",(ident,)).fetchone()
            cached=json.loads(saved[1],object_pairs_hook=unique)
            check(cached["request"]==ident and record)
            expect={k:getattr(binding,k) for k in ALL}
            expect["trial"]=record[0]
            verify(cached["receipt"].encode(),bytes.fromhex(cached["signature"]),expected=expect,
                   pinned_public_key=bytes.fromhex(g["verdict"]),now=int(time.time()))
            check(current())
            return cached
        now=int(time.time())
        expiry=min(now+300,g["expires"],json.loads(ledger.execute("select body from delivery where id=?",(ident,)).fetchone()[0])["offer"]["expires"])
        check(expiry>now and current())
        signed=encode(dict(format=FORMAT,request=ident,binding=asdict(binding),nomination_sha256=sha256(raw).hexdigest(),
                           material_sha256=digest(vars(task)),issued=now,expires=expiry))
        signature=reviewer.sign(DOMAIN+signed)
        # Commit before launching. Never re-score an interrupted or rejected trial.
        with ledger:
            ledger.execute("insert into reservation values(?,?,?,?,?,?,?)",
                           (ident,digest(item),binding.trial,signed,signature,digest(g),digest(exposure)))
        assignment=dict(binding=asdict(binding),task=asdict(task),baseline=baseline,learner_uid=g["learner_uid"])
        for name,data in {"assignment.json":encode(assignment),"nomination.json":raw,"approval.json":signed,
                         "approval.bin":signature,"reviewer-public.bin":bytes.fromhex(g["review"]),
                         "verdict-public.bin":bytes.fromhex(g["verdict"])}.items():
            with (tmp/name).open("xb") as f:f.write(data)
        _guard(root/"verdict.bin")
        (tmp/"signer.bin").symlink_to(root/"verdict.bin")
        from daily_assessment_channel import Phase
        from eva.learning.daily_protected_receipt import COORDS as ALL
        phase=Phase(ident,{k:getattr(binding,k) for k in ALL},bytes.fromhex(g["verdict"]),
                    lambda:current() and time.time()<expiry,lambda:int(time.time()))
        reply=worker(root,tmp,phase)
        with ledger:
            ledger.execute("insert into returns values(?,?,?)",(ident,retry_scope,encode(reply)))
            if json.loads(reply["receipt"])["outcome"]["decision"]=="passed":
                ref=sha256(reply["receipt"].encode()+bytes.fromhex(reply["signature"])).hexdigest()
                ledger.execute("insert into proof values(?,?,?)",(ident,ref,raw))
                if "comparison" in receipt:
                    measurement=dict(task=asdict(task),blind=receipt["comparison"],trace=packet["trace"],
                                     inherited=skills,program=claim["nomination"]["program"])
                    ledger.execute("insert into contrasts values(?,?,NULL)",(ref,canonical(measurement)))
        check(current())
        return reply

# Supply-side reason codes that may cross back to the learner.  Only
# the code crosses: no material, inputs, or answers.  Anything else
# (authority/identity/binding failures) stays a bare pending, so a
# refusal oracle cannot be used to probe the protected side.
SUPPLY_REASON_CODES={"no_unique_authorized_method","input_overlap_or_exposure",
    "bank_separation","method_input_type","unknown_delivery",
    "training_binding_changed","review_or_exposure_changed",
    "input_generation_exhausted","screening_failed",
    "insufficient_evidence","review_required","invalid_request",
    "reserved_or_changed","destination_conflict",
    "expired_requires_new_review_and_request",
    "criterion_triple_outside_approved_references",
    "request_outside_approved_scope","unsupported_reference",
    "training_offer_wrong_task","training_offer_unbound",
    "training_offer_invalid"}

def _signed_supply_notice(root,packet,reason):
    """Issuer-signed held notice for one request, or None."""
    try:
        row=packet["row"]
        if not HEX.fullmatch(row["id"]) or not isinstance(row["identity"],str) \
                or not 1<=len(row["identity"])<=128:
            return None
        g=authority(root)
        if packet.get("issuer")!=g["issuer"] or row["identity"]!=g["owner"]:
            return None
        issuer=secret(root,"issuer")
        if issuer.public_key().public_bytes_raw().hex()!=g["issuer"]:
            return None
        notice={"format":"eva-independent-supply-notice/1",
                "request":row["id"],"identity":row["identity"],
                "state":"held","reason":reason,
                "at":time.strftime("%Y-%m-%dT%H:%M:%S+00:00",time.gmtime())}
        return {"notice":notice,
                "signature":issuer.sign(encode(notice)).hex()}
    except Exception:
        return None

def main(root):
    os.umask(0o077)
    if len(sys.argv)>1:
        check(sys.argv[1]=="worker" and len(sys.argv)==5)
        from daily_assessment_entry import run
        root=Path(sys.argv[3])
        folder=Path(sys.argv[4])
        private(root)
        private(folder)
        check(folder.parent==root)
        with socket.socket(fileno=int(sys.argv[2])) as sock:run(sock,folder,root/"state",root/"vault")
        return
    import fcntl
    private(root)
    with (root/"station.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def lease():
            print("lease",flush=True)
            return sys.stdin.buffer.readline(16)==b"held\n"
        result={"pending":True}
        packet=None
        line=b""
        try:
            line=sys.stdin.buffer.readline(1000002)
            check(line.endswith(b"\n"))
            packet=json.loads(line,object_pairs_hook=unique)
            result=handle(root,packet,lease)
            stage="returned"
        except Exception as err:
            import traceback
            frame=traceback.extract_tb(err.__traceback__)[-1]
            stage=type(err).__name__+"@"+Path(frame.filename).name+"#"+str(frame.lineno)
            if type(err)==ValueError and str(err) in SUPPLY_REASON_CODES:
                stage=str(err)
                result={"pending":True,"reason":stage}
                notice=_signed_supply_notice(root,packet,stage) \
                    if isinstance(packet,dict) else None
                if notice is not None:result["notice"]=notice
        with (root/"events.jsonl").open("a") as log:
            print(canonical(dict(time=int(time.time()),stage=stage,packet_sha256=sha256(line).hexdigest())),file=log)
        sys.stdout.buffer.write(encode(result)+b"\n")
        sys.stdout.buffer.flush()
if __name__=="__main__":
    # The relay authenticates the pinned deployment before spawning its private worker.
    # Worker admission and exact assignment are then checked by daily_assessment_entry.
    for path in (() if sys.argv[1:2]==["worker"] else (ANCHOR,ANCHOR.parent,BASE,Path(__file__).resolve())):
        st=path.lstat()
        check(path.resolve()==path and st.st_uid==0 and not st.st_mode&0o022)
    main(HOME)
