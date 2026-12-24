"""Trusted Windows operator. Run from an independent, fixed copy, never learner code."""
import argparse,json,os,re,sqlite3,subprocess,sys,threading,time
from contextlib import closing
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"work/EVA")]
from eva.kernel import canonical,digest
from eva.memory import Store
from eva.cognition.daily_training_nomination import KIND,decode as training
from eva.cognition.independent_material import REQUEST,visible_examples,HELD_REASON,PENDING_REASON,hold_request,formal_protected_task
from eva.cognition.research_origin import source
from eva.cognition.daily_wire_exposure import WireExposure
from eva.learning.daily_profile_lease import stopped_profile,_require_clean,_stamp
from eva.learning.daily_nomination_transfer import export
from eva.learning.daily_protected_receipt import verify,COORDS
from eva.perception.example_manifest import unique
import tempfile

def publish(path,value):
    fd,name=tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd,"wb") as f:
        f.write(canonical(value).encode())
        f.flush()
        os.fsync(f.fileno())
    for retry in range(21):
        try:
            os.replace(name,path)
            break
        except PermissionError:
            if retry==20:raise
            time.sleep(.025)
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

def require(ok):
    if not ok: raise PermissionError("window_refused")

def snapshot(db,wire,owner,issuer,offset):
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True)) as con:
        con.row_factory=sqlite3.Row
        con.execute("pragma trusted_schema=off")
        Store._verify(con)
        s=Store.__new__(Store)
        s.db=con
        require(s.identity()["id"]==owner and s.get("operational","daily-protected-training-profile")==
            {"format":"eva-daily-protected-training-profile/1","training_signer":issuer})
        rows=[]
        for _,r in s.rows("operational",-1,kind=REQUEST,status="pending_independent_material"):
            if r.get("resume_when")!="protected_assessment" or r.get("identity")!=owner:continue
            ident=r["id"]
            session=s.get("operational",r["session"],{})
            if (ident!=digest([r["session"],r["task"],r["sources"],"protected_training/1"])
                or not r["sources"] or not all(source(s,k) for k in r["sources"])
                or session.get("state")!="waiting" or session.get("independent_request")!=ident
                # A held session (wait limit exceeded, or a supply
                # reason recorded) is still a pending request: picking
                # it up is how late material revives it.  Only the
                # waiting reason differs; every binding check is same.
                or session.get("reason") not in (PENDING_REASON,HELD_REASON)):continue
            pending=s.get("operational",KIND+":"+ident,{})
            if pending and pending.get("status")!="pending_evaluation":continue
            # Exclude question, notes and conversation from the operator projection.
            projection={k:r[k] for k in ("id","session","identity","task","sources","required","status","resume_when")}
            rows.append((projection,bool(pending),pending.get("ordinary_training")))
        genome=s.genome()
        parent=genome["genome_id"]
        history=s.get("generation_history",parent,{})
        adoption=None
        if history.get("status")=="adopted" and len(history.get("skills",[]))==1:
            skill=s.get("skills",history["skills"][0],{})
            ref=skill.get("protected_regression_ref")
            if ref:
                for _,record in s.rows("operational",-1,kind=KIND,status="protected_assessment_adopted"):
                    result=record.get("result") or {}
                    if result.get("receipt_sha256")==ref and result.get("skill_id")==skill["id"]:
                        adoption=dict(previous=history["previous"],ref=ref,created_at=genome["created_at"],
                                      strategy=result["strategy"])
                        break
        if not rows:return [],None,parent,adoption
        rows.sort(key=lambda x:x[0]["id"])
        i=offset%len(rows)
        rows=(rows[i:]+rows[:i])[:48]
        w=WireExposure.__new__(WireExposure)
        w.identity=owner
        with closing(sqlite3.connect(wire.as_uri()+"?mode=ro&immutable=1",uri=True)) as wc:
            wc.execute("pragma trusted_schema=off")
            require(wc.execute("select identity from coverage").fetchall()==[(owner,)])
            w.db=wc
            exposure=w.typed_snapshot([r for r,_,_ in rows],visible_examples(s))
        require(exposure is not None)
        return rows,exposure,parent,adoption

def exchange(cmd,packet,live,seconds):
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    timer=threading.Timer(seconds,lambda:proc.kill() if proc.poll() is None else None)
    timer.start()
    try:
        def send(data):
            require(live())
            proc.stdin.write(data+b"\n")
            proc.stdin.flush()
        raw=canonical(packet).encode()
        require(len(raw)<=1000000)
        send(raw)
        while True:
            line=proc.stdout.readline(150000)
            require(line.endswith(b"\n") and live())
            if line==b"lease\n":
                send(b"held")
                continue
            reply=json.loads(line,object_pairs_hook=unique)
            require(proc.wait(timeout=5)==0 and live())
            return reply
    finally:
        timer.cancel()
        if proc.poll() is None:proc.kill()
        proc.wait(timeout=5)
        proc.stdin.close()
        proc.stdout.close()

def _reason_code(exc):
    """Stable reason code for a failure, never material or answers."""
    code=str(exc) if type(exc) in (ValueError,PermissionError) else ""
    return code if re.fullmatch(r"[a-z0-9_:/-]{1,80}",code or "") \
        else type(exc).__name__

def _writeback_supply_reasons(db,notices):
    """Record supply reason codes on the EVA-side request state.

    Runs inside the stopped-profile lease, after every transport has
    finished and the clean stamps were re-verified, so the exposure
    snapshot the station judged is untouched.  Only the reason code
    (and held state) is written -- the task, sources, and session
    binding are verified unchanged first.  Best effort: the signed
    notice file in the training inbox is the durable fallback.
    Returns [(ident, error_code)] for writebacks that failed.
    """
    failures=[]
    if not notices:return failures
    store=Store(db)
    try:
        for row,reason,at in notices:
            ident=row["id"]
            try:
                wants=store.get("operational",REQUEST+":"+ident,{})
                if (wants.get("session")!=row["session"]
                        or wants.get("identity")!=row["identity"]
                        or wants.get("task")!=row["task"]
                        or wants.get("sources")!=row["sources"]
                        or wants.get("status")!=PENDING_REASON):
                    failures.append([ident,"supply_reason_writeback_unbound"])
                    continue
                hold_request(store,wants,reason,
                             rejection={"reason":reason,"at":at})
            except Exception as exc:
                failures.append([ident,"supply_reason_writeback_failed:"
                                 +_reason_code(exc)])
    finally:
        store.close()
    return failures

def process(run,cfg,window,transport):
    db=run/"profile/eva.db"
    wire=db.with_name("evaluation-wire.sqlite")
    deadline=window["until"]
    def active():
        return (time.time()<deadline and not (run/"STOP").exists()
                and json.loads((run/"window.json").read_bytes())==window)
    with stopped_profile(db) as held:
        stamps=(_require_clean(db),_require_clean(wire))
        def live():
            return held() and active() and stamps==(_require_clean(db),_require_clean(wire))
        require(live())
        rows,exposure,parent,adoption=snapshot(db,wire,cfg["owner"],cfg["training_pin"],window["epoch"])
        summary=[]
        if adoption and (not rows or window.get("sync_only")):
            require(live() and deadline-time.time()>6)
            packet=dict(action="sync",owner=cfg["owner"],parent=parent,adoption=adoption,
                        authority=cfg["authority"],operator_sid=cfg["operator_sid"],learner_sid=cfg["learner_sid"],
                        issuer=cfg["training_pin"],verdict=cfg["verdict_pin"])
            answer=transport(packet,live,min(180,deadline-time.time()-2))
            require(live() and answer=={"synced":parent})
            summary.append([parent,"synchronized"])
        if window.get("sync_only"):return summary
        notices=[]
        for row,candidate,trace in sorted(rows,key=lambda x:not x[1]):
            if deadline-time.time()<6:break
            ident=row["id"]
            try:
                raw=export(db,ident,exclusive=live) if candidate else b""
                packet=dict(trace=trace,adoption=adoption,row=row,exposure=exposure,parent=parent,nomination=raw.decode(),
                            authority=cfg["authority"],operator_sid=cfg["operator_sid"],learner_sid=cfg["learner_sid"],
                            issuer=cfg["training_pin"],verdict=cfg["verdict_pin"])
                answer=transport(packet,live,min(180,deadline-time.time()-2))
                require(live())
                if isinstance(answer,dict) and answer.get("pending") is True \
                        and set(answer)<={"pending","reason","notice"}:
                    reason=answer.get("reason","pending")
                    if not (isinstance(reason,str) and re.fullmatch(
                            r"[a-z0-9_:/-]{1,80}",reason)):
                        reason="pending"
                    notice=answer.get("notice")
                    at=None
                    if isinstance(notice,dict) and set(notice)=={"notice","signature"}:
                        body=notice.get("notice") or {}
                        if (body.get("request")==ident
                                and body.get("identity")==row["identity"]
                                and body.get("reason")==reason
                                and body.get("state")=="held"
                                and isinstance(notice.get("signature"),str)
                                and re.fullmatch(r"[0-9a-f]{128}",notice["signature"])):
                            at=body.get("at")
                            dest=run/"training"/(ident+".supply.json")
                            require(dest.parent.resolve()==dest.parent
                                    and not dest.is_symlink())
                            if not dest.exists() or \
                                    json.loads(dest.read_bytes())!=notice:
                                publish(dest,notice)
                    if reason!="pending":
                        notices.append((row,reason,at))
                    summary.append([ident,reason])
                    continue
                if candidate:
                    claim=json.loads(raw)
                    receipt=answer["receipt"].encode()
                    require(set(answer)=={"format","signature","receipt","request"} and answer["request"]==ident)
                    outcome=json.loads(receipt)["outcome"]
                    expected={k:claim[k] if k in claim else outcome[k] for k in COORDS}
                    verify(receipt,bytes.fromhex(answer["signature"]),expected=expected,
                           pinned_public_key=bytes.fromhex(cfg["verdict_pin"]),now=int(time.time()))
                    dest=run/"verdicts"/(ident+".verdict.json")
                else:
                    # The offer schema carries the formal triple; a
                    # legacy free-wording row is bound by that triple,
                    # re-derived here, not by exact proposal wording.
                    decode_row={**row,"task":formal_protected_task(row["task"])[0]}
                    training(canonical(answer).encode(),Ed25519PublicKey.from_public_bytes(
                        bytes.fromhex(cfg["training_pin"])),decode_row,int(time.time()))
                    dest=run/"training"/(ident+".training.json")
                require(live() and dest.parent.resolve()==dest.parent and not dest.is_symlink())
                if dest.exists():require(json.loads(dest.read_bytes())==answer)
                else:publish(dest,answer)
                summary.append([ident,"verdict" if candidate else "training"])
                if candidate:break
            except Exception as exc:
                # Verdict/training application failures keep their
                # reason code in the summary (published to
                # window-result.json), not just the exception type.
                summary.append([ident,_reason_code(exc)])
                if not live():raise
        require(live())
        summary.extend(_writeback_supply_reasons(db,notices))
    return summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("config",type=Path)
    a=p.parse_args()
    cfg=json.loads(a.config.read_text(encoding="utf-8-sig"))
    run=Path(cfg["run"])
    require(run.is_absolute() and run.resolve()==run and re.fullmatch("growth-[0-9a-f]{32}",run.name)
            and all((run/d).resolve()==run/d for d in ("profile","training","verdicts"))
            and re.fullmatch("[A-Za-z0-9][A-Za-z0-9-]{0,63}",cfg["distro"]))
    import win32security as sec,win32api,win32con
    token=sec.OpenProcessToken(win32api.GetCurrentProcess(),win32con.TOKEN_QUERY)
    sid=sec.ConvertSidToStringSid(sec.GetTokenInformation(token,sec.TokenUser)[0])
    require(sid==cfg["operator_sid"] and sid!=cfg["learner_sid"])
    def owned():
        for path in (run,run/"profile",run/"profile/eva.db",run/"profile/evaluation-wire.sqlite"):
            owner=sec.GetFileSecurity(str(path),sec.OWNER_SECURITY_INFORMATION).GetSecurityDescriptorOwner()
            require(sec.ConvertSidToStringSid(owner)==cfg["learner_sid"])
    require(re.fullmatch("[a-z_][a-z0-9_-]{0,30}",cfg["linux_user"]))
    cmd=[str(Path(os.environ["SystemRoot"])/"System32/wsl.exe"),"-d",cfg["distro"],"-u",cfg["linux_user"],"--cd","/","--exec",
        "/opt/eva-venv/bin/python","-I","-B","/opt/eva/evaluator/station.py"]
    last=None
    while True:
        try:
            file=run/"window.json"
            if not file.exists():time.sleep(1);continue
            _stamp(file)
            require(file.stat().st_size<512)
            window=json.loads(file.read_bytes())
            if (window["token"]!=last and re.fullmatch("[0-9a-f]{32}",window["token"])
                    and time.time()<window["until"]<=time.time()+3600):
                owned()
                summary=process(run,cfg,window,lambda *args:exchange(cmd,*args))
                last=window["token"]
                print(json.dumps(summary),flush=True)
                publish(run/"window-result.json",dict(token=last,results=summary))
        except Exception as e:print(type(e).__name__,flush=True)
        time.sleep(1)

if __name__=="__main__":main()
