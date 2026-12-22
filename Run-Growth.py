"""Local unattended Daily supervisor. Only public verification pins enter this process."""
import argparse,hashlib,json,os,re,sqlite3,subprocess,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parent
APP=ROOT/"work/EVA"

def write(path,data):
    tmp=path.with_name(uuid.uuid4().hex+".partial")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf8")
    for retry in range(21):
        try:
            os.replace(tmp,path)
            break
        except PermissionError:
            if retry==20:raise
            time.sleep(.025)

def read(path,default=None):
    try:return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError,ValueError):return default

def event(path,kind,**data):
    with (path/"events.jsonl").open("a",encoding="utf8") as f:
        print(json.dumps(dict(time=time.time(),kind=kind,**data),ensure_ascii=False),file=f,flush=True)
        os.fsync(f.fileno())

def collect(run,epoch):
    db=run/"profile/eva.db"
    with sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        state={t:conn.execute("SELECT count(*) FROM "+t).fetchone()[0] for t in
           ("episodes","inquiry_threads","interests","experience_access","skills","learning_results",
            "improvement_methods","experiments","generation_history")}
        for uid,body in conn.execute("""SELECT id,body FROM operational WHERE
             json_extract(body,'$.kind') IN ('daily-protected-nomination','daily-evaluation-request')
             OR id LIKE 'daily-transfer-use:%' OR id LIKE 'inference_budget:%'
             OR json_extract(body,'$.kind')='cognition_session'"""):
            row=json.loads(body)
            keep={k:row[k] for k in ("state","status","stage","generation","failures","attempts",
                "candidate","session","model","prompt_tokens","completion_tokens","ms","retry_index",
                "failure_stage","finish_reason","resume_when") if k in row}
            if isinstance(row.get("result"),dict):
                keep["result"]={k:v for k,v in row["result"].items() if k in ("status","generation",
                    "skill_id","strategy","attempts","holdout_passed","prior_capabilities_preserved","receipt_sha256")}
            if isinstance(row.get("reason"),str) and re.fullmatch("[a-z_]{1,80}",row["reason"]):
                keep["reason"]=row["reason"]
            event(run,"checkpoint",epoch=epoch,record=uid,metrics=keep)
        for key,body in conn.execute("SELECT id,body FROM skills"):
            row=json.loads(body)
            todo=[row.get("executable_representation",{})];edges=set()
            while todo:
                x=todo.pop()
                if isinstance(x,dict):
                    if x.get("op")=="call" and isinstance(x.get("skill"),str):edges.add(x["skill"])
                    todo.extend(x.values())
                elif isinstance(x,list):todo.extend(x)
            event(run,"skill",epoch=epoch,skill=key,dependencies=sorted(edges))
    event(run,"growth",epoch=epoch,metrics=state)
    return state

def cycle(run,config,epoch):
    profile=run/"profile"
    cmd=[sys.executable,"-B","-X","utf8","-m","eva","--daily","--data-dir",str(profile),
         "--experiment-dir",str(profile/"experiments"),"--protected-training-inbox",str(run/"training"),
         "--evaluation-signer",config["training_pin"],"--protected-verdict-inbox",str(run/"verdicts"),
         "--protected-verdict-signer",config["verdict_pin"]]
    if config.get("public_research") is True:
        providers=config.get("public_providers",["Crossref"])
        if not isinstance(providers,list) or not providers or not set(providers)<={"Crossref","Wikipedia","arXiv"}:
            raise ValueError("invalid public provider selection")
        cmd+=["--public-research"]
        for provider in dict.fromkeys(providers):cmd+=["--public-provider",provider]
    start=time.monotonic()
    with (run/"process.log").open("ab") as f:
        child=subprocess.Popen(cmd,cwd=APP,stdout=f,stderr=subprocess.STDOUT,
            env={k:v for k,v in os.environ.items() if not k.upper().startswith("EVA_")})
        event(run,"started",epoch=epoch,pid=child.pid)
        stop=None;instance=None;last=-60
        while child.poll() is None:
            state=read(profile/"daily-status.json",{})
            elapsed=time.monotonic()-start
            if state.get("pid")==child.pid and state.get("stage")=="running":
                instance=state.get("instance")
                if elapsed-last>=60:
                    event(run,"heartbeat",epoch=epoch,seconds=int(elapsed),generation=state.get("generation"),
                          skills=state.get("skills"),backends=state.get("backends"))
                    last=elapsed
            if instance and not stop and (elapsed>=config["seconds"] or (run/"STOP").exists()):
                write(profile/"daily-stop.json",{"instance":instance})
                stop=time.monotonic()
            if (not instance and elapsed>300) or (stop and time.monotonic()-stop>360):
                raise RuntimeError("process_not_confirmed_stopped_check_status_before_restart")
            time.sleep(1)
        final=read(profile/"daily-status.json",{})
        if (child.returncode!=0 or not instance or final.get("instance")!=instance or final.get("stage")!="stopped"):
            raise RuntimeError("daily_exit_or_stop_not_verified")
        event(run,"stopped",epoch=epoch,code=child.returncode)
    return collect(run,epoch)

def assessment_window(run,config,epoch):
    seconds=config["assessment_wait"]
    deadline=time.monotonic()+seconds
    enabled=config.get("independent_station") is True
    window=dict(token=uuid.uuid4().hex,epoch=epoch,until=time.time()+seconds)
    if enabled and epoch+1==config.get("cycles"):window["sync_only"]=True
    event(run,"assessment_window",epoch=epoch,external=enabled)
    if enabled:write(run/"window.json",window)
    try:
        while time.monotonic()<deadline and not (run/"STOP").exists():
            reply=read(run/"window-result.json",{}) if enabled else {}
            if isinstance(reply,dict) and reply.get("token")==window["token"]:
                event(run,"assessment_exchange",epoch=epoch,results=reply.get("results",[]))
                return
            time.sleep(1)
        if enabled:event(run,"assessment_unconfirmed",epoch=epoch)
        if window.get("sync_only") and not (run/"STOP").exists():
            raise RuntimeError("final_sync_unconfirmed_resume_required")
    finally:
        if enabled:write(run/"window.json",dict(token=window["token"],until=0,epoch=epoch))

def install_initial(run,config):
    from io import BytesIO
    from zipfile import ZipFile
    profile=run/"profile"
    if any(profile.iterdir()):raise PermissionError("initial profile must be empty")
    archive=(ROOT/"initial.zip").read_bytes()
    if hashlib.sha256(archive).hexdigest()!=config["initial_sha256"]:
        raise PermissionError("initial seed mismatch")
    with ZipFile(BytesIO(archive)) as z:
        if sorted(z.namelist())!=["daily-profile.json","eva.db","evaluation-wire.sqlite"]:
            raise PermissionError("unexpected initial content")
        for name in z.namelist():
            with (profile/name).open("xb") as f:f.write(z.read(name))
    with sqlite3.connect((profile/"eva.db").as_uri()+"?mode=ro&immutable=1",uri=True) as db:
        if db.execute("select id,current_genome from identity").fetchall()!=[(config["owner"],config["parent"])]:
            raise PermissionError("wrong initial identity")
        marker=db.execute("select body from operational where id='daily-protected-training-profile'").fetchone()
        if not marker or json.loads(marker[0])["training_signer"]!=config["training_pin"]:
            raise PermissionError("wrong initial training key")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--resume")
    p.add_argument("--prepare",action="store_true")
    args=p.parse_args()
    config=read(ROOT/"local-run.json",{})
    pins=[config.get(k,"") for k in ("training_pin","verdict_pin")]
    if len(set(pins))!=2 or not all(re.fullmatch("[0-9a-f]{64}",v) for v in pins):
        p.error("two distinct enrolled public pins required")
    for k in ("seconds","cycles","assessment_wait"):
        if type(config.get(k))!=int or not 1<=config[k]<=2592000:p.error("invalid "+k)
    if config.get("independent_station") is True and (not 15<=config["assessment_wait"]<=3600
            or config["seconds"]+2*config["assessment_wait"]>=3500):
        p.error("keep both windows and a training cycle inside the signed offer lifetime")
    routing=read(ROOT/"daily-models.json",{})
    if config.get("lamq35") is True:
        if (ROOT/"daily-models.json").exists():p.error("use a dedicated fresh single-model installation")
        import http.client
        conn=http.client.HTTPConnection("127.0.0.1",8000,timeout=8)
        try:
            conn.request("GET","/v1/models")
            response=conn.getresponse()
            if response.status!=200 or "qwen4-35b-a3b" not in {m["id"] for m in json.loads(response.read(131072))["data"]}:
                p.error("expected local qwen4-35b-a3b")
            routing={"server":"127.0.0.1:8000","model":"qwen4-35b-a3b"}
        finally:conn.close()
    elif routing.get("mode") not in ("A","B","C","D"):p.error("select A/B/C/D first")
    fingerprint=hashlib.sha256(json.dumps([config,routing],sort_keys=True).encode()).hexdigest()
    if config.get("independent_station") is True and not args.resume and not args.prepare:
        p.error("initialize once with --prepare and use --resume")
    if args.resume and args.prepare:p.error("prepare requires a new run")
    if args.resume:
        if not re.fullmatch("growth-[a-f0-9]{32}",args.resume):p.error("use the run directory name only")
        run=ROOT/args.resume
        state=read(run/"progress.json",{})
        if state.get("config")!=fingerprint or run.resolve()!=run:p.error("unknown run or configuration mismatch")
    else:
        run=ROOT/("growth-"+uuid.uuid4().hex);run.mkdir()
        for name in ("profile","training","verdicts"):(run/name).mkdir()
        state={"config":fingerprint,"completed":0}
        write(run/"progress.json",state)
    print(run,flush=True)
    if args.prepare:
        if config.get("independent_station") is True:
            key=config["initial_sha256"]
            if not re.fullmatch("[0-9a-f]{64}",key):p.error("invalid seed digest")
            with (ROOT/("assigned-"+key+".txt")).open("x") as assigned:assigned.write(run.name)
            install_initial(run,config)
        return
    if config.get("independent_station") is True:
        if (ROOT/("assigned-"+config["initial_sha256"]+".txt")).read_text()!=run.name:
            p.error("unassigned directory")
        if config["cycles"]<3 or not (run/"profile/eva.db").is_file():
            p.error("use --prepare, enroll new seed, then --resume with at least three cycles")
    if any((run/n).resolve()!=run/n for n in ("profile","training","verdicts")):p.error("unexpected linked directory")
    from PySide6.QtCore import QLockFile
    lock=QLockFile(str(run/"supervisor.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):p.error("run already supervised")
    try:
        state=read(run/"progress.json")
        if state.get("window_pending") and not (run/"STOP").exists():
            assessment_window(run,config,state["completed"]-1)
            if (run/"STOP").exists():
                event(run,"paused",cycles=state["completed"])
                return
            state.pop("window_pending")
            write(run/"progress.json",state)
        for i in range(state["completed"],config["cycles"]):
            if (run/"STOP").exists():break
            if read(run/"profile/daily-status.json",{}).get("stage")=="running":
                raise RuntimeError("existing_running_marker_requires_inspection")
            if config.get("independent_station") is True:
                guard=QLockFile(str(run/"profile/eva.lock"))
                guard.setStaleLockTime(0)
                if not guard.tryLock(10000):raise RuntimeError("assessment_lease_not_released")
                guard.unlock()
            metrics=cycle(run,config,i)
            state.update(completed=i+1,last=metrics)
            if config.get("independent_station") is True:
                state["window_pending"]=True
            write(run/"progress.json",state)
            if i+1<config["cycles"] or state.get("window_pending"):
                assessment_window(run,config,i)
                if not (run/"STOP").exists():
                    state.pop("window_pending",None)
                    write(run/"progress.json",state)
            if i+1==config["cycles"] and config.get("independent_station") is True:
                event(run,"final_observation",epoch=i,unassessed_new_requests_possible=True)
        event(run,"paused" if (run/"STOP").exists() else "finished",cycles=state["completed"])
    except BaseException as exc:
        event(run,"interrupted",error=type(exc).__name__,reason=str(exc) if type(exc)==RuntimeError else None)
        raise
    finally:lock.unlock()
if __name__=="__main__":main()
