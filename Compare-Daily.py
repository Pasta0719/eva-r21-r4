"""Run controlled preflight then observed Daily trials in new private directories."""
import argparse,asyncio,json,shutil,sys,tempfile,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"work/EVA"))
from eva.app import EVA
from eva.daily import Daily,profile
from eva.intelligence import daily_models as dm
from eva.memory import Store
from eva.observation_feed import attach,detach
from eva.evolution import dependencies
from eva.cognition.daily_training_nomination import KIND
from eva.cognition.independent_material import REQUEST
from eva.kernel import digest
from eva.intelligence.backends import InferenceRequest
import psutil

def snapshot(s):
    g=s.genome()
    values={k:s.db.execute("SELECT count(*) FROM "+k).fetchone()[0] for k in
            ("episodes","interests","inquiry_threads","experience_access","learning_results","improvement_methods","experiments")}
    skills=g["inherited_skill_ids"]
    values.update(identity=s.identity()["id"],generation=g["generation"],skills=len(skills),
        dependency_edges=sum(len(dependencies((s.get("skills",k,{}).get("executable_representation") or {}).get("ast",{}))) for k in skills),
        nominations=len(s.rows("operational",-1,kind=KIND)),
        waiting=len(s.rows("operational",-1,kind=REQUEST,status="pending_independent_material")),
        sessions=len(s.rows("operational",-1,kind="cognition_session")),
        transfers=s.db.execute("SELECT count(*) FROM operational WHERE id LIKE 'daily-transfer-use:%'").fetchone()[0])
    return values

async def arm(out,seed,cfg,trial,mode,seconds,cap):
    path=out/f"{trial}-{mode}"
    shutil.copytree(seed,path)
    dm.CONFIG=out/"selection.json"
    dm.CONFIG.write_text(json.dumps({**cfg,"mode":mode}),encoding="utf8")
    counters={"calls":0,"decoded":0,"lost":0,"prompt":0,"completion":0,"unknown_usage":0,"switches":0}
    last=None
    started=time.monotonic()
    before=None
    log=out/"attempts.jsonl"
    for half in range(2):
        app=EVA(path/"eva.db",path/"experiments",daily=Daily(path))
        feed=attach(app.store.path)
        seq=0
        try:
            if before is None:
                before=snapshot(app.store)
            elif snapshot(app.store)["identity"]!=before["identity"]:
                raise RuntimeError("identity changed")
            await app.start()
            deadline=started+seconds*(half+1)/2
            while time.monotonic()<deadline:
                await asyncio.sleep(min(.25,deadline-time.monotonic()))
                events,seq,lost=feed.read(seq)
                counters["lost"]+=lost
                for _,_,kind,data in events:
                    if kind!="inference_finished":continue
                    model=data.get("model")
                    counters["calls"]+=1
                    counters["decoded"]+=int(data.get("status")=="decoded")
                    if model and last and model!=last:counters["switches"]+=1
                    last=model or last
                    if not all(type(data.get(k)) is int for k in ("prompt_tokens","completion_tokens")):
                        counters["unknown_usage"]+=1
                    for k in ("prompt","completion"):
                        counters[k]+=data.get(k+"_tokens") or 0
                    with log.open("a",encoding="utf8") as f:
                        print(json.dumps(dict(trial=trial,mode=mode,half=half,ram=psutil.virtual_memory().used,
                            **{k:data.get(k) for k in ("model","task","status","ms","prompt_tokens","completion_tokens","failure_stage")})),file=f)
                if cap and counters["prompt"]+counters["completion"]>=cap*(half+1)/2:
                    break
            after=snapshot(app.store)
        finally:
            detach(app.store.path,feed)
            await app.close()
    return dict(mode=mode,trial=trial,wall_seconds=time.monotonic()-started,before=before,after=after,
        observed=counters,token_target=cap,complete=bool(counters["decoded"] and not counters["lost"] and
        (not cap or not counters["unknown_usage"] and counters["prompt"]+counters["completion"]>=cap)))

async def compare(args):
    cfg=json.loads((ROOT/"daily-models.json").read_text(encoding="utf-8-sig"))
    out=Path(tempfile.mkdtemp(prefix="comparison-",dir=ROOT))
    print(out,flush=True)
    seed=out/"seed";seed.mkdir();profile(seed)
    store=Store(seed/"eva.db")
    store.close()
    failed=0
    for trial in range(args.trials):
        order="ABCD"
        offset=trial%4
        for mode in order[offset:]+order[:offset]:
            try:
                record=await arm(out,seed,cfg,trial,mode,args.seconds,args.tokens)
            except Exception as exc:
                record=dict(mode=mode,trial=trial,complete=False,error=type(exc).__name__)
            failed+=int(not record["complete"])
            with (out/"summary.jsonl").open("a",encoding="utf8") as f:
                print(json.dumps(record),file=f)
    print("INCOMPLETE" if failed else "OBSERVED","Daily observation only, no growth certification")
    return int(bool(failed))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trials",type=int,default=3)
    p.add_argument("--seconds",type=int,default=600)
    p.add_argument("--tokens",type=int,default=0)
    args=p.parse_args()
    if args.trials<2 or args.seconds<30 or args.tokens<0:p.error("invalid budgets")
    subprocess.run([sys.executable,"-B",str(ROOT/"Verify-Models.py")],check=True)
    raise SystemExit(asyncio.run(compare(args)))
