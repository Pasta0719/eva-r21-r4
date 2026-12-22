"""Local controlled inference only. Never opens an existing Daily profile."""
import asyncio, json, os, shutil, sys, time, tempfile, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"work/EVA"))
from eva.app import EVA
from eva.daily import Daily, profile
from eva.intelligence import daily_models as dm
from eva.intelligence.backends import InferenceRequest
import psutil

def memory():
    result={"system_used_bytes":psutil.virtual_memory().used}
    try:
        result["gpu_used_MiB"]=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],timeout=4).splitlines()[0])
    except (OSError,ValueError,subprocess.SubprocessError,IndexError):
        pass
    return result

async def main():
    config=json.loads((ROOT/"daily-models.json").read_text(encoding="utf-8-sig"))
    out=Path(tempfile.mkdtemp(prefix="verify-",dir=ROOT))
    print(out,flush=True)
    dm.CONFIG=out/"selection.json"
    seed=out/"seed"
    seed.mkdir()
    profile(seed)
    def create(p):
        app=EVA(p/"eva.db",p/"experiments",daily=Daily(p))
        app.daily.configure(app)
        return app
    app=create(seed)
    identity=app.store.identity()["id"]
    await app.close()
    failed=0
    with (out/"metrics.jsonl").open("x",encoding="utf8") as log:
        for trial in range(3):
            modes="ABC" if failed else "ABCD"
            for mode in modes:
                if mode=="D" and failed:
                    continue
                dm.CONFIG.write_text(json.dumps({**config,"mode":mode}),encoding="utf8")
                path=out/f"{trial}-{mode}"
                shutil.copytree(seed,path)
                app=create(path)
                try:
                    if app.store.identity()["id"]!=identity:
                        raise RuntimeError("identity mismatch")
                    await app.registry.refresh()
                    for task in ("chat","research","chat"):
                        stats=[]
                        row={"trial":trial,"mode":mode,"task":task,"before":memory()}
                        req=InferenceRequest(task,[{"role":"user","content":'JSONのみで 2+3 の結果を {"sum":整数} で返してください。'}],
                            response_schema={"type":"object","required":["sum"],"properties":{"sum":{"type":"integer"}}},
                            token_budget=1536,local_only=True,diagnostics=stats)
                        start=time.monotonic()
                        try:
                            answer,key=await app.router.generate(req)
                            model=app.store.get("model_registry",key)["model_id"]
                            target=config["glimmer" if mode=="B" or (mode=="C" and task=="research") else "qwen"]
                            row.update(model=model,ok=answer=={"sum":5} and (model==target or mode=="D" and model in (config["qwen"],config["glimmer"])))
                        except Exception as exc:
                            row.update(ok=False,error=type(exc).__name__)
                        row.update(seconds=time.monotonic()-start,after=memory(),
                            attempts=[{k:a[k] for k in ("model","status","error","ms","prompt_tokens","completion_tokens","reasoning_tokens","retry_index","finish_reason") if k in a} for a in stats])
                        failed+=int(not row["ok"])
                        print(json.dumps(row),file=log,flush=True)
                finally:
                    await app.close()
    print("FAIL" if failed else "PASS","controlled inference only",failed)
    return int(bool(failed))

if __name__=="__main__":
    raise SystemExit(asyncio.run(main()))
