"""Use only a dedicated loopback router. Never discover or stop other servers."""
from pathlib import Path
import argparse,http.client,json,os,subprocess,sys,time,uuid
root=Path(__file__).resolve().parent
def models():
    c=http.client.HTTPConnection("127.0.0.1",18081,timeout=5)
    try:
        c.request("GET","/v1/models")
        r=c.getresponse()
        if r.status!=200:raise RuntimeError("models HTTP "+str(r.status))
        return {m["id"] for m in json.loads(r.read(1048576))["data"]}
    finally:c.close()
def main():
    p=argparse.ArgumentParser()
    choices=["verify","daily","compare","growth","all"]
    p.add_argument("action",choices=choices,nargs="?")
    p.add_argument("--resume")
    a=p.parse_args()
    action=a.action or input(" / ".join(choices)+" > ").strip()
    local=root/"local-run.json"
    if local.exists() and action in ("all","growth") and not a.resume:
        if json.loads(local.read_text(encoding="utf-8-sig")).get("independent_station") is True:
            p.error("dedicated station requires growth --resume growth-ID")
    if action not in choices or (a.resume and action!="growth"):p.error("invalid action")
    cfg=json.loads((root/"daily-models.json").read_text(encoding="utf-8-sig"))
    if cfg["mode"] not in list("ABCD") or cfg["qwen"]==cfg["glimmer"]:p.error("invalid model pair")
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("EVA_")}
    try:ids=models()
    except ConnectionRefusedError:
        opt=json.loads((root/"server.json").read_text(encoding="utf-8-sig"))
        exe,folder=map(Path,[opt["server"],opt["models_dir"]])
        if not (exe.is_absolute() and exe.name.lower()=="llama-server.exe" and exe.is_file()
                and folder.is_absolute() and folder.is_dir()):p.error("invalid server paths")
        proc=subprocess.Popen([str(exe),"--host","127.0.0.1","--port","18081","--models-dir",str(folder),
            "--models-max","1","--jinja","-c",str(cfg["context"]),"-np","1","-fa","on","-ctk","q8_0",
            "-ctv","q8_0","-ngl","12"],env=env,cwd=exe.parent,creationflags=subprocess.CREATE_NEW_CONSOLE)
        print("Dedicated server stays open. PID",proc.pid,flush=True)
        for _ in range(90):
            time.sleep(1)
            if proc.poll() is not None:raise RuntimeError("server exited")
            try:ids=models()
            except (OSError,RuntimeError):continue
            if proc.poll() is None:break
        else:raise RuntimeError("router timeout")
    if not {cfg["qwen"],cfg["glimmer"]}<=ids:p.error("check both IDs in daily-models.json")
    def run(*args,cwd=root):
        subprocess.run([sys.executable,"-B","-X","utf8",*args],env=env,cwd=cwd,check=True)
    if action=="daily":
        profile=root/("desktop-"+uuid.uuid4().hex)
        profile.mkdir()
        print(profile,flush=True)
        run("-m","eva","--daily","--data-dir",str(profile),"--experiment-dir",str(profile/"experiments"),cwd=root/"work/EVA")
    if action in ("verify","growth"):run("Verify-Models.py")
    if action in ("compare","all"):run("Compare-Daily.py")
    if action in ("growth","all"):run("Run-Growth.py",*(["--resume",a.resume] if a.resume else []))
if __name__=="__main__":main()
