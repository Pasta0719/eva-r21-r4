"""Custodian only. Provision one new, inactive, pre-research profile. Never import an individual."""
import sys,os,asyncio,argparse,hashlib,json,zipfile,re
from pathlib import Path
from contextlib import closing
BASE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(BASE/"work/EVA"),str(BASE/"work/operator")]
from eva.daily import Daily,profile
from eva.app import EVA
from eva.memory import Store
from daily_retention_vault import Vault

async def birth(root,pin):
    if (not re.fullmatch("[0-9a-f]{64}",pin) or pin=="0"*64 or os.getuid()==0
            or root.resolve()!=root or not root.is_absolute()):
        raise ValueError("new private absolute directory and independently enrolled training pin required")
    root.mkdir(mode=0o700,exist_ok=False)
    for child in ("state","state/scratch","records","reviews","vault","blank","empty"):
        (root/child).mkdir(mode=0o700)
    Vault(root/"vault",create=True)
    path=root/"blank"
    profile(path)
    daily=Daily(path,protected_training_inbox=root/"empty",evaluation_signer=pin,fresh_profile=True)
    app=EVA(path/"eva.db",path/"experiments",daily=daily)
    try:
        store=app.store
        # Split the fresh genesis before any Daily configuration, event loop, user input or network activity.
        if store.genome()["inherited_skill_ids"]:raise ValueError("not genesis")
        with closing(Store(root/"state/judge.sqlite")) as judge:
            store.db.backup(judge.db)
            if judge.genome()!=store.genome():raise ValueError("unequal genesis")
        daily.configure(app)
        if not daily.wire or not daily.wire.db:raise ValueError("incomplete journal")
        identity=dict(owner=store.identity()["id"],parent=store.genome()["genome_id"],issuer=pin)
    finally:
        await app.close()
    output=root/"initial.zip"
    with zipfile.ZipFile(output,"x",zipfile.ZIP_DEFLATED) as bundle:
        for f in ("daily-profile.json","eva.db","evaluation-wire.sqlite"):
            if any((path/(f+suffix)).exists() for suffix in ("-wal","-shm","-journal",".recovery-required")):
                raise ValueError("unclean genesis")
            bundle.write(path/f,f)
    return dict(**identity,sha256=hashlib.sha256(output.read_bytes()).hexdigest())

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("new_root",type=Path)
    p.add_argument("issuer")
    a=p.parse_args()
    print(json.dumps(asyncio.run(birth(a.new_root,a.issuer))))
