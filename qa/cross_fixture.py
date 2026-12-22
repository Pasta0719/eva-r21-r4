"""Disposable Ubuntu test only. No access to production enrollment."""
import os,sys,json,tempfile,base64
from pathlib import Path
import re
from contextlib import closing
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/k) for k in ("work/EVA","work/operator","tests","qa","evaluator")]
import station
from test_station import setup,PROFILES,SAMPLE,public_lane,Store,digest,Ed25519PrivateKey
os.umask(0o077)
if len(sys.argv)==1:
    folder=Path(tempfile.mkdtemp(prefix="synthetic-",dir=root))
    (folder/"station").mkdir()
    sample={**SAMPLE[0],"abstract":"River station codes use consistent lengths in these rainfall records."}
    record=public_lane.source(sample)
    seed=folder/"unused.db"
    with closing(Store(seed)) as store:
        row=dict(identity=store.identity()["id"],sources=[digest([record["url"],record["body"]])])
        cfg=setup(folder/"station",store,row,PROFILES["identifier-length"][0],Ed25519PrivateKey.generate())
    print(json.dumps([folder.name,cfg,base64.b64encode(seed.read_bytes()).decode()]))
else:
    if not re.fullmatch("synthetic-[a-z0-9_]{8}",sys.argv[1]):raise ValueError("not synthetic")
    folder=root/sys.argv.pop(1)/"station"
    station.ANCHOR=folder/"authority.pub"
    station.main(folder)
