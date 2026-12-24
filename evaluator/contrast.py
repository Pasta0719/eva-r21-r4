"""Private post-adoption measurement. Never writes verdicts or modifies the learner."""
import asyncio,json,sqlite3,os,sys,fcntl,time
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import station
from eva.evolution import dependencies
from eva.learning import Task,input_signature
from eva.learning.daily_growth import STRATEGIES,paired,schedule_for
from eva.kernel import digest,canonical
from eva.memory import Store

async def measure(m,scratch,check):
    task=Task(**m["task"])
    task.validate()
    before=m["inherited"]
    program=m["program"]
    trace=m["trace"] or {}
    def save(**entry):return {"status":"unmeasured",**entry}
    calls=set(dependencies(program["ast"]))
    if len(calls)!=1 or not calls.issubset(before):return save(reason="no_single_inherited_call")
    a,=calls
    if any(a in dependencies(v["ast"]) for k,v in before.items() if k!=a):
        return save(reason="cannot_isolate_removal")
    ordered=trace.get("available_in_order",[])
    if (set(ordered)!=set(before) or len(ordered)!=len(before) or trace.get("training")!=digest(task.training)
        or not trace.get("stages")):return save(reason="unknown_search_conditions")
    visible={k:before[k] for k in ordered}
    absent={k:v for k,v in visible.items() if k!=a}
    if any(stage.get("strategy") not in STRATEGIES for stage in trace["stages"]):
        return save(reason="unknown_strategy")
    schedule=schedule_for(trace)
    if not 1<=len(schedule)<=4 or any(stage not in STRATEGIES for stage in schedule):
        return save(reason="unknown_strategy")
    blind=m["blind"]
    signatures=[input_signature(x) for x,y in task.training+task.holdout+blind]
    if len(blind)<4 or len(set(signatures))!=len(signatures):return save(reason="comparison_overlap")
    return await paired(task,trace,program,a,visible,absent,schedule,blind,digest(blind),
                        scratch,check,save,training_only=True)

def sweep(root):
    station.private(root)
    g=station.authority(root)
    def check():station.check(station.authority(root)==g)
    db=root/"ledger.sqlite"
    station._guard(db)
    with closing(sqlite3.connect(db)) as ledger,closing(Store(root/"state/judge.sqlite")) as s:
        for ref,assignment in ledger.execute("SELECT ref,assignment FROM contrasts WHERE report IS NULL").fetchall():
            # Match an already verified adoption, including its parent inventory and private trial.
            mark=next((v for k,v in s.rows("operational",-1) if k.startswith("station-lineage:")
                       and v.get("grant")==digest(g) and v.get("ref")==ref),None)
            if not mark:continue
            row=ledger.execute("""SELECT reservation.approval,proof.nomination FROM reservation
                                  JOIN proof USING(id) WHERE proof.ref=? AND reservation.grant_hash=?""",(ref,digest(g))).fetchone()
            station.check(row)
            admission=json.loads(row[0])
            m=json.loads(assignment)
            station.check(digest(m["inherited"])==admission["binding"]["inventory"]
                          and digest(m["program"])==admission["binding"]["candidate"]
                          and digest(m["task"])==admission["material_sha256"])
            with ledger:
                ledger.execute("update contrasts set report=? where ref=?",(canonical({"status":"interrupted"}),ref))
            report=asyncio.run(measure(m,root/"state/scratch",check))
            check()
            with ledger:ledger.execute("update contrasts set report=? where ref=?",(canonical(report),ref))
            print(canonical(dict(receipt=ref,measurement=report)),flush=True)

if __name__=="__main__":
    os.umask(0o077)
    root=station.HOME
    station.private(root)
    while True:
        with (root/"station.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:sweep(root)
            except sqlite3.OperationalError as e:
                if "no such table" not in str(e):raise
            except FileNotFoundError:
                if (root/"ledger.sqlite").exists():raise
        if sys.argv[1:]!=["--watch"]:break
        time.sleep(15)
