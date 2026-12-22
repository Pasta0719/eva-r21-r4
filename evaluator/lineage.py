"""Mirror only a previously attested transition into the isolated judge's shadow state."""
import json
from datetime import datetime,timezone
from hashlib import sha256
from contextlib import closing
from eva.memory import Store
from eva.evolution import Evolution
from eva.kernel import digest
from eva.learning import Task
from eva.learning.daily_nomination_transfer import decode
from eva.learning.daily_protected_receipt import DOMAIN
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from daily_protected_assessment import retention_commitment
from daily_retention_vault import Vault,_guard

def require(value):
    if not value:raise PermissionError("unverified_lineage")

def synchronize(root,g,packet,ledger,live):
    state=root/"state"
    _guard(state/"judge.sqlite")
    with closing(Store(state/"judge.sqlite")) as judge,judge.transaction(),judge.local_experience():
        previous=judge.genome()
        old=previous["genome_id"]
        require(previous["eva_id"]==g["owner"] and live())
        mark=judge.get("operational","station-lineage:"+old)
        count=0 if old==g["parent"] else (mark or {}).get("count")
        if old!=g["parent"]:
            require(mark and mark["grant"]==digest(g) and type(count) is int and 0<count<=g.get("descendants",0))
        if old==packet["parent"]:return
        limit=g.get("descendants",0)
        require(type(limit) is int and count<limit<=128)
        info=packet["adoption"]
        require(type(info) is dict and info["previous"]==old and info["strategy"] in ("compose","novelty","reuse"))
        stamp=info["created_at"]
        dt=datetime.fromisoformat(stamp)
        require(dt.tzinfo==timezone.utc and dt.isoformat()==stamp)
        # This is an archived, already verified decision. It cannot issue or reissue a receipt.
        row=ledger.execute("""SELECT proof.nomination,returns.wire,reservation.trial,reservation.grant_hash
          FROM proof JOIN returns USING(id) JOIN reservation USING(id) WHERE proof.ref=?""",(info["ref"],)).fetchone()
        require(row and row[3]==digest(g))
        candidate=decode(row[0])
        returned=json.loads(row[1])
        raw=returned["receipt"].encode()
        sig=bytes.fromhex(returned["signature"])
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(g["verdict"])).verify(sig,DOMAIN+raw)
        ref=sha256(raw+sig).hexdigest()
        body=json.loads(raw)
        decision=body["outcome"]
        require(ref==info["ref"] and body["issued"]<=dt.timestamp()<body["expires"]
                and decision["decision"]=="passed" and decision["trial"]==row[2]
                and decision["parent"]==old and decision["owner"]==g["owner"]
                and decision["candidate"]==candidate["candidate"] and decision["scope"]==candidate["scope"]
                and decision["epoch"]==judge.genome_pointer_epoch(g["owner"],old))
        record=judge.get("operational","daily-protected-assessment:"+row[2])
        require(record and record["state"]=="complete" and record["receipt"]==decision)
        evolution=Evolution(judge,state/"scratch")
        require(decision["inventory"]==digest(evolution.inherited()))
        n=candidate["nomination"]
        task=Task(n["task"],n["description"],n["input_type"],n["output_type"],n["training"],[])
        method=digest([task.features,info["strategy"]])
        proposal=dict(id=digest(["daily-protected-candidate/1",row[2],decision["candidate"]]),
            target_capability=task.key,parent_genome_id=old,identified_problem=task.description,
            proposed_structure=n["program"],experiment_ids=[ref],compatibility=True,_local_experience=True)
        # Rebuild from the evaluator's original measured candidate. Never import a learner skill or method.
        evolution._commit_capability(previous,task,proposal,method,protected=True,
            regression={"protected_regression_ref":ref},observed_at=stamp)
        head=judge.genome()
        require(head["genome_id"]==packet["parent"] and head["generation"]==previous["generation"]+1)
        retention_commitment(judge,head,Vault(root/"vault"))
        require(live())
        judge.put("operational","station-lineage:"+head["genome_id"],dict(grant=digest(g),count=count+1,ref=ref))

