"""Executes a bounded data-only routing policy, never changes action permissions."""
from ..learning import policy_sample
from .route_contract import deliver
from .route_lifecycle import observe

# Order is a hard acyclicity constraint. Only advisory channels are evolvable.
# The structural choice actually determines which role receives an upstream result.
EDGES = (
    ("Association","Imagination"), ("Association","Planning"),
    ("Criticism","Reflection"), ("Criticism","Planning"),
    ("Reflection","Learning"), ("Prediction","Planning"),
    ("Curiosity","Learning"), ("Metacognition","Planning"),
)
FIELDS=("grounded","open_gap","has_analogy","has_recent_verified",
        "edge_ordinal","stagnation")


def _active(store, frame):
    enabled=[]
    checked=[]
    for index,(source,target) in enumerate(EDGES):
        values=[float(frame["Criticism"]["source_count"]>0),float(frame["Curiosity"]["open_gap"]),
                float(frame["Imagination"]["analogy_available"]),float(frame["Reflection"]["recent_verified"]>0),
                index / (len(EDGES)-1),float(frame["Metacognition"]["stagnation"])]
        decision,receipt=policy_sample(store,"policy:cognition_edge",values,0.)
        if receipt["status"]=="unconfigured":
            return {"edges":[],"receipt":receipt,"inputs":{}}
        checked.append({"source":source,"target":target,"enabled":decision==1.,"status":receipt["status"]})
        if receipt["status"]!="evaluated":
            return {"edges":[],"receipt":receipt,"inputs":{}}
        if decision==1.:
            enabled.append((source,target))
    try:
        nodes=deliver(enabled,frame)
    except (KeyError,TypeError,ValueError):
        return {"edges":[],"receipt":{**receipt,"status":"invalid_advisory_route"},"inputs":{}}
    return {"edges":checked,"receipt":receipt,"inputs":nodes}


def evaluate(store, frame, *, rank_probe=None):
    active=_active(store,frame)
    if active["receipt"]["status"] not in {"unconfigured","evaluated"}:
        return active
    links=[(item["source"],item["target"]) for item in active["edges"] if item["enabled"]]
    # The private projection exists only within a watched normal selection.
    if shadow:=observe(store,frame,links,active["inputs"],rank_probe=rank_probe):
        active["shadow"]=shadow
        if rank_probe is not None and "inputs" in rank_probe:
            alternate=rank_probe.pop("inputs")
            rank_probe["delta"]=sum(deltas({"inputs":alternate}).values())-sum(deltas(active).values())
            rank_probe["active_skill"]=active["receipt"].get("skill_id")
    return active


def deltas(route):
    # Gate output is structural (information flow); any scheduling nudge is
    # capped and purely advisory, and depends on actual upstream state.
    values=route["inputs"]
    return {
        "Planning": .025*bool(values.get("Planning",{}).get("Association"))
                   -.025*float(values.get("Planning",{}).get("Metacognition",0.)),
        "Learning": .025*bool(values.get("Learning",{}).get("Reflection"))+
                    .015*bool(values.get("Learning",{}).get("Curiosity")),
        "Imagination": .02*bool(values.get("Imagination",{}).get("Association")),
    }
