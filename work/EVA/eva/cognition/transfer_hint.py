"""Only re-order available typed features. No new primitives, permissions or acceptance criteria."""
from ..kernel import digest


def remember(store,request,plan,cards,offered,model):
    ids=plan.get("transfer_refs",[])
    if not plan.get("hypothesis") or not isinstance(ids,list) or not 2<=len(ids)<=4:
        return
    delivered={c["id"]:c for c in cards if c["id"] in offered}
    # One bad reference must not discard a valid head skill reference.
    ids=[i for i in dict.fromkeys(ids) if isinstance(i,str) and i in delivered]
    if len(ids)<2:
        return
    first=delivered[ids[0]]
    if first["kind"]!="acquisition" or first["refs"][0]["table"]!="skills":
        return
    skill=first["refs"][0]["id"]
    if skill not in store.genome()["inherited_skill_ids"]:
        return
    store.put("operational","daily-transfer:"+request,{"refs":ids,"skill":skill,
        "hypothesis_digest":digest(plan["hypothesis"]),"model":model,"parent":store.genome()["genome_id"]})


def prioritize(store,request,skills,task):
    hint=store.get("operational","daily-transfer:"+request,{})
    key=hint.get("skill")
    if (key not in skills or hint.get("parent")!=store.genome()["genome_id"]
        or skills[key]["input_type"]!=task.input_type or skills[key]["output_type"]!=task.output_type):
        return skills,None
    return {key:skills[key],**skills},hint
