"""One local model reconsideration after a corroborated first-origin setback."""

from dataclasses import dataclass
from ..cognition.graph_runtime import _runtime_admitted, _runtime_token
from ..cognition.parent_result import _uuid
from ..cognition.semantic import object_schema
from ..kernel import digest, uid
from .first_method_choice import _FAMILIES, choice_budget
from .first_method_observation_scope import choice_coordinates
from .method_lifecycle import _hex
from .method_selection_binding import bind_first
from .ordinary_setback_inventory import verified_inventory
from .prospective_method_admission import RESULT_KIND, RESULT_PREFIX
from .proposal_methods import MAX_PLANS

PREFIX = "private-founder-first-method-alternate:"
MARKER = "private-first-method-initial-spend:"
KIND = "private_founder_first_method_alternate"
_MAX_OBSERVED = 64
_ROW_KEYS = {"kind","version","_local_experience","owner","evaluated_genome","intent_key",
             "intent_hash","plan_hash","protocol_ref","comparison_ref","observations",
             "teacher_evidence","adoption_allowed","at"}


@dataclass(frozen=True)
class Alternate:
    """Non-authorizing handoff coordinates; evaluator still verifies independently."""
    key: str
    decision_sha256: str
    selection: object


def _observation(key,row):
    if (type(row) is not dict or set(row)!=_ROW_KEYS
            or key != RESULT_PREFIX+digest({k:v for k,v in row.items() if k!="at"})
            or row["kind"]!=RESULT_KIND or type(row["version"]) is not int or row["version"]!=1
            or row["_local_experience"] is not True or row["teacher_evidence"] is not False
            or row["adoption_allowed"] is not False or not all(
                _hex(row[k]) for k in ("intent_hash","plan_hash","protocol_ref","comparison_ref"))
            or type(row["observations"]) is not list or not 2<=len(row["observations"])<=8):
        return None
    setback = False
    for item in row["observations"]:
        if (type(item) is not dict or set(item)!={"holdout_cases","replay_cases","incumbent",
                                  "selected","selected_replay","preservation"}
                or type(item["holdout_cases"]) is not int or not 1<=item["holdout_cases"]<=128
                or type(item["replay_cases"]) is not int or not 1<=item["replay_cases"]<=4
                or item["preservation"] not in {None,"pass","failed_or_unmeasured"}):
            return None
        for name, count in (("incumbent",item["holdout_cases"]),("selected",item["holdout_cases"]),
                            ("selected_replay",item["replay_cases"])):
            part=item[name]
            if type(part) is not dict or set(part)!={"status","exact","experiment_ref"}:
                return None
            if part["status"]=="reproduced":
                if type(part["exact"]) is not int or not 0<=part["exact"]<=count or not _hex(part["experiment_ref"]):
                    return None
                if name!="incumbent" and part["exact"]<count:
                    setback=True
            elif (part["status"] not in {"not_reproduced","no_candidate"} or
                  part["exact"] is not None or part["experiment_ref"] is not None):
                return None
    return setback


def _inspect_scope(store, seal, catalog, family, sourcepack, *, retain_experience=False):
    if not _hex(sourcepack) or family not in _FAMILIES:
        return "initial_evidence_invalid", None
    origin=verified_inventory(store,seal,approved_documents=catalog)
    original=choice_coordinates(store,seal,catalog,family)
    if (origin is None or original is None or origin["type_shape"]!="nums>num"
            or not 1<=len(origin["plans"])<=MAX_PLANS):
        return "initial_evidence_invalid", None
    first, initial_choice=original
    owner,parent,epoch=(origin[k] for k in ("owner","parent","epoch"))
    if store.identity()["id"]!=owner or store.genome()["genome_id"]!=parent or (
            store.genome_pointer_epoch(owner,parent)!=epoch):
        return "initial_evidence_invalid", None
    binding=digest([owner,sourcepack])
    marker_key=MARKER+binding

    def remember(outcome):
        if retain_experience:
            from ..cognition.observation_experience import retain
            retain(store,binding,outcome,family)
    marker=store.get("operational",marker_key)
    if marker is None:
        rows=store.rows("operational",_MAX_OBSERVED+1,kind=RESULT_KIND)
        if len(rows)>_MAX_OBSERVED or any(
                r.get("intent_key")==seal or r.get("intent_hash")==first.intent_hash
                for _,r in rows):
            return "initial_evidence_invalid", None
        return "initial_unmeasured", None
    if (type(marker) is dict
            and set(marker)=={"kind","_local_experience","status"}
            and marker["kind"]=="private_first_method_initial_spend"
            and marker["_local_experience"] is True
            and marker["status"] in ("started","failed","interrupted")):
        # A crash marker ('started') alone does not prove a terminal attempt.
        if marker["status"] in ("failed","interrupted"):
            remember("inconclusive")
        return "initial_measurement_incomplete", None
    if (type(marker) is not dict or set(marker)!={"kind","_local_experience","status","observation_ref"}
            or marker["kind"]!="private_first_method_initial_spend" or marker["_local_experience"] is not True
            or marker["status"]!="recorded" or not _hex(marker["observation_ref"])):
        return "initial_evidence_invalid", None
    rows=store.rows("operational",_MAX_OBSERVED+1,kind=RESULT_KIND)
    if len(rows)>_MAX_OBSERVED:
        return "initial_evidence_invalid", None
    measured, initial_ref, initial_setback, initial_complete = {}, None, False, False
    for ref,item in rows:
        # A malformed row bearing either coordinate can conceal an already
        # measured plan for this event. Do not ignore or retry it.
        is_target = digest(ref)==marker["observation_ref"]
        if not is_target and item.get("intent_key")!=seal and item.get("intent_hash")!=first.intent_hash:
            continue
        setback=_observation(ref,item)
        if (setback is None or (item["owner"],item["evaluated_genome"],item["intent_key"],item["intent_hash"])
                != (owner,parent,seal,first.intent_hash)):
            return "initial_evidence_invalid", None
        if is_target:
            if initial_ref is not None or item["plan_hash"]!=first.plan_hash:
                return "initial_evidence_invalid", None
            initial_ref,initial_setback=ref,setback
            initial_complete=all(
                group[arm]["status"]=="reproduced" and group[arm]["exact"]==group[total]
                for group in item["observations"]
                for arm,total in (("selected","holdout_cases"),("selected_replay","replay_cases")))
        measured[digest(ref)]=item["plan_hash"]
    if initial_ref is None:
        return "initial_evidence_invalid", None
    remember("setback" if initial_setback else "matched" if initial_complete else "inconclusive")
    if not initial_setback:
        return "initial_no_reproduced_setback", None
    q=PREFIX+digest(["first-method-alternate/1",owner,parent,epoch,seal,digest(catalog),
                     origin["plan_inventory_sha256"],initial_choice,digest(marker_key),digest(initial_ref)])
    return "ready", (q, tuple(origin["plans"]), measured, digest(initial_ref))



def _scope(store, seal, catalog, family, sourcepack):
    return _inspect_scope(store,seal,catalog,family,sourcepack)[1]


def verified_alternate(store, seal, catalog, family, sourcepack):
    with store.transaction():
        ctx=_scope(store,seal,catalog,family,sourcepack)
        if ctx is None:
            return None
        key,plans,measured,initial_ref=ctx
        row=store.get("operational",key,{})
        if (row.get("status")!="selected" or row.get("kind")!=KIND or row.get("family")!=family
                or row.get("_local_experience") is not True or row.get("adoption_allowed") is not False
                or row.get("teacher_evidence") is not False or row.get("grants_training_authority") is not False
                or not _uuid(row.get("request_id")) or not _hex(row.get("plan_sha256"))
                or not _hex(row.get("menu_sha256"))
                or type(row.get("observations_at_choice")) is not list
                or not 1<=len(row["observations_at_choice"])<=_MAX_OBSERVED
                or any(not _hex(ref) or ref not in measured for ref in row["observations_at_choice"])
                or len(set(row["observations_at_choice"]))!=len(row["observations_at_choice"])
                or initial_ref not in row["observations_at_choice"]
                or row.get("request_sha256")!=digest([key,row["request_id"],row["menu_sha256"],
                                                      row["observations_at_choice"]])
                or type(row.get("model")) is not str or not 1<=len(row["model"])<=160):
            return None
        previously_measured={measured[ref] for ref in row["observations_at_choice"]}
        frozen_menu = [plan for plan in plans if digest(plan) not in previously_measured]
        if (row["menu_sha256"]!=digest(frozen_menu)
                or row["plan_sha256"] not in {digest(plan) for plan in frozen_menu}):
            return None
        if "sealed_offer_sha256" in row or store.get("operational",key+":sealed-offer") is not None:
            from .first_method_alternate_split import verify_retained_commit
            if not verify_retained_commit(store,key,row,frozen_menu):
                return None
        try:
            selection=bind_first(store,seal,row["plan_sha256"],catalog)
            if row.get("intent_sha256")!=selection.intent_hash:
                return None
        except (PermissionError,ValueError,TypeError,KeyError):
            return None
        return Alternate(key,digest([key,row]),selection)


async def consider(app, seal, catalog, family, sourcepack, *, admitted, timeout):
    """From protected founder host only; never open a cohort or receive labels."""
    if (not callable(admitted) or type(timeout) is not int or not 1<=timeout<=90
            or type(catalog) is not dict or not _hex(sourcepack)):
        return None
    store=app.store
    token=_runtime_token(app)
    def idle():
        return (admitted() is True and _runtime_admitted(app,token)
                and not app.workers and not app.worker_lock.locked())

    if not idle() or app.deliberation_lock.locked():
        return None
    catalog=dict(catalog)
    async with app.deliberation_lock:
        with store.transaction(), store.local_experience():
            ctx=_scope(store,seal,catalog,family,sourcepack)
            if ctx is None or not idle():
                return None
            key, inventory, measured, _=ctx
            plans=[p for p in inventory if digest(p) not in set(measured.values())]
            if (store.get("operational",key,{}) or store.get("operational",key+":sealed-offer") is not None
                    or not plans):
                return verified_alternate(store,seal,catalog,family,sourcepack)
            request=uid()
            menu={f"P{i}": plan for i,plan in enumerate(plans,1)}
            menu_hash=digest(list(menu.values()))
            retained=sorted(measured)
            state={"kind":KIND,"_local_experience":True,"status":"attempted","family":family,
                   "request_id":request,"menu_sha256":menu_hash,"observations_at_choice":retained,
                   "request_sha256":digest([key,request,menu_hash,retained]),
                   "adoption_allowed":False,"teacher_evidence":False,"grants_training_authority":False}
            store.put("operational",key,state)
        public_menu=[{"id":k,"stages":[{"operation":p["op"],"type":p["kind"]} for p in plan["stages"]]}
                     for k,plan in menu.items()]
        response, model=await app.deliberation.infer(
            "初回の独立試験を受けた方法の再検討",
            "初回の方法は独立試験で一部の結果が不正確でした。未試験の方法を一つ検討してください。"
            "独立検証、採用、正解はこの選択では確定しません。判断材料が足りなければ none を選んでください。",
            {"public_task_family":_FAMILIES[family],"type_shape":"nums>num","untested_plans":public_menu},
            object_schema(choice={"type":"string","enum":["none",*menu]}),
            request_id=request,lean_contract=True,**choice_budget(timeout))
        with store.transaction(), store.local_experience():
            if _scope(store,seal,catalog,family,sourcepack)!=ctx or not idle() or store.get("operational",key,{})!=state:
                return None
            chosen=response.get("choice") if type(response) is dict and set(response)=={"choice"} else None
            if type(model) is not str or not 1<=len(model)<=160 or type(chosen) is not str:
                return None
            if chosen=="none":
                store.put("operational",key,{**state,"model":model,"status":"declined"})
            elif chosen in menu:
                plan=digest(menu[chosen])
                sel=bind_first(store,seal,plan,catalog)
                row={**state,"model":model,"status":"selected","plan_sha256":plan,"intent_sha256":sel.intent_hash}
                store.put("operational",key,row)
                return Alternate(key,digest([key,row]),sel)
        return None
