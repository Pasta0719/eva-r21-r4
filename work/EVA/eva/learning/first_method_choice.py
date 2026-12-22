"""A preview-only admitted model choice; never a grant or evaluation result."""
from ..cognition.graph_runtime import _runtime_admitted, _runtime_token
from ..cognition.semantic import object_schema
from ..intelligence.prompt_budget import Packet
from ..kernel import canonical, digest, uid
from ..first_alternate_wire import _FAMILIES
from .method_selection_binding import bind_first as bind
from .ordinary_setback_inventory import verified_inventory
from .proposal_methods import MAX_PLANS

PREFIX = "private-founder-first-method-choice:"
_CHOICE_INITIAL_TOKENS = 1536
_CHOICE_MAX_TOKENS = 3072


def choice_budget(timeout):
    # The compact final enum needs few tokens, but the fixed 35B provider
    # accounts reasoning tokens against the same completion limit. Give it
    # room while retaining the whole admitted plan menu.
    return dict(tokens=_CHOICE_INITIAL_TOKENS,timeout=timeout,adaptive=True,
                resource_ceiling=(8192,_CHOICE_MAX_TOKENS,timeout),
                packet_budget=Packet((),completion_floor=_CHOICE_INITIAL_TOKENS),
                retry_schema=False,retry_length=True)

def _scope(store, seal, catalog):
    origin = verified_inventory(store, seal, approved_documents=catalog)
    if origin is None or not 1 <= len(origin["plans"]) <= MAX_PLANS:
        return None, None
    return PREFIX + digest(["first-method-choice/1", seal, origin["owner"], origin["parent"],
                             origin["epoch"], origin["plan_inventory_sha256"], digest(catalog)]), origin


def verified_choice(store, seal, catalog, family):
    if family not in _FAMILIES:
        return None
    with store.transaction():
        key, origin = _scope(store, seal, catalog)
        if key is None:
            return None
        row = store.get("operational", key, {})
        if (row.get("status") != "selected" or row.get("kind") != "private_founder_first_method_choice"
                or row.get("family") != family or row.get("_local_experience") is not True
                or row.get("adoption_allowed") is not False or row.get("teacher_evidence") is not False
                or row.get("request_sha256") != digest([key,row.get("request_id"),family])
                or type(row.get("model")) is not str or not row["model"] or len(row["model"])>160):
            return None
        try:
            binding = bind(store,seal,row["plan_sha256"],catalog)
            if row.get("intent_sha256") != binding.intent_hash:
                return None
        except (KeyError, ValueError, TypeError, PermissionError):
            return None
        return binding


async def consider(app, seal, catalog, family, *, timeout):
    """Offer only public typed plan structure; omit evidence and results."""
    if family not in _FAMILIES or type(timeout) is not int or not 1 <= timeout <= 90:
        return None
    store = app.store
    # This routine runs only inside the preview founder dispatch. Capture the
    # ordinary runtime epoch once and never renew the permit after the await.
    token = _runtime_token(app)
    def idle():
        return _runtime_admitted(app, token) and not app.workers and not app.worker_lock.locked()

    if not idle() or app.deliberation_lock.locked():
        return None
    catalog = dict(catalog)
    async with app.deliberation_lock:
        with store.transaction(), store.local_experience():
            key, origin = _scope(store, seal, catalog)
            if key is None or not idle():
                return None
            previous = store.get("operational",key,{})
            if previous:
                return verified_choice(store,seal,catalog,family)
            # An interrupted inference consumes this bounded opportunity, not
            # a failure label and not permission to keep querying indefinitely.
            request = uid()
            state = {"kind":"private_founder_first_method_choice","_local_experience":True,
                     "family":family,"request_id":request,
                     "request_sha256":digest([key,request,family]),"status":"attempted",
                     "adoption_allowed":False,"teacher_evidence":False}
            plans = {f"P{i}": plan for i,plan in enumerate(origin["plans"],1)}
            store.put("operational",key,state)
        menu = [{"id":label, "stages":[{"operation":part["op"],"type":part["kind"]}
                                      for part in plan["stages"]]}
                for label,plan in plans.items()]
        response, model = await app.deliberation.infer(
            "学習方法の再検討",
            "同じ学習で正確な候補を得られませんでした。今回の型と公開の課題分類に照らし、"
            "独立した試験に値する操作の組み合わせを一つ選んでください。"
            "選択は採用や評価結果を意味しません。情報不足なら none を選んでください。",
            {"task_family": _FAMILIES[family], "type_shape":origin["type_shape"], "plans":menu,
             "current_eva":{"status":"ordinary_preview"}},
            object_schema(choice={"type":"string","enum":["none",*plans]}),
            request_id=request, lean_contract=True, **choice_budget(timeout))
        with store.transaction(), store.local_experience():
            current, _ = _scope(store,seal,catalog)
            if current != key or not idle() or store.get("operational",key,{}) != state:
                return None
            value = response.get("choice") if type(response) is dict and set(response)=={"choice"} else None
            if type(model) is not str or not model or len(model)>160:
                return None
            if value=="none":
                store.put("operational",key,{**state,"status":"declined","model":model})
                return None
            if type(value) is not str or value not in plans:
                return None
            try:
                selection=bind(store,seal,digest(plans[value]),catalog)
            except (ValueError, TypeError, PermissionError):
                return None
            store.put("operational",key,{**state,"status":"selected","model":model,
                     "intent_sha256":selection.intent_hash,"plan_sha256":selection.plan_hash})
            return selection
