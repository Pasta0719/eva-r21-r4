"""Local lineage for a single optional forecast-mismatch reflection.

Forecast comparison remains inspection-only unless a separate setting is on.
Nothing from this bridge counts as a reward, goal result, or action authority.
"""
from ..dsl import typecheck
from ..kernel import CognitiveEvent, digest
from ..perception import PERMISSION_REVISION
from . import calculation_forecast as forecast, stall_evidence

SETTING = "reflect_on_calculation_forecast_mismatch"
TABLE = "verified_calculation_prediction_error"
SOURCE = "local_calculation_comparison"
START = "prediction-origin-start:"
SEEN = "prediction-origin-execution:"
CLAIM = "prediction-origin-claim:"
QUEUED = "ready_for_prediction_reflection"
CAP = 512
SETTINGS_REVISION = "prediction-authority-settings-revision"
PRESENTATION_SETTINGS = frozenset({"notification_style", "notification_interval"})
SUMMARY_SCOPE = "same_local_snapshot_not_a_real_world_prediction_or_reward"


def enabled(app):
    return (not app._legacy_regression and app.settings.get(forecast.SETTING) is True
            and app.settings.get(SETTING) is True)


def _settings_fingerprint(settings):
    # Only local notification presentation is unrelated to this pathway.
    # New settings stay inside the authority boundary by default.
    return digest({key: value for key, value in settings.items() if key not in PRESENTATION_SETTINGS})


def track_settings_change(store, previous, updated):
    """Use the same transaction as the settings update; retain ABA history."""
    if not any(config.get(SETTING) is True and config.get(forecast.SETTING) is True
               for config in (previous, updated)):
        return
    if _settings_fingerprint(previous) == _settings_fingerprint(updated):
        return
    counter = store.get("operational", SETTINGS_REVISION, {})
    epoch = counter.get("revision", 0) if isinstance(counter, dict) else None
    if type(epoch) is int and epoch >= 0:
        store.put("operational", SETTINGS_REVISION, {"revision": epoch + 1})


def _authority(app):
    store = app.store
    if not enabled(app) or not all(app.settings.get(key) for key in ("background_reasoning","background_enabled")):
        return None
    # Include persisted update revisions so revoke+restore isn't mistaken
    # for no change. Refuse a truncated permission snapshot.
    permissions = list(map(tuple,store.db.execute("SELECT id,body,updated FROM permissions ORDER BY id LIMIT 101")))
    if len(permissions)>100:
        return None
    revision = store.get("operational", PERMISSION_REVISION, {}).get("revision", 0)
    if type(revision) is not int or revision < 0:
        return None
    settings = app.settings
    setting_epoch = store.get("operational", SETTINGS_REVISION, {}).get("revision", 0)
    if type(setting_epoch) is not int or setting_epoch < 0:
        return None
    return digest([store.identity()["id"],store.genome()["genome_id"],permissions,
                   revision,_settings_fingerprint(settings),setting_epoch])


def _source_hash(app,row,sources):
    from .session import recheck_source

    if not isinstance(sources,list) or not 1<=len(sources)<=8:
        return None
    seen=set()
    for ref in sources:
        ident=ref["document_id"]
        doc=app.store.get("observed_documents",ident,{})
        event=app.store.get("events",ident,{})
        meta=event.get("provenance",{})
        if (doc.get("id")!=ident or doc.get("sha256")!=ref.get("sha256") or not doc.get("sha256")
                or doc.get("status")!="complete" or doc.get("manual_selection") is not True
                or doc.get("cognition_reply_request") or ref.get("origin") not in (None,"observed_document")
                or event.get("source")!="file" or event.get("id")!=ident or event.get("event_type")!="source_observation"
                or event.get("status")!="processed" or meta.get("document_id")!=ident
                or meta.get("local_document") is not True or meta.get("private") is not True
                or not recheck_source(app,row,ref)):
            return None
        key=digest(stall_evidence.source(ref))
        if key in seen:
            return None
        seen.add(key)
    return digest(sources)


def start(app,row,forecast_id,sources):
    """Called synchronously in the actual pre-worker forecast transaction."""
    if not enabled(app) or row["seed"]["table"]==TABLE:
        return None
    try:
        authority=_authority(app)
        anchor=_source_hash(app,row,sources)
        record=forecast._committed(app.store,forecast_id)
        if not authority or not anchor or not record:
            return None
        body={"forecast":forecast_id,"session":row["id"],"intent":row["pending"]["intent"],
              "authority":authority,"source_hash":anchor,"record_hash":digest(record),
              "execution":record["binding"]["execution_hash"],"scope":"before_local_isolated_pair"}
        app.store.put("operational",START+forecast_id,{**body,"start_hash":digest(body)})
    except (KeyError,TypeError,ValueError,AttributeError,LookupError,ArithmeticError):
        return None


def _observation(app,session_id,forecast_id,comparison_id):
    store=app.store
    phase=store.get("operational",START+forecast_id,{})
    proposal=forecast._committed(store,forecast_id)
    comparison=store.get("operational",comparison_id,{})
    if (not phase or digest({k:v for k,v in phase.items() if k!="start_hash"})!=phase["start_hash"]
            or phase["scope"]!="before_local_isolated_pair" or phase["forecast"]!=forecast_id
            or phase["session"]!=session_id or not phase["authority"] or phase["authority"]!=_authority(app)
            or not proposal or proposal["session_id"]!=session_id or proposal["intent"]!=phase["intent"]
            or digest(proposal)!=phase["record_hash"] or proposal["binding"]["execution_hash"]!=phase["execution"]
            or comparison_id!=forecast.COMPARISON+forecast_id.removeprefix(forecast.PROPOSAL)
            or comparison.get("kind")!="calculation_forecast_comparison" or comparison.get("status")!="compared"
            or comparison.get("forecast_id")!=forecast_id or comparison.get("session_id")!=session_id):
        return None
    measured_id=comparison["measured_receipt"]
    measured=store.get("operational",measured_id,{})
    row=store.get("operational",session_id,{})
    index=measured["journal_size"]
    extras={k:measured[k] for k in ("phase","output_hash","execution_hash","adopted_source_receipt","evidence_locations")}
    if (not row or row["seed"]["table"]==TABLE or phase["intent"] not in row["completed_intents"]
            or measured.get("kind")!=stall_evidence.KIND or measured.get("category")!="isolated_outcome"
            or measured.get("session_id")!=session_id or measured.get("status")!="reproduced" or extras["phase"]!="calculate"
            or type(index) is not int or not 2<=index<=len(row["journal"])
            or measured_id!="cognition-stall:"+digest([session_id,"isolated_outcome","reproduced",index,extras])
            or extras["execution_hash"]!=phase["execution"]):
        return None
    plan, result = row["journal"][index-2:index]
    refs=result.get("provenance")
    actual=result.get("outputs")
    kind=proposal["binding"]["output_type"]
    predicted=forecast.parse(proposal["value"],kind)
    if (plan["kind"]!="validated_plan" or plan["status"]!="validated_for_execution" or plan["execution_key"]!=phase["execution"]
            or result["kind"]!="measured_result" or result["status"]!="reproduced"
            or result["scope"]!="isolated_computation_on_saved_values"
            or result.get("unverified_report_ids") or result.get("attachment_document_ids")
            or not refs or phase["source_hash"]!=_source_hash(app,row,refs)
            or [stall_evidence.source(ref) for ref in refs]!=extras["evidence_locations"]
            or not isinstance(actual,list) or len(actual)!=1 or not typecheck(actual[0],kind) or predicted is None
            or digest(actual)!=extras["output_hash"] or comparison["output_hash"]!=extras["output_hash"]
            or comparison["output_type"]!=kind or comparison["comparison"]!=("equal" if predicted==actual[0] else "different")
            or (kind=="num" and comparison.get("absolute_difference")!=abs(actual[0]-predicted))):
        return None
    return phase,comparison,{"status":"verified_reproducible_calculation_mismatch","output_type":kind,
                            "source_count":len(refs),"scope":SUMMARY_SCOPE}


def finish(app,session_id,forecast_id,comparison_id):
    """Finish only the actual normal calculation's committed pair; never backfill."""
    if not enabled(app) or not comparison_id:
        return None
    try:
        observed=_observation(app,session_id,forecast_id,comparison_id)
        if not observed:
            return None
        phase,comparison,_=observed
        store=app.store
        key=SEEN+phase["execution"]
        with store.local_experience(),store.transaction():
            if store.get("operational",key) is not None:
                return None
            used=list(store.db.execute("SELECT id FROM operational WHERE id>=? AND id<? LIMIT ?",(SEEN,SEEN+"\uffff",CAP)))
            if len(used)>=CAP:
                return None  # Never evict an execution key to make it runnable again.
            proof={"forecast":forecast_id,"comparison":comparison_id,"comparison_hash":digest(comparison),
                   "execution":phase["execution"],"session":session_id,"start_hash":phase["start_hash"],
                   "verdict":comparison["comparison"]}
            # Equality consumes the exact execution identity too. Do not allow
            # a deliberately changed forecast to generate a mismatch on replay.
            if comparison["comparison"]=="equal":
                store.put("operational",key,proof)
                return None
            event=CognitiveEvent(SOURCE,"prediction_error",{"execution":phase["execution"],"scope":SUMMARY_SCOPE},
                    provenance={"private":True,"local_document":True},confidence=1.,novelty=0.)
            event_id=store.emit(event)
            store.put("operational",key,{**proof,"event_id":event_id,"event_hash":_event_hash(store.get("events",event_id))})
            return event_id
    except (KeyError,TypeError,ValueError,AttributeError,LookupError,ArithmeticError):
        return None


def _event_hash(event):
    return digest({k:event.get(k) for k in ("id","source","event_type","content","provenance","_local_experience")})


def verify(app,event_id,event):
    try:
        if (not event or event["id"]!=event_id or event["source"]!=SOURCE or event["event_type"]!="prediction_error"
                or event.get("_local_experience") is not True or not event["provenance"].get("private")):
            return None,"prediction_event_not_local"
        if not enabled(app):
            return None,"prediction_reflection_disabled"
        execution=event["content"]["execution"]
        saved=app.store.get("operational",SEEN+execution,{})
        if (saved.get("event_id")!=event_id or saved.get("event_hash")!=_event_hash(event)
                or saved.get("execution")!=execution or saved.get("verdict")!="different"):
            return None,"prediction_event_missing_local_execution_seal"
        observed=_observation(app,saved["session"],saved["forecast"],saved["comparison"])
        if not observed:
            return None,"prediction_event_evidence_stale_or_unverified"
        phase,comparison,summary=observed
        if phase["start_hash"]!=saved["start_hash"] or digest(comparison)!=saved["comparison_hash"]:
            return None,"prediction_event_commit_mismatch"
        return summary,"verified_local_calculation_mismatch"
    except (KeyError,TypeError,ValueError,AttributeError,LookupError,ArithmeticError):
        return None,"prediction_event_malformed_local_evidence"


def stamp(store,event_id,event,status,reason):
    with store.local_experience():
        store.put("events",event_id,{**event,"status":status,"reason":reason})


def queue(app,event_id,event):
    summary,reason=verify(app,event_id,event)
    if summary and app.store.get("operational",CLAIM+event["content"]["execution"]):
        summary,reason=None,"prediction_event_already_claimed"
    stamp(app.store,event_id,event,QUEUED if summary else "processed",reason)
