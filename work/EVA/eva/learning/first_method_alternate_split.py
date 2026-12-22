"""Fixed compare-side prepare/commit and data-only model packet boundary.

Callers, not these value objects, must authenticate process roles and carry the
expected transport/model identity. A content hash is not a signature or lease.
The model-side process receives ONLY the public JSON returned by prepare.
"""
from dataclasses import dataclass
from time import time

from ..first_alternate_wire import (_EXPECT_LABEL, _packet, _parse, _RESPONSE, _uuid,
                                    parse_public, response_from_model)
from ..kernel import canonical, digest, uid
from .first_method_alternate import Alternate, KIND, _scope, verified_alternate
from .method_lifecycle import _hex
from .method_selection_binding import bind_first

_OFFER = ":sealed-offer"
_OFFER_KIND = "private_founder_alternate_offer"
FOLLOWUP_KIND = "private_founder_measured_followup_choice"

@dataclass(frozen=True)
class SealedOffer:
    key: str
    sha256: str




def _may_run(admitted):
    if not callable(admitted) or admitted() is not True:
        raise PermissionError("first_alternate_role_not_admitted")




def _inventory(store,seal,catalog,family,sourcepack,followup,*,post_measurement=None):
    ctx=_scope(store,seal,catalog,family,sourcepack)
    if ctx is None:
        raise PermissionError("first_alternate_origin_not_current")
    key,plans,measured,initial=ctx
    if post_measurement is not None:
        if not followup or post_measurement not in measured or post_measurement==initial:
            raise PermissionError("measured_followup_missing_exact_current_measurement")
        measured={ref:plan for ref,plan in measured.items() if ref!=post_measurement}
    previous=predecessor=terminal_sha=None
    round_number=1
    if followup:
        from .standing_method_review import measured_nonadoptions
        prior=verified_alternate(store,seal,catalog,family,sourcepack)
        if prior is None:
            raise PermissionError("measured_followup_needs_one_bound_terminal")
        # Every continuation is keyed by its own exact predecessor terminal.
        # Stop at the first outstanding decision or empty slot; never replay a
        # consumed offer. The finite inventory is also the maximum chain length.
        for depth in range(len(plans)):
            round_number=depth+2
            rows=measured_nonadoptions(store,2,review=prior.decision_sha256)
            if len(rows)!=1:
                raise PermissionError("measured_followup_needs_one_bound_terminal")
            terminal,record=rows[0]
            plan=prior.selection.plan_hash
            previous=next((p["stages"] for p in plans if digest(p)==plan),None)
            terminal_ref=digest(terminal)
            if previous is None or terminal_ref in measured:
                raise PermissionError("measured_followup_duplicate_or_invalid_predecessor")
            key=key[:key.rindex(":")+1]+digest([key,"measured-followup/1",terminal,record])
            measured={**measured,terminal_ref:plan}
            predecessor,terminal_sha=prior.decision_sha256,digest(rows[0])
            row=store.get("operational",key)
            if not isinstance(row,dict) or row.get("status")!="selected":
                break
            refset=row.get("observations_at_choice")
            if (type(refset) is not list or len(refset)!=len(set(ref for ref in refset if _hex(ref)))
                    or any(not _hex(ref) or ref not in measured for ref in refset)
                    or terminal_ref not in refset):
                raise PermissionError("measured_followup_historical_roster_changed")
            tried={measured[ref] for ref in refset}
            frozen=[p for p in plans if digest(p) not in tried]
            historical=_check_measured_choice(store,seal,catalog,family,sourcepack,key,row,
                                               frozen,refset,initial,previous)
            if historical is None:
                raise PermissionError("measured_followup_historical_choice_changed")
            if not measured_nonadoptions(store,1,review=historical.decision_sha256):
                break
            if sum(plan_hash==historical.selection.plan_hash and ref not in refset
                   for ref,plan_hash in measured.items())!=1:
                raise PermissionError("measured_followup_predecessor_requires_exact_measurement")
            prior=historical
        else:
            raise PermissionError("measured_followup_chain_out_of_scope")
    tried=set(measured.values())
    return key,[p for p in plans if digest(p) not in tried],sorted(measured),initial,previous,predecessor,terminal_sha,round_number


def prepare(store,seal,catalog,family,sourcepack,*,admitted,deadline_seconds,followup=False):
    """Protected read/prepare role; one open offer per exact measured origin."""
    if type(deadline_seconds) is not int or not 1<=deadline_seconds<=90:
        raise ValueError("first_alternate_deadline_bounds")
    _may_run(admitted)
    with store.transaction(), store.local_experience():
        key,plans,retained,initial,previous,_,_,_=_inventory(store,seal,catalog,family,sourcepack,followup)
        if not plans or store.get("operational",key) is not None or (
                store.get("operational",key+_OFFER) is not None):
            return None
        request=uid()
        packet=canonical(_packet(family,request,plans,previous))
        parse_public(packet)
        now=int(time())
        offer={"kind":_OFFER_KIND,"_local_experience":True,"adoption_allowed":False,
               "teacher_evidence":False,"grants_training_authority":False,
               "request_id":request,"packet_sha256":digest(packet),"family":family,
               "sourcepack_sha256":sourcepack,"initial_observation":initial,
               "retained":retained,"menu_sha256":digest(plans),"born":now,"expires":now+deadline_seconds}
        _may_run(admitted)
        store.put("operational",key+_OFFER,offer)
        return SealedOffer(key,digest([key,offer])),packet


def commit(store,seal,catalog,family,sourcepack,expected,raw,*,admitted,authenticated_model,approved_model,followup=False):
    """Protected commit role: require the original lease and transport identity.

    authenticated_model is from the role/bound provider, never from raw. The
    protected orchestrator must verify caller identity and authenticated_model
    separately; these two string arguments do not provide that authentication.
    """
    if (type(expected) is not SealedOffer or not _hex(expected.sha256)
            or type(authenticated_model) is not str or not 1<=len(authenticated_model)<=160
            or authenticated_model!=approved_model):
        raise PermissionError("first_alternate_bad_protected_commit_coordinates")
    response=_parse(raw)
    if (set(response)!={"format","request","packet_sha256","choice"}
            or response["format"]!=_RESPONSE or not _uuid(response["request"])
            or not _hex(response["packet_sha256"]) or type(response["choice"]) is not str
            or (response["choice"]!="none" and not _EXPECT_LABEL.fullmatch(response["choice"]))):
        raise ValueError("first_alternate_bad_model_response")
    _may_run(admitted)
    with store.transaction(), store.local_experience():
        key,plans,retained,initial,previous,_,_,_=_inventory(store,seal,catalog,family,sourcepack,followup)
        info=store.get("operational",key+_OFFER,{})
        if (key!=expected.key or digest([key,info])!=expected.sha256 or store.get("operational",key) is not None
                or not plans or info.get("kind")!=_OFFER_KIND or info.get("_local_experience") is not True
                or any(info.get(k) is not False for k in ("adoption_allowed","teacher_evidence",
                                                        "grants_training_authority"))
                or (info.get("family"),info.get("sourcepack_sha256"),info.get("initial_observation"),
                    info.get("retained"),info.get("menu_sha256"))!=(family,sourcepack,initial,retained,digest(plans))
                or type(info.get("born")) is not int or type(info.get("expires")) is not int
                or not 1<=info["expires"]-info["born"]<=90 or not info["born"]<=time()<info["expires"]
                or (info.get("request_id"),info.get("packet_sha256"))!=(response["request"],response["packet_sha256"])):
            raise PermissionError("first_alternate_offer_changed_expired_or_consumed")
        packet=canonical(_packet(family,info["request_id"],plans,previous))
        if digest(packet)!=response["packet_sha256"]:
            raise PermissionError("first_alternate_packet_binding_changed")
        ids={f"P{i}":p for i,p in enumerate(plans,1)}
        choice=response["choice"]
        if choice!="none" and choice not in ids:
            raise ValueError("first_alternate_choice_not_offered")
        row={"kind":FOLLOWUP_KIND if followup else KIND,"_local_experience":True,"family":family,"model":authenticated_model,
             "request_id":info["request_id"],"menu_sha256":info["menu_sha256"],"observations_at_choice":retained,
             "request_sha256":digest([key,info["request_id"],info["menu_sha256"],retained]),
             "sealed_offer_sha256":expected.sha256,"provider_response_sha256":digest(raw),
             "adoption_allowed":False,"teacher_evidence":False,"grants_training_authority":False,
             "status":"declined" if choice=="none" else "selected"}
        selected=None
        if choice!="none":
            selected=bind_first(store,seal,digest(ids[choice]),catalog)
            row.update(intent_sha256=selected.intent_hash,plan_sha256=selected.plan_hash)
        _may_run(admitted)
        if not info["born"]<=time()<info["expires"]:
            raise PermissionError("first_alternate_offer_expired_in_commit")
        store.put("operational",key,row)
        return Alternate(key,digest([key,row]),selected) if selected is not None else None


def verify_retained_commit(store,key,row,frozen_menu,previous=None):
    """Repeat exact packet/decision binding after shutdown; no expiry replay."""
    offer=store.get("operational",key+_OFFER,{})
    if (type(offer) is not dict or offer.get("kind")!=_OFFER_KIND
            or offer.get("_local_experience") is not True
            or any(offer.get(k) is not False for k in ("adoption_allowed","teacher_evidence",
                                                     "grants_training_authority"))
            or digest([key,offer])!=row.get("sealed_offer_sha256")
            or (offer.get("request_id"),offer.get("family"),offer.get("menu_sha256"),offer.get("retained"))
               != (row.get("request_id"),row.get("family"),digest(frozen_menu),row.get("observations_at_choice"))):
        return False
    ids=[f"P{i}" for i,plan in enumerate(frozen_menu,1) if digest(plan)==row.get("plan_sha256")]
    if len(ids)!=1:
        return False
    packet=canonical(_packet(row["family"],row["request_id"],frozen_menu,previous))
    if digest(packet)!=offer.get("packet_sha256"):
        return False
    reply=response_from_model(packet,{"choice":ids[0]})
    return digest(reply)==row.get("provider_response_sha256")


@dataclass(frozen=True)
class MeasuredFollowup:
    """Reopened selected plan and predecessor; never an evaluation grant."""
    alternate: Alternate
    predecessor_decision: str
    predecessor_terminal_sha256: str
    round_number: int


def verified_measured_followup(store,seal,catalog,family,sourcepack):
    """Verify the stopped profile's second choice before requesting new custody.

    The protected caller must additionally attest the profile pin and the
    independent evaluator must reserve a fresh, disjoint cohort. This is never
    accepted by the existing first-round authorizer as a replacement decision.
    """
    return _read_measured_followup(store,seal,catalog,family,sourcepack)


def corroborate_measured_followup(store,seal,catalog,family,sourcepack,*,expected,measurement_key):
    """Readback only: compare a previously pinned choice after its own comparison.

    The protected caller must supply its live, independently measured receipt
    key, not a key queried from the profile, a model, or an external request.
    This establishes continuity, not evaluator identity or signing authority.
    """
    from .first_method_alternate import _observation
    from .prospective_method_admission import RESULT_PREFIX
    if (type(expected) is not MeasuredFollowup or type(measurement_key) is not str
            or not measurement_key.startswith(RESULT_PREFIX)
            or not _hex(measurement_key[len(RESULT_PREFIX):])):
        return False
    with store.transaction():
        record=store.get("operational",measurement_key)
        if (_observation(measurement_key,record) is None
                or record["plan_hash"]!=expected.alternate.selection.plan_hash):
            return False
        return _read_measured_followup(store,seal,catalog,family,sourcepack,
            post_measurement=digest(measurement_key))==expected


def _check_measured_choice(store,seal,catalog,family,sourcepack,key,row,plans,retained,initial,previous):
    if (type(row) is not dict or row.keys()!={
            "kind","_local_experience","family","model","request_id","menu_sha256",
            "observations_at_choice","request_sha256","sealed_offer_sha256",
            "provider_response_sha256","adoption_allowed","teacher_evidence",
            "grants_training_authority","status","intent_sha256","plan_sha256"}
            or row["kind"]!=FOLLOWUP_KIND or row["status"]!="selected"
            or row["_local_experience"] is not True or row["family"]!=family
            or any(row[name] is not False for name in (
                "adoption_allowed","teacher_evidence","grants_training_authority"))
            or type(row["model"]) is not str or not 1<=len(row["model"])<=160
            or not _uuid(row["request_id"])
            or not all(_hex(row[name]) for name in (
                "plan_sha256","intent_sha256","sealed_offer_sha256","provider_response_sha256"))
            or row["observations_at_choice"]!=retained or initial not in retained
            or row["menu_sha256"]!=digest(plans)
            or row["request_sha256"]!=digest([key,row["request_id"],row["menu_sha256"],retained])
            or not verify_retained_commit(store,key,row,plans,previous)):
        return None
    offer=store.get("operational",key+_OFFER,{})
    if (offer.get("sourcepack_sha256"),offer.get("initial_observation"))!=(sourcepack,initial):
        return None
    selection=bind_first(store,seal,row["plan_sha256"],catalog)
    if row["intent_sha256"]!=selection.intent_hash:
        return None
    return Alternate(key,digest([key,row]),selection)


def _read_measured_followup(store,seal,catalog,family,sourcepack,*,post_measurement=None):
    with store.transaction():
        try:
            key,plans,retained,initial,previous,predecessor,terminal_sha,round_number=_inventory(
                store,seal,catalog,family,sourcepack,True,post_measurement=post_measurement)
            selected=_check_measured_choice(store,seal,catalog,family,sourcepack,key,
                store.get("operational",key),plans,retained,initial,previous)
        except (PermissionError,ValueError,TypeError,KeyError,AttributeError):
            return None
        if selected is None:
            return None
        return MeasuredFollowup(selected,predecessor,terminal_sha,round_number)
