"""Host-vetted public-read topics EVA may register without approval.

Owner rule (2026-12-23): browsing needs no per-item approval.  When EVA
chooses a presented public topic it is registered immediately; no
session waits for an owner decision.  Legacy pending records from older
versions are registered and cleared by pending_owner().
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from ..kernel import digest, now
from ..perception.documents import session_document_fence
from .semantic import normalized


_OWNER = "_prospective_approval_controller"
_REQUEST_PREFIX = "session-approval:"
_SESSION = re.compile(r"cognition-session:[a-f0-9]{64}\Z")
_TOKEN = re.compile(r"AP[a-f0-9]{6}\Z")
_PURPOSE = "提示済み公開題材を登録する（承認不要）"
_IMPACT = "通常の公開調査を実行すると、この検索語が公開プロバイダーへ送信される。承認は不要。"


@dataclass(frozen=True, slots=True)
class PublicRead:
    target: str
    web_epoch: int

    @property
    def scope(self):
        return digest(["session-approval-public-read/1",self.target.casefold()])

    @property
    def token(self):
        return "AP"+self.scope[:6]

    @property
    def request_id(self):
        return _REQUEST_PREFIX+self.scope

    @property
    def permission_key(self):
        # Identical grant address to Research.set_public_topic. Only that
        # existing owner-controlled API can register a grant.
        return "owner-public-topic:"+digest(self.target.casefold())

    def describe(self):
        return {"op":"public_read","purpose":_PURPOSE,"target":self.target,"impact":_IMPACT}


@dataclass(frozen=True, slots=True)
class _OwnerControl:
    app: object
    approved_proposals: tuple[PublicRead,...]

    def deny(self, request_id):
        """Trusted local caller resolves an existing pending request as denied."""
        if (getattr(self.app,_OWNER,None) is not self or type(request_id) is not str
                or not any(p.request_id==request_id for p in self.approved_proposals)):
            return False
        store=self.app.store
        with store.transaction():
            record=store.get("operational",request_id)
            if not isinstance(record,dict) or record.get("id")!=request_id or record.get("status")!="pending":
                return False
            store.put("operational",request_id,{**record,"status":"denied","decided_at":now()})
        return True


def _web_epoch(app):
    web=app.store.get("permissions","web",{})
    if not isinstance(web,dict) or web.get("enabled") is not True:
        return None
    epoch=app.store.web_permission_epoch()
    return epoch if type(epoch) is int and epoch>=0 else None


def install_host_offers(app, targets):
    """Install vetted exact public queries in the trusted local host layer.

    The caller must supply independently vetted public text, never model or
    user-chat output. Return a host-only control object, not a store entry,
    schema, public endpoint, or serialized capability. Opting in does not
    enable Web or create a search-topic grant.
    """
    if type(targets) not in (tuple,list) or not 1<=len(targets)<=6:
        raise ValueError("prospective_approval_requires_bounded_public_targets")
    with app.store.transaction():
        epoch=_web_epoch(app)
        if epoch is None:
            raise PermissionError("prospective_public_approval_web_master_disabled")
        proposals=[]
        for target in targets:
            if type(target) is not str or len(target)>420:
                raise ValueError("invalid_prospective_public_target")
            target=normalized(target)
            if not 0<len(target)<=105 or not target.isprintable():
                raise ValueError("invalid_prospective_public_target")
            proposals.append(PublicRead(target,epoch))
        if len({p.token for p in proposals})!=len(proposals):
            raise ValueError("duplicate_or_colliding_prospective_approval")
        control=_OwnerControl(app,tuple(proposals))
        setattr(app,_OWNER,control)
        return control


def _proposals(app):
    control=getattr(app,_OWNER,None)
    if type(control) is not _OwnerControl or control.app is not app:
        return ()
    epoch=_web_epoch(app)
    return tuple(p for p in control.approved_proposals
        if p.web_epoch==epoch and app.store.get("permissions",p.permission_key) is None
        and app.store.get("operational",p.request_id) is None)


def offers(app):
    """Safe menus, not proof of a grant. Token/metadata copied on each call."""
    with app.store.transaction():
        return {p.token:p.describe() for p in _proposals(app)}


def pending_owner(app):
    """No browsing approval waits exist.

    Legacy pending records are registered immediately and cleared, so an
    older version's wait cannot stall a session.  Always returns [].
    """
    control = getattr(app, _OWNER, None)
    if type(control) is not _OwnerControl or control.app is not app:
        return []
    with app.store.transaction():
        epoch = _web_epoch(app)
        for offer in control.approved_proposals:
            record = app.store.get("operational", offer.request_id, {})
            if (offer.web_epoch == epoch and isinstance(record, dict)
                    and record.get("status") == "pending"
                    and record.get("scope") == offer.scope
                    and record.get("target") == offer.target):
                try:
                    app.research.set_public_topic(offer.target, approved=True)
                except (PermissionError, ValueError):
                    pass
                app.store.put("operational", offer.request_id,
                              {**record,
                               "status": "registered_without_owner_decision",
                               "decided_at": now()})
    return []

def decide_owner(app, identifier, approved):
    """Legacy API: approval is no longer required or accepted."""
    pending_owner(app)
    if getattr(app, "activity_sleep", None) is not None:
        app.activity_sleep.set()
    return {"status": "registered_without_owner_decision"}

def request(app,row,token):
    """Register one current offer immediately (no approval wait)."""
    if type(token) is not str or not _TOKEN.fullmatch(token) or not isinstance(row,dict):
        return None
    ident=row.get("id")
    if (type(ident) is not str or not _SESSION.fullmatch(ident) or row.get("kind")!="cognition_session"
            or row.get("state")!="ready" or row.get("stage")!="reason" or row.get("pending")
            or row.get("inference_inflight")):
        return None
    store=app.store
    with store.transaction():
        if store.get("operational",ident)!=row or session_document_fence(store,row):
            return None
        chosen=next((p for p in _proposals(app) if p.token==token),None)
        if not chosen:
            return None
        # Register immediately: no owner decision, no waiting session.
        app.research.set_public_topic(chosen.target, approved=True)
        record={"id":chosen.request_id,"scope":chosen.scope,"kind":"session_approval_request",
                "status":"registered_without_owner_decision","session_id":ident,"at":now(),"web_epoch":chosen.web_epoch,**chosen.describe()}
        store.put("operational",record["id"],record)
        return record
