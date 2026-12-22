"""Detached authenticated reads, with a trusted host-supplied adapter only.

The optional trusted EVA host injects adapters before startup. Observation,
conversation, sync, and model tools cannot use or bind the service. The
request capability accepts only an exact, previously issued owner grant.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from math import isfinite
import re
import sqlite3
import time
from typing import Awaitable, Callable
from uuid import uuid4

from .kernel import digest

OPERATIONS = frozenset({"read_record", "read_metadata"})
MAX_ADAPTERS = 8
MAX_GRANTS = 128
MAX_PENDING = 4
MAX_RESULTS = 16
MAX_TTL = 3600
MAX_CALL_SECONDS = 10.
MAX_BYTES = 16_384
_GRANT = "authenticated-read-grant:"
_EPOCH = "authenticated-read-broker-epoch"
_KIND = "owner_authenticated_read_once_v1"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z", re.ASCII)
_TOKEN = re.compile(r"[0-9a-f]{32}\Z", re.ASCII)
_SCOPE = ("service", "account", "operation", "object_id")


def _opaque(value, pattern=_ID):
    return type(value) is str and bool(pattern.fullmatch(value))


def _scope_ok(scope):
    return (all(_opaque(scope[key]) for key in _SCOPE)
            and scope["operation"] in OPERATIONS)


def _metadata(status):
    return {"status": status, "scope": "authenticated_read_local_only"}


def _finite_times(*values):
    try:
        return all(type(value) in (int,float) and isfinite(value) for value in values)
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class AdapterRequest:
    """The trusted adapter receives only its pre-approved read tuple."""
    service: str
    account: str
    operation: str
    object_id: str


@dataclass(frozen=True, slots=True)
class AdapterResult:
    """Opaque text data for the owner, not a command or a model response."""
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class Binding:
    """Trusted host registration. No endpoint URL, cookie, key or login API."""
    service: str
    account: str
    revision: str
    operations: frozenset[str]
    read: Callable[[AdapterRequest], Awaitable[AdapterResult]] = field(repr=False)


class _Service:
    def __init__(self, store, bindings, clock, lease_clock):
        if type(bindings) not in (tuple,list) or len(bindings)>MAX_ADAPTERS:
            raise ValueError("invalid_adapter_catalogue")
        self.store=store
        self.clock=clock
        self.lease_clock=lease_clock
        self.connection=store.db
        self.stopped=False
        # Permission rows are local bookkeeping, never a source of owner
        # authority. An old SQLite image cannot reconstruct this live state.
        self.live={}
        self.leases={}
        self.pending={}
        self.private={}
        self.bindings={}
        for entry in bindings:
            if (type(entry) is not Binding or not all(_opaque(v) for v in
                    (entry.service,entry.account,entry.revision)) or
                    type(entry.operations) is not frozenset or not 1<=len(entry.operations)<=len(OPERATIONS)
                    or any(type(op) is not str for op in entry.operations)
                    or not entry.operations<=OPERATIONS or not callable(entry.read)):
                raise ValueError("invalid_adapter_binding")
            key=(entry.service,entry.account)
            if key in self.bindings:
                raise ValueError("duplicate_adapter_binding")
            self.bindings[key]=entry
        self.owner_id=store.identity()["id"] if self.bindings else None
        self.epoch=uuid4().hex if self.bindings else None
        if self.epoch:
            with store.transaction():
                state=store.rows("permissions",MAX_GRANTS+1,kind=_KIND)
                if len(state)>MAX_GRANTS:
                    raise ValueError("authenticated_read_metadata_limit")
                store.put("operational",_EPOCH,self._epoch_record())
                for key,row in state:
                    if (type(row) is dict and _opaque(row.get("id"),_TOKEN)
                            and key==_GRANT+row["id"] and row.get("owner")==self.owner_id
                            and row.get("state") in {"ready","running","complete"}):
                        store.put("permissions",key,{**row,"state":"interrupted"})
        # No store writes, discovery, adapter calls or ambient permissions if
        # the host has not injected an explicit adapter catalogue.

    def _epoch_record(self):
        return {"epoch":self.epoch,"identity":self.owner_id}

    def active(self):
        return (not self.stopped and self.epoch is not None and self.store.db is self.connection
                and self.store.identity()["id"]==self.owner_id
                and self.store.get("operational",_EPOCH)==self._epoch_record())

    def _binding(self, scope):
        entry=self.bindings.get((scope["service"],scope["account"]))
        return entry if entry and scope["operation"] in entry.operations else None

    def _record(self, token):
        v=self.store.get("permissions",_GRANT+token)
        if (type(v) is not dict or v.get("id")!=token or v.get("kind")!=_KIND
                or v.get("owner")!=self.owner_id or v.get("authorization_epoch")!=self.epoch):
            return None
        return v

    def lookup(self, token):
        v=self._record(token)
        return v if v is not None and self.live.get(token)==v else None

    def remaining(self, row):
        now,tick=self.clock(),self.lease_clock()
        begin,end=row.get("issued_at"),row.get("expires_at")
        lease=self.leases.get(row["id"])
        if (lease is None or not _finite_times(now,tick,begin,end)
                or not 0<end-begin<=MAX_TTL or not begin<=now<end
                or not lease[0]<=tick<lease[1]):
            return 0.
        return min(end-now,lease[1]-tick)

    def _discard(self, token, *, cancel=False):
        self.live.pop(token,None)
        self.leases.pop(token,None)
        self.private.pop(token,None)
        if cancel and (job:=self.pending.get(token)) is not None:
            job.cancel()

    def _expire(self, row, *, cancel=False):
        # Within an authority-checked transaction. Remove RAM authority even
        # if the audit write fails or the old SQLite row ever reappears.
        token=row["id"]
        self._discard(token,cancel=cancel)
        self.store.put("permissions",_GRANT+token,{**row,"state":"expired"})

    def grant(self, scope, ttl):
        if (not _scope_ok(scope) or type(ttl) is not int or not 1<=ttl<=MAX_TTL):
            raise ValueError("invalid_authenticated_read_scope")
        if self.stopped:
            raise PermissionError("authenticated_read_unavailable")
        with self.store.transaction():
            entry=self._binding(scope) if self.active() else None
            if entry is None:
                raise PermissionError("authenticated_read_unavailable")
            if len(self.live)>=MAX_GRANTS or len(self.store.rows("permissions",MAX_GRANTS,kind=_KIND))>=MAX_GRANTS:
                raise ValueError("authenticated_read_metadata_limit")
            token=uuid4().hex
            now,tick=self.clock(),self.lease_clock()
            if (not _finite_times(now,tick) or not _finite_times(now+ttl,tick+ttl)
                    or not now<now+ttl or not tick<tick+ttl):
                raise ValueError("invalid_read_clock")
            grant={"kind":_KIND,"id":token,"owner":self.owner_id,"authorization_epoch":self.epoch,
                   "scope_hash":digest([scope,entry.revision]),
                   "issued_at":now,"expires_at":now+ttl,"state":"ready"}
            self.store.put("permissions",_GRANT+token,grant)
        self.live[token]=grant
        self.leases[token]=(tick,tick+ttl)
        return token

    def terminate(self, token, state):
        if self.stopped or not _opaque(token,_TOKEN):
            return False
        with self.store.transaction():
            g=self.lookup(token) if self.active() else None
            if not g or g.get("state") not in {"ready","running","complete"}:
                return False
            if not self.remaining(g):
                self._expire(g,cancel=True)
                return False
            self.store.put("permissions",_GRANT+token,{**g,"state":state})
        self._discard(token,cancel=True)
        return True

    def _purge_buffers(self):
        for key,value in list(self.private.items()):
            r=self.lookup(key)
            if (not r or r.get("state")!="complete" or r.get("attempt")!=value[0]
                    or r.get("attempt_epoch")!=self.epoch):
                self._discard(key)
            elif not self.remaining(r):
                self._expire(r)

    def take(self, token):
        if self.stopped or not _opaque(token,_TOKEN):
            return None
        with self.store.transaction():
            if not self.active():
                self._discard(token)
                return None
            self._purge_buffers()
            r=self.lookup(token)
            if r and not self.remaining(r):
                self._expire(r,cancel=True)
                return None
            raw=self.private.get(token)
            if not raw or not r:
                return None
            # A fresh binding is still required on the owner delivery path.
            entry=self._binding(raw[1])
            if not entry or r.get("scope_hash")!=digest([raw[1],entry.revision]):
                self._discard(token)
                return None
            self.store.put("permissions",_GRANT+token,{**r,"state":"delivered"})
        self._discard(token)
        return AdapterResult(raw[2])

    async def submit(self, draft):
        if (self.stopped or type(draft) is not dict or draft.keys()!=set(_SCOPE)|{"grant"}
                or not _opaque(draft.get("grant"),_TOKEN)):
            return _metadata("unavailable")
        scope={k:draft[k] for k in _SCOPE}
        token=draft["grant"]
        if not _scope_ok(scope) or not self.bindings:
            return _metadata("unavailable")
        with self.store.transaction():
            g=self.lookup(token) if self.active() else None
            entry=self._binding(scope)
            if (not entry or not g or g.get("state")!="ready" or
                    g.get("scope_hash")!=digest([scope,entry.revision])):
                return _metadata("unavailable")
            left=self.remaining(g)
            if not left:
                self._expire(g)
                return _metadata("unavailable")
            self._purge_buffers()
            live=len(self.pending)
            if live>=MAX_PENDING or len(self.private)+live>=MAX_RESULTS:
                return _metadata("busy")
            claim={**g,"state":"running","attempt":uuid4().hex,"attempt_epoch":self.epoch}
            self.store.put("permissions",_GRANT+token,claim)
        self.live[token]=claim
        # No transaction or model event spans an await. Final reply authority
        # is checked from committed storage, not from the admission copy alone.
        async def call_once():
            # A release/revoke/restart may have happened before this task
            # receives its first turn. Recheck immediately before the call.
            with self.store.transaction():
                current=self.lookup(token) if self.active() else None
                if (current!=claim or self._binding(scope) is not entry):
                    raise PermissionError("authenticated_read_unavailable")
                expired=not self.remaining(claim)
                if expired:
                    self._expire(claim)
            if expired:
                raise PermissionError("authenticated_read_unavailable")
            return await entry.read(AdapterRequest(**scope))
        job=asyncio.create_task(call_once())
        self.pending[token]=job
        job.add_done_callback(self._absorb)
        status, payload="failed",None
        try:
            done,_=await asyncio.wait((job,),timeout=min(MAX_CALL_SECONDS,left))
            if not done:
                status="timed_out"
                job.cancel()
            elif job.cancelled():
                status="cancelled"
            else:
                result=job.result()
                if (type(result) is AdapterResult and type(result.text) is str and
                        len(result.text)<=MAX_BYTES and 0<len(result.text.encode("utf-8"))<=MAX_BYTES):
                    status,payload="complete",result.text
        except asyncio.CancelledError:
            job.cancel()
            self._finish(token,claim,scope,"cancelled",None)
            raise
        except Exception:
            # Do not include arbitrary connector errors, account data, or raw
            # content in logs, metadata, cognition events or datastore rows.
            status,payload="failed",None
        finally:
            # A timed-out adapter that ignores cancellation still consumes a
            # local slot until it exits. Never create a second request for it.
            if job.done():
                self.pending.pop(token,None)
            else:
                def release(done):
                    if self.pending.get(token) is done:
                        self.pending.pop(token,None)
                job.add_done_callback(release)
        return self._finish(token,claim,scope,status,payload)

    @staticmethod
    def _absorb(job):
        # Retrieve the exception of an abandoned late task without recording it.
        if not job.cancelled():
            job.exception()

    def _finish(self, token, claim, scope, status, payload):
        if self.stopped:
            return _metadata("unavailable")
        try:
            with self.store.transaction():
                if not self.active():
                    return _metadata("unavailable")
                r=self.lookup(token)
                if r!=claim:
                    # This lookup can expose only a fixed terminal status
                    # for this precise attempt, never permission or content.
                    ended=self._record(token)
                    if ended and ended.get("attempt")==claim["attempt"] and ended.get("state") in {"revoked","cancelled","expired"}:
                        return _metadata(ended["state"])
                    return _metadata("unavailable")
                entry=self._binding(scope)
                if not entry or r.get("scope_hash")!=digest([scope,entry.revision]):
                    status="interrupted"
                elif not self.remaining(r):
                    self._expire(r)
                    return _metadata("expired")
                result={**r,"state":status}
                self.store.put("permissions",_GRANT+token,result)
            if status=="complete":
                self.live[token]=result
                self.private[token]=(r["attempt"],scope,payload)
            else:
                self._discard(token)
            return _metadata(status)
        except (ValueError,sqlite3.Error):
            return _metadata("unavailable")

    def stop(self):
        # Close the gate in memory before I/O or callback cancellation. Even
        # if the store is closed or SQLite cannot record the reason, this
        # owner capability can never become active again.
        if self.stopped:
            return False
        self.stopped=True
        previous,self.live=self.live,{}
        self.leases.clear()
        self.private.clear()
        for job in tuple(self.pending.values()):
            job.cancel()
        if self.epoch is None or self.store.db is not self.connection:
            return True
        try:
            with self.store.transaction():
                if (self.store.identity()["id"]==self.owner_id
                        and self.store.get("operational",_EPOCH)==self._epoch_record()):
                    for token,row in previous.items():
                        if self._record(token)==row:
                            self.store.put("permissions",_GRANT+token,{**row,"state":"interrupted"})
                    self.store.put("operational",_EPOCH,{**self._epoch_record(),"host_state":"stopped"})
        except (ValueError,sqlite3.Error):
            pass
        return True


class Reader:
    """The only limited callable that a future model tool could wrap."""
    __slots__=("_service",)

    def __init__(self, service):
        self._service=service

    async def submit(self, request):
        try:
            return await self._service.submit(request)
        except (ValueError,sqlite3.Error):
            return _metadata("unavailable")


class OwnerReads:
    """Keep this capability in the trusted host, not in chat or model tools."""
    __slots__=("_service",)

    def __init__(self, service):
        self._service=service

    def authorize(self, *, service, account, operation, object_id, ttl_seconds=60):
        return self._service.grant(dict(service=service,account=account,operation=operation,object_id=object_id),ttl_seconds)

    def revoke(self, grant):
        return self._service.terminate(grant,"revoked")

    def cancel(self, grant):
        return self._service.terminate(grant,"cancelled")

    def take_result(self, grant):
        return self._service.take(grant)

    def stop(self):
        """Irreversibly stop this embedding host's session on its owning loop."""
        return self._service.stop()


def setup(store, bindings=(), *, clock=time.time, lease_clock=time.monotonic):
    """Trusted host factory (no model-facing constructor/registration path).

    Each live catalogue starts a fresh owner authorization session. Grants
    require this session's exact in-memory state, binding and unexpired
    scope. Both wall-clock and process-local monotonic deadlines apply;
    expiry observed anywhere on the authority path is final. Restart,
    rebinding and backup recovery require explicit regrant:
    SQLite retains only non-authoritative local metadata, never a result
    body. No external operation already invoked is undone. A dishonest
    trusted host or adapter and process-memory rollback are not contained.
    """
    service=_Service(store,bindings,clock,lease_clock)
    return Reader(service),OwnerReads(service)

