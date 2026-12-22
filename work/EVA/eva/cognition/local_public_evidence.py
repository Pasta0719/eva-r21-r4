"""One-way, owner-local ingestion of a trusted host's public evidence.

Trust is in the host caller, not in a record's label, a setting, any model
reply, or this checksum. There is no fetcher, URL opener, adapter catalogue,
credential interface, router, or executor here. The local examiner is a
separately injected, trusted in-process callable, never configured from DB.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass
from typing import Awaitable, Callable

from ..kernel import digest
from .grounding import bind, CitationError

TABLE = "local_public_evidence"
SOURCE = "local-public-evidence:"
RECEIPT = "local-public-receipt:"
SOURCE_KIND = "host_local_public_source_v1"
RECEIPT_KIND = "host_local_public_receipt_v1"
SCOPE = "locally_imported_public_text_not_external_authority"
REFLECTION = "host_public_reading"
MAX_SOURCES = 64
MAX_BYTES = 4096
TIMEOUT = 2.
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z", re.ASCII)


def _label(v):
    return type(v) is str and bool(LABEL.fullmatch(v))


def _text(value, limit, *, multiline=False):
    if (type(value) is not str or not value.strip()
            or any(not c.isprintable() and not (multiline and c in "\r\n\t") for c in value)):
        return False
    try:
        return len(value.encode("utf-8")) <= limit
    except UnicodeEncodeError:
        return False


def _body_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class HostReadReceipt:
    """Assigned by a trusted host to an already acquired public excerpt.

    All labels are opaque identifiers, not network locations. No public
    access or remote identity is attested by the checksum alone.
    """
    receipt_id: str
    public_author: str
    public_source: str
    body_sha256: str


class HostIngress:
    def __init__(self, store, *, authority, examiner):
        if not _label(authority) or (examiner is not None and not callable(examiner)):
            raise ValueError("invalid_local_public_authority")
        self.store, self.authority, self.examiner = store, authority, examiner

    def accept(self, receipt, *, title, body):
        if (type(receipt) is not HostReadReceipt
                or not all(_label(x) for x in (receipt.receipt_id, receipt.public_author, receipt.public_source))
                or not _text(title, 180) or not _text(body, MAX_BYTES, multiline=True)
                or type(receipt.body_sha256) is not str or receipt.body_sha256 != _body_hash(body)):
            raise ValueError("invalid_local_public_receipt")
        store = self.store
        owner = store.identity()["id"]
        identity = [owner,self.authority,receipt.public_author,receipt.public_source,title,receipt.body_sha256]
        key = SOURCE + digest(identity)
        claimed = RECEIPT + digest([owner,self.authority,receipt.receipt_id])
        row={"kind":SOURCE_KIND,"scope":SCOPE,"id":key,"owner":owner,"authority":self.authority,
             "public_author":receipt.public_author,"public_source":receipt.public_source,"title":title,
             "body_sha256":receipt.body_sha256,"body":body,"receipt":claimed}
        proof={"kind":RECEIPT_KIND,"owner":owner,"authority":self.authority,
               "receipt_id":receipt.receipt_id,"source":key,"snapshot":digest(row)}
        with store.local_experience(), store.transaction():
            old = store.get("operational",claimed)
            if old is not None:
                if old != proof or store.get("operational",key) != row:
                    raise ValueError("local_public_receipt_conflict")
                return key
            if store.get("operational",key) is not None:
                # A new receipt may not replay or replace a prior snapshot.
                # Do not accept a second, unreserved receipt as an alias.
                raise ValueError("local_public_source_conflict")
            if (len(store.rows("operational",MAX_SOURCES,kind=SOURCE_KIND))>=MAX_SOURCES or
                    len(store.rows("operational",MAX_SOURCES,kind=RECEIPT_KIND))>=MAX_SOURCES):
                raise ValueError("local_public_ledger_limit")
            store.put("operational",key,row)
            store.put("operational",claimed,proof)
        return key

    def source(self, key):
        if type(key) is not str or not key.startswith(SOURCE):
            return None
        store = self.store
        row = store.get("operational",key)
        if (type(row) is not dict or row.get("kind")!=SOURCE_KIND or row.get("scope")!=SCOPE
                or row.get("id")!=key or row.get("owner")!=store.identity()["id"]
                or row.get("authority")!=self.authority
                or not all(_label(row.get(x)) for x in ("public_author","public_source"))
                or not _text(row.get("title"),180) or not _text(row.get("body"),MAX_BYTES,multiline=True)
                or row.get("body_sha256")!=_body_hash(row["body"])):
            return None
        identity=[row[k] for k in ("owner","authority","public_author","public_source","title","body_sha256")]
        receipt_key=row.get("receipt")
        if (key!=SOURCE+digest(identity) or not isinstance(receipt_key,str) or not receipt_key.startswith(RECEIPT)):
            return None
        proof=store.get("operational",receipt_key)
        if (type(proof) is not dict or not _label(proof.get("receipt_id"))
                or RECEIPT+digest([row["owner"],self.authority,proof["receipt_id"]])!=receipt_key
                or proof!={"kind":RECEIPT_KIND,"owner":row["owner"],"authority":self.authority,
                           "receipt_id":proof["receipt_id"],"source":key,"snapshot":digest(row)}):
            return None
        return row


def attach(app, *, authority, examiner: Callable[[dict], Awaitable[dict]] | None = None):
    """Trusted local host entry only; not called from GUI/model/config."""
    host=HostIngress(app.store,authority=authority,examiner=examiner)
    app._trusted_local_public_host=host
    app.activity_sleep.set()
    return host


def host_for(app):
    host=getattr(app,"_trusted_local_public_host",None)
    return host if type(host) is HostIngress and host.store is app.store and host.examiner is not None else None


def pending(app):
    host=host_for(app)
    if host is None:
        return
    store=app.store
    # Bound restart recovery to the staged local ledger. Malformed entries
    # do not themselves acquire a receipt or reach an examiner.
    for (key,) in store.db.execute("""SELECT o.id FROM operational o
            WHERE json_extract(o.body,'$.kind')=?
              AND json_extract(o.body,'$.authority')=?
              AND NOT EXISTS (SELECT 1 FROM operational c
                   WHERE c.id='center-seen:' || ? || ':' || o.id)
            ORDER BY o.updated,o.id LIMIT ?""", (SOURCE_KIND,host.authority,TABLE,MAX_SOURCES)):
        row=host.source(key)
        if row is not None:
            return {"table":TABLE,"record":key,"content":digest(row),
                    "label":row["title"],"experience":"","refs":[],"depth":0}


def checked(app, seed):
    host=host_for(app)
    if (host is None or seed.get("table")!=TABLE or app.closed
            or not app.settings["background_enabled"] or not app.settings["background_reasoning"]):
        return None,None
    row=host.source(seed.get("record"))
    if row is None or digest(row)!=seed.get("content"):
        return None,None
    return host,row


def execution_revision(store):
    """Use the same persisted setting row for STOP and restart fate.

    A stop followed by an immediate re-enable must not release a result
    already buffered in the previous settings revision.
    """
    row=store.db.execute("SELECT rowid,updated FROM operational WHERE id='settings'").fetchone()
    return tuple(row) if row is not None else ()


def packet(row):
    body=row["body"]
    offset=0
    for number, line in enumerate(body.splitlines(keepends=True),1):
        cleaned=line.rstrip("\r\n")
        visible=cleaned.lstrip()
        if visible:
            offset+=len(cleaned)-len(visible)
            excerpt=visible[:300]
            break
        offset+=len(line)
    else:
        raise ValueError("empty_local_public_evidence")
    ref={"id":"P1","file":row["title"],"text":excerpt,"line":number,
         "origin":SCOPE,"author":row["public_author"],"source":row["public_source"]}
    return {"sources":[ref],"available_actions":["wait","finish"],"scope":SCOPE},offset


async def examine(host, view):
    async with asyncio.timeout(TIMEOUT) as deadline:
        draft=await host.examiner(view)
    # A cancellation-insensitive host callback does not earn a late commit.
    return None if deadline.expired() else draft


def bounded_interpretation(reply, row, view, start):
    if (type(reply) is not dict or set(reply)!={"action","source","quote","understanding","question"}
            or not all(_text(reply[k],limit) for k,limit in
                        (("action",12),("source",8),("quote",180),("understanding",400)))
            or (reply["question"]!="" and not _text(reply["question"],260))
            or reply["action"] not in view["available_actions"]):
        return None
    ref=view["sources"][0]
    if reply["source"]!=ref["id"]:
        return None
    try:
        quote,_=bind(reply["source"],reply["quote"],reply["understanding"],{ref["id"]},{ref["id"]:ref})
    except CitationError:
        return None
    # Exact immutable parent bytes; an interpretation is not adjudicated
    # truth or authority for another tool. No generic experience card.
    if quote not in ref["text"]:
        return None
    lo=start+ref["text"].index(quote)
    return {"action":reply["action"],"understanding":reply["understanding"],"question":reply["question"],
            "provenance":{"scope":SCOPE,"source_id":row["id"],"sha256":row["body_sha256"],
                          "offset":lo,"end_offset":lo+len(quote),"quote":quote},
            "entailment":"not_independently_evaluated"}
