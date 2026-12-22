"""Bounded discovery of readable indexed material, without new authority."""
from collections import Counter

from ..perception.documents import _evaluation_access
from .inquiry_threads import related
from .session_search import normalized


def inventory(store, anchor, *, limit=6):
    choices = {}
    ambiguous = set()
    reasons = Counter()
    registered,complete=store.db.execute("""SELECT count(*),
         coalesce(sum(json_extract(body,'$.status')='complete'),0) FROM observed_documents""").fetchone()
    reasons["not_complete"]=registered-complete
    reasons["outside_scan_limit"]=max(0,complete-48)
    for key, doc in store.rows("observed_documents", 48, status="complete"):
        name = doc.get("filename")
        if doc.get("id") != key:
            reasons["invalid_record"] += 1
        elif doc.get("cognition_reply_request"):
            reasons["scoped_attachment"] += 1
        elif (type(name) is not str or not 0 < len(name) <= 96 or
              any(c in name for c in "/\\:") or name in {".", ".."}):
            reasons["invalid_filename"] += 1
        elif not doc.get("chunk_count"):
            reasons["no_saved_chunks"] += 1
        elif cause := _evaluation_access(store, doc):
            reasons[cause] += 1
        else:
            alias = normalized(name)
            old = choices.get(alias)
            if old is not None:
                if old[1] != doc["sha256"]:
                    ambiguous.add(alias)
                else:
                    reasons["duplicate_snapshot"] += 1
                continue
            choices[alias] = (name, doc["sha256"])
    reasons["ambiguous_filename"] = len(ambiguous)
    eligible = sorted((x for a, x in choices.items() if a not in ambiguous),
                      key=lambda x: (-related(anchor, x[0]), normalized(x[0])))
    return eligible[:limit], {"registered": registered,
                              "eligible_within_scan": len(eligible), "exclusions": dict(reasons)}


def projection(entries):
    return [{"id": f"N{i}", "file": name} for i, (name, _) in enumerate(entries, 1)]


def catalogue(store, anchor, *, limit=6):
    return projection(inventory(store, anchor, limit=limit)[0])


def bindings(store, entries, sent):
    """Resolve only wire-visible catalogue entries to immutable snapshots."""
    wanted={normalized(item["file"]):item["id"] for item in projection(entries)
            if item["id"] in sent}
    by_name={normalized(name):sha for name,sha in entries}
    result={}
    for key,doc in store.rows("observed_documents",48,status="complete"):
        name=doc.get("filename")
        if not isinstance(name,str):
            continue
        norm=normalized(name)
        if (alias:=wanted.get(norm)) and alias not in result and doc.get("id")==key and (
                doc.get("sha256")==by_name[norm] and not doc.get("cognition_reply_request")
                and not _evaluation_access(store,doc) and doc.get("chunk_count")):
            result[alias]={"id":key,"file":name,"sha256":by_name[norm]}
    return result
