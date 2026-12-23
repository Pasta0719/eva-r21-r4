"""Bound the text submitted to a model. Estimates are never reported as usage."""
from __future__ import annotations

import json
from math import ceil
from dataclasses import dataclass

# Byte-level estimate plus envelope/template guard. Not a provider tokenizer.
TEMPLATE_GUARD = 256


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate(text):
    return len(text.encode("utf-8", errors="replace"))


class LocalUsage:
    """Bounded observations of one local backend/model/template, not a tokenizer.

    Require two observations and one comparable payload. Never use an optimistic
    fixed ratio on cold start. A context rejection disables calibration for
    that route until the backend is re-opened.
    """
    def __init__(self):
        self.samples = []
        self.disabled = False

    def observe(self, raw, tokens, limit):
        if (self.disabled or type(raw) is not int or type(tokens) is not int
                or not 384 <= raw or not 0 < tokens <= limit):
            return False
        self.samples = [*self.samples[-11:], (raw, tokens)]
        return True

    def restore(self, samples, disabled, limit):
        """Restore persisted samples, re-validating each one as observe() does.

        Persisted values are never trusted as-is: malformed or out-of-range
        entries are dropped, and factor() conditions are unchanged, so a
        restored profile still needs two comparable samples to engage.
        """
        restored = []
        if isinstance(samples, list):
            for entry in samples[-12:]:
                if (isinstance(entry, (list, tuple)) and len(entry) == 2
                        and type(entry[0]) is int and type(entry[1]) is int
                        and 384 <= entry[0] and 0 < entry[1] <= limit):
                    restored.append((entry[0], entry[1]))
        self.samples = restored
        self.disabled = bool(disabled)
        return self

    def snapshot(self):
        return {"samples": [list(pair) for pair in self.samples],
                "disabled": bool(self.disabled)}

    def factor(self, raw):
        if (self.disabled or len(self.samples) < 2
                or not any(.55 * size <= raw <= 1.62 * size for size, _ in self.samples)):
            return None
        # 30% headroom over the worst observed ratio, plus the template
        # guard added by the caller. The previous 55% margin made the
        # factor exceed the acceptance cap for ordinary Japanese/JSON
        # payloads (ratio ~0.55), so calibration never engaged and the
        # raw UTF-8 byte count -- roughly triple the token count for
        # Japanese -- refused requests that fit the real context.
        factor = max(.48, 1.30 * max(tokens / size for size, tokens in self.samples))
        return factor if factor < .85 else None


def wire_estimate(messages):
    return TEMPLATE_GUARD + sum(14 + estimate(m["role"]) + estimate(m["content"])
                                for m in messages if isinstance(m.get("content"), str))


def native_schema_bytes(payload):
    spec=payload.get("response_format")
    return estimate(compact(spec)) if spec else 0


def payload_estimate(payload,reserve_schema=False):
    return wire_estimate(payload["messages"])+(native_schema_bytes(payload) if reserve_schema else 0)


@dataclass(frozen=True)
class Packet:
    # Optional fields are removed in ascending importance, one whole item at a
    # time. Keep question, policy, schema, and required evidence verbatim.
    fields: tuple[str, ...]
    required_ids: frozenset[str] = frozenset()
    # (dependent list, source list, reference field); S2.measure belongs to S2.
    dependencies: tuple[tuple[str, str, str], ...] = ()
    completion_floor: int = 512
    reserve_native_schema: bool = False


def packet_ids(data):
    return {key: {r["id"] for r in rows if isinstance(r,dict) and isinstance(r.get("id"),str)}
            for key,rows in data.items() if isinstance(rows,list)}


def pack(req, render, factor=None, *, retain_optional=False):
    messages = list(req.messages)
    context = dict(req.context)
    original = None
    fields = req.packet.fields if req.packet else ()
    protected = req.packet.required_ids if req.packet else frozenset()
    if fields:
        original = json.loads(messages[-1]["content"])
        data = original.copy()
    else:
        data = {}

    def prune_dependencies():
        for child,parent,ref in req.packet.dependencies if req.packet else ():
            if isinstance(data.get(child),list):
                valid=packet_ids(data).get(parent,set())
                rows=data[child]
                data[child]=[r for r in rows if isinstance(r,dict) and isinstance(r.get(ref),str) and r[ref].split(".",1)[0] in valid]
                removed["packet."+child]=removed.get("packet."+child,0)+len(rows)-len(data[child])

    def wire():
        if original is not None:
            messages[-1] = {**messages[-1], "content": compact(data)}
        return render(messages, context)

    def planned(raw):
        return min(raw, ceil(raw * factor) + TEMPLATE_GUARD) if factor is not None else raw

    reserve_schema=bool(req.packet and req.packet.reserve_native_schema)

    def costs(payload):
        # Report named sections, but include all serialized overhead in total.
        parts = {}
        working = payload["messages"]
        for i, message in enumerate(working):
            content = message.get("content")
            if not isinstance(content, str):
                continue
            role = message["role"]
            if message is working[-1] and original is not None:
                for key, value in data.items():
                    parts["packet."+key] = estimate(compact(value))
            elif content.startswith("以下はEVAの参照データです。"):
                for key, value in context.items():
                    if key not in {"benchmark", "context_limit"}:
                        parts["context."+key] = estimate(compact(value))
            else:
                name = ("schema" if content.startswith("JSONだけを返します。JSON Schema: ") else
                        "instructions" if role == "system" else
                        "question" if message is working[-1] else "history")
                parts[name] = parts.get(name, 0) + estimate(content)
        if reserve_schema and native_schema_bytes(payload):
            parts["native_schema_reserve"]=native_schema_bytes(payload)
        raw = payload_estimate(payload,reserve_schema)
        if factor is not None:
            parts = {k: int(v * factor) for k, v in parts.items()}
        total = planned(raw)
        parts["envelope_and_template"] = max(0, total - sum(parts.values()))
        return parts, total

    path, payload = wire()
    before, total = costs(payload)
    limit = req.context_length
    available = limit - req.token_budget - req.extra_prompt_guard if limit else None
    removed = {}
    # Budget planner can discard only explicitly optional sections, never
    # input instructions, final user turn, or a required evidence unit.
    while not retain_optional and available is not None and total > available:
        changed = False
        for key in fields:
            val = data.get(key)
            if isinstance(val, list):
                for i in range(len(val)-1,-1,-1):
                    row = val[i]
                    if isinstance(row,dict) and row.get("id") in protected:
                        continue
                    # Chronological conversation history loses its oldest
                    # message first; dropping the newest would remove the
                    # very exchange a follow-up continues.
                    data[key] = val[1:] if key == "conversation_history" else val[:i]+val[i+1:]
                    removed["packet."+key] = removed.get("packet."+key,0)+1
                    changed = True
                    prune_dependencies()
                    break
            elif key in data and val is not None:
                data[key] = None
                removed["packet."+key] = 1
                changed = True
            if changed:
                break
        if not changed:
            for key in req.optional_context:
                if context.get(key):
                    val = context[key]
                    context[key] = (val[1:] if key == "conversation_history" else val[:-1]) \
                        if isinstance(val,list) else None
                    removed["context."+key] = removed.get("context."+key,0)+1
                    changed = True
                    break
        if not changed:
            break
        path, payload = wire()
        total = planned(payload_estimate(payload,reserve_schema))
    parts, total = costs(payload)
    if req.budget_feedback is not None:
        req.budget_feedback["packet_ids"]=packet_ids(data)
        req.budget_feedback["context_list_counts"]={k:len(v) for k,v in context.items() if isinstance(v,list)}
        req.budget_feedback["fits"]=available is None or total <= available
        for source,label in (("evidence","evidence_ids"),("claims","claim_ids")):
            if isinstance(data.get(source),list):
                req.budget_feedback[label]={r["id"] for r in data[source] if isinstance(r,dict) and "id" in r}
    # Record only identifiers/digest, not the document contents or local paths.
    # These are the final request parts *after* budget pruning; the transport
    # marks separately whether HTTP was attempted and received.
    import hashlib
    wire_sources=[{"id":r["id"],"origin":r.get("origin"),"file":r.get("file"),
                   "lines":[r.get("line"),r.get("end_line")],
                   "excerpt_sha256":hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
                       if isinstance(r.get("text"),str) else None}
                  for r in data.get("sources",[]) if isinstance(r,dict) and "id" in r]
    metrics = {"wire_sources":wire_sources,
               "wire_record_ids":{k:sorted(v) for k,v in packet_ids(data).items() if k in {"memories","evidence","sources","document_catalogue","training_catalogue","datasets","scoped_results"}}, "max_tokens":req.token_budget, "token_estimator":"local_usage_guarded_estimate" if factor is not None else "utf8_bytes_with_template_guard",
               "input_wire_utf8":payload_estimate(payload,reserve_schema), "calibration_factor":factor,
               "schema_transport":"native" if native_schema_bytes(payload) else "embedded" if req.response_schema else "none",
               "schema_wire_bytes":native_schema_bytes(payload) or sum(estimate(m["content"]) for m in payload["messages"]
                   if isinstance(m.get("content"),str) and m["content"].startswith("JSONだけを返します。JSON Schema: ")),
               "input_estimate_before":sum(before.values()),"input_parts_before":before,
               "input_estimate":total,"input_parts":parts,"omitted_units":removed,
               "context_length":limit,"input_budget":available,
               "planned_completion_tokens":min(req.token_budget,max(0,limit-total)) if limit else None}
    # The protected C comparison is a coarse view. Retain only its digest
    # of the final serialized cognition packet, never the view or prompt.
    context_view=data.get("continuation_context")
    matched=context_view.get("matched_comparison") if type(context_view) is dict else None
    # Also overwrite a previous packing pass that found the projection.
    original_view=(original or {}).get("continuation_context")
    if type(original_view) is dict and "matched_comparison" in original_view:
        metrics["wire_matched_projection_sha256"]=None
        if type(matched) is dict and matched.get("kind")=="matched_research_comparison":
            from eva.kernel import digest
            metrics["wire_matched_projection_sha256"]=digest(matched)
    return path,payload,metrics,available is None or total <= available


def length_cause(record):
    p,c,limit,cap = (record.get(k) for k in ("prompt_tokens","completion_tokens","context_length","max_tokens"))
    if all(type(v) is int for v in (p,c,limit,cap)) and p+c >= limit and limit-p <= cap:
        return "context_window"
    if all(type(v) is int for v in (c,cap)) and c >= cap:
        return "generation_budget"
    return "unclassified"
