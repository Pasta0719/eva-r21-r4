"""Bound the text submitted to a model. Estimates are never reported as usage."""
from __future__ import annotations

import json
from math import ceil
from dataclasses import dataclass

# Envelope/template guard added to every planning estimate. Not a
# provider tokenizer; measured counters and calibrated usage still win.
TEMPLATE_GUARD = 256


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate(text):
    """UTF-8 byte length. A size measure, not a token count."""
    return len(text.encode("utf-8", errors="replace"))


def token_estimate(text):
    """Conservative planning estimate of token count, by script.

    Planning against raw UTF-8 bytes refused ordinary Japanese prompts
    before HTTP: a measured LAMQ prompt of 7335 wire bytes was 1939
    prompt tokens, so the byte count overstated it ~3.8x and every
    full reasoning contract (choice guides + schema + packet) was
    split or paused on an 8192 context even though it fits.  Weight
    each character by a deliberately ungenerous tokens-per-character
    bound instead: non-ASCII at one token per character (Japanese
    BPE merges usually do better), ASCII letters and punctuation at
    one per two (JSON punctuation merges with its neighbours), and
    ASCII digits at one per character -- digit runs, ids and hashes
    do not merge the way words do, and weighting them at one per
    two understated digit-heavy protected input below its measured
    count, so the fit judgement said "fits" for input that then
    overflowed the context.  Astral/combining characters stay above
    one.  It is
    still only an estimate: the template guard rides on top, a real
    tokenizer count or calibrated usage replaces it when available,
    and a context rejection disables calibration as before.
    """
    total = 0.0
    for char in text:
        code = ord(char)
        if code < 128:
            total += 1.0 if char.isdigit() else 0.5
        elif code < 0x300 or 0x2000 <= code < 0x3000:
            # Combining marks and general punctuation can tokenize
            # separately from their neighbours.
            total += 1.0
        elif code >= 0x10000:
            total += 2.0
        else:
            total += 1.0
    return ceil(total)


def token_lower_bound(text):
    """A floor no plausible tokenizer goes below, per character.

    Used only to decide that protected input *structurally* cannot
    fit: an estimate above the context is not proof (Japanese prose
    measures at roughly half the cold estimate), but a lower bound
    above the context is.  Letters and non-ASCII merge at best about
    three characters per token in these payloads; digits and
    punctuation at best about two.
    """
    total = 0.0
    for char in text:
        if ord(char) < 128 and not (char.isalpha() or char == " "):
            total += 0.5
        else:
            total += 1.0 / 3.0
    return ceil(total)


class LocalUsage:
    """Bounded observations of one local backend/model/template, not a tokenizer.

    Each sample is (wire bytes, measured prompt tokens, cold
    estimate of the same payload).  Calibration is a multiplier on
    the cold estimate, not tokens-per-byte: the old tokens-per-byte
    factor had a floor (.48) that made it useless for Japanese
    payloads (bytes are ~3x characters, so the calibrated plan never
    beat the cold estimate and fitting input kept being refused)
    and a cap (.85) that disengaged it exactly when measured counts
    ran above the estimate, leaving the understating cold estimate
    in charge forever.  A multiplier on the composition-aware cold
    estimate can move in both directions, and comparability checks
    both size and composition (bytes per cold-estimate token), so a
    factor learned on Japanese prose is not spent on a digit/id
    heavy payload of the same size.

    Require two comparable observations.  Never use an optimistic
    fixed ratio on cold start.  A context rejection disables
    calibration for that route until the backend is re-opened.
    """
    def __init__(self):
        self.samples = []
        self.disabled = False

    def observe(self, raw, tokens, limit, cold=None):
        if (self.disabled or type(raw) is not int or type(tokens) is not int
                or type(cold) is not int
                or not 384 <= raw or not 384 <= cold
                or not 0 < tokens <= limit):
            return False
        self.samples = [*self.samples[-11:], (raw, tokens, cold)]
        return True

    def restore(self, samples, disabled, limit):
        """Restore persisted samples, re-validating each one as observe() does.

        Persisted values are never trusted as-is: malformed or
        out-of-range entries are dropped, and multiplier() conditions
        are unchanged, so a restored profile still needs two
        comparable samples to engage.  Pre-multiplier samples carry
        no cold estimate; they are kept for the record but cannot
        engage calibration (their composition is unknown), which is
        a cold start, not an optimistic guess.
        """
        restored = []
        if isinstance(samples, list):
            for entry in samples[-12:]:
                if not (isinstance(entry, (list, tuple))
                        and len(entry) in (2, 3)
                        and type(entry[0]) is int and type(entry[1]) is int
                        and 384 <= entry[0] and 0 < entry[1] <= limit):
                    continue
                cold = entry[2] if len(entry) == 3 else None
                if cold is not None and not (
                        type(cold) is int and 384 <= cold):
                    continue
                restored.append((entry[0], entry[1], cold))
        self.samples = restored
        self.disabled = bool(disabled)
        return self

    def snapshot(self):
        return {"samples": [list(sample) for sample in self.samples],
                "disabled": bool(self.disabled)}

    def multiplier(self, cold, raw):
        """Calibrated multiplier on the cold estimate, or None.

        25% headroom over the worst comparable observed
        measured/cold ratio.  No floor that blocks downward
        correction and no cap that disengages when the estimate
        understates: both directions are the same divergence, and
        refusing to learn one of them is what made the fit judgement
        keep missing.  The only bound is a sanity floor so a freak
        sample cannot plan at a fraction no tokenizer reaches.
        """
        if (self.disabled or type(cold) is not int or cold < 384
                or type(raw) is not int or raw < 384):
            return None
        comparable = [
            tokens / sample_cold
            for size, tokens, sample_cold in self.samples
            if sample_cold
            and .55 * sample_cold <= cold <= 1.62 * sample_cold
            and .7 * (size / sample_cold) <= raw / cold
            <= 1.43 * (size / sample_cold)]
        if len(comparable) < 2:
            return None
        return max(.30, 1.25 * max(comparable))


def payload_lower_bound(payload, reserve_schema=False):
    total = sum(14 + token_lower_bound(m["role"])
                + token_lower_bound(m["content"])
                for m in payload["messages"]
                if isinstance(m.get("content"), str))
    if reserve_schema and payload.get("response_format"):
        total += token_lower_bound(compact(payload["response_format"]))
    return total


def wire_estimate(messages):
    """Planning estimate (tokens) for a message list."""
    return TEMPLATE_GUARD + sum(14 + token_estimate(m["role"]) + token_estimate(m["content"])
                                for m in messages if isinstance(m.get("content"), str))


def wire_bytes(messages):
    """Actual UTF-8 wire size, kept for calibration and diagnostics."""
    return TEMPLATE_GUARD + sum(14 + estimate(m["role"]) + estimate(m["content"])
                                for m in messages if isinstance(m.get("content"), str))


def native_schema_bytes(payload):
    spec=payload.get("response_format")
    return estimate(compact(spec)) if spec else 0


def payload_estimate(payload,reserve_schema=False):
    total = wire_estimate(payload["messages"])
    if reserve_schema and payload.get("response_format"):
        total += token_estimate(compact(payload["response_format"]))
    return total


def payload_bytes(payload,reserve_schema=False):
    return wire_bytes(payload["messages"])+(native_schema_bytes(payload) if reserve_schema else 0)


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

    used_factor = [None]

    def planned(payload):
        # The script-aware estimate is the cold-start plan.  Calibrated
        # usage is a multiplier on that estimate learned from measured
        # prompt tokens, and it moves in both directions: capping it
        # at the cold estimate kept the plan understated for payloads
        # whose measured count runs above the estimate, so "fits"
        # judgements overflowed the context.  ``factor`` is either a
        # fixed multiplier (replaying an exact prior packing) or a
        # callable(cold, wire_bytes) -> multiplier | None, resolved
        # per payload so pruning that changes the composition is
        # re-judged for comparability.
        cold = payload_estimate(payload, reserve_schema)
        multiplier = factor
        if callable(factor):
            multiplier = factor(cold, payload_bytes(payload,
                                                     reserve_schema))
        used_factor[0] = multiplier
        if multiplier is None:
            return cold
        return ceil(cold * multiplier) + TEMPLATE_GUARD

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
                    parts["packet."+key] = token_estimate(compact(value))
            elif content.startswith("以下はEVAの参照データです。"):
                for key, value in context.items():
                    if key not in {"benchmark", "context_limit"}:
                        parts["context."+key] = token_estimate(compact(value))
            else:
                name = ("schema" if content.startswith("JSONだけを返します。JSON Schema: ") else
                        "instructions" if role == "system" else
                        "question" if message is working[-1] else "history")
                parts[name] = parts.get(name, 0) + token_estimate(content)
        if reserve_schema and payload.get("response_format"):
            parts["native_schema_reserve"]=token_estimate(compact(payload["response_format"]))
        total = planned(payload)
        named = sum(parts.values())
        if named > total:
            # Calibrated planning came in below the cold estimate;
            # scale the named sections to the planned total.
            parts = {k: int(v * total / named) for k, v in parts.items()}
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
        total = planned(payload)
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
               "wire_record_ids":{k:sorted(v) for k,v in packet_ids(data).items() if k in {"memories","evidence","sources","document_catalogue","training_catalogue","datasets","scoped_results"}}, "max_tokens":req.token_budget, "token_estimator":"local_usage_guarded_estimate" if used_factor[0] is not None else "script_aware_token_estimate_with_template_guard",
               "input_wire_utf8":payload_bytes(payload,reserve_schema), "calibration_factor":used_factor[0],
               "input_estimate_cold":payload_estimate(payload,reserve_schema),
               "input_lower_bound":payload_lower_bound(payload,reserve_schema),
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
