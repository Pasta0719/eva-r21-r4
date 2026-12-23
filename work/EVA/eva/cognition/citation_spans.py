"""Turn-local citation choices for ordinary public-research reasoning."""
import re

from .grounding import CitationError
from .resolution_phases import STR
from .semantic import array_schema, object_schema

MODE = "public_original_spans_v1"
MAX_PRIMARY_SPANS = 3
GUIDE = ("sourceは今回提示されたquote_spansの原文片IDだけ。1件ならO1.1、"
         "複数なら主根拠から最大3件を半角カンマで連記（例O1.1,O2.1）。"
         "原文や資料IDだけは返さない。根拠なしは空文字。目録IDは引用不可。")
COMPARE = "comparison_sourcesも別の原文片IDだけ。"


def _chunks(text):
    for sentence in re.split(r"(?<=。|！|？)|(?<=[.!?])\s+|\n+", text):
        sentence = sentence.strip()
        while len(sentence) > 110:
            end = sentence.rfind(" ", 65, 111)
            if end < 0:
                end = 110
            yield sentence[:end].strip()
            sentence = sentence[end:].lstrip()
        if sentence:
            yield sentence


def project(packet, schema, *, comparing):
    """The parent packet row is omitted or sent as a unit by the budgeter."""
    out = {**packet, "citation_mode": MODE}
    registry = {}
    for section, field in (("sources", "text"), ("memories", "record")):
        if section not in packet:
            continue
        out[section] = []
        for row in packet[section]:
            original = row.get(field)
            if not isinstance(original, str) or (section == "memories" and not row.get("record_id")):
                out[section].append(row)
                continue
            spans = []
            for index, text in enumerate(_chunks(original), 1):
                token = f'{row["id"]}.{index}'
                entry = (section, row["id"], original, text)
                if token in registry:
                    raise ValueError("duplicate_citation_span")
                registry[token] = entry
                spans.append({"id":token,"text":text})
            out[section].append({**{k:v for k,v in row.items() if k != field}, "quote_spans":spans})
    properties = {k:v for k,v in schema["properties"].items() if k != "quote"}
    properties["source"] = STR(48)
    if comparing:
        properties["comparison_sources"] = array_schema(object_schema(source=STR(14)), 2)
    return out, {**schema, "properties":properties,
                 "required":[k for k in schema["required"] if k != "quote"]}, registry


def resolve(token, registry, offered, current):
    entry = registry.get(token.strip())
    if entry is None:
        raise CitationError("invalid_unknown_citation_span_id")
    section, parent, original, quote = entry
    if parent not in offered.get(section, ()):
        raise CitationError("invalid_citation_span_not_supplied")
    if current.get(parent, {}).get("text") != original:
        raise CitationError("source_changed")
    return parent, quote


def selections(value):
    """Bounded ordered list.

    Separator and duplication differences are form only: Japanese and
    full-width commas, surrounding brackets, empty parts, and repeated
    IDs describe the same selection as the canonical comma list.  The
    primary (first) span is never changed; extras beyond the bound are
    dropped from the tail, never promoted.
    """
    text = value.strip().strip("[]【】")
    parts = re.split(r"[,、，\s]+", text)
    tokens = []
    for part in parts:
        token = part.strip().strip("[]【】")
        if token and token not in tokens:
            tokens.append(token)
    if not tokens:
        return ("",)
    return tuple(tokens[:MAX_PRIMARY_SPANS])


def bind_primary(tokens, bind_one):
    """Bind the primary span strictly; corroborating spans are best-effort.

    The first token is the declared primary evidence (主根拠) and must bind
    exactly as before -- it is never replaced by a later span, because that
    would repair the meaning of the proposal. A corroborating span that
    fails no longer invalidates a bound primary; its rejection code is
    returned for the journal instead. When the primary fails, later spans
    are still checked and counted (diagnostics only, never promoted), so
    aggregation can tell whether promotion would have mattered.

    bind_one(token) returns the caller's bound tuple or raises
    CitationError. Returns (primary_or_None, corroborating, rejections,
    secondary_bound_count); rejections carry list positions and codes only.
    """
    primary = None
    corroborating = []
    rejections = []
    secondary_bound = 0
    try:
        primary = bind_one(tokens[0])
    except CitationError as exc:
        rejections.append({"position": 0, "code": str(exc)})
    for position, token in enumerate(tokens[1:], 1):
        try:
            item = bind_one(token)
        except CitationError as exc:
            rejections.append({"position": position, "code": str(exc)})
            continue
        secondary_bound += 1
        if primary is not None:
            corroborating.append(item[0])
    return primary, corroborating, rejections, secondary_bound
