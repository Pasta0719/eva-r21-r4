"""Bind a model quote to the exact, sent source. Never repair its meaning."""
import re


class CitationError(ValueError):
    pass


def bind(source, quote, interpretation, sent, sources):
    if not interpretation.strip():
        raise CitationError("invalid_empty_interpretation")
    if not source:
        raise CitationError("invalid_missing_citation_id")
    if source not in sources:
        raise CitationError("invalid_unknown_citation_id")
    if source not in sent:
        raise CitationError("invalid_citation_not_supplied")
    quote = quote.strip()
    if not quote:
        raise CitationError("invalid_empty_quote")
    text = sources[source]["text"]
    wrapped = len(quote) >= 3 and (quote[0],quote[-1]) in {
        ('「','」'),('『','』'),('"','"'),('“','”'),('`','`')}
    candidates = [quote] + ([quote[1:-1].strip()] if wrapped else [])
    for i, candidate in enumerate(candidates):
        if candidate and candidate in text:
            return candidate, "wrapper_removed" if i else "exact"
    # No character, digit, punctuation or case substitutions. Whitespace
    # repair is disabled for significant indentation and code quotations.
    # Newlines/indentation in a snippet can affect program meaning.
    file = sources[source].get("file","").lower()
    if file.endswith((".txt",".md",".rst",".csv",".tsv",".pdf")):
        candidate = candidates[-1]
        if len(candidate) >= 6:
            pattern = r"\s+".join(map(re.escape,candidate.split()))
            matches = list(re.finditer(pattern,text)) if pattern else []
            if len(matches)==1:
                return matches[0].group(), "whitespace_aligned"
            if len(matches)>1:
                raise CitationError("invalid_ambiguous_quote")
    raise CitationError("invalid_quote_mismatch")


def bind_session(source, quote, interpretation, sent, sources):
    """Resolve transport aliases only. A real ID with conflicting text is
    never reassigned, and ambiguous/unsent matches are not usable."""
    cleaned = source.strip()
    matched = re.fullmatch(r"(?:\[((?:[OSHMT][1-9]\d*|A[1-9]\d*_[1-9]\d*))\]|((?:[OSHMT][1-9]\d*|A[1-9]\d*_[1-9]\d*)))", cleaned, re.IGNORECASE)
    canonical = (matched.group(1) or matched.group(2)).upper() if matched else cleaned
    try:
        original, status = bind(canonical, quote, interpretation, sent, sources)
        return canonical, original, "id_normalized" if canonical != source else status, None
    except CitationError as exc:
        initial = str(exc)
        if initial not in {"invalid_unknown_citation_id","invalid_missing_citation_id"}:
            raise
    # Repair an unknown alias only by a single exact, sufficiently specific
    # source match. Whitespace repair is not used when identity itself is absent.
    if len(quote.strip()) >= 8:
        candidates = []
        for ident in sorted(set(sent) & sources.keys()):
            try:
                original, status = bind(ident, quote, interpretation, sent, sources)
                if status in {"exact","wrapper_removed"}:
                    candidates.append((ident,original))
            except CitationError:
                pass
        if len(candidates)==1:
            return (*candidates[0], "id_recovered_by_unique_quote", initial)
        if len(candidates)>1:
            raise CitationError("invalid_ambiguous_source")
    raise CitationError(initial)
