"""A transcript groups new replies by their immutable turn ID, never by arrival time."""
def ordered(rows):
    """Accept chronological (id, episode) pairs. Leave legacy messages unpaired."""
    # A pair of admissions can have identical wall-clock timestamps. Preserve
    # their durable intake order rather than the episode table's ID tie-break.
    rows = sorted(rows, key=lambda pair: (pair[1].get("timestamp") or "",
                                          pair[1].get("dialogue_sequence") or 0))
    turn_keys = {k for k, r in rows if r.get("provenance", {}).get("turn_id") == k
                 and r.get("kind") == "dialogue"}
    replies = {}
    for _, row in rows:
        target = row.get("provenance", {}).get("conversation_event")
        if target in turn_keys and row.get("kind") == "assistant" and not row.get("spontaneous"):
            replies.setdefault(target, []).append(row)
    out=[]
    for k,row in rows:
        target = row.get("provenance", {}).get("conversation_event")
        if target in turn_keys and row.get("kind")=="assistant" and not row.get("spontaneous"):
            continue
        out.append((k,row))
        if k in turn_keys:
            out.extend((k,r) for r in replies.get(k, []))
    return out
