"""Fixture transport helpers: keep test decisions, adopt the wire citation contract."""
def text(ref):
    return ref.get("text") or " ".join(p["text"] for p in ref.get("quote_spans", ()))


def select(packet, response, ref):
    if packet.get("citation_mode") != "public_original_spans_v1":
        return response
    response.pop("quote", None)
    if response.get("source"):
        assert ref["quote_spans"]
        response["source"] = ref["quote_spans"][0]["id"]
    else:
        response["source"] = ""
    return response
