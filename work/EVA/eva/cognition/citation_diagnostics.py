"""Opt-in, local-only trace. Never enters prompts, memory, or approval input."""
import json
import logging
import os

from ..kernel import now

FLAG = "EVA_R4_CITATION_DIAGNOSTICS"
FILENAME = "r4-citation-diagnostics.jsonl"
LOG = logging.getLogger(__name__)


def start(store):
    if os.environ.get(FLAG) == "1":
        return Trace(store.path.parent / FILENAME)
    return None


class Trace:
    def __init__(self, path):
        self.path = path
        self.last = None

    def write(self, kind, row, **fields):
        try:
            line = json.dumps({"format": "eva-r4-citation-trace/1", "kind": kind,
                               "at": now(), "session_id": row["id"],
                               "reason_call": row["reason_calls"], **fields},
                              ensure_ascii=True, separators=(",", ":"))
            with self.path.open("a", encoding="utf-8") as log:
                log.write(line + "\n")
        except OSError:
            # Loss of optional telemetry is not a reason to change cognition.
            LOG.warning("EVA_R4_CITATION_TRACE_WRITE_FAILED")

    def inference(self, row, request_id, phase, diag, offered, *, packet=None):
        attempt = diag[-1] if diag else {}
        sent = bool(attempt.get("http_request_started")
                    or (attempt.get("provider_started") and attempt.get("finish_reason")))
        # The planner also reports IDs for candidates refused before HTTP.
        # Do not represent those as actually sent.
        wire = attempt.get("wire_record_ids")
        aliases = (wire if wire is not None else offered) if sent else {}
        refs = {name: sorted(aliases.get(name, ()))
                for name in ("sources", "memories", "scoped_results")}
        self.last = {"request_id": request_id,
                     "router_attempt": len(diag) or None,
                     "retry_index": attempt.get("retry_index"),
                     "phase": phase or "full", "sent_to_provider": sent,
                     "sent_citation_ids": refs}
        if packet and packet.get("citation_mode"):
            self.last["sent_span_ids"] = sorted(
                span["id"] for name in ("sources", "memories") for item in packet.get(name, [])
                if item["id"] in refs[name] for span in item.get("quote_spans", []))
        self.write("reason_inference", row, **self.last,
                   inference_status=attempt.get("status"),
                   inference_error=attempt.get("error"),
                   failure_stage=attempt.get("failure_stage"))
