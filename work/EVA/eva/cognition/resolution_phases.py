"""Bounded, durable inference phases for a saved inquiry. No execution here."""
from __future__ import annotations

from ..intelligence.backends import IncompleteGeneration, InferenceUnavailable, PromptBudgetExceeded
from ..intelligence.prompt_budget import Packet
from ..kernel import digest
from .semantic import object_schema

STR=lambda n: {"type":"string","maxLength":n}
READ=object_schema(assessment={"enum":["document_answer","partial","unresolved"]},
                   interpretation=STR(230),source=STR(6),quote=STR(100),gap=STR(140))
GAPS={"enum":["information","knowledge","capability","unclear"]}
EXPR=object_schema(expression=STR(2400))
EXPR["properties"].update(prediction={"enum":["true","false",""]},revision=STR(180),next_question=STR(160))
TRAIN=object_schema(dataset=STR(6),task=STR(120))
ID_LIST={"type":"array","items":STR(6),"maxItems":3}
FIELD_ORDER=("prior_review_locations","retrieved_experience","experiences","skills","examples",
             "sources","measured_origin_feedback","interpretation")
DEPENDENCIES=(("variables","sources","ref"),("prior_review_locations","sources","source"))

class PhaseBlocked(InferenceUnavailable):
    def __init__(self, phase, reason):
        self.phase,self.reason=phase,reason
        super().__init__(phase+":"+reason)

class InvalidProposal(ValueError):
    pass

def choose_schema(options):
    return object_schema(gap=GAPS,method={"enum":options},why=STR(140),missing=STR(140),
                         review_refs=ID_LIST)

def same_scope(row, refs):
    return digest([row["question"],row.get("hypothesis"),
                   [(r["sha256"],r["chunk_id"],r["line"],r["end_line"],digest(r["text"])) for r in refs.values()],
                   [(e.get("executed"),e.get("result",{}).get("status"),e.get("request_id"))
                    for e in row.get("executions",[])]])


async def ask(app, row, name, packet, instructions, schema, save, *, validate=None,
              force_sources=(), retry_instructions=None, coverage=False):
    """One normal call and one smaller call, even across process restart.

    Only a complete schema-valid reply can become a checkpoint. A failed
    provider stream contributes telemetry, not content or a partial fact.
    """
    progress=row["phase_progress"].setdefault(name,{"calls":[]})
    if "value" in progress:
        return progress["value"],progress["model"],{k:set(v) for k,v in progress["ids"].items()}
    source_rows=packet["sources"]
    mandatory=set(force_sources)
    if mandatory-{r["id"] for r in source_rows}:
        raise InvalidProposal("unavailable_required_source")
    all_ids={r["id"] for r in source_rows}
    owned = {i for c in progress["calls"] if c.get("disposition")=="partial_coverage"
             for i in c.get("source_ids",[])}
    previous = progress.get("last_failure") or "interrupted_inference"
    for number in range(len(progress["calls"]),2):
        diagnostics=[]
        sent={}
        phase_packet=packet
        if number:
            # Existing immutable sources stay in the store. For a partial
            # reading, prioritize the missing source; for length, drop
            # auxiliary records and focus on one verification target.
            ordered=sorted(source_rows,key=lambda x:(x["id"] not in mandatory,x["id"] in owned))
            keep=max(1,len(mandatory),2 if owned else 1)
            batch=ordered[:keep]
            ids={r["id"] for r in batch}
            phase_packet={**packet,"sources":batch}
            if name=="compute":
                # Drop descriptions, not actual type signatures or alias IDs.
                phase_packet["skills"]=[{k:v for k,v in r.items() if k!="description"}
                                         for r in packet["skills"]]
            if "variables" in packet:
                phase_packet["variables"]=[r for r in packet["variables"] if r["ref"].split(".",1)[0] in ids]
            for key in ("prior_review_locations","retrieved_experience","experiences"):
                if key in phase_packet:
                    phase_packet[key]=[]
        protected=frozenset(mandatory or [phase_packet["sources"][0]["id"]])
        rec={"attempt":number+1,"disposition":"started"}
        progress["calls"].append(rec)
        save()  # Persist the consumed attempt before awaiting inference.
        try:
            value,model=await app.deliberation.infer(name,
                retry_instructions if number and retry_instructions else instructions,
                {**phase_packet,"phase":name},schema,tokens=650,timeout=120,report_failure=True,lean_contract=True,
                packet_budget=Packet(FIELD_ORDER,protected,DEPENDENCIES),budget_feedback=sent,
                diagnostics=diagnostics,retry_schema=False)
            ids=sent.get("packet_ids",{})
            supplied=ids.get("sources",set())
            rec["source_ids"]=sorted(supplied)
            rec["sent_origins"]=[{k:r[k] for k in ("id","file","line","end_line")}
                                 for r in source_rows if r["id"] in supplied]
            if validate:
                rec["proposed_reading"]={k:value.get(k) for k in ("assessment","source","quote","interpretation","gap")}
                value=validate(value,ids)
            union=owned|supplied
            rec["omitted_source_ids"]=sorted(all_ids-union)
            if coverage and value.get("method")=="wait" and all_ids-union:
                owned=union
                previous="unread_evidence_within_budget"
                rec["disposition"]="partial_coverage"
                continue
            rec["disposition"]="accepted"
            progress.update(value=value,model=model,ids={k:sorted(v) for k,v in ids.items()})
            return value,model,ids
        except PromptBudgetExceeded:
            previous="prompt_budget_exceeded"
        except IncompleteGeneration:
            previous=("prompt_budget_exceeded" if diagnostics and
                      diagnostics[-1].get("length_cause")=="context_window" else "generation_incomplete")
        except InvalidProposal as exc:
            previous=str(exc)
        except InferenceUnavailable:
            previous="inference_unavailable"
        finally:
            rec["diagnostics"]=diagnostics
            if rec["disposition"]=="started":
                rec["disposition"]=previous
            progress["last_failure"]=previous
            save()
    if previous.startswith("invalid_"):
        raise InvalidProposal(previous)
    raise PhaseBlocked(name,previous)
