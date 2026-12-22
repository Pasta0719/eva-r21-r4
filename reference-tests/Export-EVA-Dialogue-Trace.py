"""Export only recent local diagnostic metadata, never dialogue or database contents."""
from contextlib import closing
import argparse
import json
from pathlib import Path
import sqlite3

FIELDS = {
    "scope": ("status", "named_references", "contextual_anchor"),
    "retrieval": ("status", "context_providers", "self_facets", "unresolved"),
    "reasoning": ("status", "generation_path", "answer_path", "route_available", "turn_deadline_s",
                  "stages_reviewed","stages_planned","evidence_candidates","input_providers", "candidate_rejection_codes", "model_fallback_reason", "citation_validation"),
    "response": ("status", "error_type", "nonempty")}
ATTEMPT=("model","backend","local","mode","reported_structured","reasoning_effort",
         "max_tokens","timeout_s","status","http_status","error","ms","finish_reason",
         "final_chars","separate_reasoning","reasoning_chars","prompt_tokens","completion_tokens",
         "total_tokens","reasoning_tokens","stream_terminal","input_parts_before","input_parts","input_estimate_before",
         "input_estimate","input_budget","context_length","token_estimator","requested_tokens","configured_tokens",
         "resource_mode","resource_tokens","effective_completion_tokens","planned_completion_tokens",
         "omitted_units","retry_index","length_cause","adjustment","policy","explicit_fallback_used",
         "queue_ms","endpoint_wait_ms","timeout_phase","schema_rule","schema_depth","provider_started")

def select(obj, fields):
    return {key:obj[key] for key in fields if key in obj}

def export(db, count):
    with closing(sqlite3.connect(db.resolve(strict=True).as_uri()+"?mode=ro",uri=True)) as con:
        rows=con.execute("SELECT body FROM dialogue_traces ORDER BY updated DESC, id LIMIT ?",(count,))
        output=[]
        for (body,) in reversed(rows.fetchall()):
            row=json.loads(body)
            source=row.get("phases",{})
            target={key:select(source.get(key,{}),fields) for key,fields in FIELDS.items()}
            reasoning=source.get("reasoning",{})
            target["reasoning"]["attempts"]=([select(r,ATTEMPT) for r in reasoning["attempts"]]
                                              if "attempts" in reasoning else None)
            output.append({"at":row.get("at"),"phases":target})
        return output

def export_recent_tasks(db):
    with closing(sqlite3.connect(db.resolve(strict=True).as_uri()+"?mode=ro",uri=True)) as con:
        return {task:select(json.loads(row[0]),ATTEMPT) for task in ("chat","think","extract","research")
                if (row:=con.execute("SELECT body FROM operational WHERE id=?",("inference_budget:"+task,)).fetchone())}

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--db",required=True,type=Path)
    cli.add_argument("--count",default=3,type=int,choices=range(1,13),metavar="1-12")
    cli.add_argument("--tasks",action="store_true",help="show the latest budget per inference task")
    args=cli.parse_args()
    try:
        output=export_recent_tasks(args.db) if args.tasks else export(args.db,args.count)
    except (OSError,sqlite3.Error,ValueError) as err:
        cli.exit(1,f"Cannot read diagnostic traces: {type(err).__name__}\n")
    print(json.dumps(output,ensure_ascii=True,indent=2))
