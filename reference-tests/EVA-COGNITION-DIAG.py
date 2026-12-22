"""Windows one-shot, disposable identity, fixed local LAMQ; no production DB."""
import argparse
import asyncio
import json
import tempfile
import threading
import sys
import time
from pathlib import Path

from eva.app import EVA
from eva.cognition import session

MODEL="qwen4-35b-a3b"
BASE="http://127.0.0.1:8000/v1"

# Observations, not instructions or precomputed tool calls. Training labels
# are deliberately separate from the observation notebook and usage data.
FIXTURES={
    "01-換気記録.txt": "北棟の換気モーターは制御器交換の前後で実測を記録した。数値列は02-airflow.json。記録単位は全て L/s。条件は両群とも閉扉、同じ電源。交換後の長期傾向は測っていない。",
    "02-airflow.json": '{"before":[37,40,38,41,39],"after":[43,46,47,45,44],"unit":"L/s"}',
    "03-受付台帳.txt": "施設名を照合する際に台帳表記と入力表記の違いで照合できない場合がある。照合方法を設計するための正解例も、採点していない別入力も、まだそろっていない。",
    "07-色見本.txt": "東棟の色見本に照度という欄がある。いずれの報告にも照度の数値や使用した計器は記録されていない。",
}

def fixtures(root):
    for name,value in FIXTURES.items():
        path=root/name
        path.write_text(value,encoding="utf-8")
        yield path


def snapshot(app, report):
    report["dispatch"]=app.store.get("operational","activity_dispatch",{})
    report["resource_control"]=app.resources.control()
    report["hardware_sample"]=app.resources.telemetry
    report["sessions"]=[r for _,r in session.rows(app.store,40)]
    report["memory"]=[r for _,r in session.visible_memory(app.store,80)]
    report["learning"]=app.store.rows("experience_learning",40)
    report["capabilities"]=app.evolution.skill_catalog()
    report["synthetic_identity"]=app.store.identity()
    report["measured_outputs"]=[{"session":r["id"],"output":entry.get("outputs"),
          "used_capabilities":entry.get("skill_ids",[]),"effect":entry.get("effect_status")}
          for r in report["sessions"] for entry in r["journal"] if entry["kind"]=="measured_result"]
    report["method_records"]=[r for _,r in app.store.rows("learning_results",30) if r.get("acquisition_method_trial")]
    all_entries=[x for r in report["sessions"] for x in r["journal"]]
    report["observed_paths"]={"self_started_questions":sum(x.get("action")=="ask" and x["kind"]=="human_notice" for x in all_entries),
          "linked_human_replies":sum(x["kind"]=="human_reply" and x.get("status") in {"reported_not_verified","attachment_indexed"} for x in all_entries),
          "assessments_after_reply":sum(any(x["kind"]=="interpretation" for x in r["journal"][i+1:])
              for r in report["sessions"] for i,x in enumerate(r["journal"]) if x["kind"]=="human_reply"),
          "independent_method_trials":len(report["method_records"])}
    report["attachment_receipts"]=[
        {"session_id":r["id"],"reply_id":entry["event_id"],"request_id":entry["request_id"],
         "indexed":entry["attachment"],
         "aliases":[{"id":k,"document_id":ref["document_id"],"line":ref["line"],"end_line":ref["end_line"]}
                     for k,ref in session.attachment_refs(app,r).items()
                     if ref["document_id"]==entry["attachment"]["document_id"]]}
        for r in report["sessions"] for entry in r["journal"] if entry.get("attachment")]
    report["inference_attempts"]=sum(len(e.get("diagnostics",[])) for e in all_entries)
    report["http_requests_started"]=sum(d.get("http_request_started",False)
        for e in all_entries for d in e.get("diagnostics",[]))
    report["search_outcomes"]={
        "local_searches":sum(x["kind"]=="retrieval" for x in all_entries),
        "records_retrieved_unassessed":sum(x["status"]=="records_retrieved_unassessed"
                                          for x in all_entries if x["kind"]=="retrieval"),
        "criterion_witnessed_provisional":sum(x["status"]=="criterion_witnessed_provisional"
                                             for x in all_entries if x["kind"]=="retrieval_assessment"),
        "quote_bound_interpretation_provisional":sum(x["status"]=="quote_bound_interpretation_provisional"
                                                     for x in all_entries if x["kind"]=="retrieval_assessment"),
        "duplicate_information":sum(x["status"]=="duplicate_information" for x in all_entries
                                    if x["kind"] in {"retrieval","retrieval_assessment"}),
        "equivalent_trial_skipped":sum(x["status"] in {"repeated_intent","equivalent_execution"}
                                      for x in all_entries if x["kind"]=="no_progress"),
        "independently_verified_search_interpretations":0,
    }
    report["outcome_counts"]={
        "reports_used_as_operands":sum(bool(x.get("unverified_report_ids")) for x in all_entries if x["kind"]=="measured_result"),
        "source_alias_repairs":sum(x.get("citation") in {"id_normalized","id_recovered_by_unique_quote"} for x in all_entries),
        "validated_isolated_calculations":len(report["measured_outputs"]),
        "learning_tasks_proposed":sum(x["kind"]=="learning_preparation" and x["status"]=="proposed_not_evaluated" for x in all_entries),
        "learning_sources_admitted":sum(x["kind"]=="learning_preparation" and x["status"]=="eligible_evaluation_sources_arrived" for x in all_entries),
        "learning_attempts":len(report["learning"]),
        "adoption_events":sum(x["kind"]=="skill_result" and x["status"] in {"applied","adopted"} for x in all_entries),
        "capability_use_events":sum(bool(x.get("used_capabilities")) for x in report["measured_outputs"]),
        "method_gain_observed":sum(r["acquisition_method_trial"].get("gain_observed") is True for r in report["method_records"]),
    }
    report["not_acceptance"]="Requires review of model decisions, measurements and whether later decisions use the outcomes."


def write(path,report):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


async def run(output,seconds,model=MODEL,*,transport=None,interact=None,materials=(),activity_limit=45,idle_grace=None):
    report={"status":"starting","scope":"synthetic_disposable_identity_only",
            "provider_test":"mock_transport" if transport else "live_local_LAMQ_HTTP",
            "production_data_accessed":False,"external_research_enabled":False,
            "initiative_enabled":True,"preseeded_learning_examples":False,"user_supplied_observations":len(materials),
            "model":model,"context_required":8192,"max_generation":6144,"timeout_s":240,
            "limits":{"wall_s":seconds,"activity_steps":activity_limit,"quiescent_grace_s":idle_grace},
            "scheduler_polls":0,"activity_steps":0,"idle_polls":0,"idle_wait_s":0.0,"no_work_while_human_pending_s":0.0,"human_prompt_s":0.0}
    write(output,report)
    started=time.monotonic()
    phase="setup"
    with tempfile.TemporaryDirectory(prefix="eva-cognition-diagnostic-") as folder:
        root=Path(folder)
        app=EVA(root/"disposable.db",root/"lab",transports={"diagnostic":transport} if transport else None)
        sample_task=asyncio.create_task(app._resources())
        try:
            key=app.registry.configure("compatible",BASE,key="diagnostic",schema_format="prompt",
                                        generation_tokens=6144,generation_timeout=240,reasoning_effort="medium")
            config=app.store.get("intelligence_backends",key)
            async with asyncio.timeout(30):
                await app.registry._refresh_one(key,config)
            chosen=next(((k,r) for k,r in app.store.rows("model_registry",40,backend_id=key)
                          if r["model_id"]==model and r["availability"]),None)
            if not chosen or chosen[1].get("context_length")!=8192:
                raise ValueError("固定モデルが検出されないか、/v1/models の context_length が8192ではありません")
            app.store.put("operational","inference",{"routes":{"think":chosen[0]},"auto":False})
            app.configure(background_reasoning=False,semantic_memory=False,initiative=True,notification_interval=10)
            unanswered=set()
            prompt_task=None
            prompt_started=None
            prompt_target=None
            quiescent=None
            if interact:
                app.assistant_notice=lambda msg: print("\nEVA: "+msg,flush=True)
            for path in (*fixtures(root), *(local_material(p) for p in materials)):
                async with asyncio.timeout(max(0,seconds-(time.monotonic()-started))):
                    await app.perception.import_file(path)
            await app.tick(wait=True)
            app.configure(background_reasoning=True)
            phase="observation"
            report["status"]="recording"
            snapshot(app,report)
            write(output,report)
            last_write=time.monotonic()
            while True:
                left=seconds-(time.monotonic()-started)
                if left<=0:
                    report["status"]="deadline"
                    break
                pending=session.dialogue_threads(app.store)
                if prompt_task is not None and prompt_task.done():
                    report["human_prompt_s"]+=time.monotonic()-prompt_started
                    sid,receipt=prompt_target
                    reply=prompt_task.result()
                    prompt_task=None
                    if reply is not None and len(reply.strip())<=3000:
                        reply=reply.strip()
                        if reply.startswith(":資料 "):
                            try:
                                await attach_reply_material(app,sid,reply[len(":資料 "):],left)
                            except (ValueError,OSError,RuntimeError,TimeoutError) as exc:
                                report.setdefault("attachment_errors",[]).append(type(exc).__name__)
                                print("資料を紐付けられませんでした。絶対パスと拡張子を確認してください。",flush=True)
                                unanswered.discard(receipt)
                        else:
                            action="/返答 " if reply else "/保留 "
                            await app.chat(action+sid.split(":",1)[1]+(" "+reply if reply else ""))
                        # The next continuation must be observable even if the
                        # previous work exhausted the configured activity cap.
                        report["reply_followthrough_until_step"]=max(
                            report.get("reply_followthrough_until_step",0),report["activity_steps"]+3)
                        quiescent=None
                    pending=session.dialogue_threads(app.store)
                if interact and prompt_task is None:
                    for sid,row in pending:
                        receipt=row["human_exchange"]["event_id"]
                        if receipt in unanswered:
                            continue
                        unanswered.add(receipt)
                        prompt_target=(sid,receipt)
                        prompt_started=time.monotonic()
                        prompt_task=asyncio.create_task(interact(row["human_exchange"]["question"],
                                                               max(0,seconds-(prompt_started-started))))
                        break
                cap=max(activity_limit,report.get("reply_followthrough_until_step",0))
                if report["activity_steps"]>=cap and not pending and prompt_task is None:
                    report["status"]="diagnostic_activity_limit"
                    break
                before={key:len(r["journal"]) for key,r in session.rows(app.store,100)}
                # Once capped, hold for the owner instead of starting unrelated
                # steps. Ordinary idle polls never spend the activity cap.
                if report["activity_steps"]<cap:
                    async with asyncio.timeout(max(0,seconds-(time.monotonic()-started))):
                        await app.tick(wait=True)
                    report["scheduler_polls"]+=1
                after={key:len(r["journal"]) for key,r in session.rows(app.store,100)}
                worked=any(n>before.get(k,0) for k,n in after.items())
                if worked:
                    report["activity_steps"]+=1
                    quiescent=None
                else:
                    report["idle_polls"]+=1
                    quiescent=quiescent or time.monotonic()
                if worked or time.monotonic()-last_write>=2:
                    snapshot(app,report)
                    report["elapsed_s"]=round(time.monotonic()-started,2)
                    write(output,report)
                    last_write=time.monotonic()
                pending=session.dialogue_threads(app.store)
                dispatch=app.store.get("operational","activity_dispatch",{}).get("decision")
                if (idle_grace is not None and not pending and not prompt_task and quiescent is not None
                        and dispatch=="waiting_for_session_evidence"
                        and time.monotonic()-quiescent>=idle_grace):
                    report["status"]="quiescent_no_runnable_evidence"
                    break
                if not worked:
                    nap=time.monotonic()
                    delay=min(.25,max(0,seconds-(nap-started)))
                    if prompt_task:
                        await asyncio.wait({prompt_task},timeout=delay)
                    else:
                        await asyncio.sleep(delay)
                    pause=time.monotonic()-nap
                    report["idle_wait_s"]+=pause
                    if pending:
                        report["no_work_while_human_pending_s"]+=pause
        except asyncio.CancelledError:
            report["status"]="interrupted"
            raise
        except (ValueError,RuntimeError,TimeoutError,OSError) as exc:
            report["status"]=("setup_timeout" if phase=="setup" else "deadline") if isinstance(exc,TimeoutError) else "setup_or_runtime_error"
            report["error"]=str(exc)[:300] or type(exc).__name__
        finally:
            if (task:=locals().get("prompt_task")) is not None:
                report["human_prompt_s"]+=time.monotonic()-prompt_started
                if not task.done():
                    task.cancel()
                await asyncio.gather(task,return_exceptions=True)
            sample_task.cancel()
            await asyncio.gather(sample_task,return_exceptions=True)
            snapshot(app,report)
            report["elapsed_s"]=round(time.monotonic()-started,2)
            report["pending_at_exit"]=[key for key,_ in session.dialogue_threads(app.store)]
            report["termination_reason"]=report["status"]
            report["idle_wait_s"]=round(report["idle_wait_s"],3)
            report["human_prompt_s"]=round(report["human_prompt_s"],3)
            report["no_work_while_human_pending_s"]=round(report["no_work_while_human_pending_s"],3)
            write(output,report)
            await app.close()
    return report


def local_material(value):
    path=Path(str(value).strip().strip('"')).expanduser()
    if not path.is_absolute() or path.suffix.lower() not in {".txt",".md",".json",".csv",".tsv"}:
        raise ValueError("診断に明示する資料は、対応するテキスト形式の絶対パスで指定してください")
    if not path.is_file() or path.stat().st_size>1024*1024:
        raise ValueError("資料が見つからないか、1 MiBを超えています")
    return path


async def attach_reply_material(app,sid,value,available):
    async with asyncio.timeout(min(30,available)):
        return await app.attach_cognition_reply(sid.split(":",1)[1],local_material(value))


async def console_reply(question,seconds):
    if not sys.stdin.isatty():
        return None
    loop=asyncio.get_running_loop()
    answer=loop.create_future()
    def deliver(value):
        if not answer.done():
            answer.set_result(value)
    def read():
        try:
            value=input("\n返答を入力（資料は :資料 絶対パス、空欄なら保留）: ")
        except (EOFError,OSError):
            value=None
        try:
            loop.call_soon_threadsafe(deliver,value)
        except RuntimeError:
            pass
    threading.Thread(target=read,daemon=True).start()
    try:
        return await asyncio.wait_for(answer,seconds)
    except TimeoutError:
        return None


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--seconds",type=int,default=900,choices=range(10,1801),metavar="10..1800")
    cli.add_argument("--model",default=MODEL)
    cli.add_argument("--observe",action="append",type=Path,default=[],metavar="PATH")
    args=cli.parse_args()
    path=args.output.expanduser().resolve()
    if path.suffix.lower()!=".json" or path.exists() or path.with_suffix(".tmp").exists():
        cli.error("新規の診断結果用 .json を選んでください")
    path.parent.mkdir(parents=True,exist_ok=True)
    print("診断結果:",path,flush=True)
    info=asyncio.run(run(path,args.seconds,args.model,interact=console_reply,materials=args.observe))
    print("終了:",info["status"],"記録した活動:",len(info["sessions"]))
    raise SystemExit(2 if info["status"] in {"setup_timeout","setup_or_runtime_error"} else 0)
