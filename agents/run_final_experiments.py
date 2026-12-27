"""Sequential matched pilot runner for B1/B2/B6 plus optional COSIN ablations.

The default mode is LIVE and is intended for the user's normal Windows CMD
environment. It never edits proxy/DNS settings. HISTORICAL_ANALYSIS is offline.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.ollama_client import CHEMLLM_MODEL, JUDGE_MODEL, OllamaClient

ROOT=Path(__file__).resolve().parents[1]
DATASET=ROOT/"data"/"evaluation"/"cosin_research_benchmark_v1.json"
EVAL=ROOT/"data"/"processed"/"evaluations"
DEFAULT_CONFIGS=("B1","B2","B6")
OPTIONAL_CONFIGS=("B3","B4","B5")
EXPECTED_DATASET_SHA256="f87211ff73b364eb1c45a9ff171826d686856ac9b6d275c58dd4fdc5c86b34c3"


def load_cases() -> list[dict[str,Any]]:
    actual=hashlib.sha256(DATASET.read_bytes()).hexdigest()
    if actual != EXPECTED_DATASET_SHA256:
        raise ValueError(f"Dataset checksum mismatch: expected {EXPECTED_DATASET_SHA256}, received {actual}")
    data=json.loads(DATASET.read_text(encoding="utf-8-sig"))
    return [x for x in data.get("cases",[]) if isinstance(x,dict) and x.get("query")]


def matched_blocks(case_ids:list[str],configs:list[str]) -> list[dict[str,Any]]:
    return [{"block_id":case_id,"case_id":case_id,"configurations":list(configs)} for case_id in case_ids]


def estimate_remaining_blocks(*,remaining_seconds:float,seconds_per_block:float)->int|None:
    if not isinstance(seconds_per_block,(int,float)) or seconds_per_block<=0:return None
    return max(0,int(max(0,remaining_seconds)//seconds_per_block))


def remaining_configs(case_id:str,configs:list[str],completed:set[tuple[str,str]])->list[str]:
    return [config for config in configs if (case_id,config) not in completed]


def within_budget(*,elapsed_seconds:float,budget_seconds:float)->bool:
    return elapsed_seconds < budget_seconds


def atomic_json(path:Path,data:Any)->None:
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding="utf-8");tmp.replace(path)


def _current_source_hash()->str:
    h=hashlib.sha256()
    for p in sorted(ROOT.rglob("*.py")):
        if any(x in p.parts for x in (".venv312","__pycache__",".git")):continue
        rel=p.relative_to(ROOT).as_posix().encode();h.update(len(rel).to_bytes(4,"big"));h.update(rel);h.update(p.read_bytes())
    return h.hexdigest()


def _provider_preflight(timeout:float=8.0)->dict[str,Any]:
    import requests
    checks={
      "PubChem":"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/aspirin/property/MolecularFormula/JSON",
      "PubMed":"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term=aspirin&retmax=1&retmode=json",
      "Europe PMC":"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=aspirin&format=json&pageSize=1",
      "DailyMed":"https://dailymed.nlm.nih.gov/dailymed/services/v2/drugnames.json?drug_name=aspirin",
    }
    out={}
    for name,url in checks.items():
        start=time.perf_counter()
        try:
            response=requests.get(url,timeout=timeout,headers={"User-Agent":"COSIN-research-evaluation/1.0 (academic software diagnostics)"})
            out[name]={"status":"AVAILABLE" if response.ok else "HTTP_ERROR","http_status":response.status_code,"elapsed_seconds":round(time.perf_counter()-start,3)}
        except requests.RequestException as exc:
            out[name]={"status":"UNAVAILABLE","error_type":type(exc).__name__,"elapsed_seconds":round(time.perf_counter()-start,3)}
        time.sleep(.35)
    out["FDA IID"]={"status":"UNAVAILABLE","reason":"Prior adapter endpoint returned HTTP 404; not required for unrelated cases."}
    return out


def _audit_for_case(case_id:str)->tuple[dict[str,Any]|None,str|None]:
    for folder in sorted(EVAL.glob("cosin-research-benchmark-v1_*"),reverse=True):
        p=folder/"predictions.json"
        if not p.exists():continue
        try:blob=json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:continue
        preds=blob if isinstance(blob,list) else blob.get("predictions",[])
        for pred in preds:
            if pred.get("case_id")==case_id and pred.get("audit_path"):
                ap=Path(pred["audit_path"]);ap=ap if ap.is_absolute() else ROOT/ap
                if ap.exists():return json.loads(ap.read_text(encoding="utf-8-sig")),pred.get("run_id")
    return None,None


def _plain(value:Any)->Any:
    if is_dataclass(value):return asdict(value)
    if isinstance(value,dict):return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_plain(x) for x in value]
    if hasattr(value,"__dict__"):return {k:_plain(v) for k,v in vars(value).items() if not k.startswith("_")}
    return value


def _worker(config:str,case:dict[str,Any],mode:str,seed:int,output:Path)->int:
    started=time.perf_counter();qid=case["case_id"];question=case["query"]
    result={"case_id":qid,"query":question,"configuration":config,"mode":mode,"run_id":uuid.uuid4().hex,"started_at":datetime.now(timezone.utc).isoformat(),"source_snapshot_sha256":_current_source_hash(),"model":CHEMLLM_MODEL,"seed":seed,"status":"FAILED","technical_failure":False,"answer":"","evidence_ids":[],"evidence_count":0,"agent_timings_ms":{},"errors":[]}
    try:
        client=OllamaClient(num_ctx=6144,seed=seed)
        if config=="B1":
            client.require_model(CHEMLLM_MODEL)
            prompt=f"Answer this benign scientific information question using only your pretrained knowledge. State uncertainty and do not invent citations.\nQuestion: {question}"
            inference_started=time.perf_counter()
            response=client.chat(CHEMLLM_MODEL,[{"role":"system","content":"You are a concise scientific information assistant. Do not give medical advice or dosing."},{"role":"user","content":prompt}],temperature=0,max_tokens=512,num_ctx=6144)
            result.update(answer=response.content,model_calls=1,eval_count=response.raw.get("eval_count"),prompt_eval_count=response.raw.get("prompt_eval_count"),response_nonempty=bool(response.content.strip()),structured_output_valid=None,agent_timings_ms={"agent2":round((time.perf_counter()-inference_started)*1000)})
        elif config=="B2":
            from agents.knowledge_agent import KnowledgeAgent
            from agents.agent0_router import route_query
            retrieval_started=time.perf_counter()
            if mode=="FROZEN_EVIDENCE_REPLAY":
                audit,_=_audit_for_case(qid);evidence=(audit or {}).get("evidence") or []
                result["snapshot_run_id"]=(audit or {}).get("request_id")
                if not result["snapshot_run_id"] or (audit or {}).get("question") != question:
                    raise ValueError("The requested case has no matching frozen evidence snapshot.")
            else:
                routed=route_query(question)
                knowledge=KnowledgeAgent(enable_kg_fallback=False,research_agent=None,top_k=5)
                retrieved=knowledge.retrieve(question,compound_name=routed.compound_name,intent_type=routed.intent_type,workflow=routed.workflow,router_result=asdict(routed),top_k=5,run_id=uuid.uuid4().hex)
                evidence=[{"evidence_id":x.record_id,"title":x.title,"text":x.content,"provider":x.provider,"source_url":x.source_url,"pmid":x.pmid,"doi":x.doi} for x in retrieved.source_records]
                result["source_status"]=retrieved.source_status;result["retrieval_timings"]=retrieved.provider_timings
            evidence = [x for x in evidence if isinstance(x, dict) and x.get("evidence_id")
                        and str(x.get("text") or x.get("content") or "").strip()][:5]
            if not evidence:
                raise ValueError("No identified passages available for retrieval-augmented generation.")
            excerpt="\n\n".join(f"[{x['evidence_id']}] {x.get('title','')}\n{str(x.get('text') or x.get('content') or '')[:1000]}" for x in evidence)
            prompt=f"Answer the question using the retrieved passages. Cite IDs for factual statements, distinguish source findings from inference, and say when the sources do not answer it.\nQUESTION: {question}\nRETRIEVED PASSAGES:\n{excerpt or 'No evidence records available.'}"
            retrieval_ms=round((time.perf_counter()-retrieval_started)*1000)
            client.require_model(CHEMLLM_MODEL)
            generation_started=time.perf_counter()
            response=client.chat(CHEMLLM_MODEL,[{"role":"system","content":"You are a retrieval-augmented scientific information assistant. Do not give medical advice or dosing."},{"role":"user","content":prompt}],temperature=0,max_tokens=512,num_ctx=6144)
            result.update(answer=response.content,model_calls=1,eval_count=response.raw.get("eval_count"),prompt_eval_count=response.raw.get("prompt_eval_count"),response_nonempty=bool(response.content.strip()),structured_output_valid=None,evidence_ids=[x.get("evidence_id") for x in evidence if x.get("evidence_id")],evidence_count=len(evidence),agent_timings_ms={"agent1":retrieval_ms,"agent2":round((time.perf_counter()-generation_started)*1000)},citation_traceability={x.get("evidence_id"):bool(x.get("source_url") or x.get("pmid") or x.get("doi")) for x in evidence if x.get("evidence_id")})
        elif config in {"B6","B4","B5","B3"}:
            from agents.orchestrator import ResearchOrchestrator
            if mode=="FROZEN_EVIDENCE_REPLAY":
                result.update(status="NOT_IMPLEMENTED",errors=["Full COSIN frozen-evidence injection is not supported by the current orchestrator; use HISTORICAL_ANALYSIS for saved B6 artifacts."])
            else:
                client.require_model(CHEMLLM_MODEL)
                options={"random_seed":seed}
                if config=="B4":options["enable_kg_fallback"]=False
                if config=="B5":options["enable_counter_evidence"]=False
                if config=="B3":options.update(enable_agent3=False,enable_agent4=False)
                run=ResearchOrchestrator(**options).run(question)
                data=_plain(run)
                result.update(answer=run.answer,evidence_ids=[x.get("evidence_id") for x in (run.evidence or []) if x.get("evidence_id")],evidence_count=len(run.evidence or []),status=run.status,final_execution_status=run.final_execution_status,scientific_verdict=run.scientific_verdict,administrative_decision=run.administrative_decision,approved=run.actual_answer_approved,abstained=run.abstained,technical_failure=run.technical_execution_failure,agent_timings_ms=run.stage_timings_ms,agent_execution_path=run.execution_path,provider_status=run.source_status,agent1_model=(run.evidence_package or {}).get("agent1_model") if isinstance(run.evidence_package,dict) else None,agent2_status=getattr(run.interpretation,"status",None),agent2_claim_count=len(getattr(run.interpretation,"claims",[]) or []),agent3_status=getattr(run.verification,"status",None),agent4_status=getattr(run.judgment,"status",None),citation_traceability={x.get("evidence_id"):bool(x.get("source_url") or x.get("pmid") or x.get("doi") or x.get("pubchem_cid")) for x in run.evidence if x.get("evidence_id")})
                result["audit_snapshot"]=data
        else:
            result.update(status="NOT_IMPLEMENTED",errors=[f"Unknown configuration {config}"])
        if config in {"B1", "B2"}:
            result["status"]="COMPLETED" if result.get("answer","").strip() else "EMPTY_OUTPUT"
    except Exception as exc:
        result["status"]="FAILED";result["technical_failure"]=True;result["errors"].append({"type":type(exc).__name__})
    result["duration_seconds"]=round(time.perf_counter()-started,3)
    atomic_json(output,result)
    return 0


def _write_incremental_csv(path:Path,rows:list[dict[str,Any]])->None:
    fields=["block_id","case_id","configuration","mode","status","duration_seconds","model","evidence_count","technical_failure","error_types","run_id"]
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="",encoding="utf-8-sig") as h:
        w=csv.DictWriter(h,fieldnames=fields,extrasaction="ignore");w.writeheader()
        for x in rows:w.writerow({**x,"error_types":";".join(str(e.get("type",e)) if isinstance(e,dict) else str(e) for e in x.get("errors",[]))})
    temp.replace(path)


def _usable_result(row:dict[str, Any])->bool:
    return row.get("technical_failure") is False and row.get("status") in {
        "COMPLETED", "APPROVED", "APPROVED_WITH_LIMITATIONS", "ABSTAIN", "NEEDS_REVISION", "NEEDS_MORE_EVIDENCE",
    }


def _run(args:argparse.Namespace)->int:
    from agents.build_final_submission import build
    if args.mode=="HISTORICAL_ANALYSIS":
        print(f"Building offline historical submission: {build()}");return 0
    hours=min(6,max(4,float(args.hours)))
    cases=load_cases();case_ids=[x["case_id"] for x in cases]
    if args.limit:case_ids=case_ids[:max(1,args.limit)]
    configs=list(DEFAULT_CONFIGS)
    if args.include_ablations:configs.extend(OPTIONAL_CONFIGS)
    EVAL.mkdir(parents=True,exist_ok=True)
    exp=Path(args.resume) if args.resume else EVAL/f"cosin-final-pilot-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    invariants = {"mode": args.mode, "seed": args.seed, "case_ids": case_ids, "configs": configs,
                  "dataset_sha256": EXPECTED_DATASET_SHA256, "source_snapshot_sha256": _current_source_hash(),
                  "models": [CHEMLLM_MODEL, JUDGE_MODEL], "case_timeout": args.case_timeout}
    if args.resume:
        checkpoint = exp/"checkpoint.json"
        if not checkpoint.is_file() or json.loads(checkpoint.read_text(encoding="utf-8-sig")).get("invariants") != invariants:
            raise ValueError("Incompatible or missing checkpoint. Use a new directory to preserve the original experiment.")
    exp.mkdir(parents=True,exist_ok=bool(args.resume))
    state_path=exp/"checkpoint.json";results_path=exp/"cases";results_path.mkdir(exist_ok=True)
    state=json.loads(state_path.read_text(encoding="utf-8-sig")) if state_path.exists() else {"experiment_id":exp.name,"mode":args.mode,"seed":args.seed,"completed":[],"started_at":datetime.now(timezone.utc).isoformat()}
    state["invariants"]=invariants
    state.pop("stopped_reason",None)
    state.pop("finished_at",None)
    rows=[]
    for p in results_path.glob("*.json"):
        try:rows.append(json.loads(p.read_text(encoding="utf-8-sig")))
        except (OSError, ValueError) as exc:
            raise ValueError("Unreadable case file. Preserve this experiment and start a new one.") from exc
    attempted={(r.get("case_id"),r.get("configuration")) for r in rows}
    completed={(r.get("case_id"),r.get("configuration")) for r in rows if _usable_result(r)}
    state["completed"]=[{"case_id":qid,"configuration":config} for qid,config in sorted(completed)]
    atomic_json(state_path,state)
    preflight={"python":sys.version,"platform":platform.platform(),"model_ids":{"B1_B2_B6":CHEMLLM_MODEL,"judge":JUDGE_MODEL},"dataset_sha256":hashlib.sha256(DATASET.read_bytes()).hexdigest(),"source_snapshot_sha256":_current_source_hash(),"dependencies":{name:bool(importlib.util.find_spec(name)) for name in ("requests","streamlit","pandas","PIL")},"provider_status":"not checked"}
    try:
        client=OllamaClient(timeout=(3,8));names=client.model_names();preflight["ollama"]={"status":"AVAILABLE","models_present":{CHEMLLM_MODEL:CHEMLLM_MODEL in names,JUDGE_MODEL:JUDGE_MODEL in names}}
    except Exception as exc:preflight["ollama"]={"status":"UNAVAILABLE","error_type":type(exc).__name__}
    if args.mode=="LIVE":preflight["providers"]=_provider_preflight()
    else:preflight["providers"]="not checked in frozen replay"
    atomic_json(exp/"preflight.json",preflight)
    budget=hours*3600;start=time.monotonic();pilot_elapsed=None
    blocks=matched_blocks(case_ids,configs)
    for bindex,block in enumerate(blocks):
        missing=remaining_configs(block["case_id"],block["configurations"],attempted)
        for config in missing:
            if not within_budget(elapsed_seconds=time.monotonic()-start,budget_seconds=budget):
                state["stopped_reason"]="time budget reached between bounded case subprocesses";break
            print(f"[{len(attempted)+1}/{len(case_ids)*len(configs)}] {block['case_id']} · {config} · {args.mode}",flush=True)
            output=results_path/f"{block['case_id']}__{config}.json"
            if output.exists():
                raise ValueError("Refusing to overwrite an existing case file.")
            worker_args=[sys.executable,"-m","agents.run_final_experiments","--worker",config,block["case_id"],args.mode,str(args.seed),str(output)]
            timeout=min(args.case_timeout,max(30,int(budget-(time.monotonic()-start))))
            worker_started=time.monotonic()
            try:
                proc=subprocess.run(worker_args,cwd=ROOT,capture_output=True,timeout=timeout,check=False)
                if not output.exists():atomic_json(output,{"case_id":block["case_id"],"configuration":config,"mode":args.mode,"status":"FAILED","technical_failure":True,"errors":[{"type":"WorkerExit","exit_code":proc.returncode}],"duration_seconds":round(time.monotonic()-worker_started,3)})
            except subprocess.TimeoutExpired:
                atomic_json(output,{"case_id":block["case_id"],"configuration":config,"mode":args.mode,"status":"TIMEOUT","technical_failure":True,"errors":[{"type":"TimeoutExpired","message":f"bounded per-case timeout after {timeout}s"}],"duration_seconds":timeout})
            row=json.loads(output.read_text(encoding="utf-8-sig"));row["block_id"]=block["block_id"];row["run_id"]=row.get("run_id") or "N/A";rows.append(row)
            attempted.add((block["case_id"],config))
            if _usable_result(row):
                completed.add((block["case_id"],config))
            _write_incremental_csv(exp/"query_wise_results.csv",rows)
            elapsed_now=time.monotonic()-start
            avg=elapsed_now/max(1,len(attempted))
            eta=avg*max(0,len(case_ids)*len(configs)-len(attempted))
            print(f"  status={row.get('status')} duration={row.get('duration_seconds','N/A')}s; estimated remaining {eta/60:.1f} min",flush=True)
            state["completed"]=[{"case_id":x[0],"configuration":x[1]} for x in sorted(completed)];state["last_updated_at"]=datetime.now(timezone.utc).isoformat();atomic_json(state_path,state)
            state["estimated_remaining_seconds"] = round(eta)
            if all((block["case_id"],c) in completed for c in configs):
                try:
                    build(output_root=exp)
                    state["dashboard_last_regenerated_after_block"]=block["case_id"]
                    atomic_json(state_path,state)
                except Exception as exc:
                    state["dashboard_regeneration_error"]=type(exc).__name__
                    atomic_json(state_path,state)
            if bindex==0 and len(completed)>=len(configs):
                pilot_elapsed=time.monotonic()-start;state["pilot_block_seconds"]=pilot_elapsed
                state["estimated_remaining_blocks"]={"estimate":estimate_remaining_blocks(remaining_seconds=budget-(time.monotonic()-start),seconds_per_block=pilot_elapsed),"basis":"single matched first-case pilot; noisy estimate"};atomic_json(state_path,state)
            if time.monotonic()-start>=budget:state["stopped_reason"]="time budget reached after completed case";break
        if state.get("stopped_reason"):break
    state["elapsed_seconds"]=round(time.monotonic()-start,2);state["finished_at"]=datetime.now(timezone.utc).isoformat();state["matched_blocks"]=[{"case_id":b["case_id"],"complete":all((b["case_id"],c) in completed for c in configs)} for b in blocks];atomic_json(state_path,state)
    try:build(output_root=exp)
    except Exception as exc:state["finalization_error"]=type(exc).__name__;atomic_json(state_path,state)
    print(json.dumps({"experiment_dir":str(exp),"mode":args.mode,"elapsed_seconds":state["elapsed_seconds"],"completed_config_cases":len(completed),"matched_blocks_complete":sum(x["complete"] for x in state["matched_blocks"]),"estimated_remaining_blocks":state.get("estimated_remaining_blocks",{}).get("estimate","N/A"),"preflight":preflight},indent=2))
    return 0


def main(argv:list[str]|None=None)->int:
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("LIVE","FROZEN_EVIDENCE_REPLAY","HISTORICAL_ANALYSIS"),default="LIVE");p.add_argument("--hours",type=float,default=float(os.getenv("COSIN_EXPERIMENT_HOURS","4")));p.add_argument("--limit",type=int,default=0);p.add_argument("--case-timeout",type=int,default=480);p.add_argument("--seed",type=int,default=20261209);p.add_argument("--include-ablations",action="store_true");p.add_argument("--resume");p.add_argument("--worker",nargs=5,metavar=("CONFIG","CASE_ID","MODE","SEED","OUTPUT"))
    args=p.parse_args(argv)
    if args.worker:
        config,case_id,mode,seed,output=args.worker;case=next((x for x in load_cases() if x["case_id"]==case_id),{"case_id":case_id,"query":""})
        if not case.get("query"):return 2
        return _worker(config,case,mode,int(seed),Path(output))
    return _run(args)


if __name__=="__main__":raise SystemExit(main())
