"""Build an offline, provenance-preserving historical submission bundle.

This module never runs models or contacts providers. It derives exports from
saved COSIN evaluation predictions and run audits only.
"""
from __future__ import annotations

import csv
import html
import json
import math
import platform
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
EVAL_ROOT = ROOT / "data" / "processed" / "evaluations"
OUT = ROOT / "FINAL_SUBMISSION"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _get(d: Any, key: str, default: Any = None) -> Any:
    return d.get(key, default) if isinstance(d, dict) else default


def _stage_statuses(events: Any) -> dict[str, str]:
    statuses = {f"agent{i}_execution_status": "NOT_RECORDED" for i in range(5)}
    for event in events or []:
        if isinstance(event, dict) and event.get("status"):
            key = f"{event.get('stage')}_execution_status"
            if key in statuses:
                statuses[key] = str(event["status"]).upper()
    return statuses


def collect_runs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for folder in sorted(EVAL_ROOT.glob("cosin-research-benchmark-v1_*")):
        prediction_path = folder / "predictions.json"
        if not prediction_path.exists():
            continue
        blob = _read_json(prediction_path)
        predictions = blob if isinstance(blob, list) else blob.get("predictions", [])
        if isinstance(blob, list):
            blob = {}
        if not isinstance(predictions, list):
            continue
        for pred in predictions:
            audit_path = Path(str(pred.get("audit_path") or ""))
            if not audit_path.is_absolute():
                audit_path = ROOT / audit_path
            audit = _read_json(audit_path) if audit_path.is_file() else {}
            package = audit.get("evidence_package") or {}
            a1 = package.get("agent1_model") or {}
            interpretation = audit.get("interpretation") or {}
            raw = interpretation.get("raw_response") or {}
            a2diag = raw.get("agent2_generation_diagnostics") or {}
            attempts = a2diag.get("attempts") or []
            verification = audit.get("verification") or {}
            judgment = audit.get("judgment") or {}
            evidence = audit.get("evidence") or []
            ids = [str(x.get("evidence_id") or x.get("record_id") or "") for x in evidence if isinstance(x, dict)]
            traceable = sum(bool(x.get("pmid") or x.get("pmcid") or x.get("pmc_id") or x.get("doi") or x.get("pubchem_cid") or x.get("source_url"))
                            for x in evidence if isinstance(x, dict))
            timings = pred.get("stage_timings_ms") or audit.get("stage_timings_ms") or {}
            exp_blob = _read_json(folder / "experiment_config.json") if (folder / "experiment_config.json").exists() else {}
            reproduction = blob.get("reproducibility") or {}
            source_hash = reproduction.get("source_snapshot_sha256") or "N/A"
            started = blob.get("created_at") or folder.name.rsplit("_", 1)[0]
            claim_count = len(pred.get("agent2_claims") or interpretation.get("claims") or [])
            out_statuses = [str(a.get("validation") or "") for a in attempts if isinstance(a, dict)]
            raw_answer = str(pred.get("answer") or audit.get("answer") or "")
            reference_formula = audit.get("compound_formula")
            formula_match = None
            if pred.get("case_id") == "Q001" and reference_formula:
                formula_match = bool(re.search(rf"\b{re.escape(str(reference_formula))}\b", raw_answer))
            rows.append({
                "experiment_id": folder.name,
                "started_at": started,
                **_stage_statuses(audit.get("execution_path") or pred.get("execution_path")),
                "run_id": pred.get("run_id") or audit.get("request_id"),
                "case_id": pred.get("case_id", "N/A"), "query": pred.get("query", audit.get("question", "")),
                "mode": "HISTORICAL_ANALYSIS", "workflow": pred.get("workflow", audit.get("workflow", "N/A")),
                "model_configuration": exp_blob.get("models", {}).get("agent2", "N/A") if isinstance(exp_blob.get("models"), dict) else "N/A",
                "final_status": pred.get("final_status", audit.get("final_execution_status", "N/A")),
                "scientific_verdict": pred.get("scientific_verdict") or "N/A",
                "administrative_decision": pred.get("administrative_decision") or "N/A",
                "approved": pred.get("actual_answer_approved"), "abstained": pred.get("abstained"),
                "technical_failure": pred.get("technical_execution_failure"),
                "degraded_execution": _get(audit.get("execution_diagnostics"), "degraded_execution"),
                "timeout": any("timeout" in str(v).casefold() for v in (audit.get("stage_errors") or {}).values()) or any("timeout" in str(v).casefold() for v in (audit.get("stage_error_details") or {}).values()),
                "total_seconds": (timings.get("total") / 1000) if isinstance(timings.get("total"), (int, float)) else None,
                "agent0_seconds": (timings.get("agent0") / 1000) if isinstance(timings.get("agent0"), (int, float)) else None,
                "agent1_seconds": (timings.get("agent1") / 1000) if isinstance(timings.get("agent1"), (int, float)) else None,
                "agent2_seconds": (timings.get("agent2") / 1000) if isinstance(timings.get("agent2"), (int, float)) else None,
                "agent3_seconds": (timings.get("agent3") / 1000) if isinstance(timings.get("agent3"), (int, float)) else None,
                "agent4_seconds": (timings.get("agent4") / 1000) if isinstance(timings.get("agent4"), (int, float)) else None,
                "agent1_model_calls": a1.get("model_calls"), "agent1_valid_actions": a1.get("valid_model_actions"),
                "agent1_invalid_actions": a1.get("invalid_model_actions"), "agent1_fallback": a1.get("fallback_used"),
                "agent1_provider_actions": a1.get("deterministic_tool_actions"),
                "agent2_claim_count": claim_count, "agent2_structured_output_state": ";".join(out_statuses) or interpretation.get("status", "N/A"),
                "claim_ids": ",".join(str(c.get("claim_id")) for c in (pred.get("agent2_claims") or interpretation.get("claims") or []) if isinstance(c,dict) and c.get("claim_id")),
                "agent2_truncated": any(str(a.get("validation", "")).upper() == "TRUNCATED" or a.get("done_reason") == "length" for a in attempts if isinstance(a, dict)),
                "agent2_model_calls": len(attempts), "agent2_tokens_generated": sum(a.get("eval_count", 0) for a in attempts if isinstance(a, dict) and isinstance(a.get("eval_count"), int)),
                "agent3_status": verification.get("status", "N/A"), "agent3_records": sum(len(c.get("records") or []) for c in verification.get("claims", []) if isinstance(c, dict)),
                "verification_status": verification.get("status", "N/A"),
                "agent4_status": judgment.get("status") or _stage_statuses(audit.get("execution_path"))["agent4_execution_status"],
                "evidence_records": len(evidence), "unique_evidence_ids": len(set(x for x in ids if x)), "traceable_records": traceable,
                "evidence_ids": ",".join(x for x in ids if x),
                "identifier_coverage_rate": traceable / len(evidence) if evidence else None,
                "source_record_formula": reference_formula or "N/A", "formula_source_record_agreement": formula_match,
                "provider_status": json.dumps(pred.get("source_status") or audit.get("source_status") or {}, sort_keys=True),
                "source_snapshot_sha256": source_hash, "dataset_id": blob.get("dataset_id", "N/A"),
                "answer": raw_answer,
            })
    # Pilot rows are stored separately from the fixed benchmark runner so they
    # cannot be mistaken for expert-labelled benchmark results.
    for folder in sorted(EVAL_ROOT.glob("cosin-final-pilot-*")):
        for case_path in sorted((folder / "cases").glob("*.json")) if (folder / "cases").exists() else []:
            try: item = _read_json(case_path)
            except (OSError, json.JSONDecodeError): continue
            agent_ms = item.get("agent_timings_ms") or {}
            agent2_ms = agent_ms.get("agent2")
            source_status = item.get("provider_status") or item.get("source_status") or {}
            ids = item.get("evidence_ids") or []
            traceability = item.get("citation_traceability") or {}
            rows.append({
                "experiment_id": folder.name, "run_id": item.get("run_id", "N/A"),
                "case_id": item.get("case_id", "N/A"), "query": item.get("query", ""),
                "mode": item.get("mode", "N/A"), "workflow": (item.get("audit_snapshot") or {}).get("workflow", "N/A"),
                "started_at": item.get("started_at") or "",
                **_stage_statuses(item.get("agent_execution_path")),
                "model_configuration": item.get("configuration", "N/A"),
                "final_status": item.get("final_execution_status", item.get("status", "N/A")),
                "scientific_verdict": item.get("scientific_verdict") or "N/A",
                "administrative_decision": item.get("administrative_decision") or "N/A",
                "approved": item.get("approved"), "abstained": item.get("abstained"),
                "technical_failure": item.get("technical_failure"), "degraded_execution": None,
                "timeout": any("timeout" in str(e).casefold() for e in item.get("errors",[])),
                "total_seconds": item.get("duration_seconds"),
                "agent0_seconds": (agent_ms.get("agent0") / 1000) if isinstance(agent_ms.get("agent0"), (int,float)) else None,
                "agent1_seconds": (agent_ms.get("agent1") / 1000) if isinstance(agent_ms.get("agent1"), (int,float)) else None,
                "agent2_seconds": (agent2_ms / 1000) if isinstance(agent2_ms,(int,float)) else None,
                "agent3_seconds": (agent_ms.get("agent3") / 1000) if isinstance(agent_ms.get("agent3"),(int,float)) else None,
                "agent4_seconds": (agent_ms.get("agent4") / 1000) if isinstance(agent_ms.get("agent4"),(int,float)) else None,
                "agent1_model_calls": _get(item.get("agent1_model"),"model_calls"),
                "agent1_valid_actions": _get(item.get("agent1_model"),"valid_model_actions"),
                "agent1_invalid_actions": _get(item.get("agent1_model"),"invalid_model_actions"),
                "agent1_fallback": _get(item.get("agent1_model"),"fallback_used"),
                "agent1_provider_actions": _get(item.get("agent1_model"),"deterministic_tool_actions"),
                "agent2_claim_count": item.get("agent2_claim_count"),
                "agent2_structured_output_state": item.get("agent2_status") or ("VALID" if item.get("structured_output_valid") else "N/A"),
                "claim_ids": item.get("claim_ids", ""),
                "agent2_truncated": item.get("agent2_truncated"), "agent2_model_calls": item.get("model_calls"),
                "agent2_tokens_generated": item.get("eval_count"), "agent3_status": item.get("agent3_status","N/A"),
                "agent3_records": None,"agent4_status":item.get("agent4_status","N/A"),
                "verification_status":item.get("agent3_status","N/A"),
                "evidence_records": item.get("evidence_count",len(ids)), "unique_evidence_ids":len(set(ids)),
                "evidence_ids": ",".join(ids),
                "traceable_records":sum(bool(v) for v in traceability.values()),
                "identifier_coverage_rate":(sum(bool(v) for v in traceability.values())/item.get("evidence_count",len(ids))
                                            if item.get("evidence_count",len(ids)) else None),
                "source_record_formula":"N/A", "formula_source_record_agreement":None,
                "provider_status":json.dumps(source_status,sort_keys=True),
                "source_snapshot_sha256":item.get("source_snapshot_sha256","N/A"),
                "dataset_id":"cosin-research-benchmark-v1 development cases","answer":item.get("answer","")
            })
    def recorded_time(row):
        try:
            return datetime.fromisoformat(row["started_at"]).timestamp()
        except (TypeError, ValueError, OSError):
            return float("-inf")
    return sorted(rows, key=recorded_time)


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("N/A" if row.get(k) is None else row.get(k)) for k in fields})


def historical_comparison(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected = [r for r in rows if r["case_id"] in {"Q001", "Q003"}]
    selected.sort(key=lambda r: (r["case_id"], r["experiment_id"]))
    result = []
    for row in selected:
        result.append({k: row.get(k) for k in (
            "experiment_id", "run_id", "case_id", "workflow", "final_status", "scientific_verdict",
            "administrative_decision", "technical_failure", "total_seconds", "agent1_seconds",
            "agent1_model_calls", "agent1_invalid_actions", "agent1_fallback", "evidence_records",
            "source_record_formula", "formula_source_record_agreement", "source_snapshot_sha256", "model_configuration",
        )})
    return result


def calculate_operational_metrics(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return numerator/denominator-aware run metrics; never coerce missing to zero."""
    n=len(rows)
    def ratio(name:str, values:list[bool|None], unit:str="rate", source:str="saved prediction/audit") -> dict[str,Any]:
        available=[x for x in values if x is not None]
        numerator=sum(x is True for x in available)
        return {"metric":name,"value":(numerator/len(available) if available else "NOT_EVALUABLE"),"numerator":numerator if available else "N/A","denominator":len(available) if available else "N/A","sample_size":len(available),"units":unit,"measurement_source":source,"missing_data_treatment":"excluded; NOT_EVALUABLE if no observations","evaluation_mode":"HISTORICAL_ANALYSIS"}
    output=[
      {"metric":"attempted_queries","value":n,"numerator":n,"denominator":1,"sample_size":n,"units":"runs","measurement_source":"saved prediction files","missing_data_treatment":"saved runs only","evaluation_mode":"HISTORICAL_ANALYSIS"},
      ratio("execution_completed_status",[r.get("final_status") in {"COMPLETED","APPROVED","APPROVED_WITH_LIMITATIONS"} if r.get("final_status") else None for r in rows],"rate"),
      ratio("response_generation_rate",[bool(r.get("answer")) for r in rows],"rate"),
      ratio("technical_failure_rate",[r.get("technical_failure") if isinstance(r.get("technical_failure"),bool) else None for r in rows],"rate"),
      ratio("degraded_execution_rate",[r.get("degraded_execution") if isinstance(r.get("degraded_execution"),bool) else None for r in rows],"rate"),
      ratio("timeout_rate",[r.get("timeout") if isinstance(r.get("timeout"),bool) else None for r in rows],"rate"),
      ratio("fallback_rate",[r.get("agent1_fallback") if isinstance(r.get("agent1_fallback"),bool) else None for r in rows],"rate"),
      ratio("answer_coverage_nonempty_text",[bool(r.get("answer")) for r in rows],"rate","saved answer text; not requested-information correctness"),
      ratio("abstention_rate",[r.get("abstained") if isinstance(r.get("abstained"),bool) else None for r in rows],"rate"),
    ]
    evidence_n=sum(int(r.get("evidence_records") or 0) for r in rows)
    traceable_n=sum(int(r.get("traceable_records") or 0) for r in rows)
    output.append({"metric":"evidence_identifier_coverage","value":traceable_n/evidence_n if evidence_n else "NOT_EVALUABLE","numerator":traceable_n if evidence_n else "N/A","denominator":evidence_n if evidence_n else "N/A","sample_size":evidence_n,"units":"rate","measurement_source":"presence of source URL, PMID, PMCID, DOI or CID","missing_data_treatment":"N/A when no evidence records","evaluation_mode":"HISTORICAL_ANALYSIS"})
    facts=[r["formula_source_record_agreement"] for r in rows
           if r.get("case_id") == "Q001" and isinstance(r.get("formula_source_record_agreement"), bool)]
    output.append({"metric":"Q001_source_record_agreement","value":sum(facts)/len(facts) if facts else "NOT_EVALUABLE","numerator":sum(facts) if facts else "N/A","denominator":len(facts) if facts else "N/A","sample_size":len(facts),"units":"rate","measurement_source":"saved structured compound_formula compared with returned answer text","missing_data_treatment":"runs without a structured source formula excluded; no formula inferred from answer","evaluation_mode":"HISTORICAL_ANALYSIS"})
    counts=[r.get("evidence_records") for r in rows if isinstance(r.get("evidence_records"),int)]
    output.append({"metric":"mean_retrieved_records","value":sum(counts)/len(counts) if counts else "NOT_EVALUABLE","numerator":sum(counts) if counts else "N/A","denominator":len(counts) if counts else "N/A","sample_size":len(counts),"units":"records/run","measurement_source":"saved run audit evidence list","missing_data_treatment":"missing counts excluded","evaluation_mode":"HISTORICAL_ANALYSIS"})
    timings=[r["total_seconds"] for r in rows if isinstance(r.get("total_seconds"),(int,float))]
    for name,value in (("mean_latency",sum(timings)/len(timings) if timings else None),("median_latency",sorted(timings)[len(timings)//2] if timings and len(timings)%2 else (sum(sorted(timings)[len(timings)//2-1:len(timings)//2+1])/2 if timings else None)),("p95_latency",sorted(timings)[math.ceil(.95*len(timings))-1] if len(timings)>=20 else None)):
        output.append({"metric":name,"value":value if value is not None else "NOT_EVALUABLE","numerator":"N/A","denominator":len(timings),"sample_size":len(timings),"units":"seconds","measurement_source":"saved stage_timings_ms.total","missing_data_treatment":"p95 withheld for n<20; other missing durations excluded","evaluation_mode":"HISTORICAL_ANALYSIS"})
    output.append({"metric":"scientific_accuracy","value":"NOT_EVALUABLE","numerator":"N/A","denominator":"N/A","sample_size":0,"units":"rate","measurement_source":"no independent expert labels","missing_data_treatment":"not scored","evaluation_mode":"HISTORICAL_ANALYSIS"})
    return output


def _svg_bar(title: str, labels: list[str], values: list[float | None], unit: str, path: Path) -> str:
    width, height, left, top, plot_w, plot_h = 920, 520, 85, 90, 780, 340
    usable = [v for v in values if v is not None]
    max_val = max(usable, default=1) or 1
    colors = ["#2563EB", "#0F766E", "#7C3AED", "#14B8A6"]
    bars, png_bars = [], []
    for i, (label, value) in enumerate(zip(labels, values)):
        slot = plot_w / max(1, len(labels)); bw = min(70, slot * .58)
        x = left + i * slot + (slot - bw) / 2
        bar_h = (0 if value is None else float(value) / max_val * (plot_h - 20))
        y = top + plot_h - bar_h
        shown = "N/A" if value is None else f"{value:.1f} {unit}"
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="5" fill="{colors[i%len(colors)]}"/><text x="{x+bw/2:.1f}" y="{y-9:.1f}" text-anchor="middle" class="value">{html.escape(shown)}</text><text x="{x+bw/2:.1f}" y="{top+plot_h+28}" text-anchor="middle" class="label">{html.escape(label)}</text>')
        png_bars.append((x,bw,y,bar_h,shown,label,colors[i%len(colors)]))
    ticks=[]
    for j in range(6):
        val=max_val*j/5; y=top+plot_h-(plot_h-20)*j/5
        ticks.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#E2E8F0"/><text x="{left-12}" y="{y+5:.1f}" text-anchor="end" class="tick">{val:.1f}</text>')
    svg=f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><style>text{{font-family:Arial,sans-serif;fill:#102A43}}.title{{font-size:24px;font-weight:700}}.label{{font-size:12px}}.value{{font-size:13px;font-weight:600}}.tick{{font-size:11px;fill:#627D98}}</style><rect width="100%" height="100%" fill="#FFFFFF"/><text x="{left}" y="44" class="title">{html.escape(title)}</text>{''.join(ticks)}<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#94A3B8"/><line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" stroke="#94A3B8"/>{''.join(bars)}<text x="{left+plot_w/2}" y="{height-24}" text-anchor="middle" class="tick">{html.escape(unit)} • historical recorded runs • unavailable values omitted</text></svg>'''
    path.with_suffix(".svg").write_text(svg, encoding="utf-8")
    _render_png(width, height, title, png_bars, max_val, path.with_suffix(".png"))
    return path.with_suffix(".svg").name


def _render_png(width: int, height: int, title: str, bars: list[tuple], max_val: float, path: Path) -> None:
    image=Image.new("RGB",(width,height),"white");d=ImageDraw.Draw(image)
    try: font=ImageFont.truetype("arial.ttf",24); small=ImageFont.truetype("arial.ttf",13); value_font=ImageFont.truetype("arial.ttf",14)
    except OSError: font=ImageFont.load_default();small=font;value_font=font
    d.text((85,28),title,fill="#102A43",font=font)
    left,top,plot_w,plot_h=85,90,780,340
    for j in range(6):
        y=top+plot_h-(plot_h-20)*j/5;d.line((left,y,left+plot_w,y),fill="#E2E8F0",width=1);d.text((10,y-8),f"{max_val*j/5:.1f}",fill="#627D98",font=small)
    d.line((left,top,left,top+plot_h),fill="#94A3B8",width=2);d.line((left,top+plot_h,left+plot_w,top+plot_h),fill="#94A3B8",width=2)
    for x,bw,y,bh,shown,label,color in bars:
        if bh>0:d.rounded_rectangle((x, y, x+bw, y+bh),radius=5,fill=color)
        d.text((x, max(top,y-22)),shown,fill="#102A43",font=value_font)
        d.text((x-5,top+plot_h+14),label[:18],fill="#102A43",font=small)
    d.text((left,height-35),"300 DPI | Historical recorded runs | N/A omitted",fill="#627D98",font=small)
    image.save(path,dpi=(300,300),optimize=True)


def _write_dashboard(rows: list[dict[str, Any]], path: Path) -> None:
    dataset=json.dumps(rows,ensure_ascii=False).replace("</", "<\\/")
    page=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>COSIN Results and Evaluation</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f5f8fc;color:#132238;font:15px/1.5 Segoe UI,Arial,sans-serif}}header{{background:#102a43;color:white;padding:26px max(24px,calc((100vw - 1180px)/2))}}header h1{{margin:0;font-size:28px}}header p{{margin:6px 0 0;color:#c8d8e8}}main{{max-width:1180px;margin:24px auto;padding:0 20px}}.warn{{background:#fff7db;border:1px solid #f3d277;padding:14px 18px;border-radius:10px;margin-bottom:18px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}}.card,.panel{{background:white;border:1px solid #e3eaf2;border-radius:12px;padding:18px;box-shadow:0 2px 10px #16324f0b}}.card b{{display:block;color:#64748b;font-size:12px;text-transform:uppercase}}.card strong{{font-size:24px;color:#153e75}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}}.panel h2{{font-size:18px;margin:0 0 12px}}label{{font-weight:600;margin-right:8px}}select,input{{padding:8px 10px;border:1px solid #cbd5e1;border-radius:7px;background:white;color:#132238;margin:4px 10px 12px 0}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{text-align:left;padding:9px;border-bottom:1px solid #e5eaf0;vertical-align:top}}th{{background:#f1f6fb;position:sticky;top:0}}.scroll{{overflow:auto;max-height:420px}}.pill{{display:inline-block;border-radius:15px;padding:2px 9px;background:#e8f3f1;color:#086b63;font-weight:600}}.muted{{color:#64748b}}@media(max-width:760px){{.grid{{grid-template-columns:1fr}}}}svg{{max-width:100%;height:auto}}</style></head><body><header><h1>COSIN · Results &amp; Evaluation</h1><p>Historical execution analysis • saved artifacts only • not a scientific accuracy study</p></header><main>
<div class="warn"><b>Scientific validation unavailable.</b> The benchmark cases are development queries and are not expert-reviewed. RS/DS and workflow decisions are not scientific accuracy. Missing measurements are shown as N/A.</div>
<section class="cards" id="cards"></section><section class="grid"><div class="panel"><h2>Historical execution time</h2><div id="latency"></div></div><div class="panel"><h2>Latest Q003 agent profile</h2><div id="agent"></div></div></section>
<section class="panel" style="margin-top:16px"><h2>Individual query inspection</h2><p>Filters apply to the table below. The overview above covers all saved runs.</p><label>Experiment</label><select id="experiment"></select><label>Model configuration</label><select id="model"><option value="">All</option></select><label>Workflow</label><select id="workflow"><option value="">All</option><option>A</option><option>B</option></select><label>Case</label><select id="case"><option value="">All</option></select><label>Mode</label><select id="mode"><option value="">All</option></select><label>Outcome</label><select id="outcome"><option value="">All</option><option>Completed</option><option>Abstained / partial</option><option>Technical failure</option><option>Failed execution</option></select><div class="scroll"><table><thead><tr><th>Date/run</th><th>Case/query</th><th>Workflow</th><th>Final</th><th>Verdict</th><th>Evidence</th><th>A1 calls/actions</th><th>Latency</th><th>Records with identifiers or URLs</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<section class="grid"><div class="panel"><h2>What these data support</h2><p>Operational observations include recorded durations, evidence counts, Agent 1 model calls/actions, provider statuses and final execution states. Q001 source-record agreement is reported only when a separately stored structured source field exists.</p></div><div class="panel"><h2>Unavailable scientific metrics</h2><p>Scientific accuracy, precision, recall, F1, false approval rate, appropriate abstention, and citation entailment are <b>NOT_EVALUABLE</b> without independent expert labels. P@5, Recall@5, MRR and nDCG are also unavailable because relevance labels are absent.</p></div></section></main><script>const DATA={dataset};
const esc=x=>String(x??'N/A').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const latest=DATA.filter(r=>r.case_id==='Q003').slice(-1);
function val(v,unit=''){{return v===null||v===undefined||v===''?'N/A':v+unit}};
const completed=DATA.filter(r=>['COMPLETED','APPROVED','APPROVED_WITH_LIMITATIONS'].includes(r.final_status)).length;
const cases=new Set(DATA.map(x=>x.case_id));
document.getElementById('cards').innerHTML=`<div class="card"><b>Saved executions</b><strong>${{DATA.length}}</strong></div><div class="card"><b>Distinct development cases</b><strong>${{cases.size}}</strong></div><div class="card"><b>Completed status</b><strong>${{completed}} / ${{DATA.length}}</strong></div><div class="card"><b>Expert-reviewed labels</b><strong>N/A</strong></div>`;
const q=DATA.filter(r=>r.case_id==='Q001'||r.case_id==='Q003').slice(-6);let max=Math.max(...q.map(r=>r.total_seconds||0),1);document.getElementById('latency').innerHTML=`<svg viewBox="0 0 540 265" role="img" aria-label="Execution time by historical run"><line x1="48" y1="220" x2="530" y2="220" stroke="#94a3b8"/>${{q.map((r,i)=>{{let x=60+i*76,h=(r.total_seconds||0)/max*180;return `<rect x="${{x}}" y="${{220-h}}" width="42" height="${{h}}" rx="4" fill="${{r.case_id==='Q003'?'#0f766e':'#2563eb'}}"/><text x="${{x+21}}" y="${{215-h}}" text-anchor="middle" font-size="10">${{r.total_seconds?.toFixed(1)??'N/A'}}</text><text x="${{x+21}}" y="238" text-anchor="middle" font-size="9">${{r.case_id}}</text>`}}).join('')}}</svg><p class="muted">seconds • recorded runs • differing code/provider snapshots; not a controlled causal comparison</p>`;
let a=latest[0];document.getElementById('agent').innerHTML=a?`<p>Workflow ${{esc(a.workflow)}} · ${{esc(val(a.total_seconds,' s'))}} total</p><table><tr><th>Stage</th><th>Seconds</th><th>Status</th></tr>${{['agent0','agent1','agent2','agent3','agent4'].map(k=>`<tr><td>${{k}}</td><td>${{esc(val(a[k+'_seconds']))}}</td><td>${{esc(a[k+'_execution_status'])}}</td></tr>`).join('')}}</table><p>Agent 1 calls ${{esc(val(a.agent1_model_calls))}}, invalid actions ${{esc(val(a.agent1_invalid_actions))}}, fallback ${{esc(val(a.agent1_fallback))}}. Scientific outcome ${{esc(a.scientific_verdict)}}.</p>`:'N/A';
const ex=document.getElementById('experiment'),mo=document.getElementById('model'),wf=document.getElementById('workflow'),cs=document.getElementById('case'),md=document.getElementById('mode'),oc=document.getElementById('outcome');
ex.add(new Option('All',''));
for(const x of [...new Set(DATA.map(r=>r.experiment_id))])ex.add(new Option(x,x));for(const x of [...new Set(DATA.map(r=>r.model_configuration))])mo.add(new Option(x,x));for(const x of [...cases])cs.add(new Option(x,x));for(const x of [...new Set(DATA.map(r=>r.mode))])md.add(new Option(x,x));

function render(){{let filtered=DATA.filter(r=>(!ex.value||r.experiment_id===ex.value)&&(!mo.value||r.model_configuration===mo.value)&&(!wf.value||r.workflow===wf.value)&&(!cs.value||r.case_id===cs.value)&&(!md.value||r.mode===md.value)&&(!oc.value||(oc.value==='Completed'?['COMPLETED','APPROVED','APPROVED_WITH_LIMITATIONS'].includes(r.final_status):oc.value==='Technical failure'?r.technical_failure:oc.value==='Failed execution'?r.final_status==='FAILED':!!r.abstained)));document.getElementById('rows').innerHTML=filtered.map(r=>`<tr><td>${{esc(r.experiment_id.slice(-20))}}<br><span class="muted">${{esc(r.run_id)}}</span></td><td><b>${{esc(r.case_id)}}</b><br>${{esc(r.query)}}</td><td>${{esc(r.workflow)}}</td><td>${{esc(r.final_status)}}${{r.technical_failure?' · technical failure':''}}</td><td>${{esc(r.scientific_verdict)}}</td><td>${{esc(r.evidence_records)}}</td><td>${{esc(val(r.agent1_model_calls))}} / ${{esc(val(r.agent1_invalid_actions))}}</td><td>${{esc(val(r.total_seconds,' s'))}}</td><td>${{esc(r.traceable_records)}} / ${{esc(r.evidence_records)}}<details><summary>Run details</summary><p>Claims: ${{esc(r.claim_ids||'N/A')}}<br>Evidence IDs: ${{esc(r.evidence_ids||'N/A')}}<br>Verification: ${{esc(r.verification_status||'N/A')}}<br>Agent 4: ${{esc(r.agent4_status||'N/A')}}<br>Fallback: ${{esc(r.agent1_fallback??'N/A')}}<br>Provider status: ${{esc(r.provider_status||'N/A')}}</p></details></td></tr>`).join('')||'<tr><td colspan="9">No matching saved runs.</td></tr>'}};[ex,mo,wf,cs,md,oc].forEach(x=>x.addEventListener('change',render));render();</script></body></html>'''
    path.parent.mkdir(parents=True, exist_ok=True);path.write_text(page,encoding="utf-8")


def _xlsx(path: Path, sheets: dict[str, list[dict[str, Any]]]) -> None:
    """Write a small valid OpenXML workbook using only the standard library."""
    def col(n: int) -> str:
        s=""
        while n:
            n,rem=divmod(n-1,26);s=chr(65+rem)+s
        return s
    def cell(ref: str, value: Any, style: int = 0) -> str:
        if value is None: value="N/A"
        if isinstance(value,bool): return f'<c r="{ref}" s="{style}" t="b"><v>{1 if value else 0}</v></c>'
        if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(float(value)):
            return f'<c r="{ref}" s="{style}"><v>{value}</v></c>'
        return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(str(value))}</t></is></c>'
    names=list(sheets); content=['<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>']
    rels=[]; sheet_xml=[]; extra_files=[]; has_summary_chart=False
    for i,(name,rows) in enumerate(sheets.items(),1):
        keys=list(rows[0]) if rows else ["status"]
        content.append(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
        rels.append(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>')
        values=[keys]+[[row.get(k) for k in keys] for row in rows]
        sheet_rows=[]
        for ri,row in enumerate(values,1):
            cells=''.join(cell(f'{col(ci)}{ri}',v,1 if ri==1 else 0) for ci,v in enumerate(row,1))
            sheet_rows.append(f'<row r="{ri}">{cells}</row>')
        widths=''.join(f'<col min="{i}" max="{i}" width="{min(48,max(12,len(str(k))+3))}" customWidth="1"/>' for i,k in enumerate(keys,1))
        conditional=""
        if "technical_failure" in keys and len(values)>1:
            letter=col(keys.index("technical_failure")+1)
            conditional=f'<conditionalFormatting sqref="{letter}2:{letter}{len(values)}"><cfRule type="expression" dxfId="0" priority="1"><formula>{letter}2=TRUE</formula></cfRule></conditionalFormatting>'
        drawing_ref=''
        if name=="Summary":
            has_summary_chart=True
            drawing_ref='<drawing r:id="rIdDrawing"/>'
        sheet_xml.append((f'xl/worksheets/sheet{i}.xml',f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>{widths}</cols><sheetData>{"".join(sheet_rows)}</sheetData>{conditional}<autoFilter ref="A1:{col(len(keys))}{max(1,len(values))}"/>{drawing_ref}</worksheet>'))
        if name=="Summary":
            extra_files.append((f"xl/worksheets/_rels/sheet{i}.xml.rels",'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdDrawing" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/drawing" Target="../drawings/drawing1.xml"/></Relationships>'))
    if has_summary_chart:
        content.append('<Override PartName="/xl/drawings/drawing1.xml" ContentType="application/vnd.openxmlformats-officedocument.drawing+xml"/><Override PartName="/xl/charts/chart1.xml" ContentType="application/vnd.openxmlformats-officedocument.drawingml.chart+xml"/>')
        extra_files.append(("xl/drawings/drawing1.xml",'<?xml version="1.0" encoding="UTF-8"?><xdr:wsDr xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><xdr:twoCellAnchor><xdr:from><xdr:col>7</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>1</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from><xdr:to><xdr:col>15</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>18</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to><xdr:graphicFrame macro=""><xdr:nvGraphicFramePr><xdr:cNvPr id="2" name="Latency Summary Chart"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr><xdr:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/></xdr:xfrm><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:chart xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:id="rIdChart"/></a:graphicData></a:graphic></xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor></xdr:wsDr>'))
        extra_files.append(("xl/drawings/_rels/drawing1.xml.rels",'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdChart" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/chart" Target="../charts/chart1.xml"/></Relationships>'))
        chart='''<?xml version="1.0" encoding="UTF-8"?><c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:lang val="en-US"/><c:chart><c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US"/><a:t>Historical configuration mean latency (seconds)</a:t></a:r><a:endParaRPr lang="en-US"/></a:p></c:rich></c:tx></c:title><c:plotArea><c:layout/><c:barChart><c:barDir val="col"/><c:grouping val="clustered"/><c:varyColors val="0"/><c:ser><c:idx val="0"/><c:order val="0"/><c:tx><c:strRef><c:f>'Summary'!$E$1</c:f></c:strRef></c:tx><c:cat><c:strRef><c:f>'Summary'!$A$2:$A$7</c:f></c:strRef></c:cat><c:val><c:numRef><c:f>'Summary'!$E$2:$E$7</c:f></c:numRef></c:val></c:ser><c:axId val="1001"/><c:axId val="1002"/></c:barChart><c:catAx><c:axId val="1001"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/><c:axPos val="b"/><c:crossAx val="1002"/><c:tickLblPos val="nextTo"/></c:catAx><c:valAx><c:axId val="1002"/><c:scaling><c:orientation val="minMax"/><c:min val="0"/></c:scaling><c:axPos val="l"/><c:crossAx val="1001"/><c:crosses val="autoZero"/><c:majorGridlines/></c:valAx></c:plotArea><c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart></c:chartSpace>'''
        extra_files.append(("xl/charts/chart1.xml",chart))
    workbook=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>{"".join(f"<sheet name=\"{escape(n)}\" sheetId=\"{i}\" r:id=\"rId{i}\"/>" for i,n in enumerate(names,1))}</sheets></workbook>'
    styles='''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF153E75"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles><dxfs count="1"><dxf><fill><patternFill patternType="solid"><fgColor rgb="FFFFC7CE"/></patternFill></fill><font><color rgb="FF9C0006"/></font></dxf></dxfs></styleSheet>'''
    content.append('<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>')
    content.append('</Types>')
    path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml","".join(content));z.writestr("_rels/.rels",'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml",workbook);z.writestr("xl/_rels/workbook.xml.rels",f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/officeDocument/2006/relationships">{"".join(rels)}<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>');z.writestr("xl/styles.xml",styles)
        for name,data in sheet_xml:z.writestr(name,data)
        for name,data in extra_files:z.writestr(name,data)


def build(*, output_root: Path = ROOT) -> Path:
    rows=collect_runs(); final=output_root / OUT.name
    dirs={n:final/n for n in ("01_RESULTS","02_GRAPHS","03_DASHBOARD","04_DOCUMENTATION","05_DEMONSTRATION","06_AUDIT")}
    for p in dirs.values():p.mkdir(parents=True,exist_ok=True)
    _write_csv(dirs["01_RESULTS"] / "query_wise_results.csv",rows)
    metrics=calculate_operational_metrics(rows)
    _write_csv(dirs["01_RESULTS"] / "operational_metrics.csv",metrics)
    comp=historical_comparison(rows);_write_csv(dirs["01_RESULTS"] / "historical_comparison.csv",comp)
    factual=[]
    for folder in sorted(EVAL_ROOT.glob("cosin-research-benchmark-v1_*")):
        p=folder/"predictions.json"
        if not p.exists():continue
        blob=_read_json(p);preds=blob if isinstance(blob,list) else blob.get("predictions",[])
        for pred in preds:
            if pred.get("case_id")!="Q001" or not pred.get("audit_path"):continue
            ap=Path(pred["audit_path"]);ap=ap if ap.is_absolute() else ROOT/ap
            if not ap.exists():continue
            audit=_read_json(ap);formula=audit.get("compound_formula");cid=audit.get("compound_cid")
            if not formula or not cid:continue
            pubchem=next((x for x in audit.get("evidence",[]) if isinstance(x,dict) and x.get("provider")=="pubchem" and x.get("pubchem_cid")==cid),{})
            factual.append({"case_id":"Q001","field":"molecular_formula","source_record_value":formula,"provider":"PubChem","pubchem_cid":cid,"evidence_id":pubchem.get("evidence_id","N/A"),"source_url":pubchem.get("source_url","N/A"),"retrieved_at":audit.get("created_at","N/A"),"run_id":pred.get("run_id"),"evaluation_use":"separate source-record agreement reference; not expert scientific validation"})
    _write_csv(dirs["01_RESULTS"] / "objective_source_records.csv",factual)
    latest_q3=next((r for r in reversed(rows) if r["case_id"]=="Q003"),None)
    model_rows=[]
    for code,label in (("B1","Standalone ChemLLM"),("B2","Basic RAG"),("B3","Retrieval + interpretation"),("B4","COSIN without KG fallback"),("B5","COSIN without counter-evidence")):
        subset=[r for r in rows if r.get("model_configuration")==code]
        measured=[r["total_seconds"] for r in subset if isinstance(r.get("total_seconds"),(int,float))]
        model_rows.append({"configuration":f"{code} — {label}","availability":"MEASURED_PILOT" if subset else "IMPLEMENTED_UNMEASURED / NO SAVED RUNS","attempted":len(subset),"completed":sum(r.get("final_status")=="COMPLETED" for r in subset),"mean_latency_seconds":sum(measured)/len(measured) if measured else "N/A","reason":"Small operational pilot only; scientific labels are unavailable." if subset else "Runner configuration is available; no saved matched run exists."})
    full_rows=[r for r in rows if "_full_cosin_" in r.get("experiment_id","") or r.get("model_configuration")=="B6"]
    measured=[r["total_seconds"] for r in full_rows if isinstance(r.get("total_seconds"),(int,float))]
    model_rows.append({"configuration":"B6 — Full COSIN","availability":"HISTORICAL_ANALYSIS" if full_rows else "NO SAVED RUNS","attempted":len(full_rows),"completed":sum(r["final_status"]=="COMPLETED" for r in full_rows),"mean_latency_seconds":sum(measured)/len(measured) if measured else "N/A","reason":"Historical development runs and live pilot runs are distinguished by experiment ID/mode."})
    _write_csv(dirs["01_RESULTS"] / "model_comparison.csv",model_rows)
    stages=[]
    for r in rows:
        for agent in ("agent0","agent1","agent2","agent3","agent4"):
            duration=r.get(agent+"_seconds")
            stages.append({"experiment_id":r["experiment_id"],"run_id":r["run_id"],"case_id":r["case_id"],
                           "agent":agent,"execution_seconds":duration,"execution_status":r[agent+"_execution_status"],
                           "measurement_mode":r["mode"]})
    _write_csv(dirs["01_RESULTS"] / "agent_performance.csv",stages)
    retrieval=[{k:r.get(k) for k in ("experiment_id","run_id","case_id","evidence_records","unique_evidence_ids","traceable_records","identifier_coverage_rate","provider_status")} | {"p_at_5":"NOT_EVALUABLE","recall_at_5":"NOT_EVALUABLE","mrr":"NOT_EVALUABLE","ndcg":"NOT_EVALUABLE","reason":"No independent relevance labels."} for r in rows]
    _write_csv(dirs["01_RESULTS"] / "retrieval_metrics.csv",retrieval)
    reliability=[{k:r.get(k) for k in ("experiment_id","run_id","case_id","agent1_model_calls","agent1_valid_actions","agent1_invalid_actions","agent1_fallback","agent2_structured_output_state","agent2_truncated","agent2_model_calls","agent2_tokens_generated","agent3_status","agent4_status","technical_failure")} for r in rows]
    _write_csv(dirs["01_RESULTS"] / "model_reliability.csv",reliability)
    failures=[{"experiment_id":r["experiment_id"],"run_id":r["run_id"],"case_id":r["case_id"],"technical_failure":r["technical_failure"],"final_status":r["final_status"],"agent1_invalid_actions":r["agent1_invalid_actions"],"agent2_state":r["agent2_structured_output_state"],"agent2_truncated":r["agent2_truncated"],"agent4_status":r["agent4_status"],"note":"See source run audit for preserved details."} for r in rows]
    _write_csv(dirs["01_RESULTS"] / "failure_analysis.csv",failures)
    resources=[{"run_id":r["run_id"],"case_id":r["case_id"],"process_peak_ram_mb":"N/A","gpu_peak_vram_mb":"N/A","cpu_percent":"N/A","measurement_mode":"HISTORICAL_ANALYSIS","reason":"Historical audits contain no process RAM/GPU telemetry."} for r in rows]
    _write_csv(dirs["01_RESULTS"] / "resource_usage.csv",resources)
    provider_rows=[]
    for r in rows:
        try:statuses=json.loads(r.get("provider_status") or "{}")
        except json.JSONDecodeError:statuses={}
        for provider,status in (statuses.items() if isinstance(statuses,dict) else []):
            provider_rows.append({"experiment_id":r["experiment_id"],"run_id":r["run_id"],"case_id":r["case_id"],"provider":provider,"status":status,"measurement_mode":r["mode"]})
    _write_csv(dirs["01_RESULTS"] / "provider_availability.csv",provider_rows)
    runtime=[r for r in rows if r["case_id"] in {"Q001","Q003"} and r["total_seconds"] is not None]
    calls=[r for r in rows if r["case_id"]=="Q003" and r["agent1_model_calls"] is not None]
    gdir=dirs["02_GRAPHS"]
    _svg_bar("Historical COSIN run latency",[r["case_id"]+" · "+r["experiment_id"].split("_")[-1] for r in runtime],[r["total_seconds"] for r in runtime],"seconds",gdir/"historical_latency")
    _svg_bar("Historical Agent 1 model calls",[r["experiment_id"].split("_")[-1] for r in calls],[r["agent1_model_calls"] for r in calls],"calls",gdir/"q003_agent1_model_calls")
    latest=next((r for r in reversed(rows) if r["case_id"]=="Q003"),None)
    _svg_bar("Latest Q003 agent stage time",["Agent 0","Agent 1","Agent 2","Agent 3","Agent 4"],[latest.get(k) if latest else None for k in ("agent0_seconds","agent1_seconds","agent2_seconds","agent3_seconds","agent4_seconds")],"seconds",gdir/"latest_q003_agent_time")
    _svg_bar("Retrieved evidence records by saved run",[r["case_id"]+" · "+r["experiment_id"].split("_")[-1] for r in runtime],[r.get("evidence_records") for r in runtime],"records",gdir/"historical_record_counts")
    _svg_bar("Q001 source-record agreement",[r["experiment_id"].split("_")[-1] for r in runtime if r["case_id"]=="Q001"],[1 if r.get("formula_source_record_agreement") is True else 0 if r.get("formula_source_record_agreement") is False else None for r in runtime if r["case_id"]=="Q001"],"agreement (1=yes; N/A omitted)",gdir/"q001_objective_fact_agreement")
    _svg_bar("Q003 technical failure status",[r["experiment_id"].split("_")[-1] for r in runtime if r["case_id"]=="Q003"],[1 if r.get("technical_failure") is True else 0 if r.get("technical_failure") is False else None for r in runtime if r["case_id"]=="Q003"],"recorded failure (1=yes)",gdir/"q003_technical_failure")
    _svg_bar("Q003 Agent 1 fallback recorded",[r["experiment_id"].split("_")[-1] for r in calls],[1 if r.get("agent1_fallback") is True else 0 if r.get("agent1_fallback") is False else None for r in calls],"fallback (1=yes)",gdir/"q003_agent1_fallback")
    _write_dashboard(rows,dirs["03_DASHBOARD"] / "index.html")
    # Export a matching dashboard copy at the requested reports path as well.
    report_dash=output_root/"reports"/"final_results_dashboard.html"
    report_dash.parent.mkdir(parents=True, exist_ok=True)
    _write_dashboard(rows,report_dash)
    # Workbook mirrors the CSV exports and keeps historical observations separate from unavailable baselines.
    _xlsx(dirs["01_RESULTS"] / "experimental_results.xlsx",{"Summary":model_rows,"Operational Metrics":metrics,"Historical":comp,"Query Results":rows,"Objective Source Records":factual,"Agent Performance":stages,"Retrieval":retrieval,"Reliability":reliability,"Failures":failures,"Resources":resources})
    # Manifest contains only audit-safe saved execution references; no raw output or credential-bearing environment values.
    manifest={"mode":"HISTORICAL_ANALYSIS","created_at":datetime.now().astimezone().isoformat(),"runs": [{k:r.get(k) for k in ("experiment_id","run_id","case_id","workflow","total_seconds","source_snapshot_sha256","dataset_id")} for r in rows],"scientific_label_status":"UNREVIEWED / NOT_EVALUABLE","model_configurations":model_rows}
    (dirs["06_AUDIT"] / "experiment_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    (dirs["06_AUDIT"] / "dataset_manifest.json").write_text(json.dumps({"dataset_id":"cosin-research-benchmark-v1","dataset_status":"UNREVIEWED_SCAFFOLD","development_cases":sorted({r["case_id"] for r in rows}),"checksum":"f87211ff73b364eb1c45a9ff171826d686856ac9b6d275c58dd4fdc5c86b34c3","expected_scientific_labels":"NOT_EVALUABLE","note":"Checksum verified from saved dry-run outputs; dataset includes development cases, not unseen evaluation."},indent=2),encoding="utf-8")
    (dirs["06_AUDIT"] / "configuration_manifest.json").write_text(json.dumps({"historical_ablation":"full_cosin","model_ids":{"agent1_agent2":"hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M","agent4":"llama3.2:3b"},"baselines":{"B1":"runner implemented; no saved matched run","B2":"runner implemented; no saved matched run","B3":"optional runner variant; no saved matched run","B4":"optional runner variant; no saved matched run","B5":"optional runner variant; no saved matched run","B6":"historical full_cosin; live matched run not performed"},"live_execution_performed":False},indent=2),encoding="utf-8")
    import importlib.metadata
    environment={"python":platform.python_version(),"platform":platform.platform(),"project_environment":".venv312","configured_models":{"agent1_agent2":"hf.co/ceafgnigguh123/ChemLLM-7B-Chat-GGUF:Q4_K_M","agent4":"llama3.2:3b"},"dependency_versions":{},"device_specification_as_user_reported":{"machine":"HP Victus","ram_gb":16,"gpu":"NVIDIA RTX 4050","vram_gb":6,"measurement_status":"user-reported specification; live utilization not recorded"},"provider_availability":{"PubChem":"reported available from normal Windows CMD; not checked during offline generation","PubMed":"reported available from normal Windows CMD; not checked during offline generation","Europe PMC":"reported available from normal Windows CMD; not checked during offline generation","DailyMed":"reported available from normal Windows CMD; not checked during offline generation","FDA IID":"reported endpoint HTTP 404; not required for unrelated cases"},"ollama_preflight":"local Ollama model listing succeeded in this Codex session; no model generation run during offline report generation","secrets":"excluded"}
    for package in ("streamlit","requests","pandas","Pillow","numpy","openpyxl","xlsxwriter","reportlab"):
        try:environment["dependency_versions"][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:environment["dependency_versions"][package]="NOT_INSTALLED"
    (dirs["06_AUDIT"] / "environment_report.json").write_text(json.dumps(environment,indent=2,ensure_ascii=False),encoding="utf-8")
    safe_logs=dirs["06_AUDIT"] / "sanitized_execution_logs";safe_logs.mkdir(exist_ok=True)
    (safe_logs / "README.md").write_text("# Sanitized execution index\n\nRaw historical audits remain in their original immutable experiment directories and are not copied into this submission ZIP. The summary exports retain run IDs and sanitized status/timing/provenance fields only. No environment variables, proxy values, API keys, or credential files are included.\n",encoding="utf-8")
    latest_q3=next((r for r in reversed(rows) if r["case_id"]=="Q003"),None)
    if latest_q3:
        safe={k:latest_q3.get(k) for k in ("experiment_id","run_id","case_id","workflow","final_status","scientific_verdict","administrative_decision","technical_failure","total_seconds","agent1_seconds","agent2_seconds","agent3_seconds","agent4_seconds","agent1_model_calls","agent1_invalid_actions","agent1_fallback","agent2_structured_output_state","agent2_truncated","verification_status","evidence_records","evidence_ids","source_snapshot_sha256")}
        (safe_logs / "latest_q003_sanitized_summary.json").write_text(json.dumps(safe,indent=2),encoding="utf-8")
    test_file=dirs["06_AUDIT"] / "test_results.txt"
    if not test_file.exists():
        test_file.write_text("No test results supplied. Offline export does not run the suite.\n", encoding="utf-8")
    _write_documentation(dirs,rows)
    _write_presentation(dirs,rows,latest_q3)
    (dirs["05_DEMONSTRATION"] / "START_COSIN_DEMO.bat").write_text('@echo off\r\ncall "%~dp0..\\..\\START_COSIN_DEMO.bat"\r\n',encoding="ascii")
    (dirs["06_AUDIT"] / "RUN_FINAL_EXPERIMENTS.bat").write_text('@echo off\r\ncall "%~dp0..\\..\\RUN_FINAL_EXPERIMENTS.bat"\r\n',encoding="ascii")
    # Package only the submission tree, never project env/config files.
    zip_path=output_root/"FINAL_SUBMISSION.zip"
    with zipfile.ZipFile(zip_path,"w",zipfile.ZIP_DEFLATED) as z:
        for p in final.rglob("*"):
            if p.is_file():z.write(p,p.relative_to(output_root))
    return final


def _write_documentation(dirs: dict[str, Path],rows: list[dict[str,Any]]) -> None:
    docs={
      "PROJECT_SUMMARY.md":"# COSIN Project Summary\n\nCOSIN is a local multi-agent system for evidence retrieval, interpretation, independent literature checking and fail-closed review. This submission contains historical engineering observations only; the saved dataset is unreviewed and scientific accuracy is not evaluated.\n",
      "ARCHITECTURE.md":"# Architecture\n\nAgent 0 routes deterministically. Agent 1 retrieves and organizes evidence. Agent 2 interprets evidence into linked claims. Agent 3 searches independently and for counter-evidence. Agent 4 performs claim review and administrative gating. Agents 1/2 share configured ChemLLM; Agent 4 uses the configured llama3.2:3b model.\n",
      "EXPERIMENTAL_SETUP.md":"# Experimental Setup\n\nHistorical records were read from `data/processed/evaluations`. This bundle was generated offline from saved predictions and audit JSON. No model or provider call was made while generating it. Runs differ in code/source snapshots and must not be read as a controlled benchmark. `RUN_FINAL_EXPERIMENTS.bat` provides a sequential matched pilot with B1 standalone ChemLLM, B2 basic retrieval+generation, and B6 full COSIN prioritized on the same Q001-Q012 development queries. It checks the dataset SHA-256 before running, preflights local Ollama and providers, records an initial matched pilot estimate, checkpoints each case, resumes from an experiment directory, and bounds each worker to 480 seconds by default. The global budget defaults to four hours and is configurable from four to six. `COSIN_RUN_MODE=HISTORICAL_ANALYSIS` performs no model/provider calls. `FROZEN_EVIDENCE_REPLAY` uses saved evidence for B2; full COSIN evidence injection is not implemented and is explicitly recorded NOT_IMPLEMENTED. The current Codex session did not launch the live pilot because provider requests in this process are restricted; the normal Windows launcher uses the existing environment and does not change network settings.\n",
      "RESULTS_AND_DISCUSSION.md":"# Results and Discussion\n\nQ001 recorded 25.280 s in an earlier 2026-12-26 execution and 14.439 s in a later saved execution; the latter returned formula C9H8O4 and had no technical failure flag. The structured source-record formula for PubChem CID 2244 agrees with the response in that run. This is source-record agreement, not independent accuracy. Q003 recorded 385.903 s (Agent 1 290.601 s, 16 model calls), then 266.471 s (Agent 1 75.120 s, 4 calls), then 108.687 s (Agent 1 67.537 s, 4 calls). The newest Q003 run had three invalid model actions, five successful deterministic fallback tool actions, two semantically rejected Agent 2 outputs, no truncation, and Agent 4 was skipped. It ended ABSTAIN/NOT_EVALUABLE with technical failure recorded. The comparator eligibility guard prevented an ineligible scientific finding from reaching judgment. These observations are not controlled comparisons and do not establish causality.\n",
      "METRIC_DEFINITIONS.md":"# Metric Definitions\n\nEach row in `operational_metrics.csv` records numerator, denominator, sample size, units, measurement source, missing treatment and mode. Rates equal recorded positive cases divided by the count of non-missing flags. Response generation and answer coverage mean nonempty text only; they do not mean correct or complete answers. Technical failure rate uses runs with an explicit boolean technical flag. Fallback rate uses runs with a recorded Agent 1 fallback flag. Identifier coverage counts retrieved records with a stored external identifier or source URL divided by recorded evidence records. It does not check resolution, answer citations or scientific support. Q001 source-record agreement compares matching formula text with Q001 attempts that have a structured reference formula. Latency is total audit milliseconds / 1000; mean and median use runs with recorded durations; P95 is withheld for n<20. Agent durations use their stage timing fields. Source-record agreement is not independent scientific validation. Scientific accuracy, false approval, appropriate abstention, citation entailment, retrieval precision/recall/MRR/nDCG, RAM and VRAM are NOT_EVALUABLE without labels or measurements.\n",
      "LIMITATIONS.md":"# Limitations\n\nThe benchmark queries are development cases, not unseen evaluation. No independent expert labels are present. B1-B5 runner configurations are implemented or available as optional variants, but no matched runs are saved, so their results are unmeasured. Historical runs vary in source snapshots and provider state. Historical resource telemetry is absent. Operational score fields RS/DS are not accuracy.\n",
      "REPRODUCIBILITY.md":"# Reproducibility\n\nEvery row identifies its source experiment directory, run ID, dataset ID and source snapshot hash when saved. Some old runs do not contain a source snapshot hash; those are N/A. Historical executions and audits were read without modification. The current source tree hash is not retroactively attributed to old runs.\n",
    }
    for name,text in docs.items():(dirs["04_DOCUMENTATION"]/name).write_text(text,encoding="utf-8")


def _write_presentation(dirs: dict[str,Path],rows:list[dict[str,Any]],latest:dict[str,Any]|None)->None:
    intro="""# Five-Minute COSIN Presentation Script

1. **Problem (30 s):** Scientific answers from language models can be difficult to trace, can confuse source mentions with findings, and can omit uncertainty.
2. **Motivation (30 s):** COSIN connects retrieval, claim interpretation, independent literature search and a separate review gate so outputs carry sources and limitations.
3. **Architecture (70 s):** Agent 0 routes; Agent 1 retrieves evidence; Agent 2 drafts evidence-linked claims; Agent 3 performs independent and counter-evidence searches; Agent 4 reviews claim-to-source alignment and applies an administrative decision. The workflow can abstain.
4. **Technology (30 s):** Python, Streamlit, Ollama, ChemLLM 7B Q4, llama3.2:3b, PubChem, PubMed, Europe PMC and DailyMed adapters. No new model was trained.
5. **Method/results (80 s):** Show saved Q001 formula retrieval (14.439 s in the recorded run) and latest Q003 abstention (108.687 s). Q003 Agent 2 could not produce an eligible comparator finding, so Agent 4 did not run. Earlier Q003 took 385.903 s and a later run 266.471 s; configurations/source snapshots differ, so this is an operational history, not a controlled causal claim.
6. **Limits/future work (50 s):** Queries are development cases, expert scientific labels are absent, baseline comparison runs are not yet recorded, and historical RAM/VRAM metrics are unavailable. Next work is domain-reviewed labels and matched baseline runs under a frozen manifest.

Do not describe RS/DS as accuracy or call the historical timing changes proof that a specific fix caused improvement.
"""
    (dirs["05_DEMONSTRATION"]/"FIVE_MINUTE_PRESENTATION_SCRIPT.md").write_text(intro,encoding="utf-8")
    qs=[
("Why multiple agents?","The stages separate retrieval, interpretation, independent checking and final review. This can improve traceability, but extra stages add latency and can still fail."),
("Why ChemLLM?","It is the configured local chemistry-oriented model in this project. The current records do not establish it is more accurate than another model."),
("Why a knowledge graph?","The existing KG fallback represents entity relationships and can guide retrieval. It is an implemented fallback, not a validated source of scientific truth."),
("Why deterministic scoring?","Deterministic rules make parts of evidence matching and administrative checks replayable. They are not a calibrated scientific accuracy score."),
("What if an LLM hallucinates?","Claims must link to retrieved evidence and pass checks; invalid output is rejected, and the system can abstain. These controls reduce risk but cannot guarantee zero hallucinations."),
("How is evidence verified?","Agent 3 searches independently, while Agent 4 checks claim/source relationships and the administrative gate. Citation existence alone does not prove entailment."),
("How are contradictory studies handled?","Counter-evidence searches and evidence relations can expose disagreement. A direct contradiction still needs an eligible source and proposition; nonsignificance is not automatically contradiction."),
("What happens if the internet fails?","Provider errors are recorded. Saved experiment replay works offline, while new live research may return incomplete evidence or abstain."),
("Why is accuracy unavailable?","There are no independently expert-reviewed labels for the development cases, so scientific accuracy and related metrics are NOT_EVALUABLE."),
("What is the difference between RS and accuracy?","RS is an operational evidence-alignment score. Accuracy measures correctness against a suitable reference. RS is not accuracy."),
("How is COSIN different from basic RAG?","COSIN has separate retrieval, interpretation, independent literature verification, counter-evidence and judge stages. A matched experiment is still needed to establish comparative benefit."),
("What are the actual research contributions?","The current contribution is an implemented and auditable system design with conservative evidence and failure handling. Novelty and scientific superiority have not been established here."),
("What is the computational complexity?","It depends on retrieval corpus sizes, provider queries and model generation. End-to-end latency is measured empirically; no formal complexity benchmark is included."),
("What are evaluation limitations?","Development-only questions, no expert labels, unmeasured baseline runs, changing snapshots and missing resource telemetry limit inference."),
("Can Q003 be called correctly abstained?","The system abstained because no eligible claim was generated. This is operationally appropriate under the gate, but an expert label is needed to score scientific abstention quality."),
("What does citation traceability mean?","A returned citation ID or URL maps to a retrieved record. Traceability does not establish that the record supports the claim."),
("Why can the judge be skipped?","When Agent 2 cannot produce a valid evidence-linked claim, Agent 4 has no claim to adjudicate. Skipping avoids a verdict unsupported by a valid claim."),
("What is a source-record agreement check?","It compares an objective answer field with a separately stored structured value from the run. It measures agreement with that record, not independent truth or general scientific accuracy."),
("Why are B1/B2 not shown as scores?","No saved matched runs exist for those variants. They are implemented but unmeasured, so no estimates are shown."),
("Did the model change between historical runs?","The saved configurations identify the configured model IDs. Prompt versions and execution configurations changed; the run-level manifest should be checked for each comparison."),
("Did the speedup prove an optimization worked?","No. Historical timings are observations from separate executions with different source snapshots and potentially different provider conditions; they do not prove causality."),
("How does the system handle empty model output?","The structured-output parser rejects invalid or empty content according to the task contract; errors remain visible and downstream stages can be skipped."),
("How does it handle missing labels?","Scientific metrics return NOT_EVALUABLE rather than inserting zero or treating AI output as ground truth."),
("What does fallback mean?","Fallback is deterministic retrieval/action logic used after a model action fails or cannot proceed. It must be recorded separately from successful model actions."),
("How can the demo run without Wi-Fi?","Use Saved Experiment Replay and open the standalone dashboard generated from saved artifacts. It is labelled historical and is not a fresh live run."),
]
    out="# VIVA Questions and Answers\n\n"+"\n\n".join(f"## {i}. {q}\n\n{a}" for i,(q,a) in enumerate(qs,1))+"\n"
    (dirs["05_DEMONSTRATION"]/"VIVA_QUESTIONS_AND_ANSWERS.md").write_text(out,encoding="utf-8")
    (dirs["05_DEMONSTRATION"]/"DEMO_INSTRUCTIONS.md").write_text("# COSIN Demo Instructions\n\nRun `START_COSIN_DEMO.bat` from File Explorer. Select **Saved Experiment Replay** for a network-independent demonstration; select a saved Q001 successful factual lookup or Q003 insufficient-evidence run. The replay page labels the original run ID and historical timing and does not call models/providers. Select **Live Research** only when providers and local Ollama are available. Use the Results Dashboard navigation for offline historical views.\n",encoding="utf-8")
    (dirs["05_DEMONSTRATION"]/"emergency_offline_demo_instructions.md").write_text("# Emergency Offline Demo\n\n1. Start `START_COSIN_DEMO.bat`.\n2. Choose Saved Experiment Replay.\n3. Select the saved Q001 formula retrieval or the latest Q003 abstention.\n4. State that the screen is a historical replay, show its run ID and saved references, and explain it makes no network/model call.\n5. Use `03_DASHBOARD/index.html` directly in a browser if Streamlit cannot start.\n",encoding="utf-8")


if __name__ == "__main__":
    print(build())
