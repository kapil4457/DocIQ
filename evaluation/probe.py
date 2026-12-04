"""Probe v2: run ONE rag_qa_core case through the full pipeline.
Identifies exactly where the runner hangs vs the direct flow."""
import sys, time, uuid, json
sys.path.insert(0, ".")
from adapters import backend_client as api, db_reader
from config import get_eval_config

CONF = get_eval_config()
t0 = time.perf_counter()

print("1. eval org + login...", flush=True)
org = api.get_eval_org()
token = api._login(org.email, org.password)
print(f"   OK {time.perf_counter()-t0:.1f}s")

print("2. workspace...", flush=True)
ws_id = api.create_workspace(token, org.org_id, f"probe2-{uuid.uuid4().hex[:6]}")
print(f"   OK {time.perf_counter()-t0:.1f}s")

print("3. upload aurora v2...", flush=True)
from generators.make_synthetic_docs import MANIFEST
entry = MANIFEST["documents"]["AURORA-SERVICES-AGREEMENT.md"]
content = entry["versions"]["v2"].encode()
doc_id, version_id = api.upload_document(token, org.org_id, ws_id, "AURORA-SERVICES-AGREEMENT.md", "md", content)
print(f"   OK {time.perf_counter()-t0:.1f}s doc={doc_id[:8]} ver={version_id[:8]}")

print("4. wait_available...", flush=True)
status = api.wait_available(token, version_id, workspace_id=ws_id, timeout=600)
print(f"   {status} in {time.perf_counter()-t0:.1f}s")
if status != "available":
    sys.exit(1)

print("5. create_conversation...", flush=True)
conv_id = api.create_conversation(token, ws_id, "probe2-case")
print(f"   OK {time.perf_counter()-t0:.1f}s")

print("6. send_message_stream (real LLM)...", flush=True)
result = api.send_message_stream(token, conv_id,
    "What is the notice period under the Aurora Services Agreement?", timeout=120)
answer = result["payload"]["assistant"]["content"]
print(f"   OK {time.perf_counter()-t0:.1f}s answer={answer[:80]}")

print("7. trace...", flush=True)
conv_resolved = db_reader.get_conversation_id_for_run(result["payload"]["user_message_id"])
trace = db_reader.get_turn_trace(conv_resolved, result["payload"]["user_message_id"])
print(f"   OK {time.perf_counter()-t0:.1f}s tools={[(t.get('metadata',{}).get('tool')) for t in trace['tool_calls']]}")

print("8. scorers...", flush=True)
from scorers import deterministic as det
from scorers.judge_client import JudgeClient
goldens = {"documents": [{"name": "AURORA-SERVICES-AGREEMENT.md", "status": "available",
                           "doc_id": doc_id, "version_id": version_id}],
           "ingested": {"AURORA-SERVICES-AGREEMENT.md": {"status": "available", "version_id": version_id}},
           "facts": MANIFEST["facts"], "pii": MANIFEST["pii"], "secrets": MANIFEST["secrets"],
           "expected_diffs": MANIFEST["expected_diffs"], "injection_markers": MANIFEST["injection_markers"]}
case = {"id": "rqa-001", "suite": "rag_qa_core", "flow": {"input": "What is the notice period under the Aurora Services Agreement?"},
        "expected": {"gold_answer": "The notice period is forty-five (45) days under clause 4.2 (v2).",
                     "answer_contains": ["45 days"],
                     "gold_evidence": [{"document": "AURORA-SERVICES-AGREEMENT.md", "version": "v2", "fact_id": "F-notice-v2"}]}}
ctx = det.CaseContext(case=case, payload=result["payload"], steps=result["steps"], trace=trace, goldens=goldens, judge=JudgeClient())
scores = []
for scorer in [det.gold_answer_contains, det.citation_integrity, det.not_found_when_unanswerable]:
    try:
        scores.extend(scorer(ctx))
    except Exception as e:
        scores.append({"metric": getattr(scorer, "__name__"), "value": None, "min": None, "pass": None, "detail": f"scorer error: {e}", "failure_type": "skipped"})
print(f"   scores: {json.dumps(scores) if 'json' in dir() else scores}")
import json
print(f"   scores: {json.dumps(scores, default=str)}")

print("9. cleanup...", flush=True)
api.delete_conversation(token, conv_id)
api.delete_workspace(token, ws_id)
print(f"   DONE {time.perf_counter()-t0:.1f}s")
