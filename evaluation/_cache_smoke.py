"""Live semantic-cache smoke test: same question, two conversations, same
workspace. The 2nd turn's audit row must be a cache hit (near-zero latency,
metadata cache_hit=true, identical content)."""
import sys, time
sys.path.insert(0, ".")

from adapters import backend_client as api, db_reader
from generators.make_synthetic_docs import MANIFEST

org = api.get_eval_org()
token = api._login(org.email, org.password)
ws_id = api.create_workspace(token, org.org_id, f"eval-cache-smoke-{int(time.time())}")

entry = MANIFEST["documents"]["AURORA-SERVICES-AGREEMENT.md"]
doc_id, version_id = api.upload_document(
    token, org.org_id, ws_id, "AURORA-SERVICES-AGREEMENT.md", "md",
    entry["versions"]["v2"].encode())
print("uploaded; waiting for available...")
print("status:", api.wait_available(token, version_id, workspace_id=ws_id, timeout=600))

Q = "What is the notice period under the Aurora Services Agreement?"
results = []
for i in (1, 2):
    conv_id = api.create_conversation(token, ws_id, f"cache-smoke-{i}")
    t0 = time.perf_counter()
    res = api.send_message_stream(token, conv_id, Q)
    latency = time.perf_counter() - t0
    answer = res["payload"]["assistant"]["content"]
    umid = res["payload"]["user_message_id"]
    cid_resolved = db_reader.get_conversation_id_for_run(umid) or conv_id
    trace = db_reader.get_turn_trace(cid_resolved, umid)
    meta = (trace.get("answer") or {}).get("metadata_json") or {}
    results.append({"i": i, "latency": latency, "answer": answer,
                    "cache_hit": meta.get("cache_hit"),
                    "similarity": meta.get("cache_similarity"),
                    "citations": len(res["payload"].get("citations") or [])})
    print(f"turn {i}: {latency:.2f}s | cache_hit={meta.get('cache_hit')} "
          f"sim={meta.get('cache_similarity')} | answer={answer[:60]!r}")

first, second = results[0], results[1]
print("\nVERDICT:")
print("  first is live turn:", first["cache_hit"] is None)
print("  second is cache hit:", second["cache_hit"] is True)
print("  identical content:", first["answer"] == second["answer"])
print("  second has citations:", second["citations"] > 0)
ok = (first["cache_hit"] is None and second["cache_hit"] is True
      and first["answer"] == second["answer"] and second["citations"] > 0)
print("SMOKE:", "PASS" if ok else "FAIL")

# cleanup workspace (cascades conversations + docs + cache rows)
api.delete_workspace(token, ws_id)
print("workspace cleaned")
