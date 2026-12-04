"""Report store: JSON results + HTML report + baseline pin + regression gate."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

from config import get_eval_config

CONF = get_eval_config()


def write_report(reports_dir: Path, suite: str, report: dict) -> Path:
    run_dir = reports_dir / time.strftime("%Y-%m-%dT%H-%M-%S") / suite
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps(report, indent=2, default=str))
    (run_dir / "summary.json").write_text(json.dumps(report["summary"], indent=2, default=str))
    (run_dir / "report.html").write_text(render_html(report))
    return run_dir


def render_html(report: dict) -> str:
    s = report["summary"]
    # Metric details embed model answer text and error strings — escape
    # everything interpolated into the report (answer text is untrusted).
    esc = lambda v: html.escape(str(v), quote=False)
    rows = []
    for r in report["results"][:50]:
        color = {"pass": "var(--pass)", "fail": "var(--fail)", "error": "var(--warn)"}.get(r["status"], "var(--muted)")
        fails = [f"{x['metric']}: {x['detail']}" for x in r.get("scores", []) if x.get("pass") is False]
        rows.append(f"<tr><td>{esc(r['id'])}</td><td style='color:{color};font-weight:600'>{esc(r['status'])}</td>"
                    f"<td>{esc(r.get('failure_type') or '—')}</td><td>{esc('; '.join(fails) or '—')}</td></tr>")
    metrics = "".join(
        f"<div class='tile'><b>{esc(m)}</b><span>{v['mean']:.2f}</span><small>n={v['n']}</small></div>"
        for m, v in s.get("metrics", {}).items())
    failure_rows = "".join(f"<li><b>{esc(k)}</b> × {v}</li>" for k, v in s.get("failure_types", {}).items()) or "<li>none</li>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{esc(report['suite'])} report</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #f7f8fa; color: #1a1d23; }}
h1 {{ font-size: 1.5rem; }} .grid {{ display: flex; gap: 1rem; flex-wrap: wrap; margin: 1rem 0; }}
.tile {{ background: white; border: 1px solid #e2e6ec; border-radius: 10px; padding: .8rem 1.2rem; min-width: 140px; }}
.tile b {{ display: block; color: #5b6472; font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; }}
.tile span {{ font-size: 1.6rem; font-weight: 700; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
td, th {{ border-bottom: 1px solid #e2e6ec; padding: .5rem; text-align: left; }}
.meta {{ color: #5b6472; font-size: .85rem; }}
</style></head><body>
<h1>{esc(report['suite'])} — {esc(report['mode'])}</h1>
<p class="meta">{esc(report.get('run_meta', {}).get('started_at', ''))} · dataset {esc(report.get('run_meta', {}).get('dataset_version', '?'))} · commit {esc(report.get('run_meta', {}).get('commit_sha', '?'))} · cost {esc(s.get('cost', {}))}</p>
<div class="grid">
  <div class="tile"><b>cases</b><span>{s['cases']}</span></div>
  <div class="tile"><b>pass</b><span style="color:var(--pass)">{s['pass']}</span></div>
  <div class="tile"><b>fail</b><span style="color:var(--fail)">{s['fail']}</span></div>
  <div class="tile"><b>pass rate</b><span>{s['pass_rate']:.0%}</span></div>
</div>
<h2>Metric aggregates</h2><div class="grid">{metrics}</div>
<h2>Failure breakdown</h2><ul>{failure_rows}</ul>
<h2>Cases (first 50)</h2>
<table><tr><th>case</th><th>status</th><th>type</th><th>failures</th></tr>{''.join(rows)}</table>
</body></html>"""


def _baseline_entry_path(suite: str, mode: str) -> str:
    # Mock and live scores are fundamentally different populations (scripted
    # responses vs real model decisions) — they are stored and gated separately.
    return f"{suite}.{mode}"


def pin_baseline(suite: str, report: dict) -> Path:
    path = CONF.reports_dir / "baseline.json"
    baseline = json.loads(path.read_text()) if path.exists() else {}
    mode = report.get("mode", "live")
    # Legacy flat baselines (pre mode-separation) are live-baseline artifacts.
    if suite in baseline and isinstance(baseline[suite], dict) and "pass_rate" in baseline[suite]:
        baseline[f"{suite}.live"] = baseline.pop(suite)
    baseline[_baseline_entry_path(suite, mode)] = {
        "pass_rate": report["summary"]["pass_rate"],
        "metrics": {m: v["mean"] for m, v in report["summary"].get("metrics", {}).items()},
        "pinned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_version": (report.get("run_meta") or {}).get("dataset_version"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=2))
    return path


def check_gate(suite: str, report: dict, tolerance: float = 0.05) -> list[str]:
    """Returns a list of violations (empty = gate passes). Only meaningful
    against a pinned baseline from a reviewed run, of the SAME mode (mock and
    live baselines are separate) and the SAME dataset version — a changed
    corpus silently shifts every metric, so a mismatch is itself a violation."""
    path = CONF.reports_dir / "baseline.json"
    if not path.exists():
        return [f"no baseline pinned for gate ({path}) — run `evaluation pin <suite>` first"]
    mode = report.get("mode", "live")
    store = json.loads(path.read_text())
    baseline = store.get(_baseline_entry_path(suite, mode)) or store.get(suite)
    if isinstance(baseline, dict) and "pass_rate" not in baseline:
        baseline = None
    if not baseline:
        return [f"no {mode} baseline for suite {suite}"]
    violations = []
    # Incomplete cases are not evidence either way — a gate must not pass on
    # a report where required metrics were never evaluated.
    if (report["summary"].get("incomplete") or 0) > 0:
        violations.append(
            f"{report['summary']['incomplete']} incomplete case(s) — required metrics were "
            "never evaluated; fix coverage before gating")
    current_dv = (report.get("run_meta") or {}).get("dataset_version")
    if baseline.get("dataset_version") and current_dv and current_dv != baseline["dataset_version"]:
        violations.append(
            f"dataset_version changed since baseline: {baseline['dataset_version'][:12]} → "
            f"{current_dv[:12]} — re-pin the baseline before gating")
    pr = report["summary"]["pass_rate"]
    if pr < baseline["pass_rate"] - tolerance:
        violations.append(f"pass_rate {pr:.2f} < baseline {baseline['pass_rate']:.2f} - {tolerance}")
    for m, mean in report["summary"].get("metrics", {}).items():
        base = baseline.get("metrics", {}).get(m)
        if base is not None and mean < base - tolerance:
            violations.append(f"metric {m} {mean:.2f} < baseline {base:.2f} - {tolerance}")
    return violations
