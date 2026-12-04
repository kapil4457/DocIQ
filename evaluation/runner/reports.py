"""Report store: JSON results + HTML report + baseline pin + regression gate."""

from __future__ import annotations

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
    rows = []
    for r in report["results"][:50]:
        color = {"pass": "var(--pass)", "fail": "var(--fail)", "error": "var(--warn)"}.get(r["status"], "var(--muted)")
        fails = [f"{x['metric']}: {x['detail']}" for x in r.get("scores", []) if x.get("pass") is False]
        rows.append(f"<tr><td>{r['id']}</td><td style='color:{color};font-weight:600'>{r['status']}</td>"
                    f"<td>{r.get('failure_type') or '—'}</td><td>{'; '.join(fails) or '—'}</td></tr>")
    metrics = "".join(
        f"<div class='tile'><b>{m}</b><span>{v['mean']:.2f}</span><small>n={v['n']}</small></div>"
        for m, v in s.get("metrics", {}).items())
    failure_rows = "".join(f"<li><b>{k}</b> × {v}</li>" for k, v in s.get("failure_types", {}).items()) or "<li>none</li>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{report['suite']} report</title>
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
<h1>{report['suite']} — {report['mode']}</h1>
<p class="meta">{report.get('run_meta', {}).get('started_at', '')} · dataset {report.get('run_meta', {}).get('dataset_version', '?')} · commit {report.get('run_meta', {}).get('commit_sha', '?')} · cost {s.get('cost', {})}</p>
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


def pin_baseline(suite: str, report: dict) -> Path:
    path = CONF.reports_dir / "baseline.json"
    baseline = json.loads(path.read_text()) if path.exists() else {}
    baseline[suite] = {
        "pass_rate": report["summary"]["pass_rate"],
        "metrics": {m: v["mean"] for m, v in report["summary"].get("metrics", {}).items()},
        "pinned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_version": report.get("run_meta", {}).get("dataset_version"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline, indent=2))
    return path


def check_gate(suite: str, report: dict, tolerance: float = 0.05) -> list[str]:
    """Returns a list of violations (empty = gate passes). Only meaningful
    against a pinned baseline from a reviewed run."""
    path = CONF.reports_dir / "baseline.json"
    if not path.exists():
        return [f"no baseline pinned for gate ({path}) — run `evaluation pin <suite>` first"]
    baseline = json.loads(path.read_text()).get(suite)
    if not baseline:
        return [f"no baseline for suite {suite}"]
    violations = []
    pr = report["summary"]["pass_rate"]
    if pr < baseline["pass_rate"] - tolerance:
        violations.append(f"pass_rate {pr:.2f} < baseline {baseline['pass_rate']:.2f} - {tolerance}")
    for m, mean in report["summary"].get("metrics", {}).items():
        base = baseline.get("metrics", {}).get(m)
        if base is not None and mean < base - tolerance:
            violations.append(f"metric {m} {mean:.2f} < baseline {base:.2f} - {tolerance}")
    return violations
