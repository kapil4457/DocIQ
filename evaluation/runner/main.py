"""Evaluation CLI.

  python -m runner.main run <suite|all> [--mode live|mock|shadow] [--limit N] [--gate]
  python -m runner.main pin <suite>                 # pin baseline from the LATEST report
  python -m runner.main shadow [--hours 24]
  python -m runner.main mcp-setup | mcp-disable
"""

from __future__ import annotations

import argparse
import json
import sys

from config import get_eval_config

CONF = get_eval_config()


def _latest_report(suite: str) -> dict | None:
    reports = sorted(CONF.reports_dir.glob(f"*/{suite}/summary.json"))
    if not reports:
        return None
    run_dir = reports[-1].parent
    return json.loads((run_dir / "results.json").read_text())


def main():
    parser = argparse.ArgumentParser(prog="evaluation")
    parser.add_argument("command", choices=["run", "pin", "shadow", "mcp-setup", "mcp-disable"])
    parser.add_argument("target", nargs="?", default="all")
    parser.add_argument("--mode", default=None, choices=["live", "mock", "shadow"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="fail unless every case passes with no skips or incomplete metrics")
    parser.add_argument("--fail-on-errors", action="store_true",
                        help="exit nonzero if any case ends with status=error")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--tolerance", type=float, default=0.05)

    args = parser.parse_args()

    from runner.engine import run_suite, run_shadow, _summarize, _RunBudget
    from runner.reports import check_gate, pin_baseline

    if args.command == "shadow":
        report = run_shadow(since_hours=args.hours, limit=500)
        print(json.dumps(report["summary"], indent=2, default=str))
        return

    if args.command == "pin":
        report = _latest_report(args.target)
        if not report:
            print(f"no report found for {args.target} — run it first")
            sys.exit(1)
        path = pin_baseline(args.target, report)
        print(f"baseline pinned for {args.target}: {path}")
        return

    if args.command in ("mcp-setup", "mcp-disable"):
        from runner.mcp_setup import main as mcp_main
        sys.argv = [sys.argv[0]] + (["--disable"] if args.command == "mcp-disable" else [])
        mcp_main()
        return

    suites = list(__import__("runner.suites", fromlist=["SUITES"]).SUITES.keys()) \
        if args.target == "all" else [args.target]
    # Gate semantics: `--gate` is the zero-cost PR gate — mock mode unless a
    # mode was given explicitly. Shadow runs via its own command only.
    if args.mode == "shadow":
        print("error: `run` does not accept --mode shadow; use `evaluation shadow`")
        sys.exit(2)
    mode = args.mode or ("mock" if args.gate else None)

    all_violations = []
    case_errors = 0
    strict_failures = []
    # One budget for the whole invocation: `run all` shares the ceiling across
    # suites so the limit is a run ceiling, not a per-suite one.
    budget = _RunBudget()
    for suite in suites:
        print(f"=== {suite} ===", flush=True)
        report = run_suite(suite, mode=mode or "live", limit=args.limit, only_ids=args.only,
                           budget=budget)
        summary = report.get("summary", {})
        case_errors += int(summary.get("error", 0) or 0)
        if args.strict:
            cases = int(summary.get("cases", 0) or 0)
            passed = int(summary.get("pass", 0) or 0)
            failures = {
                key: int(summary.get(key, 0) or 0)
                for key in ("fail", "error", "incomplete", "skipped")
            }
            if cases <= 0 or passed != cases or any(failures.values()):
                strict_failures.append((suite, cases, passed, failures))
        print(f"  cases={summary.get('cases', 0)} pass={summary.get('pass', 0)} "
              f"fail={summary.get('fail', 0)} error={summary.get('error', 0)} "
              f"incomplete={summary.get('incomplete', 0)} "
              f"pass_rate={summary.get('pass_rate', 0):.0%}", flush=True)
        for result in report.get("results", []):
            if result.get("status") == "error":
                print(f"  ERROR {result.get('id', '<unknown>')}: "
                      f"{result.get('detail') or 'no details'}", flush=True)
        if summary.get("failure_types"):
            print(f"  failure types: {summary['failure_types']}", flush=True)
        if report.get("summary", {}).get("cost"):
            print(f"  cost: {report['summary']['cost']}", flush=True)
        skipped = [s.get("detail") for s in
                   [x for r in report.get("results", []) for x in r.get("scores", [])]
                   if s.get("failure_type") == "skipped"]
        for s in set(skipped):
            print(f"  skipped: {s[:120]}")
        if args.gate:
            violations = check_gate(suite, report, tolerance=args.tolerance)
            for v in violations:
                print(f"  GATE VIOLATION: {v}")
            all_violations.extend(violations)

    if all_violations:
        print(f"\nGATE FAILED: {len(all_violations)} violation(s)")
        sys.exit(1)
    if strict_failures:
        for suite, cases, passed, failures in strict_failures:
            print(f"  STRICT FAILURE {suite}: cases={cases}, pass={passed}, "
                  f"non-pass={failures}")
        print(f"\nSTRICT RUN FAILED: {len(strict_failures)} suite(s) were not fully passing")
        sys.exit(1)
    if args.fail_on_errors and case_errors:
        print(f"\nRUN FAILED: {case_errors} case(s) ended with errors")
        sys.exit(1)
    print("\ngate passed" if args.gate else "\ndone")


if __name__ == "__main__":
    main()
