"""Command line:  adore-doe validate | run | resume | report | version      (or: python -m adore_doe ...)

Exit codes: 0 completed / ok, 1 error, 3 waiting for results, 4 stopped (e.g. the validation gate failed).
"""
from __future__ import annotations

import argparse
import sys

from . import __version__

EXIT = {"completed": 0, "waiting_for_results": 3, "stopped": 4}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="adore-doe", description="Adaptive design of experiments pipeline")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="check a configuration file").add_argument("config")
    for name, arg, text in (("run", "config", "start a new run"), ("resume", "run_dir", "continue a paused or failed run"),
                            ("report", "run_dir", "write the HTML report of a run")):
        p = sub.add_parser(name, help=text)
        p.add_argument(arg)
        p.add_argument("--language", choices=("en", "zh-TW"), help="report language (default: from the configuration)")
        if name != "report":
            p.add_argument("--no-report", action="store_true", help="do not write the report when the run ends")
    sub.add_parser("version", help="print versions")
    return ap


def _finish(run, args) -> int:
    from .pipeline import generate_report, pending_runs_file
    print(f"status: {run.status}" + (f" ({run.state['reason']})" if run.state["reason"] else ""))
    print(f"run directory: {run.path}")
    if run.status == "waiting_for_results":
        print(f"fill in the response columns of: {pending_runs_file(run)}")
        print(f'then:  adore-doe resume "{run.path}"')
    else:
        if run.state["warnings"]:
            print(f"warnings recorded: {len(run.state['warnings'])} (see the report / state.json)")
        if not args.no_report:
            print(f"report: {generate_report(run.path, args.language)}")
            if "xlsx" in run.config.report.formats:
                print("note: Excel output is not implemented yet")
    return EXIT.get(run.status, 1)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = _parser().parse_args(argv)
    try:
        if args.command == "version":
            from .pipeline import environment_info
            info = environment_info()
            print(f"adore-doe {__version__}  (python {info['python']})")
            for name, version in info["packages"].items():
                print(f"  {name}: {version or 'not installed'}")
            return 0
        from .pipeline import generate_report, load_config, resume_pipeline, run_pipeline
        if args.command == "validate":
            cfg = load_config(args.config)
            print(f"OK: project '{cfg.project.name}', {len(cfg.factors)} factor(s), {len(cfg.responses)} response(s)")
            return 0
        if args.command == "run":
            return _finish(run_pipeline(args.config), args)
        if args.command == "resume":
            return _finish(resume_pipeline(args.run_dir), args)
        print(f"report: {generate_report(args.run_dir, args.language)}")
        return 0
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1
    except Exception as e:                  # a clear message instead of a traceback; a failed run records it in state.json
        print(f"error ({type(e).__name__}): {e}", file=sys.stderr)
        return 1
