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
                            ("report", "run_dir", "write the report(s) of a run")):
        p = sub.add_parser(name, help=text)
        p.add_argument(arg)
        p.add_argument("--language", choices=("en", "zh-TW"), help="report language (default: from the configuration)")
        if name != "report":
            p.add_argument("--no-report", action="store_true", help="do not write the report when the run ends")
    sub.add_parser("version", help="print versions")
    return ap


def _write_reports(run, language) -> int:
    """Write the formats listed in the configuration; one failing format never hides the other.  Returns 0 or 1."""
    from .pipeline import generate_excel, generate_report
    code = 0
    for fmt, make in (("html", generate_report), ("xlsx", generate_excel)):
        if fmt not in run.config.report.formats:
            continue
        try:
            print(f"report: {make(run.path, language)}")
        except Exception as e:
            print(f"error: the {fmt} report was not written ({type(e).__name__}): {e}", file=sys.stderr)
            code = 1
    return code


def _finish(run, args) -> int:
    from .pipeline import pending_runs_file
    print(f"status: {run.status}" + (f" ({run.state['reason']})" if run.state["reason"] else ""))
    print(f"run directory: {run.path}")
    failed = 0
    if run.status == "waiting_for_results":
        print(f"fill in the response columns of: {pending_runs_file(run)}")
        print(f'then:  adore-doe resume "{run.path}"')
    else:
        if run.state["warnings"]:
            print(f"warnings recorded: {len(run.state['warnings'])} (see the report / state.json)")
        if not args.no_report:
            failed = _write_reports(run, args.language)
    return failed or EXIT.get(run.status, 1)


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
        from .pipeline import RunDirectory, load_config, resume_pipeline, run_pipeline
        if args.command == "validate":
            cfg = load_config(args.config)
            print(f"OK: project '{cfg.project.name}', {len(cfg.factors)} factor(s), {len(cfg.responses)} response(s)")
            return 0
        if args.command == "run":
            return _finish(run_pipeline(args.config), args)
        if args.command == "resume":
            return _finish(resume_pipeline(args.run_dir), args)
        return _write_reports(RunDirectory.open(args.run_dir), args.language)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1
    except Exception as e:                  # a clear message instead of a traceback; a failed run records it in state.json
        print(f"error ({type(e).__name__}): {e}", file=sys.stderr)
        return 1
