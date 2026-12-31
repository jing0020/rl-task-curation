"""python -m dv.tune run|export|effects  (see README.md)"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

from . import policy
from .author import PRESETS, CommandAuthor, ManualAuthor, Waiting
from .export import export
from .harbor_io import Harbor
from .loop import Config, Loop, Stuck


def main() -> int:
    p = argparse.ArgumentParser(prog="tune", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="tune one task into the pass-rate band; run again to continue")
    r.add_argument("task", type=Path)
    r.add_argument("run", type=Path, help="folder for this run")
    r.add_argument("--agent", required=True, help="Harbor agent that attempts the task, or module:Class")
    r.add_argument("--model")
    r.add_argument("--ak", action="append", default=[], help="agent option key=value, passed to Harbor")
    r.add_argument("--author", default="manual", help=f"manual, {', '.join(PRESETS)}, or a command with {{prompt}}")
    r.add_argument("--author-name", help="which agent and model writes the edits; its results are tracked under this name "
                   "(default: the command's name)")
    r.add_argument("--log", type=Path, help="edit-effect log shared between runs (default: in the run folder)")
    r.add_argument("--learn-from", type=Path, nargs="+", default=[], help="more effect logs to learn from, for example of other solvers")
    r.add_argument("--env", default="docker")
    r.add_argument("--concurrency", type=int, default=4, help="trials at once per Harbor job; a screen runs one job per variant")
    r.add_argument("--band", type=float, nargs=2, default=(0.25, 0.75), metavar=("LO", "HI"))
    for f in fields(Config):
        if f.name not in ("lo", "hi"):
            r.add_argument("--" + f.name.replace("_", "-"), default=f.default, choices=list(policy.HARDER) if f.name == "hardening" else None,
                           type={"target": float, "notice_max": float, "hardening": str}.get(f.name, int))
    x = sub.add_parser("export", help="accepted runs to JSON lines for datavalue's scripts/rl/run_arms.py")
    x.add_argument("runs", type=Path, nargs="+")
    e = sub.add_parser("effects", help="how far each edit type moved the pass rate")
    e.add_argument("log", type=Path)
    e.add_argument("--solver", help="only this solver")
    a = p.parse_args()

    if a.cmd == "export":
        for d in a.runs:
            rep = json.loads((d / "report.json").read_text())
            if rep["status"] == "accepted":
                print(json.dumps(export(d, rep), ensure_ascii=False))
    elif a.cmd == "effects":
        rows = [json.loads(s) for s in a.log.read_text().splitlines() if s.strip()]
        for s, w in sorted({(r["solver"], r["author"]) for r in rows if a.solver in (None, r["solver"])}):
            print(f"{s}, edited by {w}\n\n{policy.summary(policy.read_log([a.log], s, w))}\n")
    else:
        cfg = Config(lo=a.band[0], hi=a.band[1],
                     **{f.name: getattr(a, f.name) for f in fields(Config) if f.name not in ("lo", "hi")})
        if not (0 <= cfg.lo < cfg.hi <= 1 and cfg.lo <= cfg.aim <= cfg.hi and 0 < cfg.aim < 1):
            p.error("the band needs 0 <= LO < HI <= 1 with the target inside it")
        author = ManualAuthor(a.author_name or "manual") if a.author == "manual" else CommandAuthor(a.author, name=a.author_name)
        runner = Harbor(a.agent, a.model, a.ak, a.concurrency, a.env)
        try:
            rep = Loop(a.task, a.run, runner, author, cfg, a.log, learn_from=a.learn_from).run()
        except Waiting as w:
            print(f"Waiting for the author: follow {w}/REQUEST.md, then run this command again.")
            return 3
        except Stuck as s:
            print(f"Stuck: {s}")
            return 4
        print((a.run / "report.md").read_text())
        return 0 if rep["status"] == "accepted" else 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
