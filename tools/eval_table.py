#!/usr/bin/env python3
# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Turn `claude plugin eval --json` results into the README's results table (gate G3).

    python3 tools/eval_table.py results/                 # print the table (Markdown)
    python3 tools/eval_table.py results/ --readme README.md   # also rewrite it in the README

`results/` holds one folder per model, each with one JSON file per plugin, as the `evals`
workflow writes them: results/<model>/<plugin>.json. Case folders are named <skill>--<case>, so
cases are grouped by skill.

Per skill and model:
  with     mean score of its cases with the plugin
  without  mean score of the same cases without it
  delta    with - without
  fired    runs with the plugin in which the agent called the skill (the with-only `tool_used:
           Skill` grader, which claude plugin eval reports apart from the score)
A skill meets the bar on a model when with >= 0.8, delta >= +0.25, no case scores lower with the
plugin than without (CONTRIBUTING.md, gate G3), and the skill fired in at least one run: a with
arm in which it never fired did not measure the skill (a plugin that failed to load looks the same).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

START, END = "<!-- eval-table:start -->", "<!-- eval-table:end -->"
BAR_WITH, BAR_DELTA = 0.8, 0.25
MODEL_ORDER = ["opus", "sonnet", "haiku"]


def load(root: Path) -> tuple[dict, dict]:
    """skill -> model -> list of (case, with, without, runs, fired); and run metadata per model.

    fired is the number of with-arm runs in which the skill was called, or None when the case has
    no skill-fired grader."""
    cells: dict = defaultdict(lambda: defaultdict(list))
    meta: dict = defaultdict(lambda: {"cost": 0.0, "dates": set(), "versions": set(), "partial": False})
    for f in sorted(root.glob("*/*.json")):
        model = f.parent.name
        d = json.loads(f.read_text())
        m = meta[model]
        m["cost"] += float(d.get("costUsd") or 0)
        m["dates"].add(str(d.get("startedAt", ""))[:10])
        m["versions"].add(str(d.get("claudeVersion", "")))
        m["partial"] |= bool(d.get("partial"))
        for c in d.get("cases", []):
            name = c.get("name", "")
            skill = name.split("--", 1)[0]
            a = c.get("aggregates") or {}
            w, wo = a.get("score"), a.get("scoreWithout")
            if w is None or wo is None:
                continue  # a case with no baseline arm says nothing about the skill
            arms = c.get("arms") or {}
            runs = len(arms.get("with") or []) or int(c.get("runsPerCase") or 0)  # runs that happened
            cells[skill][model].append((name, float(w), float(wo), runs, fired_runs(arms.get("with"))))
    return cells, meta


def fired_runs(with_runs: list | None) -> int | None:
    """With-arm runs whose skill-fired grader passed; None when no run has one."""
    seen, fired = False, 0
    for r in with_runs or []:
        g = [g for g in r.get("graders") or []
             if g.get("name") == "skill-fired" or str(g.get("explanation", "")).startswith("Skill called")]
        if g:
            seen = True
            fired += any(x.get("passed") for x in g)
    return fired if seen else None


def summarise(rows: list) -> dict:
    n = len(rows)
    w = sum(r[1] for r in rows) / n
    wo = sum(r[2] for r in rows) / n
    worse = [r[0] for r in rows if r[1] < r[2]]
    known = [r for r in rows if r[4] is not None]
    fired = sum(r[4] for r in known) if known else None
    fired_of = sum(r[3] for r in known) if known else None
    meets = w >= BAR_WITH and (w - wo) >= BAR_DELTA and not worse and fired != 0
    return {"with": w, "without": wo, "delta": w - wo, "cases": n, "runs": min(r[3] for r in rows),
            "worse": worse, "fired": fired, "fired_of": fired_of, "meets": meets}


def table(cells: dict, meta: dict) -> str:
    models = sorted(meta, key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, m))
    if not models:
        return "_No published run yet. The cases are in each plugin's `evals/` folder. To fill this table, run the `evals` workflow; to run one plugin's cases yourself, `claude plugin eval` (see CONTRIBUTING.md)._"
    head = "| Skill | " + " | ".join(f"{m}: with / without (delta)" for m in models) + " | Meets the bar on |"
    sep = "|---|" + "---|" * len(models) + "---|"
    out = [head, sep]
    for skill in sorted(cells):
        parts, meets = [], []
        for m in models:
            rows = cells[skill].get(m)
            if not rows:
                parts.append("not run")
                continue
            s = summarise(rows)
            k = len(s["worse"])
            note = f" ({k} case{'s' if k > 1 else ''} worse)" if k else ""
            if s["fired"] is not None:
                note += f", fired {s['fired']}/{s['fired_of']}"
            parts.append(f"{s['with']:.2f} / {s['without']:.2f} ({s['delta']:+.2f}){note}")
            if s["meets"]:
                meets.append(m)
        out.append(f"| `{skill}` | " + " | ".join(parts) + f" | {', '.join(meets) or 'none'} |")
    lines = ["\n".join(out), ""]
    for m in models:
        x = meta[m]
        runs = sorted({r[3] for sk in cells.values() for r in sk.get(m, [])})
        lines.append(
            f"- **{m}**: {', '.join(str(r) for r in runs)} run(s) per case per arm, "
            f"{'/'.join(sorted(x['dates']))}, Claude Code {'/'.join(sorted(x['versions']))}, "
            f"US${x['cost']:.2f}{' (partial: the cost ceiling was hit)' if x['partial'] else ''}."
        )
    lines.append(f"- The bar: with >= {BAR_WITH}, delta >= +{BAR_DELTA}, no case worse with the skill, "
                 "and the skill fired in at least one run. Fired: runs with the plugin in which the "
                 "agent called the skill.")
    return "\n".join(lines)


def write_readme(readme: Path, body: str) -> None:
    text = readme.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{readme}: markers {START} ... {END} not found")
    pre, rest = text.split(START, 1)
    _, post = rest.split(END, 1)
    readme.write_text(f"{pre}{START}\n{body}\n{END}{post}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--readme", type=Path, help="rewrite the table between the eval-table markers")
    a = ap.parse_args()
    cells, meta = load(a.results)
    body = table(cells, meta)
    print(body)
    if a.readme:
        write_readme(a.readme, body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
