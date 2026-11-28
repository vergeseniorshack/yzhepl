#!/usr/bin/env python3
"""Build skills.json, the README's "By use case" section and its skill-count badge from the skills' frontmatter.

    python3 tools/build_index.py           # write both
    python3 tools/build_index.py --check   # exit 1 if either is out of date (tools/check.py runs this)

Each SKILL.md names its use cases, the Aperiodic datasets that fit its inputs (optional) and an
example prompt under `metadata:`. skills.json is what other sites read (aperiodic.io's use-case
pages, directories); it is generated, never edited by hand. Stdlib only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/aperiodic-io/quant-skills"
MARKETPLACE = "quant-skills"
UTM = "utm_source=github&utm_medium=readme&utm_campaign=quant-skills"
START, END = "<!-- use-cases:start -->", "<!-- use-cases:end -->"
BADGE = re.compile(r"(badge/Agent%20Skills-)\d+(-)")

# Ids match aperiodic.io's /use-cases/<slug> where a page exists.
USE_CASES = [
    {"id": "improve-your-backtest", "title": "Improve your backtest",
     "summary": "Trust a backtest only after its fills, costs, funding, look-ahead and selection are checked.",
     "website": "https://aperiodic.io/use-cases/improve-your-backtest"},
    {"id": "find-new-alpha", "title": "Find and test signals",
     "summary": "Test whether a signal predicts, for how long, and whether the best of many tries is real.",
     "website": "https://aperiodic.io/use-cases/find-new-alpha"},
    {"id": "execute-smarter", "title": "Execute smarter",
     "summary": "Measure what execution cost, against the right benchmark, with the signs right.",
     "website": "https://aperiodic.io/use-cases/execute-smarter"},
    {"id": "perp-funding", "title": "Get perp funding right",
     "summary": "Settled funding, intervals that change, the sign for each side, and carry net of costs.",
     "website": None},
    {"id": "size-and-allocate", "title": "Size and allocate",
     "summary": "Volatility targets and risk budgets estimated without look-ahead.",
     "website": None},
    {"id": "load-and-clean-data", "title": "Load and clean the data",
     "summary": "Get data in, check it, and know what each column means before any analysis.",
     "website": None},
]


def frontmatter(text: str) -> dict:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        raise ValueError("no frontmatter")
    out: dict = {}
    key = None
    for line in m.group(1).splitlines():
        top = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if top and not line.startswith((" ", "\t")):
            key, val = top.group(1), top.group(2).strip()
            out[key] = {} if key == "metadata" else val
            continue
        if key == "metadata":
            sub = re.match(r"^\s+([A-Za-z0-9_-]+):\s*(.*)$", line)
            if sub:
                out["metadata"][sub.group(1)] = sub.group(2).strip()
        elif key is not None:
            out[key] = (out[key] + " " + line.strip()).strip()
    return out


def unquote(v: str) -> str:
    v = v.strip()
    if v[:1] in {">", "|"}:
        v = v[1:].lstrip("-+").strip()
    if len(v) >= 2 and v[0] == v[-1] == '"':
        return json.loads(v)
    if len(v) >= 2 and v[0] == v[-1] == "'":
        return v[1:-1]
    return v


def skills() -> list[dict]:
    known = {u["id"] for u in USE_CASES}
    out = []
    for md in sorted(ROOT.glob("plugins/*/skills/*/SKILL.md")):
        fm = frontmatter(md.read_text())
        meta = fm.get("metadata") or {}
        name = unquote(fm["name"])
        ucs = unquote(meta.get("use-cases", "")).split()
        unknown = [u for u in ucs if u not in known]
        if not ucs or unknown:
            raise SystemExit(f"{md.relative_to(ROOT)}: metadata.use-cases must name at least one of "
                             f"{sorted(known)} (got {ucs})")
        plugin = md.parents[2].name
        rel = md.relative_to(ROOT).as_posix()
        out.append({
            "name": name,
            "plugin": plugin,
            "description": unquote(fm["description"]),
            "use_cases": ucs,
            "aperiodic_datasets": unquote(meta.get("aperiodic-datasets", "")).split(),
            "example_prompt": unquote(meta.get("example-prompt", "")),
            "path": rel,
            "url": f"{REPO}/blob/main/{rel}",
            "install": f"/plugin install {plugin}@{MARKETPLACE}",
        })
    return out


def index_json(items: list[dict]) -> str:
    doc = {
        "generated_by": "tools/build_index.py",
        "repository": REPO,
        "marketplace": MARKETPLACE,
        "add_marketplace": f"/plugin marketplace add {REPO.removeprefix('https://github.com/')}",
        "use_cases": [{**u, "skills": [s["name"] for s in items if u["id"] in s["use_cases"]]}
                      for u in USE_CASES],
        "skills": items,
    }
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def readme_section(items: list[dict]) -> str:
    lines = ["Skills grouped by the job you are doing. A skill can serve more than one."]
    for u in USE_CASES:
        # Skills whose main job this is come first, then the ones that also help with it.
        names = sorted((s for s in items if u["id"] in s["use_cases"]),
                       key=lambda s: (s["use_cases"][0] != u["id"], s["name"]))
        title = u["title"]
        lines += ["", f"**{title}.** {u['summary']}"]
        if u["website"]:
            slug = u["website"].removeprefix("https://")
            lines[-1] += f" Aperiodic's data and notebooks for it: [{slug}]({u['website']}?{UTM})."
        lines.append("")
        for s in names:
            lines.append(f"- [`{s['name']}`]({s['path']}): \"{s['example_prompt']}\"")
    return "\n".join(lines)


def splice(text: str, body: str) -> str:
    if START not in text or END not in text:
        raise SystemExit(f"README.md: markers {START} ... {END} not found")
    pre, rest = text.split(START, 1)
    _, post = rest.split(END, 1)
    return f"{pre}{START}\n{body}\n{END}{post}"


def badge(text: str, n: int) -> str:
    if not BADGE.search(text):
        raise SystemExit("README.md: the 'Agent Skills' badge was not found")
    return BADGE.sub(rf"\g<1>{n}\g<2>", text)


def main() -> int:
    check = "--check" in sys.argv
    items = skills()
    want_json = index_json(items)
    readme = ROOT / "README.md"
    want_readme = badge(splice(readme.read_text(), readme_section(items)), len(items))
    out_json = ROOT / "skills.json"
    stale = []
    if not out_json.exists() or out_json.read_text() != want_json:
        stale.append("skills.json")
    if readme.read_text() != want_readme:
        stale.append("README.md (use-cases section or skill-count badge)")
    if check:
        for s in stale:
            print(f"{s} is out of date: run python3 tools/build_index.py")
        return 1 if stale else 0
    out_json.write_text(want_json)
    readme.write_text(want_readme)
    print(f"wrote skills.json ({len(items)} skills) and the README's use-cases section")
    return 0


if __name__ == "__main__":
    sys.exit(main())
