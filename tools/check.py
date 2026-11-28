#!/usr/bin/env python3
"""Gate G0: the static checks every pull request runs. Free, offline, no model calls.

    python3 tools/check.py            # exit 0 pass, 1 fail

What it enforces (CONTRIBUTING.md, "The gates"):

- every plugin in .claude-plugin/marketplace.json exists, and every plugin folder is listed;
- each plugin folder is self-contained: .claude-plugin/plugin.json, README.md (40+ words), LICENSE;
- each skill's SKILL.md frontmatter uses only Agent Skills spec keys, its name matches its folder,
  its description says when to use it and stays under 500 characters, and the body stays short;
- skill names are unique across the repo;
- nothing in a plugin folder is over 256 KiB or binary (except images), and no parquet: fixtures
  live in tests/fixtures/, outside the plugins, so a directory submission is never held;
- a skill that touches Aperiodic says so in its SKILL.md and says how to use your own data;
- every skill has at least three eval cases (claude plugin eval format) and, if it ships scripts,
  known-answer tests under tests/;
- each eval case has a prompt.md with frontmatter, at least one grader and a skill-fired grader
  that names its own skill (tools/eval_table.py counts "fired" from it), its folder prefix names a
  skill of the same plugin, and a case.yaml (if any) carries the folder's name and existing add_dirs;
- every script a SKILL.md names exists, every script is named in its SKILL.md (an agent never runs
  a script it is not told about) and in its tests, and script file names are unique across skills
  (tests/conftest.py puts every scripts/ folder on one import path);
- plugin.json and marketplace.json agree on each plugin's description, and dependencies name
  plugins in the marketplace.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_DESCRIPTION = 500
MAX_SKILL_LINES = 250
MAX_FILE_BYTES = 256 * 1024
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
TEXT_EXT = {".md", ".py", ".json", ".yaml", ".yml", ".txt", ".csv", ".toml", ".sh", ""}
MIN_EVAL_CASES = 3
MIN_README_WORDS = 40

errors: list[str] = []
script_names: dict[str, Path] = {}
market_entries: dict[str, dict] = {}


def err(where: Path | str, msg: str) -> None:
    rel = where.relative_to(ROOT) if isinstance(where, Path) else where
    errors.append(f"{rel}: {msg}")


def frontmatter(text: str) -> tuple[dict[str, str], str] | None:
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    if not m:
        return None
    fields: dict[str, str] = {}
    key = None
    for line in m.group(1).splitlines():
        top = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        if top and not line.startswith((" ", "\t")):
            key = top.group(1)
            fields[key] = top.group(2).strip()
        elif key is not None:  # folded or nested continuation
            fields[key] = (fields[key] + " " + line.strip()).strip()
    return fields, m.group(2)


def unquote(value: str) -> str:
    value = value.strip()
    if value[:1] in {">", "|"}:
        value = value[1:].lstrip("-+").strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return value


def check_skill(skill_dir: Path, plugin_dir: Path, seen: dict[str, Path]) -> None:
    md = skill_dir / "SKILL.md"
    if not md.exists():
        err(skill_dir, "no SKILL.md")
        return
    text = md.read_text(encoding="utf-8")
    parsed = frontmatter(text)
    if parsed is None:
        err(md, "no YAML frontmatter")
        return
    fields, body = parsed
    extra = set(fields) - SPEC_KEYS
    if extra:
        err(md, f"frontmatter keys outside the Agent Skills spec: {sorted(extra)} "
                "(claude.ai uploads reject them)")
    name = unquote(fields.get("name", ""))
    if name != skill_dir.name:
        err(md, f"name '{name}' must equal the folder name '{skill_dir.name}'")
    if not NAME_RE.match(name) or len(name) > 64:
        err(md, f"name '{name}' must be 1-64 chars of a-z, 0-9 and single hyphens")
    if "claude" in name or "anthropic" in name:
        err(md, "name must not contain 'claude' or 'anthropic'")
    if name in seen:
        err(md, f"skill name '{name}' also used in {seen[name].relative_to(ROOT)}")
    seen[name] = skill_dir
    desc = unquote(fields.get("description", ""))
    if not desc:
        err(md, "description is empty")
    if len(desc) > MAX_DESCRIPTION:
        err(md, f"description is {len(desc)} chars; keep it under {MAX_DESCRIPTION} "
                "(Codex trims the whole skill list at 8,000)")
    if not re.search(r"\buse (this skill )?when\b", desc, re.I):
        err(md, "description must say when to use it ('Use when ...')")
    lines = text.count("\n") + 1
    if lines > MAX_SKILL_LINES:
        err(md, f"{lines} lines; keep SKILL.md under {MAX_SKILL_LINES} and move detail to references/")

    # Aperiodic disclosure: a skill that touches it says so, and says how to swap it out.
    touches = any(
        re.search(r"aperiodic", p.read_text(encoding="utf-8", errors="ignore"), re.I)
        for p in skill_dir.rglob("*")
        if p.is_file() and p.suffix in TEXT_EXT and "__pycache__" not in p.parts
    )
    if touches:
        if not re.search(r"Aperiodic", body):
            err(md, "a file in this skill uses Aperiodic; SKILL.md must say so")
        if not re.search(r"your own data", body, re.I):
            err(md, "a skill that uses Aperiodic must say how to use your own data")

    # Evals: case folders named <skill>--<case> under the plugin's evals/.
    if not (plugin_dir / "evals").exists():
        err(plugin_dir, "no evals/ folder")
    cases = [p for p in (plugin_dir / "evals").glob(f"{name}--*") if p.is_dir()]
    if len(cases) < MIN_EVAL_CASES:
        err(skill_dir, f"{len(cases)} eval case(s) in {plugin_dir.name}/evals/{name}--*; "
                       f"need {MIN_EVAL_CASES}")
    for case in cases:
        check_case(case, name)
    # Known-answer tests for scripts, and scripts the SKILL.md actually points at.
    scripts = sorted((skill_dir / "scripts").glob("*.py")) if (skill_dir / "scripts").exists() else []
    tests = list((ROOT / "tests").glob(f"test_{name.replace('-', '_')}*.py"))
    if scripts and not tests:
        err(skill_dir, f"ships scripts but has no tests/test_{name.replace('-', '_')}*.py")
    test_text = "\n".join(t.read_text(encoding="utf-8") for t in tests)
    for ref in sorted(set(re.findall(r"\b((?:scripts|references)/[\w.-]+\.(?:py|md))", text))):
        if not (skill_dir / ref).exists():
            err(md, f"names {ref}, which does not exist")
    for script in scripts:
        if script.name == "qsio.py":
            continue
        if script.name not in body:
            err(md, f"never names scripts/{script.name}; say when to run it, or remove it")
        if tests and not re.search(rf"\b{re.escape(script.stem)}\b", test_text):
            err(script, f"no test in tests/test_{name.replace('-', '_')}*.py mentions {script.stem}")
        other = script_names.setdefault(script.name, script)
        if other != script:
            err(script, f"script name also used in {other.relative_to(ROOT)}; tests import every "
                        "script by its bare name, so names must be unique across skills")


def check_case(case: Path, skill: str) -> None:
    prompt = case / "prompt.md"
    if not prompt.exists():
        err(case, "no prompt.md")
    elif frontmatter(prompt.read_text(encoding="utf-8")) is None:
        err(prompt, "no frontmatter (max_turns, allowed_tools, ...)")
    graders = sorted((case / "graders").glob("*.md"))
    if not graders:
        err(case, "no graders/*.md")
    fired = case / "graders" / "skill-fired.md"
    if not fired.exists():
        err(case, "no graders/skill-fired.md: the results table cannot tell whether the skill ran")
    elif not re.search(rf"(?<![\w-]){re.escape(skill)}(?![\w-])", fired.read_text(encoding="utf-8")):
        err(fired, f"does not match the skill '{skill}'")
    spec = case / "case.yaml"
    if spec.exists():
        y = spec.read_text(encoding="utf-8")
        m = re.search(r"^name:\s*['\"]?([\w-]+)", y, re.M)
        if not m or m.group(1) != case.name:
            err(spec, f"name must equal the folder name '{case.name}'")
        dirs = re.search(r"add_dirs:\s*\[([^\]]*)\]", y)
        for d in (dirs.group(1).split(",") if dirs else []):
            d = d.strip().strip("'\"")
            if d and not (case / d).is_dir():
                err(spec, f"add_dirs names '{d}', which is not a folder in the case")


def check_plugin(plugin_dir: Path, seen: dict[str, Path]) -> None:
    manifest = plugin_dir / ".claude-plugin" / "plugin.json"
    if not manifest.exists():
        err(plugin_dir, "no .claude-plugin/plugin.json")
    else:
        data = json.loads(manifest.read_text())
        if data.get("name") != plugin_dir.name:
            err(manifest, f"name '{data.get('name')}' must equal the folder '{plugin_dir.name}'")
        entry = market_entries.get(plugin_dir.name, {})
        if entry and entry.get("description") != data.get("description"):
            err(manifest, "description differs from its entry in .claude-plugin/marketplace.json")
        for dep in data.get("dependencies", []):
            if dep not in market_entries:
                err(manifest, f"depends on '{dep}', which is not in the marketplace")
            elif dep == plugin_dir.name:
                err(manifest, "depends on itself")
    readme = plugin_dir / "README.md"
    if not readme.exists():
        err(plugin_dir, "no README.md")
    else:
        prose = re.sub(r"```.*?```", "", readme.read_text(), flags=re.S)
        if len(prose.split()) < MIN_README_WORDS:
            err(readme, f"under {MIN_README_WORDS} words of prose (directory rule)")
    if not (plugin_dir / "LICENSE").exists():
        err(plugin_dir, "no LICENSE (directory rule: each plugin folder is self-contained)")
    for p in plugin_dir.rglob("*"):
        if not p.is_file() or "results" in p.parts or "__pycache__" in p.parts:
            continue
        if p.suffix == ".parquet":
            err(p, "parquet inside a plugin folder; move fixtures to tests/fixtures/")
        elif p.stat().st_size > MAX_FILE_BYTES:
            err(p, f"{p.stat().st_size // 1024} KiB; files in a plugin stay under 256 KiB")
        elif p.suffix not in TEXT_EXT | IMAGE_EXT:
            err(p, f"unexpected file type '{p.suffix}' in a plugin folder")
    skills = plugin_dir / "skills"
    if not skills.exists():
        err(plugin_dir, "no skills/ folder")
        return
    skill_dirs = sorted(d for d in skills.iterdir() if d.is_dir())
    for skill_dir in skill_dirs:
        check_skill(skill_dir, plugin_dir, seen)
    names = {d.name for d in skill_dirs}
    for case in sorted(p for p in (plugin_dir / "evals").glob("*") if p.is_dir() and p.name != "results"):
        if case.name.split("--", 1)[0] not in names or "--" not in case.name:
            err(case, f"eval case must be named <skill>--<case> for a skill in {plugin_dir.name}")


def main() -> int:
    market = ROOT / ".claude-plugin" / "marketplace.json"
    if not market.exists():
        err(market, "missing")
        print("\n".join(errors))
        return 1
    data = json.loads(market.read_text())
    market_entries.update({e.get("name"): e for e in data.get("plugins", [])})
    listed = {}
    for entry in data.get("plugins", []):
        src = entry.get("source", "")
        if not isinstance(src, str) or not src.startswith("./plugins/"):
            err(market, f"plugin '{entry.get('name')}' source must be ./plugins/<name>")
            continue
        listed[entry["name"]] = ROOT / src
    on_disk = {d.name: d for d in (ROOT / "plugins").iterdir() if d.is_dir()} \
        if (ROOT / "plugins").exists() else {}
    for name in sorted(set(on_disk) - set(listed)):
        err(on_disk[name], "plugin folder not listed in marketplace.json")
    seen: dict[str, Path] = {}
    for name, path in sorted(listed.items()):
        if not path.exists():
            err(market, f"plugin '{name}' points at {path.relative_to(ROOT)}, which does not exist")
            continue
        if path.name != name:
            err(market, f"plugin '{name}' must live in plugins/{name}")
        check_plugin(path, seen)
    if subprocess.run([sys.executable, str(ROOT / "tools" / "sync_shared.py"), "--check"]).returncode:
        errors.append("a skill's scripts/qsio.py differs from tools/shared/qsio.py")
    if subprocess.run([sys.executable, str(ROOT / "tools" / "build_index.py"), "--check"]).returncode:
        errors.append("skills.json or the README's use-cases section is out of date")
    if errors:
        print(f"G0 static checks: {len(errors)} problem(s)")
        print("\n".join(f"  - {e}" for e in errors))
        return 1
    print(f"G0 static checks: ok ({len(listed)} plugin(s), {len(seen)} skill(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
