# free signals: https://194-242-56-10.sslip.io/m/gh
"""tools/build_index.py: skills.json and the README's use-cases section come from the frontmatter."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "build_index.py"


def test_index_is_up_to_date():
    assert subprocess.run([sys.executable, str(TOOL), "--check"]).returncode == 0


def test_every_skill_is_indexed_once_with_a_use_case_and_a_prompt():
    doc = json.loads((ROOT / "skills.json").read_text())
    on_disk = sorted(p.parent.name for p in ROOT.glob("plugins/*/skills/*/SKILL.md"))
    names = sorted(s["name"] for s in doc["skills"])
    assert names == on_disk
    ids = {u["id"] for u in doc["use_cases"]}
    for s in doc["skills"]:
        assert s["use_cases"] and set(s["use_cases"]) <= ids, s["name"]
        assert s["example_prompt"].endswith(("?", ".")), s["name"]
        assert (ROOT / s["path"]).exists() and s["install"].endswith("@quant-skills")


def test_use_cases_list_their_skills_and_site_pages_match_aperiodic_slugs():
    doc = json.loads((ROOT / "skills.json").read_text())
    by_id = {u["id"]: u for u in doc["use_cases"]}
    assert "backtest-audit" in by_id["improve-your-backtest"]["skills"]
    assert by_id["execute-smarter"]["skills"] == ["execution-tca"]
    for u in doc["use_cases"]:
        if u["website"]:
            assert u["website"] == f"https://aperiodic.io/use-cases/{u['id']}"


def test_the_readme_badge_counts_the_skills():
    doc = json.loads((ROOT / "skills.json").read_text())
    assert f"Agent%20Skills-{len(doc['skills'])}-" in (ROOT / "README.md").read_text()
