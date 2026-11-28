# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""tools/check.py (gate G0): passes on the repository, and catches each planted break."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = Path("plugins/quant-stat-arb/skills/pairs-mean-reversion")
EVALS = Path("plugins/quant-stat-arb/evals")


def run(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(root / "tools" / "check.py")],
                          capture_output=True, text=True)


def test_the_repository_passes():
    out = run(ROOT)
    assert out.returncode == 0, out.stdout


@pytest.fixture
def repo(tmp_path):
    dst = tmp_path / "repo"
    keep = ["tools", "plugins", ".claude-plugin", "tests", "README.md", "skills.json"]
    skip = shutil.ignore_patterns("__pycache__", "fixtures")
    for k in keep:
        src = ROOT / k
        if src.is_dir():
            shutil.copytree(src, dst / k, ignore=skip)
        else:
            shutil.copy2(src, dst / k)
    assert run(dst).returncode == 0
    return dst


def _first_case(repo: Path) -> Path:
    return sorted((repo / EVALS).glob("pairs-mean-reversion--*"))[0]


def test_a_missing_skill_fired_grader_fails(repo):
    (_first_case(repo) / "graders" / "skill-fired.md").unlink()
    assert "no graders/skill-fired.md" in run(repo).stdout


def test_a_skill_fired_grader_for_another_skill_fails(repo):
    f = _first_case(repo) / "graders" / "skill-fired.md"
    f.write_text(f.read_text().replace("pairs-mean-reversion", "backtest-audit"))
    assert "does not match the skill" in run(repo).stdout


def test_an_orphan_eval_case_fails(repo):
    (repo / EVALS / "no-such-skill--x").mkdir()
    assert "<skill>--<case>" in run(repo).stdout


def test_a_script_the_skill_md_does_not_name_fails(repo):
    shutil.copy(repo / SKILL / "scripts" / "half_life.py", repo / SKILL / "scripts" / "extra_tool.py")
    out = run(repo).stdout
    assert "never names scripts/extra_tool.py" in out and "mentions extra_tool" in out


def test_a_skill_md_naming_a_missing_script_fails(repo):
    md = repo / SKILL / "SKILL.md"
    md.write_text(md.read_text() + "\nRun scripts/does_not_exist.py first.\n")
    assert "names scripts/does_not_exist.py, which does not exist" in run(repo).stdout


def test_duplicate_script_names_across_skills_fail(repo):
    other = repo / "plugins/quant-foundations/skills/performance-metrics/scripts/half_life.py"
    shutil.copy(repo / SKILL / "scripts" / "half_life.py", other)
    assert "unique across skills" in run(repo).stdout


def test_an_unknown_dependency_and_a_drifted_description_fail(repo):
    f = repo / "plugins/quant-execution/.claude-plugin/plugin.json"
    d = json.loads(f.read_text())
    d["dependencies"] = ["quant-nope"]
    d["description"] = "Something else."
    f.write_text(json.dumps(d))
    out = run(repo).stdout
    assert "depends on 'quant-nope'" in out and "description differs" in out
