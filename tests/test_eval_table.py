# free signals: https://194-242-56-10.sslip.io/m/gh
"""tools/eval_table.py turns claude plugin eval results into the README table: known answers."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "eval_table.py"


def case(name, with_, without, runs=3):
    return {"name": name, "runsPerCase": runs,
            "arms": {"with": [{}] * runs, "without": [{}] * runs},
            "aggregates": {"score": with_, "scoreWithout": without, "delta": with_ - without}}


def write(root, model, plugin, cases, cost=1.5):
    d = root / model
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{plugin}.json").write_text(json.dumps(
        {"startedAt": "2026-12-01T10:00:00Z", "claudeVersion": "9.9.9", "costUsd": cost,
         "partial": False, "cases": cases}))


def run(root, *extra):
    out = subprocess.run([sys.executable, str(TOOL), str(root), *extra],
                         capture_output=True, text=True, check=True)
    return out.stdout


def test_meets_the_bar_only_with_high_score_big_delta_and_no_case_worse(tmp_path):
    write(tmp_path, "opus", "p", [
        case("good--a", 1.0, 0.0), case("good--b", 0.9, 0.6),        # with .95, without .30, +.65
        case("small--a", 0.9, 0.8),                                 # +.10: below the delta bar
        case("worse--a", 1.0, 0.0), case("worse--b", 0.6, 0.7),     # +.45 but one case worse
        case("low--a", 0.7, 0.2),                                   # +.50 but with < .8
    ])
    t = run(tmp_path)
    assert "| `good` | 0.95 / 0.30 (+0.65) | opus |" in t
    assert "| `small` | 0.90 / 0.80 (+0.10) | none |" in t
    assert "| `worse` | 0.80 / 0.35 (+0.45) (1 case worse) | none |" in t
    assert "| `low` | 0.70 / 0.20 (+0.50) | none |" in t


def test_models_in_order_and_missing_model_says_not_run(tmp_path):
    write(tmp_path, "haiku", "p", [case("s--a", 1.0, 0.0, runs=1)], cost=0.5)
    write(tmp_path, "opus", "p", [case("s--a", 1.0, 1.0), case("t--a", 1.0, 0.0)])
    t = run(tmp_path)
    assert t.index("opus: with") < t.index("haiku: with")
    assert "| `t` | 1.00 / 0.00 (+1.00) | not run | opus |" in t
    assert "- **haiku**: 1 run(s) per case per arm, 2026-12-01, Claude Code 9.9.9, US$0.50." in t


def test_readme_is_rewritten_between_markers_only(tmp_path):
    write(tmp_path / "r", "opus", "p", [case("s--a", 1.0, 0.0)])
    readme = tmp_path / "README.md"
    readme.write_text("before\n<!-- eval-table:start -->\nold\n<!-- eval-table:end -->\nafter\n")
    run(tmp_path / "r", "--readme", str(readme))
    text = readme.read_text()
    assert text.startswith("before\n<!-- eval-table:start -->\n| Skill |")
    assert "old" not in text and text.endswith("<!-- eval-table:end -->\nafter\n")


def fired_case(name, with_, without, fired):
    """A case whose with-arm runs carry the skill-fired grader; `fired` is one bool per run."""
    c = case(name, with_, without, runs=len(fired))
    c["arms"]["with"] = [{"graders": [{"name": "skill-fired", "passed": f, "withOnly": True,
                                       "explanation": "Skill called 1x" if f else "Skill called 0x"}]}
                         for f in fired]
    return c


def test_fired_runs_are_counted_and_a_skill_that_never_fired_cannot_meet_the_bar(tmp_path):
    write(tmp_path, "haiku", "p", [
        fired_case("used--a", 1.0, 0.0, [True, True, False]), fired_case("used--b", 1.0, 0.5, [True] * 3),
        fired_case("unused--a", 1.0, 0.0, [False] * 3),  # a plugin that did not load looks like this
    ])
    t = run(tmp_path)
    assert "| `used` | 1.00 / 0.25 (+0.75), fired 5/6 | haiku |" in t
    assert "| `unused` | 1.00 / 0.00 (+1.00), fired 0/3 | none |" in t


def test_no_results_says_how_to_get_them(tmp_path):
    assert "run the `evals` workflow" in run(tmp_path)


def test_several_worse_cases_are_counted_in_the_plural(tmp_path):
    write(tmp_path, "opus", "p", [case("w--a", 0.5, 0.6), case("w--b", 0.5, 0.7), case("w--c", 1.0, 0.0)])
    assert "(2 cases worse)" in run(tmp_path)
