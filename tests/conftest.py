# free signals: https://194-242-56-10.sslip.io/m/gh
"""Make every skill's scripts importable in tests: `import qsio`, `import <script>`."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
for scripts in sorted(ROOT.glob("plugins/*/skills/*/scripts")):
    sys.path.insert(0, str(scripts))
sys.path.insert(0, str(ROOT / "tools" / "shared"))
sys.dont_write_bytecode = True  # no __pycache__ inside plugin folders
