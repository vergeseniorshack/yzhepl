#!/usr/bin/env python3
# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Copy tools/shared/qsio.py into every skill that ships scripts, so each plugin folder is
self-contained (claude.ai uploads one skill folder; Anthropic's directory takes one plugin folder).

    python3 tools/sync_shared.py          # write the copies
    python3 tools/sync_shared.py --check  # exit 1 if any copy differs (tools/check.py runs this)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANON = ROOT / "tools" / "shared" / "qsio.py"


def targets() -> list[Path]:
    return sorted(p / "qsio.py" for p in ROOT.glob("plugins/*/skills/*/scripts") if p.is_dir())


def main() -> int:
    check = "--check" in sys.argv
    src = CANON.read_text()
    stale = [t for t in targets() if not t.exists() or t.read_text() != src]
    if check:
        for t in stale:
            print(f"{t.relative_to(ROOT)}: differs from tools/shared/qsio.py; run tools/sync_shared.py")
        return 1 if stale else 0
    for t in stale:
        t.write_text(src)
        print(f"wrote {t.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
