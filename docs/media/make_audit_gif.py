#!/usr/bin/env python3
"""Render docs/media/backtest-audit.gif: a replay of a real `audit_backtest.py --demo` run.

    python docs/media/make_audit_gif.py            # runs the demo, then renders the GIF
    python docs/media/make_audit_gif.py --text out.txt --stderr err.txt   # render saved output

The demo audits a naive backtest on Aperiodic's free BTC-USDT 5m sample (May 2025, no key):
long for one bar after a bar with positive taker volume delta, earning the signal bar's own
return, with no fees and no funding. Nothing in the GIF is typed by hand: the text is the
script's stdout and stderr, cropped to the terminal's width (long table rows are cut, not
wrapped). Colour marks FAIL / WARN / PASS and the bold Markdown spans; the words are unchanged.

Needs Pillow. The published GIF uses JetBrains Mono (SIL Open Font License): set QS_MONO_FONT to
its .ttf, or QS_FONT_DIR to a folder holding JetBrainsMono.ttf. Without it: DejaVu Sans Mono.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / "plugins/quant-foundations/skills/backtest-audit"
OUT = Path(__file__).resolve().parent / "backtest-audit.gif"

W, H = 1200, 760
FONT_PX, LINE_PX, PAD_X, PAD_Y, BAR_PX = 20, 27, 26, 18, 44
BG, BAR, BORDER = (12, 12, 13), (24, 24, 26), (35, 35, 35)
INK, MUTED, DIM = (239, 239, 237), (154, 154, 161), (110, 110, 116)
SIGNAL, PASS, WARN = (239, 90, 31), (111, 191, 138), (214, 178, 92)
PROMPT = "backtest-audit $ "
COMMAND = "python scripts/audit_backtest.py --demo"


def font() -> ImageFont.FreeTypeFont:
    font_dir = os.environ.get("QS_FONT_DIR", "")
    candidates = [os.environ.get("QS_MONO_FONT", ""),
                  os.path.join(font_dir, "JetBrainsMono.ttf") if font_dir else "",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"]
    for c in candidates:
        if c:
            try:
                return ImageFont.truetype(c, FONT_PX)
            except OSError:
                continue
    raise SystemExit("no monospace font found: set QS_MONO_FONT to a .ttf")


def run_demo() -> tuple[str, str]:
    p = subprocess.run([sys.executable, "scripts/audit_backtest.py", "--demo"], cwd=SKILL,
                       capture_output=True, text=True, check=True)
    return p.stdout, p.stderr


def spans(line: str, kind: str) -> list[tuple[str, tuple]]:
    """Split a line into (text, colour) runs."""
    if kind == "err" or line.startswith("Data: "):
        return [(line, DIM)]
    if kind == "cmd":
        return [(PROMPT, MUTED), (line, INK)]
    if line.startswith("#"):
        return [(line, INK)]
    out: list[tuple[str, tuple]] = []
    pat = re.compile(r"\*\*[^*]+\*\*|\bFAIL\b|\bWARN\b|\bPASS\b|Net total return [-\d.]+%")
    pos = 0
    for m in pat.finditer(line):
        out.append((line[pos:m.start()], MUTED if line.startswith("|---") else INK))
        tok = m.group(0)
        colour = {"FAIL": SIGNAL, "WARN": WARN, "PASS": PASS}.get(tok, SIGNAL)
        out.append((tok, colour))
        pos = m.end()
    out.append((line[pos:], MUTED if line.startswith("|---") else INK))
    return out


class Term:
    def __init__(self) -> None:
        self.f = font()
        self.cw = self.f.getlength("M")
        self.cols = int((W - 2 * PAD_X) // self.cw)
        self.rows = (H - BAR_PX - 2 * PAD_Y) // LINE_PX
        self.lines: list[tuple[str, str]] = []  # (text, kind)

    def frame(self, typing: str | None = None, cursor: bool = True) -> Image.Image:
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W - 1, BAR_PX - 1], fill=BAR)
        d.line([0, BAR_PX - 1, W, BAR_PX - 1], fill=BORDER)
        for i in range(3):
            cx = 24 + i * 22
            d.ellipse([cx - 6, BAR_PX // 2 - 6, cx + 6, BAR_PX // 2 + 6], fill=(58, 58, 61))
        title = "quant-skills / backtest-audit"
        d.text(((W - self.f.getlength(title) * 0.8) / 2, BAR_PX // 2), title, fill=MUTED,
               font=self.f.font_variant(size=int(FONT_PX * 0.8)), anchor="lm")
        shown = list(self.lines)
        if typing is not None:
            shown.append((typing, "cmd"))
        view = shown[-self.rows:]
        y = BAR_PX + PAD_Y
        last_x = PAD_X
        for text, kind in view:
            x, used = PAD_X, 0
            for run, colour in spans(text, kind):
                run = run[: max(0, self.cols - used)]
                if run:
                    d.text((x, y), run, fill=colour, font=self.f)
                    x += self.f.getlength(run)
                    used += len(run)
            last_x = x
            y += LINE_PX
        if cursor and typing is not None:
            cy = y - LINE_PX
            d.rectangle([last_x + 2, cy + 2, last_x + 2 + self.cw - 2, cy + LINE_PX - 4], fill=INK)
        d.rectangle([0, 0, W - 1, H - 1], outline=BORDER)
        return im


def build(stdout: str, stderr: str) -> tuple[list[Image.Image], list[int]]:
    t = Term()
    frames: list[Image.Image] = []
    durs: list[int] = []

    def add(im: Image.Image, ms: int) -> None:
        frames.append(im)
        durs.append(ms)

    add(t.frame(typing="", cursor=True), 500)
    add(t.frame(typing="", cursor=False), 400)
    for i in range(2, len(COMMAND) + 2, 2):
        add(t.frame(typing=COMMAND[:i]), 55)
    add(t.frame(typing=COMMAND), 500)
    t.lines.append((COMMAND, "cmd"))
    for line in stderr.rstrip("\n").splitlines():  # printed while the free sample loads
        t.lines.append((line, "err"))
        add(t.frame(), 220)
    out = stdout.rstrip("\n").splitlines()
    holds = {
        next(i for i, s in enumerate(out) if s.startswith("The verdict says")): 2600,
        next(i for i, s in enumerate(out) if s.startswith("| 12 |")): 3800,
        next(i for i, s in enumerate(out) if s.startswith("- Net total return")): 3000,
    }
    step = 2
    for i in range(0, len(out), step):
        chunk = range(i, min(i + step, len(out)))
        for j in chunk:
            t.lines.append((out[j], "out"))
        ms = max([holds.get(j, 0) for j in chunk] + [70])
        add(t.frame(), ms)
    add(t.frame(typing=""), 600)
    add(t.frame(typing="", cursor=False), 500)
    add(t.frame(typing=""), 5200)
    return frames, durs


def save(frames: list[Image.Image], durs: list[int], path: Path) -> None:
    sample = Image.new("RGB", (W, H * 3))
    for k, idx in enumerate([len(frames) // 3, 2 * len(frames) // 3, -1]):
        sample.paste(frames[idx], (0, k * H))
    pal = sample.quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--text", type=Path, help="saved stdout of audit_backtest.py --demo")
    ap.add_argument("--stderr", type=Path, help="saved stderr of the same run")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.text:
        stdout = a.text.read_text()
        stderr = a.stderr.read_text() if a.stderr else ""
    else:
        stdout, stderr = run_demo()
    frames, durs = build(stdout, stderr)
    save(frames, durs, a.out)
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.2f} MB, {len(frames)} frames, "
          f"{sum(durs) / 1000:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
