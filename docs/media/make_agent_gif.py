#!/usr/bin/env python3
"""Render docs/media/ask-your-agent.gif: three real Claude Code sessions with the plugins loaded.

    python docs/media/make_agent_gif.py                     # render from agent-sessions.json
    python docs/media/make_agent_gif.py --record            # re-record the three sessions, then render
    python docs/media/make_agent_gif.py --from-streams a.jsonl b.jsonl c.jsonl   # trim saved runs

Each session is one plain question asked in an empty folder, with only this repository's plugins
loaded (`claude -p ... --plugin-dir plugins --output-format stream-json`). The agent picks the
skills itself and answers from the free sample (Binance BTC-USDT perpetual, 5m bars, May 2025, no
key). The one instruction added to the system prompt is SHORT below: keep the final answer to four
lines, so it fits the window.

agent-sessions.json keeps, per session, the question, the skills it loaded, the commands it ran
and its final answer, as the stream recorded them (no model name, session id or path to a home
folder). Nothing in the GIF is typed by hand. What the window crops: commands are shown by script
name, without directories, shell variables, `--help` calls or output redirection; the tool search
that loads the MCP schemas is not shown; long lines wrap. The answer's words are unchanged, and
its **bold** spans are drawn in the accent colour.

Needs Pillow; --record also needs the `claude` CLI, signed in. The published GIF uses JetBrains
Mono (SIL Open Font License): set QS_MONO_FONT to its .ttf (a variable font with a Bold instance),
or QS_FONT_DIR to a folder holding JetBrainsMono.ttf. Without it: DejaVu Sans Mono.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "ask-your-agent.gif"
SESSIONS = HERE / "agent-sessions.json"

QUESTIONS = [
    "What's the annualised Sharpe of the BTC perp's 5-minute returns in May 2025? "
    "Use the free sample.",
    "Does net taker buying in one 5-minute bar predict the BTC perp's next bar? "
    "Use the free sample, May 2025.",
    "What did a short on the BTC perp earn in funding in May 2025, annualised? "
    "Use the free sample.",
]
SHORT = ("Keep the final answer to four short lines or fewer: no tables, no headings, "
         "no bullet lists.")

W = 1200
H = 0  # set by build() from the tallest scene
FONT_PX, LINE_PX, GAP_PX, PAD_X, PAD_Y, BAR_PX = 20, 28, 10, 28, 24, 44
BG, BAR, BORDER = (12, 12, 13), (24, 24, 26), (35, 35, 35)
INK, MUTED, DIM = (239, 239, 237), (154, 154, 161), (110, 110, 116)
SIGNAL, PASS, CODE = (239, 90, 31), (111, 191, 138), (150, 180, 230)


# --------------------------------------------------------------------------- recording

def record(out_dir: Path) -> list[Path]:
    """Run the three sessions with the claude CLI; return the stream-json files."""
    paths = []
    for i, q in enumerate(QUESTIONS):
        work = Path(tempfile.mkdtemp(prefix="research-"))
        path = out_dir / f"session-{i + 1}.jsonl"
        with path.open("w") as fh:
            subprocess.run(
                ["claude", "-p", q, "--plugin-dir", str(ROOT / "plugins"),
                 "--setting-sources", "project",
                 "--allowedTools", "Skill Bash Read Glob Grep Write",
                 "--append-system-prompt", SHORT,
                 "--output-format", "stream-json", "--verbose"],
                cwd=work, stdout=fh, check=True, timeout=900)
        paths.append(path)
    return paths


def script_calls(command: str) -> list[str]:
    """The python and curl calls in a Bash command, by script name, for display."""
    calls = []
    for raw in re.split(r"\n|;|&&", command):
        part = raw.strip()
        if part.startswith("else "):  # an if/else fallback: show the branch the run took
            continue
        part = re.sub(r"^(then|do)\s+", "", part)
        if not part.startswith(("python3 ", "python ", "curl ")) or "--help" in part:
            continue
        part = part.split(" | ")[0].split(" > ")[0]
        try:
            words = shlex.split(part)
        except ValueError:
            words = part.split()
        shown = []
        for w in words:
            w = re.sub(r"\$\{?\w+\}?/", "", w)  # $D/f.parquet -> f.parquet
            if "/" in w and not w.startswith(("http", "-")):
                w = w.rsplit("/", 1)[-1]
            if w.startswith("http"):  # host and file name, not the full URL
                host, _, path = w.split("//", 1)[-1].partition("/")
                w = f"{host}/…/{path.rsplit('/', 1)[-1]}" if path else host
            shown.append(w)
        if shown[0] == "curl":
            shown = ["curl"] + [w for w in shown[1:] if "/" in w]
        calls.append(" ".join(shown))
    return calls


def trim(stream: Path, question: str) -> dict:
    """One stream-json run -> {question, steps, answer}; drops ids, paths and the model name.

    The stream does not echo the prompt, so the question is passed in."""
    steps, answer = [], ""
    for line in stream.read_text().splitlines():
        e = json.loads(line)
        if e.get("type") == "assistant":
            for c in e["message"]["content"]:
                if c["type"] != "tool_use":
                    continue
                if c["name"] == "Skill":
                    steps.append({"tool": "Skill", "text": c["input"]["skill"]})
                elif c["name"] == "Bash":
                    for call in script_calls(c["input"]["command"]):
                        steps.append({"tool": "Bash", "text": call})
        if e.get("type") == "result":
            answer = e.get("result", "").strip()
    return {"question": question, "steps": steps, "answer": answer}


# --------------------------------------------------------------------------- rendering

def font(bold: bool = False) -> ImageFont.FreeTypeFont:
    font_dir = os.environ.get("QS_FONT_DIR", "")
    candidates = [os.environ.get("QS_MONO_FONT", ""),
                  os.path.join(font_dir, "JetBrainsMono.ttf") if font_dir else "",
                  "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"]
    for c in candidates:
        if not c:
            continue
        try:
            f = ImageFont.truetype(c, FONT_PX)
        except OSError:
            continue
        if bold:
            try:
                f.set_variation_by_name("Bold")
            except (OSError, ValueError):
                pass
        return f
    return ImageFont.load_default()


class Window:
    def __init__(self) -> None:
        self.f, self.fb = font(), font(bold=True)
        self.cw = self.f.getlength("M")
        self.cols = int((W - 2 * PAD_X) // self.cw)

    def wrap(self, text: str, indent: int) -> list[str]:
        width = self.cols - indent
        out = []
        for para in text.splitlines():
            out += textwrap.wrap(para, width, break_long_words=True,
                                 break_on_hyphens=False) or [""]
        return out

    def frame(self, lines: list[tuple], title: str, counter: str,
              cursor_after: int | None = None) -> Image.Image:
        """lines: (kind, text) with kind in prompt, prompt+, tool, tool+, answer, answer+, blank."""
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W - 1, BAR_PX - 1], fill=BAR)
        d.line([0, BAR_PX - 1, W, BAR_PX - 1], fill=BORDER)
        for i in range(3):
            cx = 24 + i * 22
            d.ellipse([cx - 6, BAR_PX // 2 - 6, cx + 6, BAR_PX // 2 + 6], fill=(58, 58, 61))
        small = self.f.font_variant(size=int(FONT_PX * 0.8))
        d.text((W / 2, BAR_PX // 2), title, fill=MUTED, font=small, anchor="mm")
        d.text((W - 24, BAR_PX // 2), counter, fill=DIM, font=small, anchor="rm")
        y = BAR_PX + PAD_Y
        bold = code = False
        for n, (kind, text) in enumerate(lines):
            x = PAD_X
            if kind == "gap":
                y += GAP_PX
                continue
            if kind == "prompt":
                d.text((x, y), ">", fill=SIGNAL, font=self.fb)
            elif kind in ("tool", "answer"):
                r, cy = 5, y + LINE_PX // 2 - 1
                d.ellipse([x + 2, cy - r, x + 2 + 2 * r, cy + r],
                          fill=PASS if kind == "tool" else INK)
            x += 2 * self.cw
            if kind == "tool":
                name, _, rest = text.partition(" ")
                d.text((x, y), name, fill=INK, font=self.fb)
                d.text((x + self.fb.getlength(name + " "), y), rest, fill=MUTED, font=self.f)
            elif kind.startswith("tool"):
                d.text((x, y), text, fill=MUTED, font=self.f)
            elif kind.startswith("prompt"):
                d.text((x, y), text, fill=INK, font=self.f)
            elif kind.startswith("answer"):  # **bold** in the accent, `code` in blue
                for part in re.split(r"(\*\*|`)", text):
                    if part == "**":
                        bold = not bold
                        continue
                    if part == "`":
                        code = not code
                        continue
                    if part:
                        f = self.fb if bold else self.f
                        d.text((x, y), part, fill=SIGNAL if bold else CODE if code else INK,
                               font=f)
                        x += f.getlength(part)
            if cursor_after == n:
                end = PAD_X + 2 * self.cw + self.f.getlength(text)
                d.rectangle([end + 3, y + 3, end + 3 + self.cw - 2, y + LINE_PX - 5], fill=INK)
            y += LINE_PX
        d.rectangle([0, 0, W - 1, H - 1], outline=BORDER)
        return im


def build(sessions: list[dict]) -> tuple[list[Image.Image], list[int]]:
    global H
    win = Window()
    H = 0
    frames: list[Image.Image] = []
    durs: list[int] = []
    ends: list[int] = []
    H = BAR_PX + 2 * PAD_Y + max(_height(win, s) for s in sessions)
    title = "~/research · claude with the quant-skills plugins"

    def add(lines, counter, ms, cursor_after=None):
        frames.append(win.frame(lines, title, counter, cursor_after))
        durs.append(ms)

    for k, s in enumerate(sessions):
        counter = f"{k + 1} / {len(sessions)}"
        q = win.wrap(s["question"], 2)
        # type the question, a few characters a frame
        typed = ""
        flat = " ".join(q)
        for i in range(0, len(flat) + 1, 5):
            typed = flat[:i]
            rows = win.wrap(typed, 2) or [""]
            lines = [("prompt" if j == 0 else "prompt+", r) for j, r in enumerate(rows)]
            add(lines, counter, 45, cursor_after=len(lines) - 1)
        lines = [("prompt" if j == 0 else "prompt+", r) for j, r in enumerate(q)]
        add(lines, counter, 700)
        lines.append(("blank", ""))
        for st in s["steps"]:
            rows = win.wrap(f'{st["tool"]} {st["text"]}', 2)
            lines += [("tool" if j == 0 else "tool+", r) for j, r in enumerate(rows)]
            add(lines, counter, 650)
        lines.append(("blank", ""))
        paras = [p for p in s["answer"].splitlines() if p.strip()]
        for i, para in enumerate(paras):
            if i:
                lines.append(("gap", ""))
            for j, r in enumerate(win.wrap(para, 2)):
                lines.append(("answer" if i == 0 and j == 0 else "answer+", r))
                add(lines, counter, 140)
        durs[-1] = 7500
        ends.append(len(frames) - 1)
    build.ends = ends
    return frames, durs


def _height(win: Window, s: dict) -> int:
    """Pixel height of a finished scene."""
    rows = len(win.wrap(s["question"], 2)) + 2
    rows += sum(len(win.wrap(f'{st["tool"]} {st["text"]}', 2)) for st in s["steps"])
    paras = [p for p in s["answer"].splitlines() if p.strip()]
    rows += sum(len(win.wrap(p, 2)) for p in paras)
    return rows * LINE_PX + (len(paras) - 1) * GAP_PX


def save(frames: list[Image.Image], durs: list[int], path: Path) -> None:
    sample = Image.new("RGB", (W, H * 3))
    for k, idx in enumerate([len(frames) // 3, 2 * len(frames) // 3, -1]):
        sample.paste(frames[idx], (0, k * H))
    pal = sample.quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=durs, loop=0, optimize=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", action="store_true", help="re-record the three sessions")
    ap.add_argument("--from-streams", nargs="+", type=Path, help="trim saved stream-json runs")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--still", type=Path, help="also save the last frame as a PNG")
    a = ap.parse_args()
    streams = a.from_streams
    if a.record:
        streams = record(Path(tempfile.mkdtemp(prefix="sessions-")))
    if streams:
        if len(streams) != len(QUESTIONS):
            ap.error(f"give one stream per question, in order ({len(QUESTIONS)})")
        SESSIONS.write_text(json.dumps([trim(p, q) for p, q in zip(streams, QUESTIONS)], indent=2,
                                       ensure_ascii=False) + "\n")
        print(f"wrote {SESSIONS}")
    sessions = json.loads(SESSIONS.read_text())
    frames, durs = build(sessions)
    save(frames, durs, a.out)
    if a.still:  # the end of each scene, for checking
        for k, idx in enumerate(build.ends):
            frames[idx].save(a.still.with_name(f"{a.still.stem}-{k + 1}{a.still.suffix}"))
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.2f} MB, {len(frames)} frames, "
          f"{sum(durs) / 1000:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
