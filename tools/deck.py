#!/usr/bin/env python3
"""deck.py - macOS/Linux twin of deck.ps1: edit the KK overview deck ON DISK with python-pptx.

For machines without a licensed PowerPoint (view-only). Same commands and layout rules as deck.ps1, but:
  * the .pptx is written directly, so it refuses while the deck is open anywhere (Office lock file ~$<name>),
  * every write first copies the deck to Results/.deck_backup/<name>_<timestamp>.pptx,
  * the write is atomic (tmp file + rename),
  * `export` renders through Keynote (read-only conversion, never saved) - close to, not identical with, PowerPoint.

  .venv/bin/python tools/deck.py list
  .venv/bin/python tools/deck.py plot --title "Fringes: 0 mbar (58405)" --images Plots/a.png Plots/b.png [--at 7]
  .venv/bin/python tools/deck.py note --text "finding / thought" [--level 1|2] [--priority]
  .venv/bin/python tools/deck.py export --at 3 [--out file.png]
  .venv/bin/python tools/deck.py delete --at 7          # only when asked
Default deck: Results/KKR_V0.pptx (override with --deck). Slide numbers are 1-based, as in PowerPoint.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Pt

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DECK = ROOT / "Results" / "KKR_V0.pptx"


# ---------------------------------------------------------------- helpers
def lock_file(deck: Path) -> Path:
    return deck.with_name("~$" + deck.name)


def check_writable(deck: Path) -> None:
    lk = lock_file(deck)
    if lk.exists():
        sys.exit(f"REFUSED: {deck.name} is open somewhere (lock file {lk.name}). Close it first, then retry.")


def backup(deck: Path) -> Path:
    bdir = deck.parent / ".deck_backup"
    bdir.mkdir(exist_ok=True)
    stamp, k = f"{dt.datetime.now():%Y%m%d_%H%M%S}", 1
    dst = bdir / f"{deck.stem}_{stamp}{deck.suffix}"
    while dst.exists():  # several edits within one second
        k += 1
        dst = bdir / f"{deck.stem}_{stamp}_{k}{deck.suffix}"
    shutil.copy2(deck, dst)
    return dst


def save(d, deck: Path) -> None:
    tmp = deck.with_name(deck.name + ".tmp")
    d.save(tmp)
    os.replace(tmp, deck)


def get_title(s) -> str:
    for sh in s.shapes:
        if sh.name.startswith("Title") and sh.has_text_frame:
            return sh.text_frame.text
    return ""


def find_slide(d, title: str):
    for s in d.slides:
        if get_title(s) == title:
            return s
    return None


def find_layout(d, name: str):
    for l in d.slide_layouts:
        if l.name == name:
            return l
    raise SystemExit(f"layout {name!r} not found")


def slide_index(d, slide) -> int:
    return list(d.slides).index(slide) + 1


def move_slide(d, slide, at: int) -> None:
    """Move slide to 1-based position at (PowerPoint AddSlide(at) semantics)."""
    lst = d.slides._sldIdLst
    ids = list(lst)
    el = next(e for e in ids if d.slides.get(int(e.get("id"))) is slide)
    lst.remove(el)
    lst.insert(at - 1, el)


def add_slide(d, at: int, layout_name: str):
    s = d.slides.add_slide(find_layout(d, layout_name))
    move_slide(d, s, at)
    return s


# ---------------------------------------------------------------- commands
def cmd_list(d, deck: Path, _a) -> None:
    lk = "OPEN (lock file present, read-only)" if lock_file(deck).exists() else "closed (writable)"
    print(f"{deck}  slides={len(d.slides)}  {lk}")
    for i, s in enumerate(d.slides, 1):
        print(f"{i:3d}  {s.slide_layout.name:<18} {get_title(s)}")


def cmd_plot(d, deck: Path, a) -> str:
    W, H = d.slide_width, d.slide_height
    at = a.at
    if not at:
        b = find_slide(d, "Backup")
        at = slide_index(d, b) if b else len(d.slides) + 1
    s = add_slide(d, at, "Title Only")
    t = s.shapes.title
    t.text_frame.text = a.title
    for p in t.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(28)
    t.left, t.top, t.width, t.height = Pt(70), Pt(8), W - Pt(140), Pt(50)
    top, gap, n = Pt(62), Pt(6), len(a.images)
    h_each = (H - top - Pt(10) - gap * (n - 1)) / n
    for i, img in enumerate(a.images):
        f = Path(img).resolve()
        if not f.exists():
            raise SystemExit(f"image not found: {img}")
        pic = s.shapes.add_picture(str(f), 0, 0)
        sc = min((W - Pt(140)) / pic.width, h_each / pic.height)
        pic.width, pic.height = int(pic.width * sc), int(pic.height * sc)
        pic.left = int((W - pic.width) / 2)
        pic.top = int(top + i * (h_each + gap))
        pic.name = f.stem
        pic._element.nvPicPr.cNvPr.set("descr", str(f))
    return f"added slide {slide_index(d, s)}: {a.title} ({n} image(s))"


def cmd_note(d, deck: Path, a) -> str:
    s = find_slide(d, "Notes")
    if s is None:
        s = add_slide(d, min(3, len(d.slides) + 1), "Title and Content")
        s.shapes.title.text_frame.text = "Notes"
    body = next(sh for sh in s.placeholders if sh.placeholder_format.idx != 0)
    tf = body.text_frame
    text = a.text
    if a.level == 1:
        text = f"{dt.date.today():%d.%m.} {text}"
    p = tf.add_paragraph() if tf.text.strip() else tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    p.level = max(a.level - 1, 0)  # PowerPoint IndentLevel 1 = python-pptx level 0
    r.font.bold = bool(a.priority)
    return f"note added on slide {slide_index(d, s)}"


def cmd_delete(d, deck: Path, a) -> str:
    if not 1 <= a.at <= len(d.slides):
        raise SystemExit(f"no slide {a.at} (deck has {len(d.slides)})")
    s = d.slides[a.at - 1]
    title = get_title(s)
    lst = d.slides._sldIdLst
    el = list(lst)[a.at - 1]
    d.part.drop_rel(el.rId)
    lst.remove(el)
    return f"deleted slide {a.at}: {title}"


def keynote_id() -> str:
    """Bundle id of the installed Keynote ("Keynote.app" or "Keynote Creator Studio.app"; id differs by version)."""
    import plistlib
    for app in sorted(Path("/Applications").glob("*Keynote*.app")):
        try:
            return plistlib.loads((app / "Contents" / "Info.plist").read_bytes())["CFBundleIdentifier"]
        except (OSError, KeyError, plistlib.InvalidFileException):
            continue
    raise SystemExit("Keynote not found in /Applications - needed for export")


def cmd_export(deck: Path, a) -> None:
    """Render slide a.at to PNG via Keynote (opens a converted copy, closes it without saving)."""
    out = Path(a.out or Path(tempfile.gettempdir()) / f"deck_slide{a.at}.png").resolve()
    work = Path(tempfile.mkdtemp(prefix="deck_export_"))
    src = work / deck.name
    shutil.copy2(deck, src)  # Keynote never touches the real deck
    KEYNOTE_ID = keynote_id()
    script = f'''
    set src to POSIX file "{src}"
    set dst to POSIX file "{work}/img"
    tell application id "{KEYNOTE_ID}"
        set doc to open src
        export doc to dst as slide images with properties {{image format:PNG, skipped slides:true}}
        close doc saving no
    end tell
    '''
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise SystemExit(f"Keynote export failed: {r.stderr.strip()}")
    pngs = sorted((work / "img").rglob("*.png"))
    if not 1 <= a.at <= len(pngs):
        raise SystemExit(f"slide {a.at} not among {len(pngs)} exported images")
    shutil.copy2(pngs[a.at - 1], out)
    shutil.rmtree(work, ignore_errors=True)
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "plot", "note", "export", "delete"])
    ap.add_argument("--title")
    ap.add_argument("--images", nargs="+", default=[])
    ap.add_argument("--at", type=int, default=0)
    ap.add_argument("--text")
    ap.add_argument("--level", type=int, default=2, choices=[1, 2])
    ap.add_argument("--priority", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--deck", default=str(DEFAULT_DECK))
    a = ap.parse_args()
    deck = Path(a.deck).resolve()

    if a.cmd == "export":
        if not a.at:
            ap.error("export needs --at")
        return cmd_export(deck, a)
    d = Presentation(str(deck))
    if a.cmd == "list":
        return cmd_list(d, deck, a)

    need = {"plot": ("title", "images"), "note": ("text",), "delete": ("at",)}[a.cmd]
    for k in need:
        if not getattr(a, k):
            ap.error(f"{a.cmd} needs --{k}")
    check_writable(deck)
    msg = {"plot": cmd_plot, "note": cmd_note, "delete": cmd_delete}[a.cmd](d, deck, a)
    b = backup(deck)
    save(d, deck)
    print(f"{msg}   (saved; backup {b})")


if __name__ == "__main__":
    main()
