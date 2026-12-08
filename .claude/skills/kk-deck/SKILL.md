---
name: kk-deck
description: Keep the KK overview PowerPoint (Results/KKR_V0.pptx) in step with the analysis - append saved plots as slides, log progress and thoughts on the Notes slide, rework the Plan slide. Use when the user says to put plots/results/findings into the deck, the PowerPoint, the plan or the notes.
---

# KK deck: bridge between local db/plots and the PowerPoint

The deck (V0 since 07.12.; older: KKR_overview_v2.pptx) is the plan + progress + thoughts logbook. Slides: Title, **Analysis setup** overview (plot cards 1-3, pressure note, run table), later **Plan** (numbered steps + run
table), **Notes** (dated log, priorities bold), sections with plot slides, **Backup** at the end.

## Which machine?
- **Windows (licensed PowerPoint):** `tools/deck.ps1` (COM, edits the OPEN window live, user saves) - sections below.
- **Mac (PowerPoint unlicensed = view-only):** `tools/deck.py` (python-pptx, writes the file ON DISK) - see "Mac" at the end.
  Same commands, same layout rules, same style. Check with `uname` / whether `powershell` exists.

## Rules
- Act only when the user asks. Minimal text: titles + short keywords, no prose, unless the user asks for more.
- Work on the OPEN PowerPoint via `tools/deck.ps1` (COM): changes appear live, the user saves. Never write the .pptx
  on disk while it is open (lock file `Results/~$*.pptx`), never overwrite or delete slides/files unless told.
- Always run `list` first: the open state can differ from disk (unsaved edits).
- After every change: `export` the touched slide and look at the PNG (overflow, overlap, wrap); fix, then report.

## Commands (PowerShell, from the repo root)
```
.\tools\deck.ps1 list
.\tools\deck.ps1 plot -Title "Fringes: 0 mbar (58405) and 2 mbar (58404)" -Images Plots\a.png,Plots\b.png [-At N]
.\tools\deck.ps1 note -Text "Priority: ..." -Level 1 -Priority      # level 1 = dated entry, level 2 = sub-point
.\tools\deck.ps1 export -At N -Out <scratchpad>\slideN.png
```
- `plot` inserts a Title Only slide before **Backup** (or at `-At`), images stacked and scaled to fit
  (1-2 per slide). Title format: `<what>: <p> mbar (<run>) ...`, like the existing fringe slides.
- Plots come from `Plots/` (pulled from jhub db); check the file exists and is the new version before adding.
- Plan slide: edit the `Content Placeholder 2` text box (left, width ~340 pt; run table on the right). Rebuild the
  whole text in one pass (paragraph-wise edits break numbering): level 1 = numbered step (24 pt), level 2 = bullet (18 pt).
- Special characters in PowerShell 5.1: use `[char]0xB0` (deg), `0x2212` (minus), `0x3C3` (sigma), `0x2192` (arrow).
- Style (V0): Calibri; navy 1E2761 (titles, badges), orange E07B24 (signal / priority), cyan 17A2B8 (reference),
  cards F3F5FA rounded, numbered navy badge + bold 12 pt caption per plot; title slide navy with a data image on the right.
  Plot crops from notebook outputs go to `Plots/v0_*.png`. Build script pattern: scratchpad build_v0.ps1 (COM).

## Mac: tools/deck.py (no licensed PowerPoint)
```
.venv/bin/python tools/deck.py list
.venv/bin/python tools/deck.py plot --title "Fringes: 0 mbar (58405) and 2 mbar (58404)" --images Plots/a.png Plots/b.png [--at N]
.venv/bin/python tools/deck.py note --text "Priority: ..." --level 1 --priority
.venv/bin/python tools/deck.py export --at N --out <scratchpad>/slideN.png
.venv/bin/python tools/deck.py delete --at N          # only when asked
```
- Setup once: `python3 -m venv .venv && .venv/bin/pip install python-pptx` (`.venv/` is gitignored).
- Writes the .pptx directly, so the deck must be CLOSED everywhere (PowerPoint viewer, Keynote): the script refuses
  while `Results/~$KKR_V0.pptx` exists. Tell the user to close it, never delete the lock file yourself.
- Every write first copies the deck to `Results/.deck_backup/<name>_<timestamp>.pptx` (gitignored) and saves
  atomically; to undo, copy a backup back (only when the user asks).
- `export` converts a temp copy through Keynote (AppleScript, closed without saving): close to PowerPoint, not identical
  (fonts/wrapping can differ slightly). The first run asks for Automation permission for the terminal -> Keynote.
- Never "save as .pptx" from Keynote on the real deck (it changes the formatting); the user views in PowerPoint/Keynote.
- Plan slide / custom edits beyond the commands: small python-pptx snippets in the scratchpad on the closed deck, same
  backup first (`deck.backup()`), same rule: rebuild the whole Plan text in one pass, level 0 = step 24 pt, level 1 = bullet 18 pt.
- Unicode can be typed directly (deg, minus, sigma, arrow) - no `[char]` codes needed.
- The full rebuild (`tools/build_deck_v0.ps1`) is Windows-only.
