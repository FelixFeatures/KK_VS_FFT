---
name: kk-deck
description: Keep the KK overview PowerPoint (Results/KKR_V0.pptx) in step with the analysis - append saved plots as slides, log progress and thoughts on the Notes slide, rework the Plan slide. Use when the user says to put plots/results/findings into the deck, the PowerPoint, the plan or the notes.
---

# KK deck: bridge between local db/plots and the PowerPoint

The deck (V0 since 07.12.; older: KKR_overview_v2.pptx) is the plan + progress + thoughts logbook. Slides: Title, **Analysis setup** overview (plot cards 1-3, pressure note, run table), later **Plan** (numbered steps + run
table), **Notes** (dated log, priorities bold), sections with plot slides, **Backup** at the end.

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
