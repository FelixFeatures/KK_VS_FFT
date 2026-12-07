<#
deck.ps1 - bridge between local plots/db and the KK overview deck, via the RUNNING PowerPoint (COM).
Edits land in the open window; nothing is written to disk (the user saves). Falls back to opening the file.

  .\tools\deck.ps1 list
  .\tools\deck.ps1 plot  -Title "Fringes 58405" -Images Plots\a.png[,Plots\b.png] [-At 7]   # new Title Only slide
  .\tools\deck.ps1 note  -Text "finding / thought" [-Level 1|2] [-Priority]                # append to Notes slide
  .\tools\deck.ps1 export -At 3 [-Out file.png]                                            # preview PNG
  .\tools\deck.ps1 delete -At 7                                                            # remove a slide (only when asked)
Default deck: Results\KKR_V0.pptx (override with -Deck).
#>
param(
  [Parameter(Position = 0, Mandatory)] [ValidateSet('list', 'plot', 'note', 'export', 'delete')] [string]$Cmd,
  [string]$Title, [string[]]$Images, [int]$At = 0, [string]$Text, [int]$Level = 2, [switch]$Priority,
  [string]$Out, [string]$Deck = "$PSScriptRoot\..\Results\KKR_V0.pptx"
)
$ErrorActionPreference = 'Stop'
$Deck = (Resolve-Path $Deck).Path
try { $pp = [Runtime.InteropServices.Marshal]::GetActiveObject('PowerPoint.Application') }
catch { $pp = New-Object -ComObject PowerPoint.Application }
$d = $null
foreach ($p in $pp.Presentations) { if ($p.FullName -eq $Deck) { $d = $p } }
if (-not $d) { $d = $pp.Presentations.Open($Deck) }
$W = $d.PageSetup.SlideWidth; $H = $d.PageSetup.SlideHeight

function Find-Layout($name) { foreach ($l in $d.SlideMaster.CustomLayouts) { if ($l.Name -eq $name) { return $l } }; throw "layout $name" }
function Find-Slide($title) {
  foreach ($s in $d.Slides) { foreach ($sh in $s.Shapes) {
    if ($sh.HasTextFrame -and $sh.Name -like 'Title*' -and $sh.TextFrame.TextRange.Text -eq $title) { return $s } } }
  return $null
}
function Get-Title($s) { foreach ($sh in $s.Shapes) { if ($sh.Name -like 'Title*' -and $sh.HasTextFrame) { return $sh.TextFrame.TextRange.Text } }; '' }

switch ($Cmd) {
  'list' {
    "$($d.FullName)  slides=$($d.Slides.Count)  saved=$($d.Saved)"
    foreach ($s in $d.Slides) { "{0,3}  {1,-18} {2}" -f $s.SlideIndex, $s.CustomLayout.Name, (Get-Title $s) }
  }
  'plot' {
    if (-not $At) { $b = Find-Slide 'Backup'; $At = if ($b) { $b.SlideIndex } else { $d.Slides.Count + 1 } }
    $s = $d.Slides.AddSlide($At, (Find-Layout 'Title Only'))
    $t = $s.Shapes.Item(1); $t.TextFrame.TextRange.Text = $Title; $t.TextFrame.TextRange.Font.Size = 28
    $t.Left = 70; $t.Top = 8; $t.Width = $W - 140; $t.Height = 50
    $top = 62; $gap = 6; $n = $Images.Count; $hEach = ($H - $top - 10 - $gap * ($n - 1)) / $n
    $i = 0
    foreach ($img in $Images) {
      $f = (Resolve-Path $img).Path
      $pic = $s.Shapes.AddPicture($f, 0, -1, 0, 0)           # linked=no, embedded
      $pic.LockAspectRatio = -1
      $sc = [Math]::Min(($W - 140) / $pic.Width, $hEach / $pic.Height); $pic.Width = $pic.Width * $sc
      $pic.Left = ($W - $pic.Width) / 2; $pic.Top = $top + $i * ($hEach + $gap)
      $pic.Name = [IO.Path]::GetFileNameWithoutExtension($f); $pic.AlternativeText = $f
      $i++
    }
    "added slide $($s.SlideIndex): $Title ($n image(s))"
  }
  'note' {
    $s = Find-Slide 'Notes'
    if (-not $s) { $s = $d.Slides.AddSlide(3, (Find-Layout 'Title and Content')); $s.Shapes.Item(1).TextFrame.TextRange.Text = 'Notes' }
    $tr = $s.Shapes.Item(2).TextFrame.TextRange
    if ($Level -eq 1) { $Text = (Get-Date -Format 'dd.MM.') + ' ' + $Text }
    if ($tr.Text.Trim()) { $p = $tr.InsertAfter("`r" + $Text) } else { $tr.Text = $Text; $p = $tr }
    $p.IndentLevel = $Level; $p.Font.Bold = [int]($Priority.IsPresent) * -1
    "note added on slide $($s.SlideIndex)"
  }
  'export' {
    if (-not $Out) { $Out = Join-Path $env:TEMP "deck_slide$At.png" }
    $d.Slides.Item($At).Export($Out, 'PNG', 1280, 720); $Out
  }
  'delete' { $t = Get-Title $d.Slides.Item($At); $d.Slides.Item($At).Delete(); "deleted slide ${At}: $t" }
}
