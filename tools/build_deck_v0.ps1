<#
build_deck_v0.ps1 - rebuilds Results\KKR_V0.pptx (title + "Analysis setup" overview) via PowerPoint COM.
Images: Plots\v0_*.png, cropped from the saved outputs of 1_KK_analysis\01_loading_and_calibration.ipynb by
tools\deck_v0_crops.py (run it first if the notebook outputs changed).
OVERWRITES Results\KKR_V0.pptx (closes it if open): later edits in the deck are lost. Only for a deliberate rebuild.
#>
$ErrorActionPreference = 'Stop'
$R = (Resolve-Path "$PSScriptRoot\..").Path
$OUT = "$R\Results\KKR_V0.pptx"
$deg = [char]0xB0; $mi = [char]0x2212; $sig = [char]0x3C3; $ar = [char]0x2192; $dot = [char]0xB7; $nd = [char]0x2013
function RGB($hex) { $r = [Convert]::ToInt32($hex.Substring(0,2),16); $g = [Convert]::ToInt32($hex.Substring(2,2),16); $b = [Convert]::ToInt32($hex.Substring(4,2),16); return $r + 256*$g + 65536*$b }
$NAVY = RGB '1E2761'; $ICE = RGB 'CADCFC'; $INK = RGB '1F2937'; $MUTED = RGB '6B7280'; $CARD = RGB 'F3F5FA'
$ORANGE = RGB 'E07B24'; $CYAN = RGB '17A2B8'; $WHITE = RGB 'FFFFFF'; $LINE = RGB 'D9DEE8'
$FONT = 'Calibri'

try { $pp = [Runtime.InteropServices.Marshal]::GetActiveObject('PowerPoint.Application') } catch { $pp = New-Object -ComObject PowerPoint.Application; $pp.Visible = -1 }
foreach ($p in $pp.Presentations) { if ($p.FullName -eq $OUT) { $p.Close() } }
$d = $pp.Presentations.Add(-1)
$d.PageSetup.SlideWidth = 960; $d.PageSetup.SlideHeight = 540
$BLANK = $d.SlideMaster.CustomLayouts.Item(7)

function Add-Text($s, $x, $y, $w, $h, $text, $size, $color, [switch]$Bold, $name, $align = 1) {
  $t = $s.Shapes.AddTextbox(1, $x, $y, $w, $h); $t.Name = $name
  $tf = $t.TextFrame; $tf.WordWrap = -1; $tf.AutoSize = 0
  $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
  $r = $tf.TextRange; $r.Text = $text; $r.Font.Name = $FONT; $r.Font.Size = $size; $r.Font.Color.RGB = $color
  $r.Font.Bold = [int]$Bold.IsPresent * -1; $r.ParagraphFormat.Alignment = $align
  return $t
}
function Add-Card($s, $x, $y, $w, $h, $name) {
  $c = $s.Shapes.AddShape(5, $x, $y, $w, $h); $c.Name = $name
  $c.Adjustments.Item(1) = 0.04; $c.Fill.ForeColor.RGB = $CARD; $c.Line.Visible = 0
  return $c
}
function Add-Badge($s, $x, $y, $label, $color, $name) {
  $b = $s.Shapes.AddShape(9, $x, $y, 18, 18); $b.Name = $name
  $b.Fill.ForeColor.RGB = $color; $b.Line.Visible = 0
  $tf = $b.TextFrame; $tf.MarginLeft = 0; $tf.MarginRight = 0; $tf.MarginTop = 0; $tf.MarginBottom = 0
  $r = $tf.TextRange; $r.Text = $label; $r.Font.Name = $FONT; $r.Font.Size = 10; $r.Font.Bold = -1; $r.Font.Color.RGB = $WHITE
  $r.ParagraphFormat.Alignment = 2; $tf.VerticalAnchor = 3
}
function Add-Pic($s, $file, $x, $y, $wMax, $hMax, $name) {
  $p = $s.Shapes.AddPicture($file, 0, -1, $x, $y); $p.LockAspectRatio = -1
  $sc = [Math]::Min($wMax / $p.Width, $hMax / $p.Height); $p.Width = $p.Width * $sc
  $p.Left = $x + ($wMax - $p.Width) / 2; $p.Top = $y + ($hMax - $p.Height) / 2
  $p.Name = $name; $p.AlternativeText = $file
  return $p
}

# ---------------------------------------------------------------- slide 1: title
$s = $d.Slides.AddSlide(1, $BLANK)
$s.FollowMasterBackground = 0; $s.Background.Fill.ForeColor.RGB = $NAVY; $s.Background.Fill.Solid()
$img = $s.Shapes.AddPicture("$R\Plots\v0_title_58389.png", 0, -1, 0, 0); $img.LockAspectRatio = -1; $img.Name = 'TitleImage'
$img.Height = 540; if ($img.Width -lt 490) { $img.Width = 490 }; $img.Left = 960 - $img.Width; $img.Top = 540 - $img.Height
$img.PictureFormat.Crop.ShapeLeft = 470; $img.PictureFormat.Crop.ShapeWidth = 490
$img.PictureFormat.Crop.ShapeTop = 0; $img.PictureFormat.Crop.ShapeHeight = 540
$null = Add-Text $s 48 150 430 120 "Kramers$($nd)Kronig vs. measured phase" 40 $WHITE -Bold 'Title'
$null = Add-Text $s 48 280 400 60 "He gas cell $dot XUV two-beam interferometry`rFLASH2 FL26, beamtime 11022169 (May 2026)" 16 $ICE 'Subtitle'
$null = Add-Text $s 48 470 300 20 "V0 $dot 07.12.2026" 12 $ICE 'Version'

# ---------------------------------------------------------------- slide 2: overview
$s = $d.Slides.AddSlide(2, $BLANK)
$null = Add-Text $s 24 14 912 32 "Analysis setup: rotation $ar ROI $ar energy calibration" 26 $NAVY -Bold 'Title'

# card 1: rotation + ROI
$null = Add-Card $s 24 56 560 240 'Card1'
Add-Badge $s 34 64 '1' $NAVY 'Badge1'
$null = Add-Text $s 58 65 520 16 "Rotation 79.82$deg $dot ROI $dot regions   (58389, dark 58412)" 12 $INK -Bold 'Caption1'
$null = Add-Pic $s "$R\Plots\v0_rotation_roi_58389.png" 32 88 544 202 'Plot1'

# card 3: calibrated load
$null = Add-Card $s 596 56 340 240 'Card3'
Add-Badge $s 606 64 '3' $NAVY 'Badge3'
$null = Add-Text $s 630 65 300 16 "Calibrated load   (58400, 28 mbar)" 12 $INK -Bold 'Caption3'
$null = Add-Pic $s "$R\Plots\v0_calibrated_load_58400.png" 604 88 324 202 'Plot3'

# card 2: calibration
$null = Add-Card $s 24 306 560 146 'Card2'
Add-Badge $s 34 314 '2' $NAVY 'Badge2'
$null = Add-Text $s 58 315 520 16 "Energy calibration: 4.08 meV/px $dot 1s3p in 58401 / 58402" 12 $INK -Bold 'Caption2'
$null = Add-Pic $s "$R\Plots\v0_calibration_plan1.png" 32 336 544 112 'Plot2'

# note: pressure logging
$null = Add-Card $s 596 306 340 146 'CardNote'
Add-Badge $s 606 314 '!' $ORANGE 'BadgeNote'
$null = Add-Text $s 630 315 300 16 "Pressure logging" 12 $INK -Bold 'NoteTitle'
$nt = Add-Text $s 612 340 316 106 ("gauge ~1 Hz, not per train; $sig 0.3 mbar`r" +
  "in-run drift up to $($mi)11 % (58340)`r" +
  "zero offset $($mi)0.8 mbar (~30 % at 2 mbar)`r" +
  "$ar smoothed p(t) per train, OD/p per step") 12 $INK 'NoteText'
$nt.TextFrame.TextRange.ParagraphFormat.Bullet.Visible = -1
$nt.TextFrame.TextRange.ParagraphFormat.Bullet.Character = 8226
$nt.TextFrame.TextRange.ParagraphFormat.SpaceAfter = 4
$nt.TextFrame.TextRange.Paragraphs(4).Font.Bold = -1; $nt.TextFrame.TextRange.Paragraphs(4).Font.Color.RGB = $ORANGE

# table: pressure series
$runs = @(58405, 58404, 58403, 58400, 58401, 58402, 58414, 58415, 58445)
$pset = @('0', '2', '10', '25', '50', '100', '200', '400', '600')
$pmeas = @("$($mi)0.7", '1.9', '10.4', '27.9', '50.4', '97.6', '199.5', '407.4', '616.2')
$tb = $s.Shapes.AddTable(3, 10, 24, 462, 912, 66); $tb.Name = 'PressureTable'
$t = $tb.Table
$t.Columns.Item(1).Width = 192; for ($j = 2; $j -le 10; $j++) { $t.Columns.Item($j).Width = 80 }
$hdr = @("p set (mbar)", "p measured (mbar)", "run   (24.4 eV, dark 58412)")
for ($i = 1; $i -le 3; $i++) {
  for ($j = 1; $j -le 10; $j++) {
    $c = $t.Cell($i, $j); $c.Shape.Fill.ForeColor.RGB = $(if ($i -eq 3) { $CARD } else { $WHITE })
    foreach ($bd in 1..4) { $c.Borders.Item($bd).Visible = 0 }
    $c.Borders.Item(3).Visible = -1; $c.Borders.Item(3).ForeColor.RGB = $LINE; $c.Borders.Item(3).Weight = 0.75
    $tf = $c.Shape.TextFrame; $tf.MarginTop = 2; $tf.MarginBottom = 2; $tf.MarginLeft = 6; $tf.MarginRight = 6; $tf.VerticalAnchor = 3
    if ($j -eq 1) { $txt = $hdr[$i - 1] } elseif ($i -eq 1) { $txt = $pset[$j - 2] } elseif ($i -eq 2) { $txt = $pmeas[$j - 2] } else { $txt = [string]$runs[$j - 2] }
    $r = $tf.TextRange; $r.Text = $txt; $r.Font.Name = $FONT; $r.Font.Size = 12
    $r.Font.Color.RGB = $(if ($j -eq 1) { $MUTED } elseif ($i -eq 3) { $NAVY } else { $INK })
    $r.Font.Bold = $(if ($i -eq 3 -and $j -gt 1) { -1 } else { 0 })
    $r.ParagraphFormat.Alignment = $(if ($j -eq 1) { 1 } else { 2 })
  }
  $t.Rows.Item($i).Height = 22
}

$d.SaveAs($OUT)
"saved $OUT"

