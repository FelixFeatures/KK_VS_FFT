# Runs for the Kramers-Kronig test

From the run table (`db/run_table.csv`) and the transcribed logbooks (`db/_logbook_notes.json`), 30.11.2026.

## What a KK test needs

- **Absorption** −ln(I/I0): best with a reference beam in the same shot (sample+ref), otherwise a 0 mbar run with the
  same settings.
- **Real part independently**: only spectral interferometry (fringes) measures the phase directly; redirection /
  reshaping gives it only via a propagation model.
- **Spectral coverage** for the KK integral (wide scans, several lines).
- **Linear response**: absorbance independent of the pulse energy (GMD bins) and proportional to the pressure, no
  saturation.
- **Low pressure (2-50 mbar) for the absorption**: at high pressure the line centre is black, and the spectrometer
  resolution distorts −ln T, which breaks KK on the measured curve.
- **Known energy axis**: calibrate with the He lines in the same run.

## Energy axis (logbook Saturday / Sunday)

Before about 58310 the Marana partly recorded the 3rd harmonic in a higher diffraction order. Nominal undulator
energy vs real: `real ≈ (nominal − 0.25) / 1.0445`.

| nominal (eV) | real (eV) | line |
|---|---|---|
| 21.2 | ≈ 20.1 | below 1s2p; lines seen here are probably doubly excited He from the 3rd harmonic |
| 22.5 | ≈ 21.3 | 1s2p (21.218) |
| 24.4 | ≈ 23.1 | 1s3p (23.087) |
| 25.0 | ≈ 23.7 | 1s4p (23.743) |

## Work order

Each step: dark (closed shutter, mean frame cached in `db/marana_mean/`), and the run to fine-tune the rotation angle
on (a run with sharp lines across the full beam height; scans over many photon energies work best, as 58298).

| step | data set | runs (signal / reference) | dark | rotation from | angle |
|---|---|---|---|---|---|
| **1** | Saturday absorption across 1s3p (build absorbance, energy axis, pressure linearity, KK transform) | 58343 (2 mbar), 58340 (25), 58339 (50) / **58342** (0 mbar, same scan) | **58313** | 58298 (done) or 58325; check on the 1s3p line of 58339 | **79.82** (58298 by hand), 79.80 (58325 survey) |
| 1b | Saturday wide scans to extend the KK integral | 58325 (500 mbar, 23.6–26), 58311, 58312 | 58313 | as step 1 | 79.8 |
| **2** | Thursday interferometry: absorption + phase, the direct KK test | 58203, 58204 / 58206; 58211–58214, 58217–58220 / 58215, 58222; 58221–58229 / 58222, 58226; 58241, 58242 | **58173** (also for 58241 / 58242, not the run-table 58278, see below) | **58225** (485 mbar, broad line structure) | ≈ 80.5 (survey: 170.5 − 90); fine-tune by hand |
| **3** | Sunday sample+ref with in-shot reference: absorption vs redirection / reshaping | 58404, 58403, 58400, 58401, 58402, 58414, 58415, 58445 / **58405**; 1s2p: 58406–58410 / **58411** | **58412** | **58389** (456 mbar undulator scan, like 58298) | ≈ 80 (survey: 169.5 − 90); fine-tune by hand |
| 4 | Kr / Ar cross-check with literature n, k | Kr 58314 / 58315; 58318, 58319 / 58317, 58320; Ar 58321 / 58323 | 58313 | as step 1 | 79.8 |

Why this order: step 1 is the cleanest set (calibration settled, same scan as reference, low pressure, dark and angle
already known from 58298) to build and validate absorbance and KK transform. Step 2 is the actual test against a
measured phase. Step 3 links the KK result to the redirection / reshaping. Step 4 validates the method on a
different atom.

### Rotation: the camera orientation is the same on all days

Automatic survey (`tests/angle_survey.py`: rotate the dark-subtracted mean frame, angle where the projection onto
`dim_2` is sharpest). It finds either the lines (≈ 80°) or the beam edges, which are perpendicular (≈ 170° = 80° + 90°):

| run | day | finds | lines at |
|---|---|---|---|
| 58298, 58325 (scans over many energies) | Sat | 79.80 | 79.8 (58298 by hand: 79.82) |
| 58339, 58343, 58342, 58314 | Sat | 169.4–169.9 | ≈ 79.5–79.9 |
| 58406 | Sun | 169.45 | ≈ 79.5 |
| 58400, 58405 | Sun | 81.8, 82.2 | unclear (in-shot reference / redirection structure) |
| 58203, 58211, 58225 | Thu | 171.9, 169.7, 170.5 | ≈ 80–82 |

So the lines lie at ≈ 80° on all days, within about ±2°. At a fixed photon energy the spectrum is narrow in
energy and long in space (beam profile); that is why 58203 at 79.8° looks like an upright strip. Fine-tune per data
set by hand on the rotation run of the table.

### Darks: camera mode must match

The Marana was switched to 16-bit high dynamic range between 58252 and 58253 (Friday). Darks before (58173, min 0)
and after (58278, 58313, 58412, min 70) differ. The run table's automatic dark for 58241 / 58242 (Friday, before the
switch) is 58278 (after the switch): use **58173** instead (`RUN_BG=58173`).

## A — Direct test: absorption + measured phase (interferometry, Thursday 14.05., sample+ref, hole and slit)

Clipping of the target cell fixed after 58202. Check in every run that the fringes are present (sideband in the
Fourier transform of the fringe ROI).

| runs | conditions | why |
|---|---|---|
| **58203**, 58204 | 502 / 299 mbar, nominal 22.5 (1s2p) | first interferometry without clipping, on 1s2p. References 58206 (0 mbar, different filter wheel setting), 58205 (saturated, aborted). 58204: delay sign wrong, flipped afterwards |
| **58211–58214, 58217–58220** | ≈ 490–500 mbar, nominal 23.9 → 24.6 in 0.1 eV steps | energy scan across 1s3p with fringes: phase on both sides of the line. References 58215 / 58216 (24.3; 58216 reference beam on the bad spot), 58222 / 58226 (23.9) |
| **58221–58229** | nominal 23.9 (≈ 22.6 real, between 1s2p and 1s3p), 344–658 mbar | off resonance: phase comes only from the line wings, a clean KK prediction, linear in pressure. References 58222, 58226 |
| 58241, 58242 | 500 mbar, nominal 23.9 / 24.0 | same settings, 10k / 17k shots |
| 58207, 58208, **58210** | 294–504 mbar, nominal 21.3 | 58210 has the optimised delay; content at ≈ 20.2 eV real uncertain (3rd harmonic) |

At 500 mbar the line centres are optically thick: take the phase from the wings.

## B — Absorption only, KK gives n, compared with redirection / reshaping (Saturday / Sunday, calibration settled)

| runs | conditions | why |
|---|---|---|
| **58343, 58340, 58339 + ref 58342** | 2 / 25 / 50 mbar, scan nominal 24.2–24.6 in 0.01 eV steps across 1s3p, ~33k shots each | **best absorption set**: same scan at 0 mbar as reference, pressure series for linearity, 2 mbar optically thin |
| 58341, 58331, 58332, 58326–58329 + ref 58330 | 2–213 mbar, nominal 24.4 (1s3p), two-beam | pressure series; redirection / reshaping from ≥ 25 mbar |
| **58404, 58403, 58400, 58401, 58402, 58414, 58415, 58445 + ref 58405** | 2–616 mbar, nominal 24.4, sample+ref, D-shaped filter F5 | reference beam in the same shot; redirection clearly visible in the gap (58400 "good") |
| 58406, 58407, 58409, 58410 + ref 58411, dark 58412 | 2–98 mbar, nominal 22.44 (actual 1s2p), F5 | same series on 1s2p; 58408 gas leak (21–26 mbar); 58410 skip the last shots |
| 58333–58336 + ref 58348 | 7–52 mbar, nominal 22.5 (1s2p), two-beam | 58348 not in the logbook, probably the second "58347" entry (0 mbar 22.5) |
| 58344, 58346, (58347) + ref 58345 | 2 / 25 / 50 mbar, nominal 25.0 (≈ 1s4p) | third line; log entry of 58347 ambiguous |
| 58311, 58312, 58324, **58325** | scans 21–24.6 (30 mbar), 21–27 (200 mbar), 23.6–26 in 0.01 eV (500 mbar) | cover the KK integral over several lines; no matching 0 mbar scan; stripes on the Marana in 58312, 58324 |
| 58385, 58386, 58388, 58389 | 456–670 mbar, undulator scans nominal 23.7–24.1, sample+ref | broad, simultaneous reference, but optically thick |

## C — Cross-check with another gas (known lines)

- Kr **58314 + ref 58315** (same 25–27 eV scan at 0 mbar), Kr 58318 / 58319 + refs 58317 / 58320, Ar 58321 + ref
  58323. Second KK case with literature n, k; these lines are also the basis of the Saturday energy calibration.

## Not suitable

- **58298 / 58299**: Saturday morning, Marana moved to 12.83 mm before the calibration was settled, no matching
  0 mbar scan. Fine for developing the pipeline, not for the KK result.
- **Friday 58244–58261**: fringes, but nominal 21.2 (≈ 20.1 eV real, below 1s2p), 3rd harmonic on the chip,
  fundamental partly saturated; bunch-ID test 58253–58255, stripes 58257, clipping 58261.
- **Tuesday / Wednesday single-beam grids 58039–58169**: 12-bit Marana until 58129, target-cell clipping, mostly
  nominal 19.4–21.4, references taken separately, unstable pointing. At most 58151–58160 for a linearity check.
- **Delay scans** 58272–58294, 58351–58360: two pulses, time-dependent response.
- Polarization 58361–58379 (VIS), knife-edge 58416–58443, alignment / test, commissioning.

## Notes

- Run-table columns `n_trains` and `gmd_hall_uJ` don't fit these runs (58298: 527 vs 12,246 frames loaded; scans
  show ~300 μJ). Not used here.
- Suggested order: absorption from 58339 / 58340 / 58343 + 58342, phase test against 58211–58229, link to
  redirection with 58400–58415.
