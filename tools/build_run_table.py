"""build_run_table.py -- db/run_table.xlsx + db/run_table.csv from the logbook extraction and the beamtime table.

Inputs (db/):
    _logbook_raw.pkl       runs transcribed from May_Beamtime_Logbook/*.pdf (one row per mention, day + pages)
    _logbook_notes.json    per-day context notes (calibrations, darks, setting changes) and the pressure/energy table
    damnit_beamtime.txt    the automatic run table of the beamtime (shared/demo_scripts/damnit.txt, run_table_v5.ipynb)
    raw_files.csv          raw H5 files per run on /asap3 (0_setup/tests/env_check.py)

Columns marked *_auto are derived here (not written in the logbook), see the README sheet.
    python tools/build_run_table.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / 'db'
LOGBOOK = ROOT / 'May_Beamtime_Logbook'
RAW = '/asap3/flash/gpfs/fl26/2026/data/11022169/raw/hdf/online-0/fl2user2'

DAY_SHORT = {'Tuesday 12.05.': 'Tue 12.05', 'Wednesday 13.05.': 'Wed 13.05', 'Thursday 14.05.': 'Thu 14.05',
             'Friday 15.05.': 'Fri 15.05', 'Saturday 16.05.': 'Sat 16.05', 'Sunday 17.05.': 'Sun 17.05'}
DAY_OF_DATE = {'2026-05-12': 'Tuesday 12.05.', '2026-05-13': 'Wednesday 13.05.', '2026-05-14': 'Thursday 14.05.',
               '2026-05-15': 'Friday 15.05.', '2026-05-16': 'Saturday 16.05.', '2026-05-17': 'Sunday 17.05.',
               '2026-05-18': 'Sunday 17.05.'}
PDF = {d: f'{i} Beamtime Logbook {d.split()[0]}.pdf - Nextcloud.pdf'
       for i, d in enumerate(['Preparations', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday',
                              'Sunday'])}
TYPE_RANK = ['background', 'calibration', 'reference', 'scan', 'signal', 'alignment/test', 'unknown']


def logbook_day(start_time):
    """Logbook day of a run start: night shifts (before 07:00) belong to the previous day's logbook."""
    if not isinstance(start_time, str) or not start_time.strip():
        return None
    t = pd.Timestamp(start_time) - pd.Timedelta(hours=7)
    return DAY_OF_DATE.get(t.strftime('%Y-%m-%d'))


def join(vals, sep=' | '):
    out = []
    for v in vals:
        v = '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        if v and v not in ('-', '?') and v not in out:
            out.append(v)
    return sep.join(out)


def num(s):
    """'1.023 ± 1.862' -> 1.023; numbers stay."""
    try:
        return float(str(s).split('±')[0])
    except ValueError:
        return np.nan


def main():
    lb = pd.read_pickle(DB / '_logbook_raw.pkl')
    lb = lb[lb.run.str.fullmatch(r'\d{5}')].copy()
    lb['run'] = lb.run.astype(int)
    dm = pd.read_csv(DB / 'damnit_beamtime.txt', sep='\t')
    raw = pd.read_csv(DB / 'raw_files.csv')
    notes = json.load(open(DB / '_logbook_notes.json', encoding='utf-8'))

    t = dm.merge(raw.rename(columns={'n_files': 'n_raw_files'}), on='run', how='outer')
    t = t.merge(pd.DataFrame({'run': sorted(set(lb.run) - set(t.run))}), on='run', how='outer').sort_values('run')
    t['day_auto'] = t.start_time.map(logbook_day)

    rows = []
    for run, g in lb.groupby('run'):
        day = t.loc[t.run == run, 'day_auto']
        day = day.iloc[0] if len(day) else None
        g = g.assign(_own=(g.day == day), _rank=g.type.map(lambda x: TYPE_RANK.index(x) if x in TYPE_RANK else 9))
        main_ = g.sort_values(['_own', '_rank'], ascending=[False, True]).iloc[0]
        ref = '; '.join(f"{DAY_SHORT.get(d, d)} p{join(gg.pages, ',')}" for d, gg in g.groupby('day', sort=False))
        rows.append(dict(
            run=run, logbook_day=main_.day, type=main_.type, type_other_mentions=join(g.type),
            description=join([main_.description] + [f"[{DAY_SHORT.get(r.day, r.day)}] {r.description}"
                                                   for r in g.itertuples() if r.Index != main_.name]),
            target=join(g.target), pressure_logbook_mbar=join(g.pressure_mbar),
            photon_energy_logbook=join(g.photon_energy_eV), scan=join(g.scan), settings=join(g.settings),
            bg_runs_logbook=join(g.bg_runs), calib_logbook=join(g.calib), quality=join(g.quality),
            shift=join(g['shift']), time=join(g.time), files_mentioned=join(g.files),
            logbook_ref=ref, logbook_pdf=join([PDF[d.split()[0]] for d in g.day]),
        ))
    t = t.merge(pd.DataFrame(rows), on='run', how='left')
    t['logbook_day'] = t.day_auto.fillna(t.logbook_day)
    t['type'] = t.type.fillna('not in logbook')
    t.loc[t.Fast_Shutter.eq('Closed') & t.type.isin(['not in logbook', 'unknown']), 'type'] = 'background'

    # derived numbers and automatic partner runs
    t['gmd_hall_uJ'] = t['GMD Hall'].map(num)
    t['gmd_tunnel_uJ'] = t['GMD Tunnel'].map(num)
    t['dark'] = t.Fast_Shutter.eq('Closed')
    t['no_gas'] = t.mbar_target.lt(5) & ~t.dark
    t['fw'] = t.filterWheel1.astype(str) + '/' + t.filterWheel2.astype(str)

    def nearest(r, pool):
        p = pool[(pool.logbook_day == r.logbook_day) & (pool.run != r.run)]
        if p.empty:
            return ''
        return ', '.join(str(x) for x in p.iloc[(p.run - r.run).abs().argsort()[:2]].run.sort_values())

    darks = t[t.dark]
    refs = t[t.no_gas]
    t['dark_runs_auto'] = [nearest(r, darks) if not r.dark else '' for r in t.itertuples()]
    t['nogas_ref_runs_auto'] = [
        '' if r.no_gas or r.dark or np.isnan(r.photonE_eV) else
        nearest(r, refs[np.isclose(refs.photonE_eV, r.photonE_eV, atol=0.05) & (refs.fw == r.fw)])
        for r in t.itertuples()]

    t['raw_glob'] = [f'{RAW}/FLASH2_USER2_main_run{r}_file*.h5' if n == n else '' for r, n in zip(t.run, t.n_raw_files)]
    t['config'], t['config_note'] = zip(*t.run.map(config))
    t.insert(0, 'use', '')
    cols = ['use', 'run', 'logbook_day', 'shift', 'time', 'start_time', 'type', 'config', 'config_note',
            'description', 'target',
            'pressure_logbook_mbar', 'mbar_target', 'photon_energy_logbook', 'photonE_eV', 'scan',
            'bg_runs_logbook', 'dark_runs_auto', 'nogas_ref_runs_auto', 'calib_logbook', 'quality', 'settings',
            'Fast_Shutter', 'gmd_hall_uJ', 'gmd_tunnel_uJ', 'filterWheel1', 'filterWheel2', 'UHVG_mbar',
            'n_trains', 'n_files', 'n_raw_files', 'size_GB', 'first_file', 'last_file', 'raw_glob',
            'logbook_ref', 'logbook_pdf', 'files_mentioned', 'type_other_mentions']
    t = t[cols].rename(columns={'mbar_target': 'pressure_measured_mbar', 'photonE_eV': 'photonE_nominal_eV',
                                'n_files': 'n_files_damnit'})
    t.to_csv(DB / 'run_table.csv', index=False)

    # side sheets
    bg = t[t.type.isin(['background', 'reference']) | t.Fast_Shutter.eq('Closed')]
    bg = bg[['run', 'logbook_day', 'type', 'Fast_Shutter', 'pressure_measured_mbar', 'photonE_nominal_eV',
             'filterWheel1', 'bg_runs_logbook', 'description', 'logbook_ref']]
    cal = t[t.type.eq('calibration') | t.calib_logbook.fillna('').ne('')]
    cal = cal[['run', 'logbook_day', 'type', 'calib_logbook', 'photonE_nominal_eV', 'description', 'logbook_ref']]
    nt = pd.DataFrame([{'day': n['day'], 'pdf': n['pdf'], 'notes': n['non_run_notes']} for n in notes])
    pt = pd.DataFrame([l.split(';') for l in notes[0].get('pt_table', '').splitlines()[1:] if l.count(';') == 3],
                      columns=['run', 'pressure_bin_mbar', 'photon_energy_eV', 'table'])
    readme = pd.DataFrame({'column / sheet': list(README), 'meaning': list(README.values())})
    write_xlsx(DB / 'run_table.xlsx', {'run_table': t, 'backgrounds': bg, 'calibrations': cal,
                                       'pressure_energy': pt, 'day_notes': nt, 'README': readme})
    print(f'{len(t)} runs -> {DB / "run_table.xlsx"}, run_table.csv;', t.type.value_counts().to_dict())


# Beam geometry of the split-and-delay mirror (E1) per run range, from the logbook pages named in the notes.
# No optical dressing laser was used: both pulses are XUV replicas of the same SASE pulse.
CONFIGS = [
    (57903, 58034, 'commissioning', 'before the logbook (April tests, Monday 11.05: logbook PDF empty)'),
    (58035, 58199, 'single', 'one beam through the cell, split mirror only limits it (Tue-Thu morning); '
                             'Wed/Thu: cell clipping found and corrected'),
    (58200, 58271, 'sample+ref', 'Thu p15-16: one split-mirror half through the cell hole (sample), the other '
                                 'through the slit past the gas (reference); on the Marana UPPER = sample, '
                                 'LOWER = reference; spatial fringes in the overlap; time zero -1.5 fs'),
    (58272, 58379, 'two-beam', 'Fri p15-17 (from 23:30): both halves through the cell, 50:50, delay scans '
                               '(DELAY.FS.READ); Sat: overlap at 0/0 um, nominal delay 0 fs unless scanned; '
                               'Sat daytime calibration runs and Sun 58361-58379 (VIS polarisation) not '
                               'restated in the logbook - assumed unchanged'),
    (58380, 58445, 'sample+ref', 'Sun p9-10 (afternoon): top part of the beam through the cell, bottom through '
                                 'the slit; on the Marana REFERENCE on TOP, SAMPLE at the BOTTOM (flipped vs '
                                 'Thursday); split mirror upper part -340'),
]
CONFIG_EXTRA = {
    **{r: 'cell clipping (interference before re-alignment)' for r in (58200, 58201, 58202)},
    **{r: 'delay -40 fs, mirror -10 um (fringe term separated from DC)' for r in range(58209, 58272)},
    58204: 'Fourier dipole points to DC -> delay sign to be flipped afterwards',
    58397: 'front filter removed: reference clipped, single beam on the Marana',
    58398: 'front filter removed: reference clipped, single beam on the Marana',
    **{r: 'front filter F5 (D-shaped), upper part of the reference partly cut' for r in range(58400, 58446)},
    **{r: 'knife-edge scan of the cell edge (beam size / position)' for r in range(58415, 58444)},
}


def config(run):
    for a, b, name, note in CONFIGS:
        if a <= run <= b:
            extra = CONFIG_EXTRA.get(run)
            return name, note + (f'; THIS RUN: {extra}' if extra else '')
    return '', ''


README = {
    'use': 'EMPTY: mark the runs you want to analyse (x / signal / bg / calib ...)',
    'run': 'FLASH DAQ run number',
    'logbook_day': 'logbook day the run belongs to (night shift after midnight = previous day)',
    'shift, time': 'from the logbook',
    'start_time ... UHVG_mbar, n_trains, n_files_damnit': 'automatic beamtime table shared/demo_scripts/damnit.txt '
        '(run_table_v5.ipynb): Fast_Shutter, GMD (mean ± std, uJ), target pressure P Gas 1 BL 8.3, nominal photon '
        'energy (undulator set value, NOT the real one), filter wheels (name or transmission)',
    'type': 'from the logbook: signal, background (dark, shutter closed), reference (0 mbar / no gas or reference '
        'beam), calibration, scan, alignment/test; "not in logbook" = only in the DAQ; runs with Fast_Shutter '
        'Closed and no logbook type are set to background',
    'config': 'beam geometry (split-and-delay mirror E1): single / sample+ref (one beam through the gas, one '
        'reference through the slit -> spatial interference on the Marana) / two-beam (both through the gas, '
        'delay scans); no optical dressing laser. Ranges from the logbook, see config_note',
    'config_note': 'which beam is where on the Marana, the logbook page, and run-specific deviations',
    'description, target, pressure_logbook_mbar, photon_energy_logbook, scan, settings, quality': 'transcribed from '
        'the logbook PDFs (all mentions of the run, other days prefixed [day]); "?" = unreadable',
    'bg_runs_logbook': 'background / reference runs the logbook names for this run (or, for a BG run, what it is for)',
    'dark_runs_auto': 'DERIVED: the two closest shutter-closed runs of the same logbook day',
    'nogas_ref_runs_auto': 'DERIVED: the two closest runs of the same day with < 5 mbar, open shutter, the same '
        'nominal photon energy and filter wheels (no-gas reference)',
    'calib_logbook': 'calibration info the logbook gives for this run; constants and validity: sheet calibrations '
        'and day_notes',
    'n_raw_files, size_GB, first_file, last_file, raw_glob': 'raw H5 files on /asap3 (raw/hdf/online-0/fl2user2)',
    'logbook_ref': 'where the run is in the logbook: day + PDF page numbers (folder May_Beamtime_Logbook)',
    'files_mentioned': 'plots / notebooks / channels the logbook names for the run',
    'sheet backgrounds': 'all dark and reference runs',
    'sheet calibrations': 'runs with calibration information',
    'sheet pressure_energy': 'the beamtime pressure x photon-energy overview (pressure_photonE_table*.pdf, estimated '
        'and nominal energy)',
    'sheet day_notes': 'per day: calibration constants, darks used, setting changes (filters, Marana bit depth, '
        'trigger), notebooks',
    'caveats': 'Monday 11.05 PDF is an empty Nextcloud printout (runs 58019-58027 have no logbook entry). '
        'Logbook typo "581670" dropped. Logbook transcription was done from page images: check the page before '
        'relying on a value.',
}


def write_xlsx(path, sheets):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    fills = {'signal': 'E2EFDA', 'background': 'D9D9D9', 'reference': 'DDEBF7', 'calibration': 'FFF2CC',
             'scan': 'FCE4D6', 'alignment/test': 'EDEDED'}
    wide = {'description': 70, 'config_note': 60, 'settings': 50, 'notes': 160, 'meaning': 120, 'calib_logbook': 40,
            'bg_runs_logbook': 35, 'quality': 30, 'photon_energy_logbook': 28, 'scan': 30, 'files_mentioned': 35,
            'first_file': 30, 'last_file': 30, 'raw_glob': 40, 'logbook_pdf': 30, 'logbook_ref': 22}
    with pd.ExcelWriter(path, engine='openpyxl') as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = 'C2' if name == 'run_table' else 'B2'
            ws.auto_filter.ref = ws.dimensions
            for j, c in enumerate(df.columns, 1):
                ws.column_dimensions[get_column_letter(j)].width = wide.get(c, max(9, min(18, len(str(c)) + 2)))
                ws.cell(1, j).font = Font(bold=True)
            wrap = Alignment(wrap_text=True, vertical='top')
            top = Alignment(vertical='top')
            tcol = list(df.columns).index('type') + 1 if 'type' in df.columns else None
            for i, row in enumerate(ws.iter_rows(min_row=2), 0):
                fill = fills.get(df.iloc[i]['type']) if tcol else None
                for cell in row:
                    cell.alignment = wrap if df.columns[cell.column - 1] in wide else top
                    if fill:
                        cell.fill = PatternFill('solid', fgColor=fill)
            if 'logbook_pdf' in df.columns:                         # link to the first PDF of the run
                j = list(df.columns).index('logbook_pdf') + 1
                for i, v in enumerate(df.logbook_pdf, 2):
                    if isinstance(v, str) and v:
                        ws.cell(i, j).hyperlink = (LOGBOOK / v.split(' | ')[0]).as_uri()
                        ws.cell(i, j).font = Font(color='0563C1', underline='single')


if __name__ == '__main__':
    main()
