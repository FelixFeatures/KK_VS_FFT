"""runtable.py -- the run table of the May 2026 beamtime (db/run_table.csv, one row per run).

Built from the logbook (May_Beamtime_Logbook PDFs: type, target, background / calibration runs, pages) and the
automatic beamtime table (db/damnit_beamtime.txt: shutter, GMD, pressure, filters, photon energy, trains, files).
db/run_table.xlsx is the same table for reading and selecting runs by hand (column 'use').
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent / 'db'


def load(db=HERE):
    """The run table as a DataFrame indexed by run."""
    return pd.read_csv(Path(db) / 'run_table.csv').set_index('run')
