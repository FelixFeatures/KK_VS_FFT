"""paths.py -- where things are on max-jhub (beamtime 11022169, FLASH FL26, May 2026)."""
from pathlib import Path

BEAMTIME = Path('/asap3/flash/gpfs/fl26/2026/data/11022169')
RAW = BEAMTIME / 'raw/hdf/online-0/fl2user2'            # FLASH2_USER2_main_run<N>_file<k>_<time>.h5 (read only)
PROJECT = BEAMTIME / 'shared/Felix/KK_investigation'    # this folder on GPFS
DB = PROJECT / 'db'                                     # run table, raw-file list, results


def run_files(run):
    """The raw H5 files of ``run``, sorted by file number."""
    import re
    fs = RAW.glob(f'FLASH2_USER2_main_run{int(run)}_file*.h5')
    return sorted(fs, key=lambda p: int(re.search(r'_file(\d+)_', p.name).group(1)))
