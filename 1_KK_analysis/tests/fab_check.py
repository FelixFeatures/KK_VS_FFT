"""Runs on jhub in 1_KK_analysis/: does fab find ../fab_config.yaml, and can one run be opened lazily?"""
import paths, runtable
print("raw files of 58178:", len(paths.run_files(58178)))
from fab.magic import config, beamtime, fl26tas
ds = fl26tas.load(daq_run=58178)
for name in ds.data_vars:
    v = ds[name]; print(f"{name:18s} dims={v.dims} shape={v.shape} dtype={v.dtype}")
