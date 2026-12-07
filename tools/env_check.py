"""Runs on jhub: kernel/package check + raw-file inventory per run -> db/raw_files.csv (in KK_investigation)."""
import sys, os, glob, re, importlib, collections
print("python", sys.version.split()[0], "| cwd", os.getcwd())
for m in ["numpy", "scipy", "pandas", "h5py", "xarray", "dask", "matplotlib", "yaml", "cv2", "openpyxl", "fab", "ipympl"]:
    try:
        mod = importlib.import_module(m); print(f"  ok   {m:10s} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  MISS {m:10s} {type(e).__name__}: {e}")
BT = "/asap3/flash/gpfs/fl26/2026/data/11022169"
print(sorted(os.listdir(BT)))
print("raw/hdf:", sorted(os.listdir(BT + "/raw/hdf")))
RAW = BT + "/raw/hdf/online-0/fl2user2"
runs = collections.defaultdict(list)
for f in os.scandir(RAW):
    m = re.search(r"_run(\d+)_file(\d+)_", f.name)
    if m:
        runs[int(m.group(1))].append((int(m.group(2)), f.name, f.stat().st_size))
os.makedirs("db", exist_ok=True)
with open("db/raw_files.csv", "w") as fh:
    fh.write("run,n_files,size_GB,first_file,last_file\n")
    for r in sorted(runs):
        fl = sorted(runs[r]); fh.write(f"{r},{len(fl)},{sum(s for *_, s in fl)/1e9:.2f},{fl[0][1]},{fl[-1][1]}\n")
print("runs with raw files:", len(runs), min(runs), max(runs))
byid = BT + "/raw/hdf/by-id"
print("by-id exists:", os.path.isdir(byid), (sorted(os.listdir(byid))[:3] if os.path.isdir(byid) else ""))
