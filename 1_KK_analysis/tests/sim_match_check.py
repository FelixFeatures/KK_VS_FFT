"""jhub check of packages/simulation.py: sim.match on real runs 58402 / 58405 (plan1), then one simulated run."""
import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis'); sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import numpy as np
from fab.magic import config, beamtime, fl26tas  # noqa
import simulation as sim, sim_ec as ec, sim_an as an
SIM = sim.defaults(); SIM['N_SHOTS'] = 60
SIM = sim.match(SIM, gas=58402, vac=58405, settings='plan1')
sim.configure(SIM)
s, c = ec.load_setup('x')
ds = ec.load_run(900402, s, c)
da = an.region_da(ds, 'between')
img, t = an.shot_image(900402, da, None, s)
print('between mean', img.shape, float(np.nanmax(img)), t)
f1, f2 = an.sideband(900405, an.region_da(ec.load_run(900405, s, c), 'between'), s, (0.10, 0.26))
print('sideband sim', round(f1, 4), round(f2, 4))
