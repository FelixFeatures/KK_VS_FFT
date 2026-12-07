import os, sys
P = '/asap3/flash/gpfs/fl26/2026/data/11022169/shared/Felix/KK_investigation'
os.chdir(P + '/1_KK_analysis'); sys.path.insert(0, P + '/common'); sys.path.insert(0, P + '/1_KK_analysis/packages')
import matplotlib; matplotlib.use('Agg')
import energy_cal as ec
setup, cal = ec.load_setup('plan1')
ec.plot_run(58404, setup, cal).savefig(P + '/db/plots/plot_run_check.png', dpi=60)
print('ok')
