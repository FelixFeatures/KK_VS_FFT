import subprocess, sys, time
import analysis as an
an.stop_worker()
for part in ['upex-beamtime', 'upex']:
    r = subprocess.run(['sbatch', '--parsable', f'--partition={part}', '--nodes=1', '--time=00:05:00', '--job-name=kk_probe',
                        f'--output={an.ADIR}/probe-%j.log', '--wrap', f'hostname; nproc; {sys.executable} -c "import fab; print(fab.__file__)"'],
                       capture_output=True, text=True)
    print(part, r.returncode, r.stdout.strip(), r.stderr.strip()[:300])
    if r.returncode == 0:
        jid = r.stdout.strip()
        for i in range(40):
            time.sleep(3)
            s = subprocess.run(['squeue', '-h', '-j', jid, '-o', '%T'], capture_output=True, text=True).stdout.strip()
            if not s: break
        print('state', s or 'finished', 'after', 3 * (i + 1), 's')
        print(open(an.ADIR / f'probe-{jid}.log').read())
        break
print(sys.executable)
