import os, subprocess
print('load avg', os.getloadavg(), 'cpus', os.cpu_count())
out = subprocess.run(['ps', '-u', os.environ.get('USER', ''), '-o', 'pid,ppid,etime,pcpu,rss,args', '--sort=-pcpu'],
                     capture_output=True, text=True).stdout.splitlines()
for l in out[:25]:
    print(l[:170])
