import time, json
import analysis as an
an.ensure_worker()
for i in range(16):
    time.sleep(15)
    alive, s = an.worker_alive()
    print(f'{15*(i+1):4d} s alive {alive} state {s.get("state")} todo {s.get("todo")} {s.get("todo_by_prio")} done {s.get("done_since_start")}', flush=True)
print(open(an.LOG).read()[-2500:])
an.status()
