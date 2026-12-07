import analysis as an, time; a,s=an.worker_alive(); print(a, s.get("state"), s.get("todo"), round(time.time()-s.get("beat",0)), "s since beat"); an.status()
