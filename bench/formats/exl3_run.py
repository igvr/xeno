# One EXL3 measurement (exl3_bench.cpp); prints a JSON line. Needs FMT_OUT (build.sh).
import os, sys, json, torch
sys.path.insert(0, os.path.join(os.environ["FMT_OUT"], "build_exl3"))
import exl3_cpu_bench as b
# args: tier threads H I K E topk T iters
a = sys.argv[1:]
r = b.bench(a[0], int(a[1]), int(a[2]), int(a[3]), float(a[4]), int(a[5]), int(a[6]), int(a[7]), int(a[8]))
med, mn, cyc, w, by = r
print(json.dumps(dict(fmt="exl3-"+a[0], threads=int(a[1]), H=int(a[2]), I=int(a[3]), bpw=float(a[4]), E=int(a[5]), topk=int(a[6]), T=int(a[7]),
  us=med*1e6, us_min=mn*1e6, cyc_per_w=cyc/w, gbps=by/med/1e9, gw_s=w/med/1e9)))
