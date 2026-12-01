#!/usr/bin/env python3
"""capture_inkling.py CAPDIR OUT.npz MODEL.gguf - xolotl-inkling --dump per trace (tap rows only, DUMP_LAST), reduced to
per-slot sums of l_out over cat 1 (other think) and cat 2 (pre end-of-thinking). Restartable (OUT.partial.npz)."""
import glob, os, subprocess, sys, time, shutil
import numpy as np
cap, out = sys.argv[1], sys.argv[2]
model = sys.argv[3]   # the Inkling-2-Mini GGUF
exe = os.environ.get("INK_EXE", "build/xolotl-inkling")
E = 2304
tmp = os.path.join(os.path.dirname(os.path.abspath(out)), "dump-tmp")
part = out.replace(".npz", ".partial.npz")
S = None; s1 = s2 = None; n1 = n2 = 0; done = set()
if os.path.exists(part):
    z = np.load(part, allow_pickle=True); s1, s2, n1, n2 = z["s1"], z["s2"], int(z["n1"]), int(z["n2"]); done = set(z["done"].tolist()); S = s1.shape[0]
traces = sorted(glob.glob(f"{cap}/*.ids"))
for f in traces:
    k = os.path.basename(f)[:-4]
    if k in done: continue
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    env = dict(os.environ, XOLOTL_INKLING_TAP_ROWS="@" + f[:-4] + ".rows", XOLOTL_INKLING_DUMP_LAST="1")
    t0 = time.time()
    r = subprocess.run([exe, "--dump", model, "--ids", "@" + f, "--out-dir", tmp], env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"{k}: FAILED rc {r.returncode} (skipped) {r.stderr[-200:]}", flush=True)
        done.add(k); continue
    cat = np.array([int(x) for x in open(f[:-4] + ".cat").read().split(",")])
    rows = np.array([int(x) for x in open(f[:-4] + ".rows").read().split(",")])
    n_ids = len(open(f).read().split(","))
    slots = sorted(int(p.split("-")[-1][:-4]) for p in glob.glob(f"{tmp}/l_out-*.f32"))
    if S is None:
        S = len(slots); s1 = np.zeros((S, E)); s2 = np.zeros((S, E))
    for sl in slots:
        x = np.fromfile(f"{tmp}/l_out-{sl}.f32", np.float32).reshape(-1, E)
        if x.shape[0] != len(cat):   # a short prompt (<= 256 ids) is not chunked: --dump writes every row, TAP_ROWS unused
            assert x.shape[0] == n_ids, (x.shape, len(cat), n_ids)
            x = x[rows]
        s1[sl] += x[cat == 1].sum(0); s2[sl] += x[cat == 2].sum(0)
    n1 += int((cat == 1).sum()); n2 += int((cat == 2).sum()); done.add(k)
    np.savez(part, s1=s1, s2=s2, n1=n1, n2=n2, done=np.array(sorted(done)))
    print(f"{k}: {len(cat)} rows, {S} slots, {time.time()-t0:.0f}s", flush=True)
np.savez(out, s1=s1, s2=s2, n1=n1, n2=n2)
shutil.rmtree(tmp, ignore_errors=True)
print("wrote", out)
