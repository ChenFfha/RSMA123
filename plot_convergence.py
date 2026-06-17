#!/usr/bin/env python3
"""Parse a run's train.log and plot convergence diagnostics.

Usage:  python plot_convergence.py [run_dir]
Default run_dir = runs/gpu_lambda5. Reads <run_dir>/train.log, writes
<run_dir>/convergence.png. Safe to run while training is still going
(it only reads the log).
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_DIR = sys.argv[1] if len(sys.argv) > 1 else "runs/gpu_lambda5"
LOG = os.path.join(RUN_DIR, "train.log")

# Ep  110/5000 | Rw: -2282.60 | R: 5982.308 | J1: 194.88 J2: 56.25 |
# Δxyz1: 0.457→0.418 (min 0.415) | ... | Δxyz2: 0.404→0.393 (min 0.315) |
# ... | c: [0.72,0.72] lam: [5.00,5.00] done: [  0/200,  0/200]
PAT = re.compile(
    r"Ep\s+(\d+)/\d+\s*\|\s*Rw:\s*(-?[\d.]+)\s*\|\s*R:\s*(-?[\d.]+)\s*\|"
    r"\s*J1:\s*(-?[\d.]+)\s*J2:\s*(-?[\d.]+).*?"
    r"Δxyz1:\s*[\d.]+→([\d.]+).*?"
    r"Δxyz2:\s*[\d.]+→([\d.]+).*?"
    r"c:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]\s*"
    r"lam:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]\s*"
    r"done:\s*\[\s*(\d+)/(\d+)\s*,\s*(\d+)/(\d+)\s*\]"
)

rows = []
with open(LOG, encoding="utf-8", errors="replace") as f:
    for line in f:
        m = PAT.search(line)
        if m:
            rows.append([float(x) for x in m.groups()])

if not rows:
    sys.exit(f"No parseable Ep lines in {LOG}")

a = np.array(rows)
(ep, rw, R, j1, j2, dxyz1, dxyz2,
 c1, c2, lam1, lam2, d1, d1n, d2, d2n) = a.T
jtot = j1 + j2
done1 = 100.0 * d1 / d1n          # % of episode steps task-1 was "done"
done2 = 100.0 * d2 / d2n

fig, ax = plt.subplots(2, 3, figsize=(16, 8))
fig.suptitle(f"Convergence diagnostics — {RUN_DIR}  "
             f"(last ep {int(ep[-1])}, λ-constraints ON, cap=5.0)",
             fontsize=13)

ax[0, 0].plot(ep, rw, lw=0.8)
ax[0, 0].set_title("Episode reward  Rw")
ax[0, 0].set_xlabel("episode"); ax[0, 0].grid(alpha=0.3)

ax[0, 1].plot(ep, jtot, lw=0.8, color="tab:red")
ax[0, 1].set_title("LQR cost  J1+J2  (want ↓ & flat = converged)")
ax[0, 1].set_xlabel("episode"); ax[0, 1].grid(alpha=0.3)

ax[0, 2].plot(ep, c1, lw=0.8, label="c1")
ax[0, 2].plot(ep, c2, lw=0.8, label="c2", ls="--")
ax[0, 2].set_title("Constraint violation  c = max(0, ζ−p_s)")
ax[0, 2].set_xlabel("episode"); ax[0, 2].grid(alpha=0.3); ax[0, 2].legend()

ax[1, 0].plot(ep, lam1, lw=0.8, label="λ1")
ax[1, 0].plot(ep, lam2, lw=0.8, label="λ2", ls="--")
ax[1, 0].set_title("Lagrange multiplier  λ  (cap 5.0)")
ax[1, 0].set_xlabel("episode"); ax[1, 0].grid(alpha=0.3); ax[1, 0].legend()

ax[1, 1].plot(ep, done1, lw=0.8, label="U1")
ax[1, 1].plot(ep, done2, lw=0.8, label="U2", ls="--")
ax[1, 1].set_title("Task-done rate  [% of 200 steps]")
ax[1, 1].set_xlabel("episode"); ax[1, 1].set_ylim(-2, 102)
ax[1, 1].grid(alpha=0.3); ax[1, 1].legend()

ax[1, 2].plot(ep, dxyz1, lw=0.8, label="U1 final Δxyz")
ax[1, 2].plot(ep, dxyz2, lw=0.8, label="U2 final Δxyz", ls="--")
ax[1, 2].set_title("End-of-episode EE position error [m]")
ax[1, 2].set_xlabel("episode"); ax[1, 2].grid(alpha=0.3); ax[1, 2].legend()

fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(RUN_DIR, "convergence.png")
fig.savefig(out, dpi=130)
print(f"saved: {out}  ({len(rows)} episodes parsed)")
