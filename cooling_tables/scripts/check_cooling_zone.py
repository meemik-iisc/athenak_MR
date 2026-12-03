#!/usr/bin/env python3
"""Compare AthenaK single-zone cooling runs (pgen cooling_zone, cool_model = uvb_table)
with an independent integration of the same physics from the original Grackle HDF5 file.

Reference: dy/dt = -(gamma-1) m_u n_H^2 [L_net(n_H, T)] / (rho k_B),  y = T/mu,
L_net = (L-G)_prim + Z (L-G)_metal at fixed z, bilinear in (log n_H, log T) on log rates,
T found from y with the table's mu(n_H, T) (fixed-point iteration). This shares no code
with make_uvb_table.py or the C++ lookup.

Usage: check_cooling_zone.py RUN_DIR CloudyData_UVB=HM2012.h5 out.png [--z 0.96]
Run files are expected as RUN_DIR/n{nH}_f{f}_T{tmu0}.hydro.hst (see the test batch).
"""
import argparse
import glob
import os
import re

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

p = argparse.ArgumentParser()
p.add_argument("rundir")
p.add_argument("h5")
p.add_argument("out")
p.add_argument("--z", type=float, default=0.96)
args = p.parse_args()

KB, MU_AMU, MH, XH, GAM = 1.380649e-16, 1.660538921e-24, 1.67262171e-24, 0.76, 5.0/3.0
T_UNIT, MU_UNIT, T_CODE = 7.216e7, 0.6, 3.086e13     # turb_tcgm units (time unit in s)
T_UNIT = MU_UNIT*MU_AMU*1e16/KB                       # mu m_u (1000 km/s)^2 / k_B

with h5py.File(args.h5, "r") as f:
    a = f["CoolingRates/Metals/Cooling"].attrs
    hd, zz, lT = a["Parameter1"], a["Parameter2"], np.log10(a["Temperature"])
    k = min(np.searchsorted(zz, args.z, side="right") - 1, len(zz) - 2)
    w = (args.z - zz[k])/(zz[k+1] - zz[k])
    g = lambda n: f["CoolingRates/" + n][:, k, :]*(1 - w) + f["CoolingRates/" + n][:, k+1, :]*w
    LP, GP, LM, GM, MMW = (g("Primordial/Cooling"), g("Primordial/Heating"),
                           g("Metals/Cooling"), g("Metals/Heating"), g("Primordial/MMW"))
logs = [np.log10(np.maximum(A, 1e-300)) for A in (LP, GP, LM, GM)]


def bilin(A, x, t):
    fx = np.clip(np.interp(x, hd, np.arange(len(hd))), 0, len(hd) - 1.001)
    ft = np.clip(np.interp(t, lT, np.arange(len(lT))), 0, len(lT) - 1.001)
    i, j = int(fx), int(ft); ax, at = fx - i, ft - j
    return ((1-ax)*(1-at)*A[i, j] + (1-ax)*at*A[i, j+1] + ax*(1-at)*A[i+1, j]
            + ax*at*A[i+1, j+1])


def temp_from_y(x, y):
    T = y*0.6
    for _ in range(60):
        Tn = y*bilin(MMW, x, np.log10(T))
        if abs(Tn/T - 1) < 1e-10:
            break
        T = 0.5*(T + Tn)
    return T


def net(x, Z, T):
    lt = np.log10(T)
    r = [10**bilin(L, x, lt) for L in logs]
    r = [v if v > 1e-200 else 0.0 for v in r]
    return (r[0] - r[1]) + Z*(r[2] - r[3])


def reference(nh, Z, y0, tend):
    x = np.log10(nh)
    rho = nh*MH/XH

    def rhs(t, ly):
        y = 10**ly[0]
        T = temp_from_y(x, y)
        dydt = -(GAM - 1)*MU_AMU*nh*nh*net(x, Z, T)/(rho*KB)
        return [dydt/(y*np.log(10))]
    s = solve_ivp(rhs, (0, tend*T_CODE), [np.log10(y0)], method="LSODA",
                  rtol=1e-6, atol=1e-9, dense_output=True)
    return s


runs = sorted(glob.glob(os.path.join(args.rundir, "*.hydro.hst")))
pat = re.compile(r"n([\d.]+)_f(\d)_T([\de.]+)\.hydro\.hst$")
dens = sorted({float(pat.search(r).group(1)) for r in runs if pat.search(r)}, reverse=True)
fig, axs = plt.subplots(2, len(dens), figsize=(3.0*len(dens), 5.6), sharey=True)
TEXT2 = "#6b6b6b"
COL = {0: "#257de0", 1: "#f47230"}           # f = 0 (0.2 Zsun), f = 1 (Zsun)
print(f"{'run':26s} {'T_end AthenaK':>14s} {'T_end ref':>11s} {'rel.diff':>9s}"
      f" {'max |dlog T| over run':>22s}")
worst = 0.0
for r in runs:
    m = pat.search(r)
    if not m:
        continue
    nh, fw, y0 = float(m.group(1)), int(m.group(2)), float(m.group(3))
    Z = 0.2 + 0.8*fw
    h = np.loadtxt(r)
    t, M, E = h[:, 0], h[:, 2], h[:, 6] - h[:, 7] - h[:, 8] - h[:, 9]   # internal energy
    y = (GAM - 1)*E/M*T_UNIT/MU_UNIT                 # T/mu from the history file
    x = np.log10(nh)
    Tsim = np.array([temp_from_y(x, v) for v in y])
    ref = reference(nh, Z, y0, t[-1])
    Tref = np.array([temp_from_y(x, 10**v) for v in ref.sol(t*T_CODE)[0]])
    dl = np.abs(np.log10(Tsim/Tref))
    rel = Tsim[-1]/Tref[-1] - 1
    worst = max(worst, abs(rel))
    print(f"{os.path.basename(r)[:-10]:26s} {Tsim[-1]:14.4e} {Tref[-1]:11.4e} {rel:9.2%}"
          f" {dl.max():22.3f}")
    col = dens.index(nh)
    ax = axs[0 if y0 > 1e4 else 1, col]
    sel = t > 0
    ax.plot(t[sel]*0.978, Tsim[sel], color=COL[fw], lw=2.4, alpha=0.55)
    ax.plot(t[sel]*0.978, Tref[sel], color=COL[fw], lw=1.0, ls="--")
for c, nh in enumerate(dens):
    axs[0, c].set_title(rf"$n_{{\rm H}}={nh:g}$ cm$^{{-3}}$", fontsize=10)
    for r_ in (0, 1):
        a_ = axs[r_, c]
        a_.set_xscale("log"); a_.set_yscale("log"); a_.grid(True, color="#e4e4e4", lw=0.6)
    axs[1, c].set_xlabel("t [Myr]")
axs[0, 0].set_ylabel("T [K]  (start hot)")
axs[1, 0].set_ylabel("T [K]  (start cold)")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=COL[0], lw=2.4, alpha=0.55),
            Line2D([], [], color=COL[1], lw=2.4, alpha=0.55),
            Line2D([], [], color=TEXT2, lw=1.0, ls="--")],
           [r"AthenaK, $Z=0.2\,Z_\odot$ ($f=0$)", r"AthenaK, $Z=Z_\odot$ ($f=1$)",
            "independent reference (HDF5 + ODE solver)"],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(args.out, dpi=170, facecolor="white")
print(f"max |T_end rel. diff| = {worst:.2%}; wrote {args.out}")
